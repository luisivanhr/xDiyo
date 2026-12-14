"""Study-local optional recurrence. Native defaults and archived models are untouched."""
from dataclasses import asdict
from pathlib import Path
from hashlib import sha256
import json,time
import numpy as np
import torch
from . import core
from .speed import SpeedBackend,Changes
from .network import install_residual
from .events import SCHEMA
from .replay import ReplayPlan,rollout
from gat_corners_propagation import metrics
from xdiyo_analytics.graphs.execution import configured_execution
from xdiyo_analytics.graphs.goal_network import optimizer_groups


class ResidualBackend(SpeedBackend):
    def __init__(self,run,job,store=None,*,changes=None):
        self.research_run=Path(run);self.research_job=job;self.parameter_generation=0;self.pass_counter=0;self.replay=None
        if changes is None:
            changes=Changes(**json.loads((Path(run)/'00_speedup/accepted_changes.json').read_text())['changes'])
        super().__init__(core.PARENT,core.protocol(),store or core.store_for(job),core.parent_job(job),changes=changes)

    def initialize(self,context):
        super().initialize(context)
        common={n:p.detach().clone() for n,p in self.model.state_dict().items()}
        install_residual(self.model,self.research_job['residual_condition'])
        if self.research_job['residual_condition']!='R_NONE':
            from .model_policy import ScientificNetwork
            self.model.__class__=ScientificNetwork;self.model.omit_unused=self.changes.omit_unused
        assert all(torch.equal(v,self.model.state_dict()[n]) for n,v in common.items())
        self.optimizer=torch.optim.AdamW(optimizer_groups(self.model,self.config),lr=self.config.learning_rate,weight_decay=self.config.weight_decay)
        self.refresh_version()
        started=time.perf_counter();self.replay=ReplayPlan(self,core.populations(self.research_run,self.research_job['fold']))
        self.replay_preparation_seconds=time.perf_counter()-started

    def refresh_version(self):
        super().refresh_version()
        self.model_version=sha256((self.model_version+json.dumps(dict(condition=self.research_job['residual_condition'],schema=SCHEMA),sort_keys=True)).encode()).hexdigest()
        self.parameter_generation+=1
        # Only immutable inputs persist. Every rollout constructs a fresh ledger.
        self.last_rollout=None

    @configured_execution
    def _loss(self,groups,targets,weights,backward=False):
        endpoint='fit' if groups is self.train_groups else 'inner' if groups is self.validation_groups else None
        if endpoint is None:raise ValueError('Unknown supervised population')
        result=rollout(self,endpoint,backward=backward);self.last_rollout=result
        if backward:self.gradient_timing=result['timing'];self._goal_loss=result['weighted_goal'];return result['weighted_ce']
        if endpoint=='inner':
            values=result['output']['inner'];self._inner_summary=metrics.summarize(values['ce'],self._validation_leagues)
            self._inner_summary['rps']=float(metrics.rps(values['probability'],targets.cpu().numpy()).mean())
            self._inner_probability=values['probability'];self._inner_rates=values['rates'];self.post_update_timing=result['timing']
            self.post_update_fit=dict(ce=float(result['output']['fit']['ce'].mean()),goal=float(result['output']['fit']['goal'].mean()))
            self._goal_loss=float(values['goal'].mean());return self._inner_summary['micro']
        self._goal_loss=float(result['output']['fit']['goal'].mean());return float(result['output']['fit']['ce'].mean())

    @configured_execution
    def step(self):
        self._update_started=time.perf_counter();self.model.train();self.optimizer.zero_grad(set_to_none=True)
        train_ce=self._loss(self.train_groups,self.train_targets,self.train_weights,True);train_goal=self._goal_loss
        penalty=self.config.prior_penalty*(self.model.league.weight.square().sum()+self.model.entry.weight.square().sum())
        penalty.backward();self.optimizer.step();self.refresh_version()
        regularization=float(penalty.detach());values=dict(train_loss=train_ce,train_goal_loss=train_goal,train_regularization=regularization,
            train_objective=train_ce+self.config.goal_auxiliary.beta*train_goal+regularization)
        self.model.eval()
        with torch.no_grad():
            val=self._loss(self.validation_groups,self.validation_targets,self.validation_weights)
            current=float(self.config.prior_penalty*(self.model.league.weight.square().sum()+self.model.entry.weight.square().sum()))
        values.update(validation_loss=val,validation_goal_loss=self._goal_loss,validation_regularization=current,
            validation_objective=val+self.config.goal_auxiliary.beta*self._goal_loss+current)
        return values

    def checkpoint_metrics(self,monitor,values):
        if monitor!=core.MONITOR:raise ValueError('Only inner raw outcome CE selects checkpoints')
        values=dict(values)
        for name,new in [('train_loss','pre_update_train_ce'),('train_goal_loss','pre_update_train_goal_loss'),
                         ('train_regularization','pre_update_train_regularization'),('train_objective','pre_update_train_objective')]:values[new]=values.pop(name)
        values.update(post_update_train_ce=self.post_update_fit['ce'],post_update_train_goal_loss=self.post_update_fit['goal'])
        values[core.MONITOR]=values['validation_loss'];values['all13_inner_raw_hda_ce_macro']=self._inner_summary['macro'];values['all13_inner_raw_rps_micro']=self._inner_summary['rps']
        values.update({f'inner_raw_ce_league_{league}':v for league,v in self._inner_summary['per_league'].items()})
        values.update(gradient_pass_seconds=self.gradient_timing['total_seconds'],post_update_filter_seconds=self.post_update_timing['warmup_seconds']+self.post_update_timing['fitting_seconds'],
            inner_scoring_seconds=self.post_update_timing['inner_seconds'],gradient_prefit_seconds=self.gradient_timing['prefit_filter_seconds'],
            gradient_metadata_build_seconds=self.gradient_timing['immutable_metadata_build_seconds'],
            post_update_metadata_build_seconds=self.post_update_timing['immutable_metadata_build_seconds'],
            input_lease_seconds=self.gradient_timing['input_lease_seconds']+self.post_update_timing['input_lease_seconds'],
            input_overlay_and_metadata_seconds=self.gradient_timing['overlay_seconds']+self.post_update_timing['overlay_seconds'],
            required_post_update_pass_seconds=self.post_update_timing['total_seconds'])
        if not all(np.isfinite(v) for v in values.values()):raise FloatingPointError('Nonfinite recurrent fitting diagnostic')
        if str(self.device).startswith('cuda'):torch.cuda.synchronize(self.device)
        values['update_seconds']=time.perf_counter()-self._update_started
        with torch.no_grad():
            values['league_prior_norm']=float(self.model.league.weight.norm());values['entry_prior_norm']=float(self.model.entry.weight.norm())
            values['parameter_norm']=float(torch.sqrt(sum(v.square().sum() for v in self.model.parameters())))
        return values

    @configured_execution
    def selected_replay(self,endpoint='inner',*,retain=True,public=False,reference=False):
        if public:
            from temporal_team_gat import make_context
            self._boundary(self._validate(make_context(self.replay.frames[endpoint],fitting=False)))
        old=self.model.training;self.model.eval()
        try:
            with torch.no_grad():return rollout(self,endpoint,retain=retain,reference=reference)
        finally:self.model.train(old)

    def close(self):
        if self.replay is not None:self.replay.close()
        super().close()

    def cache_receipt(self):
        if self.changes.borrow_inputs:
            return dict(kind='internal_readonly_borrow',**self.borrow.stats())
        pool=self.train_groups._resident.pool
        if pool is None:return dict(kind='native_uncached',resident=0,transient=0,hits=0,misses=0)
        with pool.lock:
            return dict(kind='native_clone_pool',resident=pool.resident,transient=pool.transient,hits=pool.hits,misses=pool.misses,
                counter_scope='cumulative process pool; resident bytes cover all live owners')
