"""Separately gated acceleration of the actual accepted corners backend."""
from contextlib import contextmanager
from dataclasses import dataclass,asdict
import time,weakref
import numpy as np
import torch
from gat_corners_propagation.backend import AllLeagueBackend as ReferenceBackend
from gat_corners_propagation import core as corners,metrics
from xdiyo_analytics.graphs.execution import configured_execution
from xdiyo_analytics.graphs.streaming import PreparedGroups
from xdiyo_analytics.graphs.goals import goal_loss,poisson_goal_loss
from .cache import BorrowCache
from .network import LeanNetwork

@dataclass(frozen=True)
class Changes:
    omit_diagnostic_replay:bool=True
    pack_validation:bool=True
    cache_indices:bool=True
    borrow_inputs:bool=True
    omit_unused:bool=True

class SpeedBackend(ReferenceBackend):
    def __init__(self,*args,changes=None,audit_borrow=False,**kwargs):
        self.changes=changes or Changes();self._indices=weakref.WeakKeyDictionary();self._device_positions=False
        super().__init__(*args,**kwargs)
        self.borrow=BorrowCache(self.device,self.input_cache_policy,audit=audit_borrow)

    def initialize(self,context):
        super().initialize(context)
        assert self.config.temporal_mode=='time_features' and self.config.sender_state_mode=='updated'
        assert self.config.heatmaps is None and self.config.statistics_forecast is None and self.config.boundary_memory is None
        assert self.config.goal_auxiliary.architecture=='linear'
        if self.changes.omit_unused:self.model.__class__=LeanNetwork

    def index(self,groups,i,positions):
        if not self.changes.cache_indices:return torch.as_tensor(positions,device=self.device)
        cache=self._indices.setdefault(groups,{})
        if i not in cache:cache[i]=torch.as_tensor(np.array(positions,copy=True),dtype=torch.long,device=self.device)
        return cache[i]

    @contextmanager
    def _group_lease(self,groups,index,replay=None):
        manager=self.borrow.lease(groups,index) if self.changes.borrow_inputs and type(groups) is PreparedGroups and replay is None else None
        if manager is None:
            with super()._group_lease(groups,index,replay) as (group,owned):
                if self._device_positions:group=(self.index(groups,index,group[0]),*group[1:])
                yield group,owned
        else:
            with manager as group:
                if self._device_positions:group=(self.index(groups,index,group[0]),*group[1:])
                yield group,groups.reconstruction_targets

    @configured_execution
    def _loss(self,groups,targets,weights,backward=False):
        if backward or groups is not self.validation_groups:
            old=self._device_positions;self._device_positions=self.changes.cache_indices
            try:return super()._loss(groups,targets,weights,backward)
            finally:self._device_positions=old
        if not self.changes.pack_validation:return super()._loss(groups,targets,weights,backward)
        if not torch.equal(weights,weights[0].expand_as(weights)):raise ValueError('Equal validation weights required')
        n=len(targets);losses=np.empty(n);goals=np.empty(n);probability=np.empty((n,3));rates=np.empty((n,2));seen=np.zeros(n,np.int64)
        with torch.no_grad():
            for i in range(len(groups)):
                with self._group_lease(groups,i) as (group,_):
                    positions,data,home,away,fixture=group;ix=self.index(groups,i,positions)
                    logits,goal_rates=self.model(data,home,away,fixture,return_goals=True)
                    ce=torch.nn.functional.cross_entropy(logits,targets[ix],reduction='none')
                    goal=poisson_goal_loss(goal_rates,self.validation_goals[ix]);p=torch.softmax(logits,dim=1)
                    # Concatenation changes neither float32 arithmetic nor the CPU float64 reductions.
                    packed=torch.cat((ce[:,None],goal[:,None],p,goal_rates),dim=1).cpu().numpy()
                    losses[positions]=packed[:,0];goals[positions]=packed[:,1];probability[positions]=packed[:,2:5];rates[positions]=packed[:,5:]
                    seen[positions]+=1;self._validation_forward_calls+=1
        assert (seen==1).all()
        self._inner_summary=metrics.summarize(losses,self._validation_leagues)
        self._inner_summary['rps']=float(metrics.rps(probability,targets.cpu().numpy()).mean())
        self._inner_probability=probability;self._inner_rates=rates;self._goal_loss=float(goals.mean())
        return self._inner_summary['micro']

    def checkpoint_metrics(self,monitor,values):
        if not self.changes.omit_diagnostic_replay:return super().checkpoint_metrics(monitor,values)
        if monitor!=corners.MONITOR:raise ValueError('Only the accepted inner CE selects checkpoints')
        values=dict(values)
        for name,new in [('train_loss','pre_update_train_ce'),('train_goal_loss','pre_update_train_goal_loss'),
                         ('train_regularization','pre_update_train_regularization'),('train_objective','pre_update_train_objective')]:
            values[new]=values.pop(name)
        values[corners.MONITOR]=values['validation_loss']
        assert values[corners.MONITOR]==self._inner_summary['micro']
        values['all13_inner_raw_hda_ce_macro']=self._inner_summary['macro'];values['all13_inner_raw_rps_micro']=self._inner_summary['rps']
        values.update({f'inner_raw_ce_league_{league}':v for league,v in self._inner_summary['per_league'].items()})
        if not all(np.isfinite(v) for v in values.values()):raise FloatingPointError('Nonfinite computed diagnostic')
        if str(self.device).startswith('cuda'):torch.cuda.synchronize(self.device)
        values['update_seconds']=time.perf_counter()-self._update_started
        with torch.no_grad():
            values['league_prior_norm']=float(self.model.league.weight.norm());values['entry_prior_norm']=float(self.model.entry.weight.norm())
            values['parameter_norm']=float(torch.sqrt(sum(v.square().sum() for v in self.model.parameters())))
        return values

    def close(self):
        self.borrow.close()
        for name in ('train_groups','validation_groups'):
            groups=getattr(self,name,None)
            if groups is not None:groups._resident.close()
