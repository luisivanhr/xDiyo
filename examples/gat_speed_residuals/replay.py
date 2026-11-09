"""Chronological semi-gradient passes with unchanged scored issuance batches."""
from contextlib import nullcontext
import time,weakref
import numpy as np
import pandas as pd
import torch
from .events import Schedule,Ledger,SlowLedger
from . import core
from temporal_team_gat import make_context
from xdiyo_analytics.graphs.goals import poisson_goal_loss


class ReplayPlan:
    def __init__(self,backend,populations):
        self.backend=backend;self.schedule=Schedule.from_store(backend.store,backend.config);self.frames=populations
        self.groups={'fit':backend.train_groups,'inner':backend.validation_groups}
        self.indices={name:self.schedule.indices(frame) for name,frame in populations.items()}
        scored=set(np.concatenate(list(self.indices.values())).tolist())
        self.warm_indices=np.array([i for i in range(len(self.schedule.frame)) if i not in scored],np.int64)
        self.warm_frame=self.schedule.frame.iloc[self.warm_indices].reset_index(drop=True)
        self.warm_groups=backend._stream(make_context(self.warm_frame,fitting=False))
        self.metadata=weakref.WeakKeyDictionary();self.timeline_cache={};self.metadata_bytes=0;self.metadata_build_seconds=0.

    def group_meta(self,groups,index,phase):
        cache=self.metadata.setdefault(groups,{})
        if index not in cache:
            started=time.perf_counter()
            issue,positions=groups.plan.descriptors[index];frame=groups.plan.metadata.iloc[positions]
            # Use the actual native snapshot row ordering; no new graph trimming.
            teams=set(frame.home_id)|set(frame.away_id)
            snapshot=self.backend.store.snapshot(issue,self.backend.config,teams,_columns=['kickoff_at'])
            rows=snapshot.edges.index.to_numpy(dtype=np.int64,copy=True)
            events=self.warm_indices[positions] if phase=='warmup' else self.indices[phase][positions]
            pairs=frame[['home_id','away_id']].to_numpy(np.int64)
            cache[index]=(rows,events,pairs,int(snapshot.cutoff.value))
            self.metadata_bytes+=rows.nbytes+events.nbytes+pairs.nbytes
            self.metadata_build_seconds+=time.perf_counter()-started
        return cache[index]

    def timeline(self,endpoint):
        if endpoint in self.timeline_cache:return self.timeline_cache[endpoint]
        phases=('fit',) if endpoint=='fit' else ('fit','inner') if endpoint=='inner' else ('fit','inner','outer')
        if endpoint=='outer' and 'outer' not in self.groups:
            self.groups['outer']=self.backend._stream(make_context(self.frames['outer'],fitting=False))
        end=max(t for t,_ in self.groups[endpoint].plan.descriptors);items=[]
        for order,name in enumerate((*phases,'warmup')):
            groups=self.warm_groups if name=='warmup' else self.groups[name]
            for index,(issue,_) in enumerate(groups.plan.descriptors):
                if issue<=end:items.append((issue,order,name,groups,index))
        items.sort(key=lambda row:(row[0],row[1]))
        # An issuance always has the same cutoff. Warmup uses a separate batch.
        self.timeline_cache[endpoint]=items
        return items

    def close(self):
        self.backend.borrow.close_owner(self.warm_groups);self.warm_groups._resident.close()
        if 'outer' in self.groups:
            self.backend.borrow.close_owner(self.groups['outer']);self.groups['outer']._resident.close()


def rollout(backend,endpoint,*,backward=False,retain=False,reference=False):
    """No update occurs here; the caller applies one AdamW step after the pass.

    reference=True uses the native clone leases and reconstructs every overlay;
    it is deliberately independent of the optimized read-only input cache.
    """
    if backward and endpoint!='fit':raise ValueError('Only fitting targets can contribute gradients')
    plan=backend.replay;condition=backend.research_job['residual_condition'];backend.pass_counter+=1
    ledger=(SlowLedger if reference else Ledger)(plan.schedule,model_id=backend.model_version,pass_id=f'g{backend.parameter_generation}/p{backend.pass_counter}/{endpoint}')
    phases=('fit',) if endpoint=='fit' else ('fit','inner') if endpoint=='inner' else ('fit','inner','outer')
    output={name:dict(probability=np.empty((len(plan.frames[name]),3)),rates=np.empty((len(plan.frames[name]),2)),
        logits=np.empty((len(plan.frames[name]),3)),ce=np.empty(len(plan.frames[name])),goal=np.empty(len(plan.frames[name])),
        seen=np.zeros(len(plan.frames[name]),np.int64)) for name in phases}
    support_rows=[];latencies=[];scalars=[];timing=dict(warmup_seconds=0.,fitting_seconds=0.,inner_seconds=0.,outer_seconds=0.,
        result_processing_seconds=0.,overlay_seconds=0.,forecast_seconds=0.,input_lease_seconds=0.)
    started=time.perf_counter();total_weight=backend.train_weights.sum() if backward else None
    metadata_before=plan.metadata_build_seconds
    first_fit_cut=min(plan.schedule.cut_ns[plan.indices['fit']]);prefit_seconds=0.;calls=0;edge_available=edge_total=0
    for issue,_,phase,groups,index in plan.timeline(endpoint):
        t=time.perf_counter();cut=backend.config.history_cutoff(issue).value;ledger.advance(cut)
        result_seconds=time.perf_counter()-t;timing['result_processing_seconds']+=result_seconds
        t=time.perf_counter();rows,events,teams,cutoff=plan.group_meta(groups,index,phase)
        q,support,latest=ledger.decoder(teams,condition)
        manager=groups.lease(index) if reference else None
        # Borrowed base inputs are immutable. Every pass owns its dynamic overlay.
        lease=manager if reference else backend._group_lease(groups,index)
        lease_started=time.perf_counter()
        with lease as value:
            timing['input_lease_seconds']+=time.perf_counter()-lease_started
            group=value if reference else value[0]
            positions,data,home,away,fixture=group;overlay=dict(data)
            if condition=='R_EDGE':
                residual=ledger.residual[rows].copy();overlay['edge_residual']=torch.as_tensor(residual,device=backend.device)
                edge_available+=int(residual[:,2].sum());edge_total+=len(rows)
                assert len(rows)==len(data['receiver'])
            elif condition in ('R_LAST','R_EWMA5'):overlay['decoder_residual']=torch.as_tensor(q.copy(),device=backend.device)
            overlay_seconds=time.perf_counter()-t;timing['overlay_seconds']+=overlay_seconds
            score=phase!='warmup';grad=backward and phase=='fit';t=time.perf_counter()
            with (nullcontext() if grad else torch.no_grad()):
                if score:
                    logits,rates=backend.model(overlay,home,away,fixture,return_goals=True)
                    if phase in ('fit','inner'):
                        target=backend.train_targets if phase=='fit' else backend.validation_targets
                        goals=backend.train_goals if phase=='fit' else backend.validation_goals
                        ix=backend.index(groups,index,positions)
                        per_ce=torch.nn.functional.cross_entropy(logits,target[ix],reduction='none');per_goal=poisson_goal_loss(rates,goals[ix])
                    else:
                        f=plan.frames[phase].iloc[positions]
                        target=torch.as_tensor(core.truth(f),device=backend.device)
                        goals=torch.as_tensor(f[['goals_for','goals_against']].to_numpy(np.float32),device=backend.device)
                        per_ce=torch.nn.functional.cross_entropy(logits,target,reduction='none');per_goal=poisson_goal_loss(rates,goals)
                    if grad:
                        weights=backend.train_weights[ix]
                        outcome=(per_ce*weights).sum()/total_weight;auxiliary=(per_goal*weights).sum()/total_weight
                        objective=outcome if backend.config.goal_auxiliary.beta==0 else outcome+backend.config.goal_auxiliary.beta*auxiliary
                        objective.backward();scalars.extend((outcome.detach(),auxiliary.detach()))
                    # Feedback uses the unnormalized raw float32 softmax values, detached once.
                    if backend.changes.pack_validation:
                        packed=torch.cat((logits.detach(),logits.detach().softmax(1),rates.detach(),per_ce.detach()[:,None],per_goal.detach()[:,None]),1).cpu().numpy()
                        logit_values,p,rate_values,ce_values,goal_values=packed[:,:3],packed[:,3:6],packed[:,6:8],packed[:,8],packed[:,9]
                    else:
                        logit_values=logits.detach().cpu().numpy();p=logits.detach().softmax(1).cpu().numpy()
                        rate_values=rates.detach().cpu().numpy();ce_values=per_ce.detach().cpu().numpy();goal_values=per_goal.detach().cpu().numpy()
                    dst=output[phase];dst['logits'][positions]=logit_values;dst['probability'][positions]=p
                    dst['rates'][positions]=rate_values;dst['ce'][positions]=ce_values;dst['goal'][positions]=goal_values;dst['seen'][positions]+=1
                else:
                    logits=backend.model(overlay,home,away,fixture)
                    p=logits.detach().softmax(1).cpu().numpy()
            seconds=time.perf_counter()-t
            timing['forecast_seconds']+=seconds
            timing[{'warmup':'warmup_seconds','fit':'fitting_seconds','inner':'inner_seconds','outer':'outer_seconds'}[phase]]+=seconds
            if cut<first_fit_cut:prefit_seconds+=seconds
            ledger.forecast(events,p,cutoff);calls+=1
            if retain and score:
                entry=pd.DataFrame(dict(position=positions,phase=phase,cutoff_at=pd.Timestamp(cutoff,tz='UTC'),
                    home_support=support[:,0],away_support=support[:,1],home_last=pd.to_datetime(latest[:,0],utc=True),away_last=pd.to_datetime(latest[:,1],utc=True)))
                entry[[f'state_{i}' for i in range(6)]]=q;support_rows.append(entry)
            if retain:latencies.append(dict(phase=phase,issuance_at=issue,fixtures=len(events),result_seconds=result_seconds,
                overlay_and_input_seconds=overlay_seconds,forward_and_transfer_seconds=seconds,
                initialized_state_forecast_seconds=overlay_seconds+seconds))
    for name,values in output.items():assert (values['seen']==1).all(),f'{name}: target population changed'
    weighted=torch.stack(scalars).cpu().tolist() if scalars else []
    timing.update(total_seconds=time.perf_counter()-started,prefit_filter_seconds=prefit_seconds,groups=calls,
        immutable_metadata_build_seconds=plan.metadata_build_seconds-metadata_before,
        static_metadata_bytes=plan.metadata_bytes,edge_residual_available=edge_available,edge_residual_total=edge_total,
        input_cache=backend.cache_receipt())
    result=dict(output=output,weighted_ce=sum(weighted[::2]) if weighted else None,
        weighted_goal=sum(weighted[1::2]) if weighted else None,timing=timing,ledger=ledger.receipt(detailed=retain))
    if retain:result.update(forecast_ledger=ledger.export(),state_audit=pd.concat(support_rows,ignore_index=True) if support_rows else pd.DataFrame(),latencies=pd.DataFrame(latencies))
    return result
