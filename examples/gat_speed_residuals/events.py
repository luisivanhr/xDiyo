"""Frozen issuance schedule and model-owned, detached result innovations.

Labels are read only by consume(). Forecasts are immutable after issuance.
All arithmetic below is float32, with separate multiply and add for EWMA.
"""
from bisect import bisect_left
from dataclasses import dataclass
import heapq
import numpy as np
import pandas as pd
from . import core

RHO=np.float32(2.**(-1./5.))
ONE_MINUS_RHO=np.float32(1.)-RHO
SCHEMA=dict(version=1,forecast_order=['home','draw','away'],feedback_source='own_raw_hda',
    gradient_policy='detached_feedback_full_population_update',dtype='float32',
    edge=['receiver_win_residual','receiver_draw_residual','available'],
    decoder=['home_win','home_draw','away_win','away_draw','home_available','away_available'],
    ewma=dict(half_life_matches=5,rho=float(RHO),one_minus_rho=float(ONE_MINUS_RHO),initialization='zero',
        normalized=False,arithmetic='float32 multiply(rho,state), multiply(1-rho,residual), then add; no fusion'),
    result_eligibility='native finished AND kickoff < cutoff AND available_at <= cutoff',
    ordering=['actual_kickoff','event_id','competition_id','season_id'],team_identity='stable team_id; no season reset')


def innovations(probability,outcome):
    p=np.asarray(probability,dtype=np.float32)
    if p.shape!=(3,) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('Invalid raw issued probabilities')
    if outcome not in (0,1,2):raise ValueError('Invalid outcome')
    return np.array([np.float32(outcome==0)-p[0],np.float32(outcome==1)-p[1]],dtype=np.float32),np.array([
        np.float32(outcome==2)-p[2],np.float32(outcome==1)-p[1]],dtype=np.float32)


def ewma(values):
    state=np.zeros(2,dtype=np.float32)
    for value in values:state=np.add(np.multiply(RHO,state),np.multiply(ONE_MINUS_RHO,value),dtype=np.float32)
    return state


@dataclass
class Schedule:
    frame:pd.DataFrame
    keys:tuple
    key_index:dict
    issue_ns:np.ndarray
    cut_ns:np.ndarray
    kick_ns:np.ndarray
    available_ns:np.ndarray
    eligible:np.ndarray
    teams:np.ndarray
    outcomes:np.ndarray
    directed_rows:np.ndarray
    row_count:int
    missing:tuple=()

    @classmethod
    def from_store(cls,store,config):
        source=store._history;rows=np.flatnonzero(source.side.eq('home').to_numpy())
        frame=source.iloc[rows].rename(columns={'team_id':'home_id','opponent_id':'away_id'}).reset_index(drop=True)
        identities=tuple(core.keys(frame));assert len(set(identities))==len(frame)
        issue=store.issue_times(frame,config);store.assert_targets_unobserved(frame,issue,config)
        key_index={k:i for i,k in enumerate(identities)}
        row_by_key={(key,int(team)):i for i,(key,team) in enumerate(zip(core.keys(source),source.team_id))}
        directed=np.array([[row_by_key[(key,int(h))],row_by_key[(key,int(a))]] for key,h,a in zip(identities,frame.home_id,frame.away_id)],dtype=np.int64)
        result=cls(frame,identities,key_index,issue.array.as_unit('ns').asi8,
            np.array([config.history_cutoff(t).value for t in issue],dtype=np.int64),store._kickoff_ns[rows].copy(),
            store._available_ns[rows].copy(),store._finished[rows].copy(),frame[['home_id','away_id']].to_numpy(np.int64),
            core.truth(frame),directed,len(source))
        assert np.array_equal(store._available_ns[directed[:,0]],store._available_ns[directed[:,1]])
        assert np.array_equal(store._finished[directed[:,0]],store._finished[directed[:,1]])
        return result

    def indices(self,frame):return np.array([self.key_index[k] for k in core.keys(frame)],dtype=np.int64)

    def receipt(self):
        return dict(fixtures=len(self.frame),directed_rows=self.row_count,missing_original_forecast_context=list(self.missing),
            first_kickoff=pd.Timestamp(int(self.kick_ns.min()),tz='UTC').isoformat(),
            first_issuance=pd.Timestamp(int(self.issue_ns.min()),tz='UTC').isoformat(),
            native_finished=int(self.eligible.sum()),schema=SCHEMA)


class Ledger:
    """One model/pass only. No tensor with an autograd graph can enter this object."""
    def __init__(self,schedule,*,model_id,pass_id):
        self.schedule=schedule;self.model_id=model_id;self.pass_id=pass_id;n=len(schedule.frame)
        self.probability=np.full((n,3),np.nan,np.float32);self.issued=np.zeros(n,bool);self.consumed=np.zeros(n,bool)
        self.residual=np.zeros((schedule.row_count,3),np.float32);self.pending=[];self.teams={}
        self.cutoff=np.iinfo(np.int64).min;self.delayed_inserts=0;self.consumption_cut=np.full(n,np.iinfo(np.int64).min,np.int64)
        self.unavailable_reasons={};self.result_seconds=0.;self.forecast_count=0

    def forecast(self,indices,probability,cutoff):
        indices=np.asarray(indices,dtype=np.int64);p=np.array(probability,dtype=np.float32,copy=True)
        if len(np.unique(indices))!=len(indices) or self.issued[indices].any():raise ValueError('Fixture forecast repeated')
        if p.shape!=(len(indices),3) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():raise ValueError('Invalid raw forecast')
        if not np.allclose(p.sum(1),1.,atol=2e-7,rtol=0):raise ValueError('Raw HDA probabilities must sum to one')
        if not (self.schedule.cut_ns[indices]==cutoff).all():raise ValueError('Forecast does not use its original cutoff')
        if (self.schedule.kick_ns[indices]<cutoff).any():raise ValueError('Cannot issue an already played fixture')
        self.probability[indices]=p;self.issued[indices]=True;self.forecast_count+=len(indices)
        for index in indices:
            i=int(index);available=int(self.schedule.available_ns[i]);kick=int(self.schedule.kick_ns[i])
            if self.schedule.eligible[i] and available!=np.iinfo(np.int64).min:
                heapq.heappush(self.pending,(max(available,kick+1),self.schedule.keys[i],i))
            else:self.unavailable_reasons[i]='native unfinished or unknown result release'

    def advance(self,cutoff):
        if cutoff<self.cutoff:raise ValueError('Result clock moved backwards')
        self.cutoff=int(cutoff)
        while self.pending and self.pending[0][0]<=cutoff:
            _,_,i=heapq.heappop(self.pending);self.consume(i,cutoff)

    def consume(self,i,cutoff):
        s=self.schedule
        if self.consumed[i]:raise ValueError('Fixture result consumed twice')
        if not self.issued[i]:raise ValueError('Result has no original issued forecast')
        if not (s.eligible[i] and s.kick_ns[i]<cutoff and np.iinfo(np.int64).min<s.available_ns[i]<=cutoff):raise ValueError('Unavailable result')
        home,away=innovations(self.probability[i],int(s.outcomes[i]))
        self.residual[s.directed_rows[i,0]]=[*home,1.];self.residual[s.directed_rows[i,1]]=[*away,1.]
        key=s.keys[i];order=(int(s.kick_ns[i]),int(key[2]),int(key[0]),int(key[1]))
        for team,value in zip(s.teams[i],(home,away)):
            entry=self.teams.setdefault(int(team),dict(order=[],values=[],events=[],ewma=np.zeros(2,np.float32)))
            position=bisect_left(entry['order'],order)
            if position<len(entry['order']) and entry['order'][position]==order:raise ValueError('Duplicate team perspective')
            entry['order'].insert(position,order);entry['values'].insert(position,value);entry['events'].insert(position,int(i))
            if position==len(entry['order'])-1:
                entry['ewma']=np.add(np.multiply(RHO,entry['ewma']),np.multiply(ONE_MINUS_RHO,value),dtype=np.float32)
            else:self.delayed_inserts+=1;entry['ewma']=ewma(entry['values'])
        self.consumed[i]=True;self.consumption_cut[i]=cutoff

    def decoder(self,teams,condition):
        output=np.zeros((len(teams),6),np.float32);support=np.zeros((len(teams),2),np.int64)
        latest=np.full((len(teams),2),np.iinfo(np.int64).min,np.int64)
        for row,pair in enumerate(teams):
            for side,team in enumerate(pair):
                entry=self.teams.get(int(team))
                if entry:
                    output[row,side*2:side*2+2]=entry['ewma'] if condition=='R_EWMA5' else entry['values'][-1]
                    output[row,4+side]=1.;support[row,side]=len(entry['values']);latest[row,side]=entry['order'][-1][0]
        return output,support,latest

    def export(self):
        s=self.schedule;frame=s.frame[list(core.MATCH_KEYS)+['home_id','away_id','kickoff_at','competition_id','season_id']].copy()
        frame=frame.loc[:,~frame.columns.duplicated()];frame[['p_home','p_draw','p_away']]=self.probability
        frame['issued']=self.issued;frame['consumed']=self.consumed
        frame['issuance_at']=pd.to_datetime(s.issue_ns,utc=True);frame['cutoff_at']=pd.to_datetime(s.cut_ns,utc=True)
        frame['result_available_at']=pd.to_datetime(s.available_ns,utc=True);frame['consumption_cutoff']=pd.to_datetime(self.consumption_cut,utc=True)
        frame[['home_win_residual','home_draw_residual','home_available']]=self.residual[s.directed_rows[:,0]]
        frame[['away_win_residual','away_draw_residual','away_available']]=self.residual[s.directed_rows[:,1]]
        frame['model_id']=self.model_id;frame['pass_id']=self.pass_id
        frame['missing_reason']=[self.unavailable_reasons.get(i,'' if self.issued[i] else 'not issued in this prefix') for i in range(len(frame))]
        return frame.loc[self.issued].copy()

    def receipt(self,*,detailed=False):
        # Exclude the immutable schedule and object allocator overhead. This is
        # retained-state storage, measured only on reporting replays.
        state_bytes=None
        if detailed:
            import sys
            seen=set()
            def size(value):
                if id(value) in seen:return 0
                seen.add(id(value));result=sys.getsizeof(value)
                if isinstance(value,dict):result+=sum(size(k)+size(v) for k,v in value.items())
                elif isinstance(value,(list,tuple,set)):result+=sum(size(v) for v in value)
                return result
            state_bytes=size((self.probability,self.issued,self.consumed,self.residual,self.consumption_cut,self.pending,self.teams,self.unavailable_reasons))
        return dict(issued=int(self.issued.sum()),consumed=int(self.consumed.sum()),pending=len(self.pending),teams_with_support=len(self.teams),
            delayed_insertions=self.delayed_inserts,array_bytes=sum(v.nbytes for v in (self.probability,self.issued,self.consumed,self.residual,self.consumption_cut)),
            estimated_dynamic_state_bytes=state_bytes,dynamic_state_estimate='Python getsizeof with deduplicated objects; immutable schedule and allocator overhead excluded',
            model_id=self.model_id,pass_id=self.pass_id,cutoff=self.cutoff)


class SlowLedger(Ledger):
    """Verification oracle: rebuild all eligible team sequences at every cutoff.

    This deliberately does not use the production heap/incremental insertion
    algorithm. Innovation and float32 EWMA arithmetic remain the single contract.
    """
    def advance(self,cutoff):
        if cutoff<self.cutoff:raise ValueError('Result clock moved backwards')
        s=self.schedule;self.cutoff=int(cutoff)
        eligible=self.issued&s.eligible&(s.kick_ns<cutoff)&(s.available_ns<=cutoff)&(s.available_ns!=np.iinfo(np.int64).min)
        new=eligible&~self.consumed;self.consumption_cut[new]=cutoff
        self.consumed=eligible.copy();self.residual.fill(0);self.teams={}
        rows=sorted(np.flatnonzero(eligible),key=lambda i:(s.kick_ns[i],s.keys[i][2],s.keys[i][0],s.keys[i][1]))
        for i in rows:
            pair=innovations(self.probability[i],int(s.outcomes[i]));key=s.keys[i]
            order=(int(s.kick_ns[i]),int(key[2]),int(key[0]),int(key[1]))
            for side,(team,value) in enumerate(zip(s.teams[i],pair)):
                self.residual[s.directed_rows[i,side]]=[*value,1.]
                entry=self.teams.setdefault(int(team),dict(order=[],values=[],events=[]))
                entry['order'].append(order);entry['values'].append(value);entry['events'].append(int(i))
        for entry in self.teams.values():entry['ewma']=ewma(entry['values'])
        self.pending=[item for item in self.pending if not eligible[item[2]]];heapq.heapify(self.pending)
