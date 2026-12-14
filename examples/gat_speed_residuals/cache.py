"""Study-internal pinned read-only borrowing; public clone leases stay unchanged."""
from collections import OrderedDict
from contextlib import contextmanager
from types import MappingProxyType
import weakref
import numpy as np
import torch
from xdiyo_analytics.graphs.streaming import prepare_group
from xdiyo_analytics.training.residency import tensor_bytes

def tensors(value):
    if isinstance(value,torch.Tensor):yield value
    elif isinstance(value,(dict,MappingProxyType)):
        for v in value.values():yield from tensors(v)
    elif isinstance(value,(tuple,list)):
        for v in value:yield from tensors(v)

def immutable(value,device):
    if isinstance(value,torch.Tensor):return value.to(device,copy=True)
    if isinstance(value,dict):return MappingProxyType({k:immutable(v,device) for k,v in value.items()})
    if isinstance(value,(tuple,list)):return tuple(immutable(v,device) for v in value)
    if isinstance(value,np.ndarray):
        result=value.copy();result.setflags(write=False);return result
    return value

class BorrowCache:
    """One backend owns the aggregate budget for fit/inner/warmup input owners.

    Pinned entries are never evicted. Closing an owner retires pinned storage
    until its last lease ends. No learned or recurrent value enters this cache.
    Tensor mutation checks are enabled for correctness runs, disabled in timings.
    """
    def __init__(self,device,policy,*,audit=False):
        self.device=str(device);self.policy=policy;self.audit=audit;self.entries=OrderedDict()
        self.resident=self.transient=self.peak=self.hits=self.misses=self.evictions=0
        self.closed=False

    def _drop(self,key):
        entry=self.entries.pop(key);self.resident-=entry['bytes'];self.evictions+=1

    def _trim(self,needed):
        for key,entry in list(self.entries.items()):
            dead=key[0]() is None
            if not entry['pins'] and (dead or entry['retired'] or self.resident+self.transient+needed>self.policy.max_bytes):self._drop(key)

    @contextmanager
    def lease(self,owner,index):
        if self.closed:raise RuntimeError('Borrow cache closed')
        key=(weakref.ref(owner),owner._time_encoding_key,owner._fixture_encoding_key,owner._phase_encoding_key,index)
        self._trim(0);entry=self.entries.get(key);temporary=0
        if entry is not None and entry['retired']:raise RuntimeError('Input owner was closed')
        if entry is None:
            self.misses+=1
            plan=getattr(owner,'_fixed_plan',owner.plan);pre=getattr(owner,'_fixed_preprocessor',owner.preprocessor)
            cpu=prepare_group(plan.raw(index,columns=pre.snapshot_columns(plan.store)),pre,'cpu',plan.store,reconstruction_targets=owner.reconstruction_targets)
            size=tensor_bytes(cpu);self._trim(size)
            free=torch.cuda.mem_get_info(self.device)[0] if self.device.startswith('cuda') else float('inf')
            cacheable=self.resident+self.transient+size<=self.policy.max_bytes and free>=self.policy.headroom_bytes+size
            value=immutable(cpu,self.device);del cpu
            entry=dict(value=value,bytes=size,pins=0,retired=False)
            if cacheable:self.entries[key]=entry;self.resident+=size
            else:temporary=size;self.transient+=size
        else:self.hits+=1;self.entries.move_to_end(key)
        entry['pins']+=1;self.peak=max(self.peak,self.resident+self.transient)
        value=entry['value'];versions=[(t,t._version) for t in tensors(value)] if self.audit else []
        try:yield value
        finally:
            changed=any(t._version!=version for t,version in versions)
            entry['pins']-=1;self.transient-=temporary
            if not temporary and entry['retired'] and not entry['pins']:self._drop(key)
            if changed:raise RuntimeError('Audited consumer mutated borrowed static tensors')

    def close_owner(self,owner):
        for key,entry in list(self.entries.items()):
            if key[0]() is owner:
                if entry['pins']:entry['retired']=True
                else:self._drop(key)

    def close(self):
        self.closed=True
        for key,entry in list(self.entries.items()):
            if entry['pins']:entry['retired']=True
            else:self._drop(key)

    def stats(self):return {k:getattr(self,k) for k in ('resident','transient','peak','hits','misses','evictions')}
