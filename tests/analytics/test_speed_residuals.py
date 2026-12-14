"""Exact unchanged-model checks and immutable borrowing ownership contracts."""
from pathlib import Path
from dataclasses import replace
import sys,weakref
import numpy as np
import pytest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'examples'))
from gat_example_fixtures import synthetic_parent_protocol
from gat_speed_residuals.speed import SpeedBackend,Changes,ReferenceBackend
from gat_speed_residuals.cache import BorrowCache
from gat_speed_residuals.network import LeanNetwork,install_residual
from xdiyo_analytics.training.residency import InputCachePolicy
from xdiyo_analytics.training.native_resume import capture_backend,restore_backend,rng_state
from xdiyo_analytics.graphs.execution import prepare_determinism
from test_corners_propagation import corner_store,config
from test_capacity_shots import initialize

def exact(a,b,path=''):
    assert type(a)==type(b),(path,type(a),type(b))
    if isinstance(a,torch.Tensor):assert a.dtype==b.dtype and torch.equal(a,b),path
    elif isinstance(a,np.ndarray):assert a.dtype==b.dtype and np.array_equal(a,b,equal_nan=True),path
    elif isinstance(a,dict):
        assert a.keys()==b.keys(),path
        for k in a:exact(a[k],b[k],path+'/'+str(k))
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):exact(x,y,path+'/'+str(i))
    else:assert a==b,path

def backend(store,cfg,device,optimized):
    b=initialize(store,cfg,device)
    b.__class__=SpeedBackend if optimized else ReferenceBackend
    b._validation_leagues=b.validation_groups.plan.metadata.competition_id.to_numpy(np.int64)
    b._validation_forward_calls=0;b._required_leagues=(10,)
    if optimized:
        b.changes=Changes();b._indices=weakref.WeakKeyDictionary();b._device_positions=False
        b.borrow=BorrowCache(device,InputCachePolicy(64*1024**2,0),audit=True);b.model.__class__=LeanNetwork
    return b

@pytest.fixture(autouse=True)
def threads():
    old=torch.get_num_threads();torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)

@pytest.mark.parametrize('device',['cpu','cuda:0'])
@pytest.mark.parametrize('recipe',['time_B/N','time_C/E1','time_B/CD_DW'])
def test_exact_speed_update_monitor_optimizer_rng_and_resume(device,recipe):
    if device.startswith('cuda') and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    store=corner_store();cfg=config(store,recipe,'COR_FA');prepare_determinism(cfg,device)
    a=backend(store,cfg,device,False);b=backend(store,cfg,device,True)
    for step in range(3):
        va=a.step();vb=b.step()
        for k in va:assert va[k]==vb[k],k
        ra=rng_state(device);va=a.checkpoint_metrics('all13_inner_raw_hda_ce_micro',va)
        vb=b.checkpoint_metrics('all13_inner_raw_hda_ce_micro',vb);exact(ra,rng_state(device))
        for key in ('validation_loss','all13_inner_raw_hda_ce_micro','all13_inner_raw_rps_micro'):assert va[key]==vb[key]
        assert 'train_loss' not in vb and 'pre_update_train_ce' in vb
        exact(capture_backend(a),capture_backend(b));exact(a._inner_probability,b._inner_probability);exact(a._inner_rates,b._inner_rates)
    state=capture_backend(b);c=backend(store,cfg,device,True);restore_backend(c,state)
    exact(b.step(),c.step());exact(capture_backend(b),capture_backend(c))
    b.close();c.close()

def test_borrow_lifetime_eviction_readonly_and_public_isolation():
    store=corner_store();b=initialize(store,config(store,condition='COR_FA'));groups=b.train_groups
    cache=BorrowCache('cpu',InputCachePolicy(10**8,0),audit=True)
    with cache.lease(groups,0) as a:
        with cache.lease(groups,0) as other:
            assert a[1]['x'].data_ptr()==other[1]['x'].data_ptr()
            with pytest.raises(TypeError):a[1]['new']=1
            with pytest.raises(ValueError):a[0][0]=123
            cache.close_owner(groups)
            assert cache.resident>0
            with pytest.raises(RuntimeError,match='closed'):cache.lease(groups,0).__enter__()
            a[1]['x'].sum()  # still valid while retired and pinned
        assert cache.resident>0
    assert cache.resident==0
    with pytest.raises(RuntimeError,match='mutated'):
        with cache.lease(groups,0) as a:a[1]['x'].add_(1)
    cache.close()
    with groups.lease(0) as public:
        expected=public[1]['x'].clone();public[1]['x'].add_(55)
    with groups.lease(0) as public:torch.testing.assert_close(public[1]['x'],expected,rtol=0,atol=0)
    tiny=BorrowCache('cpu',InputCachePolicy(1,0),audit=True)
    with tiny.lease(groups,0) as group:
        assert tiny.resident==0 and tiny.transient>0
        output=b.model(*group[1:]);output.square().sum().backward()
    assert tiny.transient==0;tiny.close()

@pytest.mark.parametrize('condition',['R_EDGE','R_LAST','R_EWMA5'])
def test_zero_residual_branches_common_tensors_and_auxiliary_routes(condition):
    from copy import deepcopy
    store=corner_store();b=initialize(store,config(store,'time_C/E1','COR_FA'))
    model=deepcopy(b.model);old={k:v.clone() for k,v in model.state_dict().items()};rng=torch.get_rng_state().clone()
    install_residual(model,condition);assert torch.equal(rng,torch.get_rng_state())
    for k,v in old.items():assert torch.equal(v,model.state_dict()[k])
    assert sum(p.numel() for p in model.parameters())-sum(p.numel() for p in b.model.parameters())==(768 if condition=='R_EDGE' else 384)
    group=b.train_groups[-1];data=dict(group[1]);data['edge_residual']=torch.full((len(data['x']),3),.3);data['decoder_residual']=torch.full((len(group[2]),6),.4)
    a=b.model(*group[1:],return_goals=True);z=model(data,*group[2:],return_goals=True)
    for x,y in zip(a,z):torch.testing.assert_close(x,y,atol=1e-7,rtol=1e-7)
    z[0].square().sum().backward()
    for name,p in model.named_parameters():
        if name.startswith('residual_'):assert p.grad is not None and p.grad.abs().sum()>0
    model.zero_grad(set_to_none=True);model(data,*group[2:],return_goals=True)[1].sum().backward()
    extra=[p for name,p in model.named_parameters() if name.startswith('residual_')]
    if condition=='R_EDGE':assert all(p.grad is not None and p.grad.abs().sum()>0 for p in extra)
    else:assert all(p.grad is None for p in extra)
