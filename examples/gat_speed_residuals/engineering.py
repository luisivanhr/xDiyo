"""Exact, real-population engineering gates, independent of the scientific fits."""
from contextlib import contextmanager
from dataclasses import asdict,replace
from pathlib import Path
import gc,json,random,time,hashlib
import numpy as np
import pandas as pd
import torch
from . import core
from .speed import SpeedBackend,Changes,ReferenceBackend
from gat_corners_propagation.backend import context_for
from gat_corners_propagation.execution import control
from gat_suite.fitting import setup,predict
from compare_gat_temporal import timed,MemoryProbe
from compare_gat_goals import digest_state
from xdiyo_analytics.training.native_resume import capture_backend,restore_backend,rng_state,restore_rng
from xdiyo_analytics.training.resume_loop import run_resumable_iterations
from xdiyo_analytics.graphs.execution import deterministic_execution


def exact(a,b,path='root'):
    if isinstance(a,torch.Tensor):
        assert isinstance(b,torch.Tensor) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b),path
    elif isinstance(a,np.ndarray):
        assert isinstance(b,np.ndarray) and a.dtype==b.dtype and np.array_equal(a,b,equal_nan=True),path
    elif isinstance(a,dict):
        assert a.keys()==b.keys(),path
        for k in a:exact(a[k],b[k],f'{path}/{k}')
    elif isinstance(a,(tuple,list)):
        assert type(a)==type(b) and len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):exact(x,y,f'{path}/{i}')
    else:assert a==b,(path,a,b)


def reset(seed=17):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)


def job_for(recipe):
    return next(j for j in core.matrix() if j['recipe']==recipe and j['fold']=='fold_2' and j['seed']==17 and j['reused'])


def build(job,changes=None,*,initialize=True,policy=None):
    reset(job['seed']);p=core.protocol()
    if policy:p['resources'].update(policy)
    store=core.store_for(job);ctx,pop=context_for(core.PARENT,core.parent_job(job),store)
    cls=ReferenceBackend if changes is None else SpeedBackend
    backend=cls(core.PARENT,p,store,core.parent_job(job),**({} if changes is None else dict(changes=changes)))
    if initialize:backend.initialize(ctx)
    return backend,ctx,pop


def close(b):
    if isinstance(b,SpeedBackend):b.close()
    else:
        for name in ('train_groups','validation_groups'):
            group=getattr(b,name,None)
            if group is not None:group._resident.close()


def clean():gc.collect();torch.cuda.empty_cache()


def input_audit(backend):
    """Hash the actual first cold traversal; never run this inside timing trials."""
    old=backend._group_lease;seen=set();records={}
    @contextmanager
    def lease(groups,index,replay=None):
        with old(groups,index,replay) as (group,owned):
            key=('fit' if groups is backend.train_groups else 'inner',index)
            if key not in seen:
                pos,*rest=group
                if isinstance(pos,torch.Tensor):pos=pos.detach().cpu().numpy()
                # MappingProxyType is an implementation detail, not an input change.
                records['%s/%s'%key]=digest_state((np.asarray(pos),dict(rest[0]),*rest[1:]))
                seen.add(key)
            yield group,owned
    backend._group_lease=lease
    return records


def snapshot(b,raw,values,best,stale):
    return dict(backend=capture_backend(b),rng=rng_state(b.device),raw=raw,
        validation={k:v for k,v in values.items() if k.startswith(('validation_','all13_','inner_raw_'))},
        probability=torch.from_numpy(b._inner_probability.copy()),rates=torch.from_numpy(b._inner_rates.copy()),best=best,stale=stale)


def short(run,recipe,name,changes,reference=None,*,updates=3,policy=None):
    folder=Path(run)/'00_speedup/parity'/recipe.replace('/','_')/name
    if (folder/'PASS.json').exists():return folder
    folder.mkdir(parents=True,exist_ok=True);started=time.perf_counter()
    b,_,_=build(job_for(recipe),changes,policy=policy);inputs=input_audit(b)
    best=float('inf');stale=0
    for step in range(1,updates+1):
        raw=b.step();values=b.checkpoint_metrics(core.MONITOR,raw);v=values[core.MONITOR]
        if v<best:best=v;stale=0
        else:stale+=1
        state=snapshot(b,raw,values,best,stale)
        if reference is not None:exact(torch.load(reference/f'{step:03}.pt',weights_only=True),state)
        torch.save(state,folder/f'{step:03}.pt')
        core.write_json(folder/'progress.json',dict(step=step,inner=v))
    if reference is not None:exact(json.loads((reference/'inputs.json').read_text()),inputs)
    core.write_json(folder/'inputs.json',inputs)
    core.write_json(folder/'PASS.json',dict(recipe=recipe,updates=updates,exact=True,changes=None if changes is None else asdict(changes),
        reference=str(reference),input_groups=len(inputs),seconds=time.perf_counter()-started))
    close(b);del b;clean();return folder


def short_matrix(run):
    destination=Path(run)/'00_speedup/short_gate.json'
    if destination.exists():return Changes(**json.loads(destination.read_text())['changes'])
    accepted=Changes(False,False,False,False,False);rejections=[]
    references={}
    for recipe in core.RECIPES:
        core.status(run,stage='speed_baseline_repeatability',engineering_job=recipe)
        references[recipe]=short(run,recipe,'unchanged_a',None)
        short(run,recipe,'unchanged_b',None,references[recipe])
    candidates=[('A_omit_replay',dict(omit_diagnostic_replay=True)),('B_pack_validation',dict(pack_validation=True)),
                ('C_indices',dict(cache_indices=True)),('C_borrow',dict(borrow_inputs=True)),('D_unused',dict(omit_unused=True))]
    for name,updates in candidates:
        proposal=replace(accepted,**updates)
        try:
            for recipe in core.RECIPES:
                core.status(run,stage='speed_short_exact_parity',engineering_job=f'{name}/{recipe}')
                short(run,recipe,name,proposal,references[recipe])
        except (AssertionError,RuntimeError) as error:
            entry=dict(candidate=name,reason=repr(error));rejections.append(entry)
            core.write_json(Path(run)/'00_speedup/rejected_candidates'/f'{name}.json',entry)
        else:accepted=proposal
    # Actual complete-population eviction and continuation: no relaxed numerical gate.
    recipe='time_C/E1';reference=references[recipe]
    short(run,recipe,'low_budget',accepted,reference,policy=dict(input_cache_bytes=1024*1024,headroom_bytes=1024**3))
    b,_,_=build(job_for(recipe),accepted);restore_backend(b,torch.load(reference/'002.pt',weights_only=True)['backend'])
    restore_rng(torch.load(reference/'002.pt',weights_only=True)['rng']);raw=b.step();values=b.checkpoint_metrics(core.MONITOR,raw)
    expected=torch.load(reference/'003.pt',weights_only=True)
    exact(expected,snapshot(b,raw,values,expected['best'],expected['stale']))
    close(b);del b;clean()
    core.write_json(destination,dict(changes=asdict(accepted),rejections=rejections,baseline_repeatable=True,
        recipes=list(core.RECIPES),complete_updates=3,eviction_exact=True,resume_exact=True))
    return accepted


def full(run,name,changes,reference=None):
    folder=Path(run)/'00_speedup/parity/full_C_E1_fold_2_seed_17'/name
    if (folder/'PASS.json').exists():return folder
    folder.mkdir(parents=True,exist_ok=True);job=job_for('time_C/E1')
    reset();p=core.protocol();store=core.store_for(job);ctx,pop=context_for(core.PARENT,core.parent_job(job),store)
    holder={};initialize_seconds=[]
    def factory(seed):
        cls=ReferenceBackend if changes is None else SpeedBackend
        b=cls(core.PARENT,p,store,core.parent_job(job),**({} if changes is None else dict(changes=changes)))
        old_initialize=b.initialize
        def init(context):
            start=time.perf_counter();old_initialize(context);initialize_seconds.append(time.perf_counter()-start)
        b.initialize=init
        old_step=b.step
        def step():
            values=old_step();holder['raw']=values.copy();return values
        b.step=step;holder['backend']=b
        return b
    def save(capture,*,complete):
        state=capture()
        if not complete:
            a=state['active'];b=holder['backend'];step=a['step']
            snap=snapshot(b,holder['raw'],a['last_metrics'],a['best'],a['stale'])
            snap['selection']={k:a[k] for k in ('best','best_step','progress_best','stale','schedule_stale','last_value','reason','step','stopped')}
            snap['checkpoint']=a['checkpoint']
            if reference:exact(torch.load(reference/f'{step:03}.pt',weights_only=True),snap)
            torch.save(snap,folder/f'{step:03}.pt')
            core.write_json(folder/'progress.json',dict(step=step,best_step=a['best_step'],stale=a['stale'],inner=a['last_value']))
        temporary=folder/'continuation.pt.tmp';torch.save(state,temporary);temporary.replace(folder/'continuation.pt')
    state=torch.load(folder/'continuation.pt',weights_only=True) if (folder/'continuation.pt').exists() else None
    if state is not None and state['active'] is not None:
        # A resumed active state supplies the most recent raw diagnostics until the next update.
        holder['raw']=torch.load(folder/f"{state['active']['step']:03}.pt",weights_only=True)['raw']
    with MemoryProbe(p['resources']['rss_limit_gib']) as probe:
        (b,history,summary),seconds=timed(lambda:run_resumable_iterations(factory,ctx,control(17),state=state,save=save),'cuda:0')
        selected=dict(backend=capture_backend(b),rng=rng_state(b.device),summary=summary)
        if reference:exact(torch.load(reference/'selected.pt',weights_only=True),selected)
        torch.save(selected,folder/'selected.pt')
        history.to_csv(folder/'history.csv',index=False)
        # Same selected parameters, fresh input leases, fit/inner only. Raw logits included.
        def inference():
            output={}
            with deterministic_execution(b.config,b.device),torch.no_grad():
                b.model.eval()
                for phase,groups in [('fit',b.train_groups),('inner',b.validation_groups)]:
                    rows=[]
                    for i in range(len(groups)):
                        with b._group_lease(groups,i) as (group,_):
                            positions,data,h,a,f=group;logits,rates=b.model(data,h,a,f,return_goals=True)
                            rows.append((np.asarray(positions).copy(),logits.cpu().clone(),logits.softmax(1).cpu().clone(),rates.cpu().clone()))
                    output[phase]=rows
            return output
        output=inference();torch.save(output,folder/'inference.pt')
        if reference:exact(torch.load(reference/'inference.pt',weights_only=False),output)
        # Reload into a separately initialized model and invalidate its parameter generation.
        b.restore(torch.load(folder/'selected.pt',weights_only=True)['backend']['model']);exact(output,inference())
        result=dict(exact=True,summary=summary,seconds_including_verification=seconds,initialization_seconds=initialize_seconds,
            training_update_seconds=float(history.loc[history.metric.eq('update_seconds'),'value'].sum()),
            memory=probe.result(),cuda_peak_allocated=torch.cuda.max_memory_allocated(),cuda_peak_reserved=torch.cuda.max_memory_reserved(),
            terminal_optimizer_preserved=True,standalone_logits_probabilities_rates_exact=True,outer_accessed=False)
    core.write_json(folder/'PASS.json',result);close(b);del b;holder.clear();clean();return folder


def benchmarks(run,changes):
    path=Path(run)/'00_speedup/benchmarks/timing.csv'
    if path.exists():return pd.read_csv(path)
    rows=[];job=job_for('time_C/E1')
    # ABBA, then BAAB: four independent cold starts and eight warm samples per arm.
    for trial,name in enumerate(('reference','candidate','candidate','reference','candidate','reference','reference','candidate')):
        clean();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
        b,_,_=build(job,None if name=='reference' else changes)
        torch.cuda.synchronize();init=time.perf_counter()-start
        for update in range(1,4):
            torch.cuda.synchronize();start=time.perf_counter();values=b.step();b.checkpoint_metrics(core.MONITOR,values);torch.cuda.synchronize()
            rows.append(dict(trial=trial,arm=name,update=update,cold=update==1,seconds=time.perf_counter()-start,
                initialization_seconds=init,cuda_peak_allocated=torch.cuda.max_memory_allocated(),cuda_peak_reserved=torch.cuda.max_memory_reserved()))
        # Standalone same-checkpoint inference, no update, cold then warm caches.
        b.restore(torch.load(Path(run)/'00_speedup/parity/full_C_E1_fold_2_seed_17/reference/selected.pt',weights_only=True)['backend']['model'])
        if isinstance(b,SpeedBackend):b.borrow.close();from .cache import BorrowCache;b.borrow=BorrowCache(b.device,b.input_cache_policy)
        else:b.train_groups._resident.close();b.validation_groups._resident.close()
        for kind in ('cold','warm'):
            _,seconds=timed(lambda:predict(b,b.validation_groups,core.populations(run,job['fold'])['inner']),'cuda:0')
            rows.append(dict(trial=trial,arm=name,update=0,cold=kind=='cold',seconds=seconds,task='inference'))
        close(b);del b;clean()
    frame=pd.DataFrame(rows);frame['task']=frame.task.fillna('complete_update');frame.to_csv(path,index=False);return frame


def run(run):
    run=Path(run);core.start(run);setup(core.protocol())
    source_paths=[core.ROOT/'examples/gat_speed_residuals'/f'{n}.py' for n in ('engineering','speed','cache','network')]
    identity={p.relative_to(core.ROOT).as_posix():core.digest(p) for p in source_paths}
    lock=run/'00_speedup/ENGINEERING_SOURCE.json'
    if lock.exists():exact(json.loads(lock.read_text()),identity)
    else:core.write_json(lock,identity)
    changes=short_matrix(run)
    core.status(run,stage='speed_full_early_stopping_reference',engineering_job='time_C/E1 fold_2 seed_17')
    reference=full(run,'reference',None)
    core.status(run,stage='speed_full_early_stopping_candidate')
    full(run,'candidate',changes,reference)
    core.status(run,stage='speed_interleaved_timing')
    timing=benchmarks(run,changes);warm=timing.loc[timing.task.eq('complete_update') & ~timing.cold]
    med=warm.groupby('arm').seconds.median();useful=bool(med['candidate']<med['reference'])
    result=dict(changes=asdict(changes) if useful else asdict(Changes(False,False,False,False,False)),
        numerical_gate_passed=True,accepted=useful,measured_speedup=float(med['reference']/med['candidate']),
        median_warm_update_seconds=med.to_dict(),engineering_source=identity,
        caveat='Omitting diagnostic-only fitting replay also omits failures detectable only in that replay; training and validation finite checks remain.',
        diagnostics='pre_update_v1' if useful and changes.omit_diagnostic_replay else 'post_update_reference')
    core.write_json(run/'00_speedup/accepted_changes.json',result)
    text='# Verified training speed experiment\n\n'+('Accepted the verified candidate.' if useful else 'Retained the unchanged implementation: the candidate did not improve median runtime.')
    text+=f' Warm complete updates: reference {med["reference"]:.3f}s; candidate {med["candidate"]:.3f}s ({result["measured_speedup"]:.3f}x).\n\n'
    text+='Exact checks include full fitting populations for all three recipes, cold/warm paths, low-budget eviction, continuation, and the full C/E1 fold 2 seed 17 early-stopping/restore trajectory. Model, optimizer, None gradients, RNG, inner selection, probabilities and goal rates must match exactly. New outer predictions were not accessed.\n\n'
    text+=result['caveat']+'\n\nDetailed numerical receipts are in parity/ and interleaved timing samples in benchmarks/timing.csv. Engineering fits are separate from the 54 scientific fits.\n'
    (run/'00_speedup/REPORT.md').write_text(text,encoding='utf-8')
    core.status(run,stage='speed_verified_awaiting_scientific_freeze',engineering_job=None)
