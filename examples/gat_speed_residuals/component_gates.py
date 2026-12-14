"""Reject numerically safe components that do not earn an observed timing gain."""
from dataclasses import asdict,replace
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
import torch
from . import core,engineering
from .speed import Changes

CANDIDATES=[('A_omit_replay',dict(omit_diagnostic_replay=True)),('B_pack_validation',dict(pack_validation=True)),
    ('C_indices',dict(cache_indices=True)),('C_borrow',dict(borrow_inputs=True)),('D_unused',dict(omit_unused=True))]


def trials(run,name,before,after):
    path=Path(run)/'00_speedup/benchmarks'/f'component_{name}.csv'
    if path.exists():return pd.read_csv(path)
    rows=[];job=engineering.job_for('time_C/E1')
    for trial,arm in enumerate(('before','after','after','before')):
        b,_,_=engineering.build(job,before if arm=='before' else after)
        for update in (1,2,3):
            torch.cuda.synchronize();start=time.perf_counter();raw=b.step();b.checkpoint_metrics(core.MONITOR,raw);torch.cuda.synchronize()
            seconds=time.perf_counter()-start
            if b.changes.borrow_inputs:cache=dict(kind='internal_readonly_borrow',**b.borrow.stats())
            else:
                pool=b.train_groups._resident.pool
                cache=dict(kind='native_clone_pool',resident=pool.resident,transient=pool.transient,hits=pool.hits,misses=pool.misses) if pool is not None else dict(kind='uncached',resident=0,transient=0,hits=0,misses=0)
            rows.append(dict(trial=trial,replicate=0 if trial in (0,1) else 1,arm=arm,update=update,cold=update==1,seconds=seconds,
                cache_kind=cache['kind'],cache_resident_bytes=cache['resident'],cache_transient_bytes=cache['transient'],cache_hits=cache['hits'],cache_misses=cache['misses']))
        engineering.close(b);del b;engineering.clean()
    result=pd.DataFrame(rows);result.to_csv(path,index=False);return result


def run(run):
    run=Path(run);final=run/'00_speedup/COMPONENT_GATE.json'
    if final.exists():return
    from gat_suite.fitting import setup
    setup(core.protocol())
    initial=json.loads((run/'00_speedup/short_gate.json').read_text());safe=Changes(**initial['changes'])
    plan=run/'00_speedup/component_benchmark_plan.json'
    body=dict(candidate_order=[name for name,_ in CANDIDATES],recipe='time_C/E1',fold='fold_2',seed=17,
        order=['before','after','after','before'],updates_per_start=3,warm_updates=[2,3],
        acceptance='lower warm median and lower runtime in at least 3 of 4 paired warm observations; descriptive timing screen, not a statistical guarantee',
        exact_gate='final retained combination repeats all-route complete-update parity and full C/E1 stopping/restore if its flags differ from the already verified combination')
    if plan.exists():assert json.loads(plan.read_text())==body
    else:core.write_json(plan,body)
    original=pd.read_csv(core.PARENT/'02_corners/time_C/E1/d32/fold_2/seed_17/training.csv',float_precision='round_trip')
    repeated=pd.read_csv(run/'00_speedup/parity/full_C_E1_fold_2_seed_17/reference/history.csv',float_precision='round_trip')
    observed=repeated[repeated.metric.eq(core.MONITOR)].sort_values('step').value.to_numpy()
    np.testing.assert_array_equal(observed,original[core.MONITOR].to_numpy())
    saved=torch.load(run/'00_speedup/parity/full_C_E1_fold_2_seed_17/reference/selected.pt',weights_only=True)['backend']['model']
    archived=torch.load(core.PARENT/'02_corners/time_C/E1/d32/fold_2/seed_17/model/weights.pt',weights_only=True)
    engineering.exact(saved,archived)
    core.write_json(run/'00_speedup/parity/archive_repeat.json',dict(exact_monitor_curve=True,exact_selected_parameters=True,completed_updates=len(original)))
    retained=Changes(False,False,False,False,False);decisions=[]
    for name,update in CANDIDATES:
        if not all(getattr(safe,key) for key in update):
            decisions.append(dict(candidate=name,accepted=False,reason='failed prior exact numerical gate'));continue
        proposal=replace(retained,**update);core.status(run,stage='speed_component_timing',engineering_job=name)
        samples=trials(run,name,retained,proposal);warm=samples.loc[~samples.cold]
        paired=warm.pivot(index=['replicate','update'],columns='arm',values='seconds');wins=int((paired.after<paired.before).sum())
        med=warm.groupby('arm').seconds.median();accepted=bool(med.after<med.before and wins>=3)
        decisions.append(dict(candidate=name,accepted=accepted,before_median=float(med.before),after_median=float(med.after),paired_wins=wins,
            ratio=float(med.before/med.after),reason='passed predeclared timing screen' if accepted else 'no sufficiently repeatable observed runtime benefit'))
        if accepted:retained=proposal
    if retained!=safe:
        for recipe in core.RECIPES:
            reference=run/'00_speedup/parity'/recipe.replace('/','_')/'unchanged_a'
            engineering.short(run,recipe,'final_retained',retained,reference)
        engineering.full(run,'final_retained',retained,run/'00_speedup/parity/full_C_E1_fold_2_seed_17/reference')
        path=run/'00_speedup/benchmarks/timing.csv'
        if path.exists() and not (path.parent/'all_candidates_timing.csv').exists():path.rename(path.parent/'all_candidates_timing.csv')
        engineering.benchmarks(run,retained)
    old=run/'00_speedup/accepted_changes.json';previous=json.loads(old.read_text())
    core.write_json(run/'00_speedup/combined_candidate_result.json',previous)
    samples=pd.read_csv(run/'00_speedup/benchmarks/timing.csv');warm=samples.loc[samples.task.eq('complete_update') & ~samples.cold]
    med=warm.groupby('arm').seconds.median();accepted=bool(med.candidate<med.reference)
    # If the separately measured combination fails, retain the proven original path.
    if not accepted:retained=Changes(False,False,False,False,False)
    final_body=dict(decisions=decisions,retained_changes=asdict(retained),final_combination_useful=accepted,
        measured_warm_medians=med.to_dict(),source_sha256=core.digest(core.ROOT/'examples/gat_speed_residuals/component_gates.py'))
    core.write_json(final,final_body)
    previous.update(changes=asdict(retained),accepted=accepted,median_warm_update_seconds=med.to_dict(),measured_speedup=float(med.reference/med.candidate),
        components=decisions,component_gate_sha256=core.digest(final),diagnostics='pre_update_v1' if retained.omit_diagnostic_replay else 'post_update_reference')
    core.write_json(old,previous)
