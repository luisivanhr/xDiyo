"""Read-only parent reuse and explicit warmup/bridge populations before fitting."""
from pathlib import Path
from dataclasses import asdict
from copy import deepcopy
import json,shutil,sys,subprocess
import numpy as np
import pandas as pd
import torch
from . import core
from .events import Schedule,SCHEMA
from .contrasts import declared


def prepare(run):
    run=Path(run);core.start(run)
    if (run/'PROTOCOL.json').exists():
        reconcile_manifest(run)
        return
    parent=core.protocol();p={k:deepcopy(parent[k]) for k in ('catalog','competitions','history_start','stage_mapping','resources','training','bootstrap','metrics','folds','scoring')}
    p.update(schema=1,parent=str(core.PARENT),matrix=core.matrix(),contrasts=declared(),residual_schema=SCHEMA,
        configurations={f'{r}/{f}':asdict(core.job_config(next(j for j in core.matrix() if j['recipe']==r and j['fold']==f))) for r in core.RECIPES for f in core.FOLDS},
        selection=dict(cell_ties=core.CELL_TIES,monitor=core.MONITOR,rule='Own-fold mean of three separately scored seeds; exact ties only',
            outer_gate='All 72 records, 54 new fits and 18 reused COR_FA fits; all within-recipe and overall selections sealed first'),
        calibration='None; raw HDA only. Evaluation normalization follows the inherited float64 scoring convention; feedback stores the unmodified float32 softmax.',
        gradient_policy=SCHEMA['gradient_policy'],feedback_source=SCHEMA['feedback_source'],rank_windows=core.WINDOWS,
        reuse=dict(reused_fits=18,new_fits=54,parent_condition='COR_FA',parent_stage='02_corners'),
        diagnostics_schema='pre-update gradient-pass losses and separately labeled post-update prefix-fit losses; full prefix rebuilt after every update',
        limitations=['Exploratory repeatedly examined periods; fold 2 inner overlaps fold 1 outer',
            'Detached own-feedback semi-gradients, not full backpropagation through time',
            'Filtered historical innovations use parameters learned from the full fitting population; no historical real-time estimation claim',
            'Inherited full-match statistic availability proxy and masked unsupported rank scopes',
            'C versus B changes both goal supervision and rank route; edge versus decoder also changes information granularity',
            'Goal RMSE is a curiosity, never a model-selection metric',
            'Pointwise calendar intervals condition on the fitted realized forecast paths; no family-wide guarantee'])
    store=core.store_for()
    from gat_phase_form_rank.population import assert_regular
    assert_regular(store._history);assert_regular(store.schedule)
    schedule=Schedule.from_store(store,core.job_config(core.matrix()[0]));schedule_path=run/'shared/event_schedule'
    schedule_path.mkdir(parents=True,exist_ok=True)
    frame=schedule.frame[[*core.MATCH_KEYS,'home_id','away_id','kickoff_at','round','round_stage','round_issue_at']].copy()
    frame['issuance_at']=pd.to_datetime(schedule.issue_ns,utc=True);frame['cutoff_at']=pd.to_datetime(schedule.cut_ns,utc=True)
    frame['result_available_at']=pd.to_datetime(schedule.available_ns,utc=True);frame['native_finished']=schedule.eligible
    frame.to_parquet(schedule_path/'history_forecasts.parquet',index=False)
    core.write_json(schedule_path/'coverage.json',schedule.receipt());core.write_json(run/'shared/schemas/residual.json',SCHEMA)
    coverage=[];references={};input_pointers={}
    for fold in core.FOLDS:
        populations=core.populations(run,fold);scored=set(k for f in populations.values() for k in core.keys(f))
        for population in populations.values():assert_regular(population)
        warm=np.array([k not in scored for k in schedule.keys]);warm_frame=frame.loc[warm].copy()
        warm_frame.to_parquet(schedule_path/f'{fold}_warmup_bridge.parquet',index=False)
        for name,population in populations.items():
            source=core.PARENT/'shared/populations'/f'{fold}_{name}.parquet'
            destination=run/'shared/populations'/source.name;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,destination)
            pd.testing.assert_frame_equal(pd.read_parquet(destination),population)
            indices=schedule.indices(population);end=int(schedule.issue_ns[indices].max())
            coverage.append(dict(fold=fold,phase=name,scored_fixtures=len(population),scored_groups=len(np.unique(schedule.issue_ns[indices])),
                warmup_bridge_fixtures=int((warm&(schedule.issue_ns<=end)).sum()),
                warmup_bridge_groups=len(np.unique(schedule.issue_ns[warm&(schedule.issue_ns<=end)])),missing_context=0,
                first_cutoff=int(schedule.cut_ns[indices].min()),last_cutoff=int(schedule.cut_ns[indices].max())))
    pd.DataFrame(coverage).to_csv(schedule_path/'population_coverage.csv',index=False)
    for job in p['matrix']:
        paths={'canonical_initial':core.parent_initial(job),'preprocessing':core.parent_pre(job)}
        input_pointers[job['job_id']]={k:dict(path=str(v),sha256=core.digest(v)) for k,v in paths.items()}
        if job['reused']:
            origin=core.artifact_folder(run,job);folder=run/job['path'];folder.mkdir(parents=True,exist_ok=True)
            receipt=dict(job=job,source=str(origin),source_fit_sha256=core.digest(origin/'fit.json'),
                files={n:core.digest(origin/n) for n in ('fit.json','training.csv','model/weights.pt','fit_raw.parquet','inner_raw.parquet','outer_predictions.parquet')},
                source_condition='COR_FA',new_training=False)
            core.write_json(folder/'REUSED.json',receipt);references[job['job_id']]=receipt
    core.write_json(run/'shared/context_and_preprocessing/parent_inputs.json',input_pointers)
    core.write_json(run/'shared/canonical_initializations/parent_initializations.json',{k:v['canonical_initial'] for k,v in input_pointers.items()})
    p['source_provenance']=dict(parent_complete_sha256=core.digest(core.PARENT/'COMPLETE.json'),parent_freeze_sha256=core.digest(core.PARENT/'FREEZE.json'),
        source_store_version=store.version,history_sha256=core.digest(core.PARENT/'shared/data/history_corners.parquet'))
    core.write_json(run/'PROTOCOL.json',p)
    ledger=pd.DataFrame(p['matrix']);ledger['status']=np.where(ledger.reused,'reused','pending')
    ledger['initial_sha256']=[input_pointers[j['job_id']]['canonical_initial']['sha256'] for j in p['matrix']]
    ledger['schema_sha256']=[input_pointers[j['job_id']]['preprocessing']['sha256'] for j in p['matrix']]
    ledger['recurrence_active']=~ledger.reused
    ledger['extra_parameters']=[768 if j['condition']=='R_EDGE' else 0 if j['reused'] else 384 for j in p['matrix']]
    ledger.to_csv(run/'RUN_MANIFEST.csv',index=False)
    core.status(run,stage='prepared',completed=18,new_completed=0,reused=18,failed=0,blocked=0)


def reconcile_manifest(run):
    """Add descriptive provenance columns without changing jobs or their status."""
    run=Path(run);ledger=pd.read_csv(run/'RUN_MANIFEST.csv');jobs=core.matrix()
    pointers=json.loads((run/'shared/context_and_preprocessing/parent_inputs.json').read_text())
    lookup={j['job_id']:j for j in jobs};assert set(ledger.job_id)==set(lookup)
    values={
        'initial_sha256':[pointers[k]['canonical_initial']['sha256'] for k in ledger.job_id],
        'schema_sha256':[pointers[k]['preprocessing']['sha256'] for k in ledger.job_id],
        'recurrence_active':[not lookup[k]['reused'] for k in ledger.job_id],
        'extra_parameters':[768 if lookup[k]['condition']=='R_EDGE' else 0 if lookup[k]['reused'] else 384 for k in ledger.job_id]}
    changed=False
    for name,column in values.items():
        if name not in ledger:ledger[name]=column;changed=True
        else:assert ledger[name].tolist()==column,name
    if changed:ledger.to_csv(run/'RUN_MANIFEST.csv',index=False)


def freeze(run):
    run=Path(run)
    if (run/'FREEZE.json').exists():return verify(run)
    assert json.loads((run/'checks/CORRECTNESS.json').read_text())['status']=='passed'
    accepted=json.loads((run/'00_speedup/accepted_changes.json').read_text());assert accepted['numerical_gate_passed']
    inherited=json.loads((core.PARENT/'FREEZE.json').read_text());sources=dict(inherited['sources'])
    for f in list((core.ROOT/'examples/gat_speed_residuals').glob('*.py'))+[core.ROOT/'examples/run_gat_speed_residuals.py',core.ROOT/'tests/analytics/test_speed_residuals.py',core.ROOT/'tests/analytics/test_residual_recurrence.py',core.ROOT/'tests/analytics/test_residual_reporting.py']:
        sources[f.relative_to(core.ROOT).as_posix()]=core.digest(f)
    for relative,sha in sources.items():
        source=core.ROOT/relative;assert core.digest(source)==sha
        dest=run/'shared/source_frozen'/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,dest)
    inputs={}
    for directory in ('populations','event_schedule','schemas','context_and_preprocessing','canonical_initializations'):
        for f in (run/'shared'/directory).rglob('*'):
            if f.is_file():inputs[f.relative_to(run).as_posix()]=core.digest(f)
    for name in ('HANDOFF.md','checks/CORRECTNESS.json','00_speedup/accepted_changes.json'):inputs[name]=core.digest(run/name)
    for name in ('shared/standalone_runner_v3.py','shared/launch_standalone_v3.ps1'):
        inputs[name]=core.digest(run/name)
    core.write_json(run/'FREEZE.json',dict(protocol_sha256=core.digest(run/'PROTOCOL.json'),sources=sources,inputs=inputs,
        parent_identity_sha256=core.digest(run/'00_speedup/reference_identity.json'),frozen_at=pd.Timestamp.now(tz='UTC').isoformat()))
    core.write_json(run/'ENVIRONMENT.json',dict(python=sys.version,executable=sys.executable,torch=str(torch.__version__),cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(0),deterministic=True,branch=subprocess.check_output(['git','branch','--show-current'],cwd=core.ROOT,text=True).strip()))
    core.status(run,stage='frozen',completed=18,new_completed=0,reused=18)
    return verify(run)


def verify(run):
    run=Path(run);f=json.loads((run/'FREEZE.json').read_text());assert core.digest(run/'PROTOCOL.json')==f['protocol_sha256']
    for kind,base in [('sources',core.ROOT),('inputs',run)]:
        for relative,sha in f[kind].items():
            if core.digest(base/relative)!=sha:raise ValueError(f'Frozen {kind} changed: {relative}')
    assert core.digest(run/'00_speedup/reference_identity.json')==f['parent_identity_sha256']
    for value in json.loads((run/'shared/context_and_preprocessing/parent_inputs.json').read_text()).values():
        for pointer in value.values():assert core.digest(Path(pointer['path']))==pointer['sha256']
    return json.loads((run/'PROTOCOL.json').read_text())
