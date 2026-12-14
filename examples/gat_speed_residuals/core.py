"""Fixed scientific contract and immutable pointers into the corners archive."""
from pathlib import Path
import json
import pandas as pd
from gat_corners_propagation import core as parent
from gat_all_league.core import ROOT,FOLDS,SEEDS,MONITOR,ROUND_KEYS,MATCH_KEYS,keys,truth
from compare_gat_temporal import digest,frame_hash

PARENT=ROOT/'experiments/gat_corners_propagation_20261101_01'
RECIPES=parent.RECIPES
WINDOWS=parent.WINDOWS
CONDITIONS=('R_NONE','R_EDGE','R_LAST','R_EWMA5')
STAGES=dict(R_NONE='01_references',R_EDGE='02_residual_edges',R_LAST='03_residual_decoder_last',R_EWMA5='04_residual_decoder_ewma5')
CELL_TIES=tuple(f'{r}/{c}' for c in ('R_NONE','R_LAST','R_EWMA5','R_EDGE') for r in RECIPES)
write_json=parent.write_json

def matrix():
    result=[]
    for stage,condition in enumerate(CONDITIONS,1):
        for recipe in RECIPES:
            family,route=recipe.split('/')
            for fold in FOLDS:
                for seed in SEEDS:
                    result.append(dict(job_id=f'{family}__{route}__{condition}__{fold}__{seed}',recipe=recipe,family=family,route=route,
                        residual_condition=condition,configuration=f'{recipe}/{condition}',fold=fold,seed=seed,stage=stage,
                        embedding_dim=32,shot_condition='E_FOR',condition=condition,arm='pooled',reused=condition=='R_NONE',
                        rank_window=WINDOWS[fold] if route=='CD_DW' else None,path=f'{STAGES[condition]}/{recipe}/d32/{fold}/seed_{seed}',
                        source_path=f'02_corners/{recipe}/d32/{fold}/seed_{seed}',feedback_source='own_raw_hda',
                        gradient_policy='detached_feedback_full_population_update',half_life_matches=5 if condition=='R_EWMA5' else None))
    assert len(result)==72 and len({j['job_id'] for j in result})==72
    return result

def parent_job(job):
    return next(j for j in parent.matrix() if j['condition']=='COR_FA' and all(j[k]==job[k] for k in ('recipe','fold','seed')))

def protocol():return json.loads((PARENT/'PROTOCOL.json').read_text())
def job_config(job):return parent.job_config(PARENT,parent_job(job))
def store_for(job=None):return parent.store_for(PARENT,parent_job(job or matrix()[0]))
def populations(run,fold):return parent.populations(PARENT,fold)
def parent_pre(job):return parent.preprocessing_path(PARENT,parent_job(job))
def parent_initial(job):return parent.initial_path(PARENT,parent_job(job))
def artifact_folder(run,job):return PARENT/job['source_path'] if job['reused'] else Path(run)/job['path']
def read_fit(run,job):return json.loads((artifact_folder(run,job)/'fit.json').read_text())
def status(run,**values):
    path=Path(run)/'PROGRESS.json';state=json.loads(path.read_text()) if path.exists() else {}
    state.update(values,updated_at=pd.Timestamp.now(tz='UTC').isoformat());write_json(path,state)
    (Path(run)/'STATUS.md').write_text('# Speed and own-residual study\n\n'+
        f'Stage: {state.get("stage")}. Scientific records: {state.get("completed",0)}/72; '
        f'new fits {state.get("new_completed",0)}/54; references {state.get("reused",0)}/18. '
        f'Failed: {state.get("failed",0)}.\n\nEngineering verification is counted separately. '
        'Full sequence: speed verification, R_EDGE, R_LAST, R_EWMA5, sealed selection, outer evaluation, visual reports and audit.\n',encoding='utf-8')

def start(run):
    run=Path(run);destination=run/'00_speedup/reference_identity.json'
    if destination.exists():return
    parent.load(PARENT,frozen=True,job=parent_job(matrix()[0]))
    complete=json.loads((PARENT/'COMPLETE.json').read_text());assert complete['status']=='complete_reviewed'
    files=dict(complete['files'])
    for name,sha in files.items():
        if digest(PARENT/name)!=sha:raise ValueError(f'Completed parent artifact changed: {name}')
    write_json(destination,dict(parent=str(PARENT),completion_sha256=digest(PARENT/'COMPLETE.json'),files=files,
        frozen_source_sha256=digest(PARENT/'FREEZE.json'),working_source_matches=True))
    write_json(run/'PLANNED_PROTOCOL.json',dict(matrix=matrix(),parent=str(PARENT),training=protocol()['training'],resources=protocol()['resources'],
        feedback_source='own_raw_hda',gradient_policy='detached_feedback_full_population_update',feedback_dtype='float32',
        tie_order=CELL_TIES,diagnostic_schema='pre_update_v1',outer_gate='All 72 checkpoint records and inner selections sealed first',
        speed_gate='Exact target-machine parity, baseline repeatability and measured interleaved timing before acceptance'))
    pd.DataFrame(matrix()).assign(status='pending').to_csv(run/'RUN_MANIFEST.csv',index=False)
    status(run,stage='speed_implementation',completed=0,new_completed=0,reused=0,failed=0,blocked=0)
