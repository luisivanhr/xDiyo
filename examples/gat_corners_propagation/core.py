"""Exact 54-record protocol; parent artifacts remain immutable references."""
from dataclasses import replace
from pathlib import Path
import json
import pandas as pd
from gat_capacity_shots_for import core as accepted
from gat_all_league.core import ROOT,FOLDS,SEEDS,MONITOR,ROUND_KEYS,MATCH_KEYS,keys,truth,populations
from gat_cross_league.components import ComponentStore
from compare_gat_temporal import digest,frame_hash
from xdiyo_analytics.graphs import PhaseRankLookup
from .features import CORNERS,SHOTS

PARENT=ROOT/'experiments/gat_capacity_shots_for_20261031_01'
BASELINE_PARENT=accepted.PARENT
RECIPES=accepted.RECIPES
WINDOWS=accepted.WINDOWS
CONDITIONS=('REF','COR_FA','PRIOR')
STAGES=dict(REF='01_references',COR_FA='02_corners',PRIOR='03_propagation')
CELL_TIES=tuple(f'{r}/d32/E_FOR/{c}' for c in ('REF','PRIOR','COR_FA') for r in RECIPES)
write_json=accepted.write_json
verify_reporting_gate=accepted.verify_reporting_gate

def matrix():
    rows=[]
    for stage,condition in enumerate(CONDITIONS,1):
        for recipe in RECIPES:
            family,route=recipe.split('/')
            for fold in FOLDS:
                for seed in SEEDS:
                    source=f'02_shots_edges/{recipe}/d32/{fold}/seed_{seed}'
                    rows.append(dict(job_id=f'{family}__{route}__{condition}__{fold}__{seed}',recipe=recipe,
                        family=family,route=route,embedding_dim=32,shot_condition='E_FOR',condition=condition,
                        configuration=f'{recipe}/d32/E_FOR/{condition}',fold=fold,seed=seed,arm='pooled',stage=stage,
                        rank_window=WINDOWS[fold] if route=='CD_DW' else None,
                        path=f'{STAGES[condition]}/{recipe}/d32/{fold}/seed_{seed}',reused=condition=='REF',
                        source_path=source,parent_configuration=f'{recipe}/d32/E_FOR'))
    assert len(rows)==54 and len({r['job_id'] for r in rows})==54
    return rows

def config(recipe='time_B/N',condition='REF',*,source_id=None,fold='fold_1'):
    if condition not in CONDITIONS:raise ValueError('Undeclared condition')
    base=accepted.config(recipe,32,'E_FOR',source_id=source_id,fold=fold)
    return replace(base,statistics=(*SHOTS,*CORNERS) if condition=='COR_FA' else SHOTS,
        sender_state_mode='layer_zero' if condition=='PRIOR' else 'updated')

def config_key(job):return f'{job["configuration"]}/{job["fold"]}'

def job_config(run,job):
    p=json.loads((Path(run)/'PROTOCOL.json').read_text())
    return config(job['recipe'],job['condition'],source_id=p['context_source_id'],fold=job['fold'])

def preprocessing_path(run,job):
    return Path(run)/'shared/preprocessing'/job['fold']/job['recipe']/(job['condition']+'.json')

def initial_path(run,job):
    return Path(run)/'shared/initialization'/job['fold']/f'seed_{job["seed"]}'/job['recipe']/(job['condition']+'.pt')

def parent_pre(job):
    return PARENT/'shared/preprocessing'/job['fold']/job['recipe']/'d32/E_FOR.json'

def parent_initial(job):
    return PARENT/'shared/initialization'/job['fold']/f'seed_{job["seed"]}'/job['recipe']/'d32/E_FOR.pt'

def artifact_folder(run,job):return PARENT/job['source_path'] if job['reused'] else Path(run)/job['path']

def read_fit(run,job):return json.loads((artifact_folder(run,job)/'fit.json').read_text())

def store_for(run,job=None):
    # Unselected extra columns also affect store.version: REF/PRIOR use the original store.
    parent=json.loads((PARENT/'PROTOCOL.json').read_text())
    base=PARENT if job is None or job['condition']!='COR_FA' else Path(run)
    history='history_corners.parquet' if base!=PARENT else 'history_shots.parquet'
    return ComponentStore(pd.read_parquet(base/'shared/data'/history),
        pd.read_parquet(PARENT/'shared/data/memberships.parquet'),
        schedule=pd.read_parquet(PARENT/'shared/data/schedule.parquet'),provenance=parent['provenance'],
        phase_context=PhaseRankLookup.load(PARENT/'shared/features'))

def load(run,*,frozen=False,job=None):
    run=Path(run);p=json.loads((run/'PROTOCOL.json').read_text())
    if frozen:
        freeze=json.loads((run/'FREEZE.json').read_text())
        if digest(run/'PROTOCOL.json')!=freeze['protocol_sha256']:raise ValueError('Protocol changed')
        for group,base in [('sources',ROOT),('inputs',run),('reused',ROOT)]:
            for name,sha in freeze[group].items():
                if digest(base/name)!=sha:raise ValueError(f'Frozen {group} changed: {name}')
    return p,store_for(run,job)

def status(run,**values):
    run=Path(run);path=run/'PROGRESS.json';state=json.loads(path.read_text()) if path.exists() else {}
    state.update(values,updated_at=pd.Timestamp.now(tz='UTC').isoformat());write_json(path,state)
    (run/'STATUS.md').write_text('# Corners and sender propagation\n\n'
        f'Stage: {state.get("stage")}. Completed/reused: {state.get("completed",0)}/54. '
        f'New fits: {state.get("new_completed",0)}/36; reused: {state.get("reused",0)}/18; '
        f'failed: {state.get("failed",0)}; blocked: {state.get("blocked",0)}.\n\n'
        'Width 32, two layers, two folds, seeds 17/42/73. REF then COR_FA then PRIOR. '
        'Own-fold inner raw outcome CE selects checkpoints; all selections sealed before new outer scoring.\n',encoding='utf-8')
