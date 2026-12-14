"""Declared 108-record matrix and exact inherited experiment identities."""
from dataclasses import replace
from pathlib import Path
import json
import pandas as pd
from gat_all_league.core import ROOT,FOLDS,SEEDS,MONITOR,ROUND_KEYS,MATCH_KEYS,keys,truth,populations
from gat_phase_form_rank import core as parent
from gat_cross_league.components import ComponentStore
from compare_gat_temporal import digest,frame_hash,write_json as _write_json
from xdiyo_analytics.graphs import PhaseRankLookup,PhaseRankFeatures
from xdiyo_analytics.graphs.phase_context import CORRECTED_POLICY
from .features import SHOTS,FIXTURE_COLUMNS

PARENT=ROOT/'experiments/gat_phase_form_rank_20261027_01'
RECIPES=('time_B/N','time_C/E1','time_B/CD_DW')
WIDTHS=(16,32)
SHOTS_ROUTES=('S0','E_FOR','D_FOR10')
WINDOWS={'fold_1':10,'fold_2':20}
STAGES={'S0':'01_capacity','E_FOR':'02_shots_edges','D_FOR10':'03_shots_decoder'}
CELL_TIES=tuple(f'{recipe}/d{width}/{shot}' for shot in SHOTS_ROUTES for width in WIDTHS for recipe in RECIPES)

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    return _write_json(path,value)

def matrix(*,reuse_n32=True):
    jobs=[]
    for stage,shot in enumerate(SHOTS_ROUTES,1):
        for recipe in RECIPES:
            family,route=recipe.split('/')
            for width in WIDTHS:
                for fold in FOLDS:
                    for seed in SEEDS:
                        reused=bool(reuse_n32 and recipe=='time_B/N' and width==32 and shot=='S0')
                        jobs.append(dict(job_id=f'{family}__{route}__d{width}__{shot}__{fold}__{seed}',
                            recipe=recipe,family=family,route=route,embedding_dim=width,shot_condition=shot,
                            configuration=f'{recipe}/d{width}/{shot}',fold=fold,seed=seed,arm='pooled',stage=stage,
                            rank_window=WINDOWS[fold] if route=='CD_DW' else None,
                            path=f'{STAGES[shot]}/{family}/{route}/d{width}/{fold}/seed_{seed}',reused=reused,
                            source_path=f'00_controls/time_B/N/{fold}/seed_{seed}' if reused else None))
    assert len(jobs)==108 and len({j['job_id'] for j in jobs})==108
    assert len({j['configuration'] for j in jobs})==18
    return jobs

def config(recipe='time_B/N',width=32,shot='S0',*,source_id=None,fold='fold_1'):
    if recipe not in RECIPES or width not in WIDTHS or shot not in SHOTS_ROUTES or fold not in FOLDS:
        raise ValueError('Configuration outside the declared experiment.')
    family,route=recipe.split('/')
    base=parent.config()
    phase=None if route=='N' else PhaseRankFeatures(route,source_id,WINDOWS[fold] if route=='CD_DW' else None,CORRECTED_POLICY)
    return replace(base,embedding_dim=width,phase_rank_features=phase,
        statistic_availability_policy='per_stat_release_v1',
        goal_auxiliary=replace(base.goal_auxiliary,beta=.1 if family=='time_C' else 0.),
        statistics=SHOTS if shot=='E_FOR' else (),fixture_features=FIXTURE_COLUMNS if shot=='D_FOR10' else ())

def config_key(job):return f'{job["configuration"]}/{job["fold"]}'

def job_config(run,job):
    p=json.loads((Path(run)/'PROTOCOL.json').read_text())
    return config(job['recipe'],job['embedding_dim'],job['shot_condition'],source_id=p['context_source_id'],fold=job['fold'])

def preprocessing_path(run,job):
    return Path(run)/'shared/preprocessing'/job['fold']/job['recipe']/f'd{job["embedding_dim"]}'/(job['shot_condition']+'.json')

def initial_path(run,job):
    return Path(run)/'shared/initialization'/job['fold']/f'seed_{job["seed"]}'/job['recipe']/f'd{job["embedding_dim"]}'/(job['shot_condition']+'.pt')

def artifact_folder(run,job):
    return PARENT/job['source_path'] if job['reused'] else Path(run)/job['path']

def read_fit(run,job):
    return json.loads((artifact_folder(run,job)/'fit.json').read_text())

def store_for(run,job=None):
    run=Path(run)
    if job and job['reused']:
        p=json.loads((PARENT/'PROTOCOL.json').read_text());base=PARENT
        history='history.parquet'
    else:
        p=json.loads((run/'PROTOCOL.json').read_text());base=run
        history='history_shots.parquet' if job and job['shot_condition']!='S0' else 'history.parquet'
    return ComponentStore(pd.read_parquet(base/'shared/data'/history),pd.read_parquet(base/'shared/data/memberships.parquet'),
        schedule=pd.read_parquet(base/'shared/data/schedule.parquet'),provenance=p['provenance'],
        phase_context=PhaseRankLookup.load(base/'shared/features'))

def load(run,*,frozen=False,job=None):
    run=Path(run);p=json.loads((run/'PROTOCOL.json').read_text())
    if frozen:
        freeze=json.loads((run/'FREEZE.json').read_text())
        if digest(run/'PROTOCOL.json')!=freeze['protocol_sha256']:raise ValueError('Protocol changed.')
        for group,base in [('sources',ROOT),('inputs',run),('reused',ROOT)]:
            for relative,expected in freeze[group].items():
                if digest(base/relative)!=expected:raise ValueError(f'Frozen {group} changed: {relative}')
    return p,store_for(run,job)

def status(run,**values):
    run=Path(run);path=run/'PROGRESS.json';state=json.loads(path.read_text()) if path.exists() else {}
    state.update(values,updated_at=pd.Timestamp.now(tz='UTC').isoformat());write_json(path,state)
    (run/'STATUS.md').write_text('# Capacity and shots-for experiment\n\n'
        f'Stage: {state.get("stage")}. Completed/reused records: {state.get("completed",0)}/108. '
        f'Newly fitted: {state.get("new_completed",0)}; reused: {state.get("reused",0)}; '
        f'failed: {state.get("failed",0)}; blocked: {state.get("blocked",0)}.\n\n'
        'Two folds, seeds 17/42/73, widths 16/32; S0 then E_FOR then D_FOR10. '
        'Selection uses own-fold raw inner outcome CE. Outer scoring follows the common selection seal.\n',encoding='utf-8')

def verify_reporting_gate(run):
    run=Path(run);gate=json.loads((run/'REPORTING_FREEZE.json').read_text())
    if gate['protocol_sha256']!=digest(run/'PROTOCOL.json'):raise ValueError('Reporting protocol changed.')
    for name,sha in gate['sources'].items():
        if digest(ROOT/name)!=sha:raise ValueError(f'Reporting source changed: {name}')
    if not gate['tests_passed'] or digest(run/gate['test_log'])!=gate['test_log_sha256']:raise ValueError('Reporting checks changed.')
    return gate
