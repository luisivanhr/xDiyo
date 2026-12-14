"""Fixed experiment matrix, semantic configurations and artifact identities."""
from dataclasses import asdict, replace
from pathlib import Path
import json
import pandas as pd
from gat_all_league.core import ROOT, FOLDS, SEEDS, MONITOR, ROUND_KEYS, MATCH_KEYS, keys, truth, same_keys, populations
from gat_rest_propagation import core as accepted
from gat_cross_league.components import ComponentStore
from compare_gat_temporal import digest, write_json as _write_json, frame_hash
from xdiyo_analytics.graphs import PhaseRankFeatures, PhaseRankLookup, GoalAuxiliary

PARENT = ROOT/'experiments/gat_rest_propagation_20261027_01'
BASELINES = ROOT/'experiments/gat_all_league_validation_20261026_01'
FAMILIES = ('time_B','time_C','snapshot_B','snapshot_C')
WINDOW_TIES = (10,5,20,1)
TIME_ROUTES = ('N','CD','D1','D5','D10','D20','E1','DE1','CD_DW')
SNAPSHOT_ROUTES = ('N','D1','E1','CD_DW')
CELL_TIES = (
    'time_B/N','time_C/N','snapshot_B/N','snapshot_C/N',
    'time_B/CD','time_C/CD','time_B/D10','time_C/D10','time_B/D5','time_C/D5',
    'time_B/D20','time_C/D20','time_B/D1','time_C/D1','snapshot_B/D1','snapshot_C/D1',
    'time_B/E1','time_C/E1','snapshot_B/E1','snapshot_C/E1','time_B/DE1','time_C/DE1',
    'time_B/CD_DW','time_C/CD_DW','snapshot_B/CD_DW','snapshot_C/CD_DW')


def write_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    return _write_json(path,value)


def cells():
    # Ordered stages are part of the protocol, not score-dependent scheduling.
    result = [(f,'N',0) for f in FAMILIES]
    for letter,stage in (('B',1),('C',2)):
        result += [(f'time_{letter}',r,stage) for r in ('CD','D1','D5','D10','D20')]
        result += [(f'snapshot_{letter}','D1',stage)]
    for letter,stage in (('B',3),('C',4)):
        result += [(f'time_{letter}',r,stage) for r in ('E1','DE1')]
        result += [(f'snapshot_{letter}','E1',stage)]
    result += [(f,'CD_DW',5) for f in FAMILIES]
    assert len(result)==26 and {f'{f}/{r}' for f,r,_ in result}==set(CELL_TIES)
    return result


def stage_folder(family,route):
    if route=='N': return '00_controls'
    if route=='CD': return '01_countdown'
    if route=='CD_DW': return '04_combined'
    if family.startswith('time') and route.startswith('D') and route!='DE1': return '02_rank_windows'
    return '03_rank_placement'


def matrix():
    return [dict(job_id=f'{family}__{route}__{fold}__{seed}',family=family,route=route,
        configuration=f'{family}/{route}',fold=fold,seed=seed,arm='pooled',stage=stage,
        path=f'{stage_folder(family,route)}/{family}/{route}/{fold}/seed_{seed}',
        reused=False)
        for family,route,stage in cells() for fold in FOLDS for seed in SEEDS]


def selected_window(run,fold):
    from .selection import verify_window_gate
    return verify_window_gate(run)['selected'][fold]


def config(family='time_B',route='N',*,source_id=None,window=None):
    if family not in FAMILIES or route not in (TIME_ROUTES if family.startswith('time') else SNAPSHOT_ROUTES):
        raise ValueError('Cell outside the declared matrix.')
    base=accepted.config()
    features=None
    if route!='N':
        w=window if route=='CD_DW' else {'D1':1,'D5':5,'D10':10,'D20':20,'DE1':1}.get(route)
        features=PhaseRankFeatures(route,source_id,w)
    return replace(base,temporal_mode='time_features' if family.startswith('time') else 'snapshot',
        goal_auxiliary=replace(base.goal_auxiliary,beta=.1 if family.endswith('_C') else 0.),
        phase_rank_features=features)


def job_config(run,job):
    p=json.loads((Path(run)/'PROTOCOL.json').read_text())
    window=selected_window(run,job['fold']) if job['route']=='CD_DW' else None
    return config(job['family'],job['route'],source_id=p['context_source_id'],window=window)


def variant(run,job):
    window=selected_window(run,job['fold']) if job['route']=='CD_DW' else None
    return job['route']+(f'_{window}' if window is not None else '')


def initial_path(run,job):
    mode='time_features' if job['family'].startswith('time') else 'snapshot'
    return Path(run)/'shared/initialization'/job['fold']/f'seed_{job["seed"]}'/mode/(variant(run,job)+'.pt')


def preprocessing_path(run,job):
    return Path(run)/'shared/preprocessing'/job['fold']/job['family']/(variant(run,job)+'.json')


def fit_folder(run,job):
    return PARENT/'01_rest_fix'/job['fold']/f'seed_{job["seed"]}' if job['reused'] else Path(run)/job['path']


def verify_reporting_gate(run):
    """Keep outer evaluation closed until its scoring implementation is checked."""
    run=Path(run)
    gate=json.loads((run/'REPORTING_FREEZE.json').read_text())
    if gate['protocol_sha256']!=digest(run/'PROTOCOL.json'):
        raise ValueError('Reporting protocol changed.')
    for relative,expected in gate['sources'].items():
        if digest(ROOT/relative)!=expected: raise ValueError(f'Reporting source changed: {relative}')
    evidence=run/gate['test_log']
    if digest(evidence)!=gate['test_log_sha256'] or not gate['tests_passed']:
        raise ValueError('Reporting verification changed.')
    return gate


def load(run,*,frozen=False):
    run=Path(run);p=json.loads((run/'PROTOCOL.json').read_text())
    if frozen:
        lock=json.loads((run/'FREEZE.json').read_text())
        if digest(run/'PROTOCOL.json')!=lock['protocol_sha256']: raise ValueError('Protocol changed')
        for relative,expected in lock['sources'].items():
            if digest(ROOT/relative)!=expected: raise ValueError(f'Source changed: {relative}')
        for relative,expected in lock['inputs'].items():
            if digest(run/relative)!=expected: raise ValueError(f'Frozen input changed: {relative}')
        for relative,expected in lock['reused'].items():
            if digest(ROOT/relative)!=expected: raise ValueError(f'Reused evidence changed: {relative}')
    root=run/'shared/data'
    source=PhaseRankLookup.load(run/'shared/features')
    if source.source_id!=p['context_source_id']: raise ValueError('Context source changed')
    store=ComponentStore(pd.read_parquet(root/'history.parquet'),pd.read_parquet(root/'memberships.parquet'),
        schedule=pd.read_parquet(root/'schedule.parquet'),provenance=p['provenance'],phase_context=source)
    if store.version!=p['store_version']: raise ValueError('Accepted graph source changed')
    return p,store


def status(run,**values):
    run=Path(run);path=run/'PROGRESS.json'
    state=json.loads(path.read_text()) if path.exists() else {}
    state.update(values,updated_at=pd.Timestamp.now(tz='UTC').isoformat())
    write_json(path,state)
    (run/'STATUS.md').write_text('# Season phase, form ranks and auxiliary goals\n\n'
        f"Stage: {state.get('stage')}. Completed new fits: {state.get('completed',0)}/156. "
        'All controls are refitted after the user-requested playoff exclusion.\n\n'
        'Two chronological folds; seeds 17, 42, 73; one CUDA fitting worker. '
        'Rank windows and final cells use only their own fold inner CE. '
        'No new outer predictions before final selection is sealed.\n',encoding='utf-8')
