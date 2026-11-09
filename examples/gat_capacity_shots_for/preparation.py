"""Preserve inherited coordinates and extend only the declared shot scalers."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from . import core
from .features import FIXTURE_COLUMNS
from .initialization import mapped_initial
from .contrasts import declared
from gat_suite.fitting import setup
from compare_gat_goals import digest_state
from xdiyo_analytics.graphs import PhaseRankLookup
from xdiyo_analytics.graphs.preprocessing import GraphPreprocessor,MaskedScale
from xdiyo_analytics.graphs.network import TemporalNetwork

def extend(old,new):
    result=MaskedScale();result.mean=np.r_[old.mean,new.mean];result.scale=np.r_[old.scale,new.scale]
    return result

def prepare(run):
    run=Path(run)
    if (run/'PROTOCOL.json').exists():raise ValueError('Do not replace a declared protocol.')
    parent=json.loads((core.PARENT/'PROTOCOL.json').read_text());setup(parent)
    source=PhaseRankLookup.load(run/'shared/features');configurations={};schemas={};receipts=[]
    provenance=dict(parent=parent['provenance'],parent_completion_sha256=core.digest(core.PARENT/'COMPLETE.json'),
        population_policy='exact_parent_regular_only',rank_policy=source.policy,
        shots_source_sha256=core.digest(run/'00_preparation/shot_sources.json'))
    table=pd.read_parquet(run/'shared/features/shots_rolling10.parquet').set_index(list(core.MATCH_KEYS))
    for fold in core.FOLDS:
        pop=core.populations(run,fold)
        for phase,frame in pop.items():pd.testing.assert_frame_equal(frame,core.populations(core.PARENT,fold)[phase])
        state=json.loads((core.PARENT/'shared/preprocessing'/f'{fold}.json').read_text())['state']
        base=GraphPreprocessor.from_state(core.config(),state)
        edge_new=MaskedScale().fit(np.load(run/'shared/features'/f'{fold}_eligible_shots.npy'))
        fixture_new=MaskedScale().fit(table.loc[core.keys(pop['fit']),list(FIXTURE_COLUMNS)].to_numpy(float))
        core.write_json(run/'shared/preprocessing'/f'{fold}_new_transforms.json',dict(edge=edge_new.state(),fixture=fixture_new.state(),
            edge_policy='Deduplicated actually used fitting-history team rows; component-specific latest fitting cutoff; per-statistic release mask',
            fixture_policy='Fitting target means and fractions only; ordinary native standardization with masks for all eight fields'))
        preprocessors={}
        for job in core.matrix():
            if job['fold']!=fold or job['seed']!=17:continue
            cfg=core.config(job['recipe'],job['embedding_dim'],job['shot_condition'],source_id=source.source_id,fold=fold)
            pre=GraphPreprocessor(cfg);pre.leagues=deepcopy(base.leagues)
            pre.edge_scale=extend(base.edge_scale,edge_new) if job['shot_condition']=='E_FOR' else deepcopy(base.edge_scale)
            pre.fixture_scale=extend(base.fixture_scale,fixture_new) if job['shot_condition']=='D_FOR10' else deepcopy(base.fixture_scale)
            core.write_json(core.preprocessing_path(run,job),dict(state=pre.state(),fit_identity=core.frame_hash(pop['fit'])))
            configurations[core.config_key(job)]=asdict(cfg)
            schemas[core.config_key(job)]=dict(edge=pre.edge_schema,fixture=pre.fixture_schema,phase=pre.phase_schema)
            preprocessors[job['configuration']]=pre
        for seed in core.SEEDS:
            canonical={}
            for width in core.WIDTHS:
                npre=preprocessors[f'time_B/N/d{width}/S0']
                if width==32:
                    origin=core.PARENT/'shared/initialization'/fold/f'seed_{seed}'/'time_features/N.pt'
                    initial=torch.load(origin,map_location='cpu',weights_only=True);origin_sha=core.digest(origin)
                else:
                    torch.manual_seed(seed)
                    model=TemporalNetwork(npre.config,len(npre.leagues),npre.edge_dim,npre.fixture_dim)
                    initial={k:v.clone() for k,v in model.state_dict().items()};origin_sha=None
                canonical[width]=(initial,npre,origin_sha)
            for job in core.matrix():
                if job['fold']!=fold or job['seed']!=seed:continue
                width=job['embedding_dim'];initial,npre,origin=canonical[width]
                s0=preprocessors[f'{job["recipe"]}/d{width}/S0']
                recipe_initial=mapped_initial(initial,npre,s0,allow_phase=True)
                pre=preprocessors[job['configuration']]
                final=mapped_initial(recipe_initial,s0,pre)
                model=TemporalNetwork(pre.config,len(pre.leagues),pre.edge_dim,pre.fixture_dim);model.load_state_dict(final)
                destination=core.initial_path(run,job);destination.parent.mkdir(parents=True,exist_ok=True);torch.save(final,destination)
                receipts.append(dict(job_id=job['job_id'],fold=fold,seed=seed,configuration=job['configuration'],parent_sha256=origin,
                    initial_sha256=core.digest(destination),state_digest=digest_state(final),parameters=sum(v.numel() for v in model.parameters()),
                    policy='Same-width untrained canonical; all common columns copied by unique semantic names; new inputs zero in every E/U and both heads'))
    p={k:deepcopy(parent[k]) for k in ('catalog','competitions','history_start','stage_mapping','resources','training','bootstrap','metrics','folds')}
    p.update(schema=1,parent=str(core.PARENT),assignment_sha256=core.digest(run/'HANDOFF.md'),matrix=core.matrix(),
        provenance=provenance,context_source_id=source.source_id,configurations=configurations,schemas=schemas,
        rank_windows=core.WINDOWS,contrasts=declared(),
        selection=dict(cell_ties=list(core.CELL_TIES),monitor=core.MONITOR,rule='Own-fold mean independently scored selected inner raw CE over three seeds',
            outer_gate='All 108 records and fold selections sealed before any new outer predictions'),
        reuse=dict(new_fits=102,reused_fits=6,condition='Six N32/S0 controls only, subject to active-input and checkpoint compatibility checks'),
        scoring=dict(seed_reduction='Score separately then average, never ensemble',class_order=['home','draw','away'],native_labels=[1,0,-1],
            micro_weights=[4288/8473,4185/8473],macro='Pool folds within league then equal average of all 13 leagues',
            rps='Normalized half sum of two squared cumulative probability errors',calibration='Own inner league-specific draw intercept; no selection effect'),
        limitations=['Exploratory reused development periods; fold 2 inner overlaps fold 1 outer',
            'Full-match retrospective availability proxy, not timestamped historical statistics releases',
            'Unsupported native rank scopes remain masked, targets retained',
            'Edge/decoder comparison also changes aggregation and historical horizon/competition scope',
            'Three carried recipes do not isolate auxiliary supervision from rank context'])
    core.write_json(run/'PROTOCOL.json',p);core.write_json(run/'shared/checks/initialization.json',receipts)
    ledger=pd.DataFrame(p['matrix']);ledger['status']='pending'
    ledger['source_id']=source.source_id
    ledger['schema_sha256']=[core.digest(core.preprocessing_path(run,j)) for j in p['matrix']]
    ledger.to_csv(run/'RUN_MANIFEST.csv',index=False)
    core.status(run,stage='prepared',completed=0,new_completed=0,reused=0,failed=0,blocked=0,worker=None)
