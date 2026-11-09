"""Copy exact recipe-specific E_FOR transforms and canonical initial tensors."""
from pathlib import Path
from copy import deepcopy
from dataclasses import asdict
import json
import numpy as np
import pandas as pd
import torch
from . import core
from .initialization import mapped_initial
from .contrasts import declared
from gat_capacity_shots_for.preparation import extend
from gat_suite.fitting import setup
from compare_gat_goals import digest_state
from xdiyo_analytics.graphs import PhaseRankLookup
from xdiyo_analytics.graphs.preprocessing import GraphPreprocessor,MaskedScale
from xdiyo_analytics.graphs.network import TemporalNetwork

def prepare(run):
    run=Path(run)
    if (run/'PROTOCOL.json').exists():raise ValueError('Do not overwrite a declared protocol')
    parent=json.loads((core.PARENT/'PROTOCOL.json').read_text());setup(parent)
    source=PhaseRankLookup.load(run/'shared/features');configurations={};schemas={};receipts=[]
    for fold in core.FOLDS:
        pop=core.populations(run,fold)
        for phase,frame in pop.items():pd.testing.assert_frame_equal(frame,core.populations(core.PARENT,fold)[phase])
        new=MaskedScale().fit(np.load(run/'shared/features'/f'{fold}_eligible_corners.npy'))
        core.write_json(run/'shared/preprocessing'/f'{fold}_new_transforms.json',dict(corners=new.state(),
            policy='Only corner counts; deduplicated actual fitting-history union at component-specific last fitting cutoffs with statistic release masks'))
        preprocessors={}
        for job in core.matrix():
            if job['fold']!=fold or job['seed']!=17:continue
            cfg=core.config(job['recipe'],job['condition'],source_id=source.source_id,fold=fold)
            original_cfg=core.config(job['recipe'],'REF',source_id=source.source_id,fold=fold)
            original=GraphPreprocessor.from_state(original_cfg,json.loads(core.parent_pre(job).read_text())['state'])
            pre=GraphPreprocessor(cfg);pre.leagues=deepcopy(original.leagues)
            pre.edge_scale=extend(original.edge_scale,new) if job['condition']=='COR_FA' else deepcopy(original.edge_scale)
            pre.fixture_scale=deepcopy(original.fixture_scale)
            core.write_json(core.preprocessing_path(run,job),dict(state=pre.state(),fit_identity=core.frame_hash(pop['fit']),parent_sha256=core.digest(core.parent_pre(job))))
            configurations[core.config_key(job)]=asdict(cfg)
            schemas[core.config_key(job)]=dict(edge=pre.edge_schema,fixture=pre.fixture_schema,phase=pre.phase_schema)
            preprocessors[job['configuration']]=(pre,original)
        for job in core.matrix():
            if job['fold']!=fold:continue
            pre,original=preprocessors[job['configuration']];origin=core.parent_initial(job)
            canonical=torch.load(origin,map_location='cpu',weights_only=True)
            final=mapped_initial(canonical,original,pre)
            model=TemporalNetwork(pre.config,len(pre.leagues),pre.edge_dim,pre.fixture_dim);model.load_state_dict(final)
            count=sum(v.numel() for v in model.parameters());base_count=sum(v.numel() for v in canonical.values())
            assert count-base_count==(1024 if job['condition']=='COR_FA' else 0)
            target=core.initial_path(run,job);target.parent.mkdir(parents=True,exist_ok=True);torch.save(final,target)
            receipts.append(dict(job_id=job['job_id'],parent_initial=str(origin),parent_sha256=core.digest(origin),
                initial_sha256=core.digest(target),state_digest=digest_state(final),parameters=count,extra_parameters=count-base_count,
                common_parameters_exact=True,new_corner_columns_zero=True))
    p={k:deepcopy(parent[k]) for k in ('catalog','competitions','history_start','stage_mapping','resources','training','bootstrap','metrics','folds')}
    p.update(schema=1,parent=str(core.PARENT),assignment_sha256=core.digest(run/'HANDOFF.md'),matrix=core.matrix(),
        provenance=parent['provenance'],context_source_id=source.source_id,configurations=configurations,schemas=schemas,
        rank_windows=core.WINDOWS,contrasts=declared(),selection=dict(cell_ties=list(core.CELL_TIES),monitor=core.MONITOR,
            rule='Own-fold mean independently scored selected inner raw CE across three seeds; exact ties only',
            outer_gate='All 54 records and within-recipe/overall fold choices sealed before any new outer predictions'),
        reuse=dict(new_fits=36,reused_fits=18,condition='Exact parent d32/E_FOR artifacts after active-input and checkpoint verification'),
        scoring=deepcopy(parent['scoring']),limitations=['Exploratory repeatedly inspected chronological periods; fold 2 inner overlaps fold 1 outer',
            'Accepted retrospective full-match statistic availability proxy; ingestion timestamps are not releases',
            'Unsupported rank scopes remain masked; all accepted targets retained',
            'Layer-zero sender retains trainable priors, receiver updates, all direct historical edges and opponent fixture context',
            'C/E1 versus B/N changes both auxiliary supervision and rank context; no isolated auxiliary comparison',
            'Goal RMSE is curiosity only; no model selection or ranking uses it'])
    core.write_json(run/'PROTOCOL.json',p);core.write_json(run/'shared/checks/initialization.json',receipts)
    ledger=pd.DataFrame(p['matrix']);ledger['status']='pending';ledger['source_id']=source.source_id
    ledger['schema_sha256']=[core.digest(core.preprocessing_path(run,j)) for j in p['matrix']]
    ledger['initial_sha256']=[core.digest(core.initial_path(run,j)) for j in p['matrix']]
    ledger.to_csv(run/'RUN_MANIFEST.csv',index=False)
    core.status(run,stage='prepared',completed=0,new_completed=0,reused=0,failed=0,blocked=0,worker=None)
