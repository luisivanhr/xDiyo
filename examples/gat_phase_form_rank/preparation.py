"""Freeze the amended cohort, matched untrained states and native feature maps."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from . import core
from .initialization import mapped_initial
from .population import POLICY, REGULAR, assert_regular
from .contrasts import declared as contrasts
from gat_cross_league.bootstrap import week_groups, calendar_samples
from gat_suite.fitting import setup
from compare_gat_goals import digest_state
from temporal_team_gat import make_context
from xdiyo_analytics.graphs import PhaseRankLookup
from xdiyo_analytics.graphs.network import TemporalNetwork
from xdiyo_analytics.graphs.preprocessing import GraphPreprocessor
from xdiyo_analytics.graphs.streaming import GroupPlan


def variants():
    for family in core.FAMILIES:
        routes=core.TIME_ROUTES if family.startswith('time') else core.SNAPSHOT_ROUTES
        for route in routes:
            for w in ((1,5,10,20) if route=='CD_DW' else (None,)):
                yield family,route,w,route+(f'_{w}' if w is not None else '')


def prepare(run):
    run=Path(run)
    if (run/'FREEZE.json').exists() or (run/'PROTOCOL.json').exists():
        raise ValueError('Preparation cannot replace a declared protocol.')
    parent=json.loads((core.PARENT/'PROTOCOL.json').read_text()); setup(parent)
    source=PhaseRankLookup.load(run/'shared/features')
    provenance=dict(parent=parent['provenance'],parent_completion_sha256=core.digest(core.PARENT/'COMPLETE.json'),
        population_policy=POLICY,regular_tournaments=REGULAR,
        amendment_sha256=core.digest(run/'AMENDMENTS.md'),
        availability='Original retained issuance and label conventions; reviewed supplements restricted to features')
    data=run/'shared/data'
    store=core.ComponentStore(pd.read_parquet(data/'history.parquet'),pd.read_parquet(data/'memberships.parquet'),
        schedule=pd.read_parquet(data/'schedule.parquet'),provenance=provenance,phase_context=source)
    assert_regular(store.history);assert_regular(store.schedule)
    receipts={}; inventory=[]; init=[]; configurations={}; schemas={}
    for fold in core.FOLDS:
        pop=core.populations(run,fold); cfg=core.config()
        receipts[fold]={}; last=None
        for phase,frame in pop.items():
            assert_regular(frame)
            issue=store.issue_times(frame,cfg); known=store.label_availability(frame,cfg)
            store.assert_targets_unobserved(frame,issue,cfg)
            cut=min(cfg.history_cutoff(t) for t in issue)
            if last is not None and last>cut: raise ValueError('Amended population crossed chronological boundary.')
            last=known.max()
            if not core.keys(frame).is_unique: raise ValueError('Duplicate target fixture.')
            y=frame[['goals_for','goals_against']].to_numpy(float)
            if not np.isfinite(y).all() or (y<0).any() or (y%1).any(): raise ValueError('Invalid target goals.')
            receipts[fold][phase]=dict(**{k:parent['folds'][fold][phase][k] for k in ('start','end')},
                count=len(frame),identity=core.frame_hash(frame),first_cutoff=cut.isoformat(),
                label_boundary=known.max().isoformat(),issuance_groups=issue.nunique())
            for label,item in parent['catalog'].items():
                part=frame.loc[frame.competition_id.eq(item['competition_id'])]
                if not len(part): raise ValueError('Amended cohort lost a declared league.')
                inventory.append(dict(fold=fold,phase=phase,league=label,competition_id=item['competition_id'],
                    count=len(part),playoff_count=0,first_kickoff=part.kickoff_at.min(),last_kickoff=part.kickoff_at.max()))
        old=GraphPreprocessor.from_state(cfg,json.loads((core.PARENT/'shared/preprocessing'/f'{fold}.json').read_text())['state'])
        # These scalers originate in the four-study German-only fitting source.
        # Verify that source contains no excluded stage before retaining them.
        original=core.ROOT/'experiments/gat_four_study_suite_20261026_01/shared/data'
        for surface in ('history','schedule'):
            assert_regular(pd.read_parquet(original/f'{surface}.parquet'))
        base=deepcopy(old)
        core.write_json(run/'shared/preprocessing'/f'{fold}.json',dict(state=base.state(),
            policy='Preserve accepted German-only numeric scaler source after verifying it contains no playoffs; exact common states across every route and objective',
            parent_sha256=core.digest(core.PARENT/'shared/preprocessing'/f'{fold}.json')))
        for family,route,w,name in variants():
            cfg=core.config(family,route,source_id=source.source_id,window=w)
            pre=GraphPreprocessor(cfg)
            pre.leagues=deepcopy(base.leagues);pre.edge_scale=deepcopy(base.edge_scale);pre.fixture_scale=deepcopy(base.fixture_scale)
            pre.bind_context(store)
            path=run/'shared/preprocessing'/fold/family/(name+'.json')
            core.write_json(path,dict(state=pre.state(),fit_identity=core.frame_hash(pop['fit'])))
            configurations[f'{family}/{name}']=asdict(cfg)
            schemas[f'{family}/{name}']=dict(fixture_columns=pre.fixture_encoded_columns,
                time_columns=list(pre.temporal_columns),edge_context=list(pre.phase_edge_columns),
                edge_dim=pre.edge_dim,fixture_dim=pre.fixture_dim,phase_schema=pre.phase_schema)
            for seed in core.SEEDS:
                original=core.PARENT/'shared/initialization'/fold/f'seed_{seed}'/'time_features.pt'
                canonical=torch.load(original,map_location='cpu',weights_only=True)
                mapped=mapped_initial(canonical,old,pre)
                model=TemporalNetwork(cfg,len(pre.leagues),pre.edge_dim,pre.fixture_dim);model.load_state_dict(mapped)
                mode=cfg.temporal_mode
                dest=run/'shared/initialization'/fold/f'seed_{seed}'/mode/(name+'.pt')
                if dest.exists():
                    saved=torch.load(dest,map_location='cpu',weights_only=True)
                    if digest_state(saved)!=digest_state(mapped): raise ValueError('Matched B/C initialization differs.')
                else:
                    dest.parent.mkdir(parents=True,exist_ok=True);torch.save(mapped,dest)
                init.append(dict(fold=fold,seed=seed,family=family,variant=name,source_sha256=core.digest(original),
                    initial_sha256=core.digest(dest),state_digest=digest_state(mapped),parameters=sum(p.numel() for p in model.parameters()),
                    map='Copy all common named columns; drop exactly time columns for snapshot; zero added value/mask columns in both heads and E/U in every layer'))
        print(json.dumps(dict(stage='initialization_prepared',fold=fold)),flush=True)
    p={k:deepcopy(parent[k]) for k in ('catalog','competitions','history_start','stage_mapping','resources','training','bootstrap','metrics')}
    p.update(schema=1,parent=str(core.PARENT),assignment_sha256=core.digest(run/'HANDOFF.md'),
        amendment_sha256=core.digest(run/'AMENDMENTS.md'),matrix=core.matrix(),folds=receipts,store_version=store.version,
        provenance=provenance,context_source_id=source.source_id,configurations=configurations,schemas=schemas,
        selection=dict(window_ties=list(core.WINDOW_TIES),cell_ties=list(core.CELL_TIES),monitor=core.MONITOR,
            rule='Own-fold arithmetic mean selected inner raw outcome CE over three seeds',
            windows='time_B standalone D1,D5,D10,D20 only; same sealed window in every family',
            outer_gate='All 156 fits and final selection sealed before any new outer prediction'),
        reuse=dict(fresh_fits=156,reused_fits=0,reason='User excludes every playoff; old populations and histories incompatible',
            canonical_initialization='Untrained corrected parent state by fold and seed; accepted playoff-free common scalers unchanged'),
        contrasts=contrasts(),limitations=['Exploratory previously inspected periods','Fold 2 inner overlaps fold 1 outer',
            'Curtailed 2019/20 schedules and Scottish three-round-robin ranks unsupported by unchanged native producer',
            'Native schedule exports are retrospective revised schedules, not historical schedule snapshots'])
    p['training']['objective']='Outcome fixture-mean CE + beta * summed two-team marginal Poisson loss + one native prior regularizer; beta 0 or .1'
    core.write_json(run/'PROTOCOL.json',p)
    core.write_json(run/'shared/checks/initialization.json',init)
    pd.DataFrame(inventory).to_csv(run/'league_inventory.csv',index=False)
    rng=np.random.default_rng(p['bootstrap']['seed']); boot=[]
    for fold in core.FOLDS:
        frame=core.populations(run,fold)['outer'];weeks,positions=week_groups(store.issue_times(frame,core.config()))
        counts=np.column_stack([np.bincount(positions,weights=frame.competition_id.eq(league),minlength=len(weeks)) for league in p['competitions']]).astype(np.int64)
        for _,indices in frame.groupby(list(core.ROUND_KEYS)).indices.items():
            if len(set(positions[indices]))!=1: raise ValueError('A forecast round spans bootstrap weeks.')
        folder=run/'shared/bootstrap'/fold;folder.mkdir(parents=True,exist_ok=True)
        core.write_json(folder/'weeks.json',[v.isoformat() for v in weeks])
        np.save(folder/'fixture_week.npy',positions);np.save(folder/'counts_by_league.npy',counts)
        for length in (2,4,8):
            weights,receipt=calendar_samples(counts,length,rng)
            if weights is None: raise ValueError('Cannot resample amended cohort.')
            np.save(folder/f'blocks_{length}.npy',weights);boot.append(dict(fold=fold,block_weeks=length,**receipt))
    core.write_json(run/'shared/checks/bootstrap.json',boot)
    pd.DataFrame(core.matrix()).assign(status='pending').to_csv(run/'RUN_MANIFEST.csv',index=False)
    core.status(run,stage='prepared',completed=0,worker=None)
