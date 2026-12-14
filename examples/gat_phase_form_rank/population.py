"""User-amended regular-season-only population; fail closed on stage identity."""
import json
from pathlib import Path
import pandas as pd
from compare_gat_temporal import write_json, frame_hash
from .core import PARENT, FOLDS, keys, populations

REGULAR = {
    'Bundesliga': (35, 42), 'Bundesliga_2': (44, 41), 'Championship': (18, 2),
    'Eredivisie': (37, 39), 'La_Liga': (8, 36), 'La_Liga_2': (54, 37),
    'Ligue_1': (34, 4), 'Ligue_2': (182, 19), 'Premier_League': (17, 1),
    'Premiership': (36, 54), 'Pro_League': (38, 38),
    'Serie_A': (23, 33), 'Serie_B': (53, 34),
}
POLICY = 'regular_season_only_exclude_all_playoffs_and_split_groups_v1'


def regular_mask(frame):
    required = {'source_league', 'competition_id', 'tournament_id', 'round'}
    if required - set(frame):
        raise ValueError(f'Missing stage identifiers: {required - set(frame)}')
    if frame[list(required)].isna().any().any():
        raise ValueError('Missing league/stage/round identity is not a regular season.')
    if set(frame.source_league) - set(REGULAR):
        raise ValueError('Unreviewed league stage identity.')
    competition = frame.source_league.map({k:v[0] for k,v in REGULAR.items()})
    tournament = frame.source_league.map({k:v[1] for k,v in REGULAR.items()})
    if not frame.competition_id.eq(competition).all():
        raise ValueError('League and competition identifiers disagree.')
    keep = frame.tournament_id.eq(tournament)
    # Scottish split groups are excluded even if an export mislabels their ID.
    keep &= ~(frame.source_league.eq('Premiership') & frame['round'].gt(33))
    if 'stage_json' in frame:
        for value in frame.loc[keep, 'stage_json'].dropna().unique():
            stage = json.loads(value) if isinstance(value, str) else value
            if not isinstance(stage, dict) or set(stage) - {'round'}:
                raise ValueError('Non-regular stage metadata on an allowed tournament.')
    return keep


def assert_regular(frame):
    if not regular_mask(frame).all():
        raise ValueError('Playoff or split-stage fixture reached the experiment.')


def prepare_populations(run):
    """Ordered subsets of accepted populations, with original issuance retained."""
    run = Path(run)
    source = PARENT/'shared/data'
    target = run/'shared/data'; target.mkdir(parents=True, exist_ok=True)
    output = run/'shared/populations'; output.mkdir(parents=True, exist_ok=True)
    audit, removed = {}, []
    for name in ('history', 'schedule'):
        before = pd.read_parquet(source/f'{name}.parquet')
        keep = regular_mask(before)
        after = before.loc[keep].reset_index(drop=True)
        assert_regular(after)
        after.to_parquet(target/f'{name}.parquet', index=False)
        excluded = before.loc[~keep].copy(); excluded['surface'] = name
        removed.append(excluded)
        audit[name] = dict(before=len(before), after=len(after), removed=int((~keep).sum()),
                           before_hash=frame_hash(before), after_hash=frame_hash(after))
    pd.read_parquet(source/'memberships.parquet').to_parquet(target/'memberships.parquet', index=False)
    schedule = pd.read_parquet(target/'schedule.parquet')
    for fold in FOLDS:
        audit[fold] = {}
        for phase, before in populations(PARENT, fold).items():
            # Some target files omit stage metadata: join by the full fixture key.
            keep = keys(before).isin(keys(schedule))
            after = before.loc[keep].reset_index(drop=True)
            after.to_parquet(output/f'{fold}_{phase}.parquet', index=False)
            audit[fold][phase] = dict(before=len(before), after=len(after), removed=int((~keep).sum()),
                                      before_hash=frame_hash(before), after_hash=frame_hash(after))
    pd.concat(removed, ignore_index=True).to_parquet(run/'shared/checks/excluded_playoffs.parquet', index=False)
    write_json(run/'shared/checks/regular_population_audit.json', dict(policy=POLICY, populations=audit))
    return audit
