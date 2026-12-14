"""Protocol, stage exclusion and reviewed-source safeguards for this study."""
from copy import deepcopy
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'examples'))
from gat_phase_form_rank import core,selection
from gat_phase_form_rank.contrasts import declared
from gat_phase_form_rank.population import REGULAR,regular_mask,assert_regular
from gat_phase_form_rank.reviews import declared_reviews,repair_history,SUPPLEMENT_BASE


def test_full_matrix_and_contrasts_after_playoff_amendment():
    jobs=core.matrix()
    assert len(jobs)==156 and len({j['job_id'] for j in jobs})==156
    assert not any(j['reused'] for j in jobs)
    assert len(declared())==75
    assert sum('draw_log_loss' in c['metrics'] for c in declared())==10
    for job in jobs:
        opposite=dict(job,family=job['family'].replace('_B','_C'))
        assert any((v['family'],v['route'],v['fold'],v['seed'])==
            (opposite['family'],opposite['route'],opposite['fold'],opposite['seed']) for v in jobs)


def test_stage_exclusion_is_allowlist_not_belgium_only():
    frame=pd.DataFrame([dict(source_league=k,competition_id=v[0],tournament_id=v[1],round=1)
                        for k,v in REGULAR.items()])
    assert regular_mask(frame).all()
    excluded=pd.DataFrame([
        dict(source_league='Pro_League',competition_id=38,tournament_id=t,round=1) for t in (12656,15545,92614)])
    excluded=pd.concat([excluded,pd.DataFrame([
        dict(source_league='Premiership',competition_id=36,tournament_id=t,round=34) for t in (92066,92067,54)]),
        pd.DataFrame([dict(source_league='Championship',competition_id=18,tournament_id=999,round=47)])])
    assert not regular_mask(excluded).any()
    with pytest.raises(ValueError,match='Playoff'): assert_regular(excluded)
    for field in ('source_league','tournament_id','competition_id'):
        bad=frame.copy();bad.loc[0,field]=None
        with pytest.raises(ValueError): regular_mask(bad)
    bad=frame.copy();bad['stage_json']='{"name":"playoffs"}'
    with pytest.raises(ValueError,match='stage'): regular_mask(bad)


def test_selection_uses_mean_separate_seeds_and_exact_ties():
    records=[dict(job=j,selection_score=1.) for j in core.matrix()]
    assert selection.choose_window(records,'fold_1')[0]==10
    assert selection.choose_cell(records,'fold_1')[0]=='time_B/N'
    # One exceptional seed does not override the mean of the matched screen.
    for r in records:
        if r['job']['family']=='time_B' and r['job']['route']=='D1':
            r['selection_score']=.1 if r['job']['seed']==17 else 1.6
    assert selection.choose_window(records,'fold_1')[0]==10
    with pytest.raises(ValueError): selection.choose_cell(records[:-1],'fold_2')


def test_reviews_release_dates_orientation_and_local_id_namespace():
    reviews=declared_reviews()
    assert len(reviews)==15 and sum(r['supplemental'] for r in reviews)==8
    assert {r['event_id'] for r in reviews if r['supplemental']}==set(range(SUPPLEMENT_BASE+1,SUPPLEMENT_BASE+9))
    for r in reviews:
        assert pd.Timestamp(r['result_available_at'])>pd.Timestamp(r['kickoff'])
        assert len(r['standings_score'])==2 and min(r['standings_score'])>=0
        assert r['sources']
    troyes=next(r for r in reviews if r['event_id']==11391556)
    assert troyes['standings_score']==[0,1]
    r=next(r for r in reviews if r['event_id']==12499586)
    frame=pd.DataFrame([dict(source_league='Bundesliga',competition_id=35,season_id=1,tournament_id=42,
        event_id=r['event_id'],team_id=r['home_id'] if side=='home' else r['away_id'],
        opponent_id=r['away_id'] if side=='home' else r['home_id'],side=side,round=14,
        kickoff_at=pd.Timestamp(r['kickoff']),goals_for=1,goals_against=1,status='finished',is_awarded=True)
        for side in ('home','away')])
    got=repair_history(frame,r)
    pd.testing.assert_frame_equal(got[frame.columns],frame)
    np.testing.assert_array_equal(got.standings_goals_for,[0,2])
    np.testing.assert_array_equal(got.standings_goals_against,[2,0])
    wrong=deepcopy(r);wrong['home_id'],wrong['away_id']=wrong['away_id'],wrong['home_id']
    with pytest.raises(ValueError,match='identity'): repair_history(frame,wrong)
