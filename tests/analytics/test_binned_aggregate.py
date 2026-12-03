from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from xdiyo_analytics.features import (BayesianRating, BinnedAggregate, Constant,
    FixedBins, Lag, RollingMean, MatchScore, QuantileBins, Stat, evaluate_features)
from xdiyo_analytics.histories import build_team_history
from test_match_score import score_data


A = Stat('ALL', 'Shots', 'a')
B = Stat('ALL', 'Shots', 'b')
PROFILE = BinnedAggregate(A, B, FixedBins([5, 10, 20]), window=5)


def sample():
    h = pd.DataFrame(dict(event_id=range(1, 9), competition_id=17, team_id=2,
        side=['home','away']*4, status='finished',
        kickoff_at=pd.date_range('2023-04-01 17:00', periods=8, tz='UTC'),
        a=[1, None, 8, 2, 4, 0, 9, None], b=[2, 5, 10, 5, 5, 1, np.nan, 3]))
    h.attrs['stat_columns'] = {k:dict(group_name='Shots', key=k, field='value', role='team', period='ALL') for k in 'ab'}
    return h


@pytest.mark.parametrize('method,before,after', [
    ('mean',[1,3,8,np.nan],[0,3,8,np.nan]),
    ('median',[1,3,8,np.nan],[0,3,8,np.nan]),
    ('sum',[1,6,8,np.nan],[0,6,8,np.nan]),
    ('count',[1,2,1,0],[1,2,1,0])])
def test_window_and_diagnostics(method,before,after):
    diag = {}
    f = evaluate_features(sample(), {'p':replace(PROFILE,aggregation=method)}, binned_diagnostics=diag)
    assert list(f) == [f'p::bin_{i}' for i in range(1,5)]
    np.testing.assert_allclose(f.iloc[5],before)
    np.testing.assert_allclose(f.iloc[6],after)
    assert diag['p'][5]['occupancy'] == [1,3,1,0]
    assert diag['p'][5]['valid_count'] == [1,2,1,0]
    assert diag['p'][6]['event_ids'] == [2,3,4,5,6]
    assert sum(diag['p'][7]['occupancy']) == 4  # Unknown B still consumes a slot.
    # A populated class with only missing A has a missing sum, too.
    assert diag['p'][2]['occupancy'][1] == 1
    v = f.iloc[2,1]
    assert (v == 0 if method == 'count' else np.isnan(v))


@pytest.mark.parametrize('population', ['window', 'league'])
def test_count_starts_only_when_quantile_bins_exist(population):
    history = sample().iloc[:3].copy()
    history['b'] = [5, 5, 5]
    spec = replace(PROFILE, bins=QuantileBins(2, population, min_reference=2), aggregation='count')
    diagnostics = {}
    result = evaluate_features(history, {
        'profile': spec,
        'below': replace(spec, lookup=Constant(4)),
        'at_cut': replace(spec, lookup=Constant(5)),
    }, binned_diagnostics=diagnostics)

    assert result.iloc[:2].isna().all().all()
    assert diagnostics['profile'][1]['edges'] is None
    assert np.isnan(diagnostics['profile'][1]['aggregates']).all()
    # The cut now exists. Both B values land in the upper bin, but only one A is valid.
    assert diagnostics['profile'][2]['edges'] == [5]
    assert diagnostics['profile'][2]['occupancy'] == [0, 2]
    assert result.iloc[2].to_dict() == {'profile::bin_1': 0, 'profile::bin_2': 1, 'below': 0, 'at_cut': 1}


def test_default_venues_and_lookup():
    h = sample()
    opts = dict(binned_diagnostics={})
    default = evaluate_features(h, {'p':PROFILE})
    pd.testing.assert_frame_equal(default,evaluate_features(h, {'p':replace(PROFILE,aggregation='mean')}))
    for venue, expected in [('home',[3,5]),('away',[4,6]),('all',[5,6])]:
        evaluate_features(h, {'p':replace(PROFILE,window=2,venue=venue)}, **opts)
        assert opts['binned_diagnostics']['p'][6]['event_ids'] == expected
    res = evaluate_features(h,{'p':replace(PROFILE, lookup=Constant(5))})
    np.testing.assert_allclose(res.p,default.iloc[:,1])
    with pytest.raises(ValueError,match='pre-match'):
        evaluate_features(h,{'p':replace(PROFILE,lookup=A)})
    with pytest.raises(ValueError,match='only for mean'):
        replace(PROFILE, aggregation='median', shrinkage=2)


def test_coincident_quantiles_lookup_and_truncation():
    h = sample()
    h['b'] = [3,3,3,3,4,5,2,9]
    spec = replace(PROFILE, bins=QuantileBins(4,'window',2))
    ds = {}
    f = evaluate_features(h,{'bins':spec,'which':replace(spec,lookup=Constant(3))},binned_diagnostics=ds)
    assert ds['bins'][3]['edges'] == [3,3,3]
    assert ds['bins'][3]['occupancy'] == [0,0,0,3]
    assert f.which.iloc[3] == 4.5 and len(f.columns) == 5
    assert np.isnan(f.which.iloc[1])
    for bins in (spec.bins, QuantileBins(4,'league')):
        p = replace(spec,bins=bins)
        before = evaluate_features(h,{'p':p})
        h2 = h.copy()
        h2.loc[5:,['a','b']] = 999
        pd.testing.assert_frame_equal(before.iloc[:6],evaluate_features(h2,{'p':p}).iloc[:6])
        pd.testing.assert_frame_equal(before.iloc[:6],evaluate_features(h.iloc[:6],{'p':p}))


@pytest.mark.parametrize('reference', ['window','league'])
def test_inherits_monday_evening_cutoff_and_finished_source_set(reference):
    h = sample().iloc[:4].copy()
    h['kickoff_at'] = pd.to_datetime(['2023-07-02T10:00Z', '2023-07-03T10:00Z',
                                      '2023-07-03T19:00Z', '2023-07-04T18:00Z'])
    h['result_available_at'] = pd.to_datetime(['2023-07-02T12:00Z', '2023-07-03T12:00Z',
                                              '2023-07-03T21:00Z', '2023-07-04T20:00Z'])
    h['a'] = [2, 10, 100, 999]
    h['b'] = [1, 9, 100, 999]
    issued = h.kickoff_at.copy()
    issued.iloc[-1] = pd.Timestamp('2023-07-03T20:00Z')
    p = replace(PROFILE, bins=QuantileBins(2, reference))
    features = {'one':replace(PROFILE,bins=FixedBins(())), 'ordinary':RollingMean(A,window=5),
                'lookup':replace(p,lookup=Lag(B)), 'previous':Lag(B)}
    diag = {}
    result = evaluate_features(h,features,cutoffs=issued,binned_diagnostics=diag)
    assert result.one.iloc[-1] == result.ordinary.iloc[-1] == 6
    assert diag['one'][-1]['event_ids'] == [1,2]
    assert diag['lookup'][-1]['edges'] == [5]
    assert result.previous.iloc[-1] == 9 and result.lookup.iloc[-1] == 10
    # Equality at release is eligible. A frozen midnight cutoff still excludes Monday.
    for cutoff, expected in [('2023-07-03T12:00Z',6),('2023-07-03T00:00Z',2)]:
        issued.iloc[-1] = pd.Timestamp(cutoff)
        result = evaluate_features(h, features, cutoffs=issued)
        assert result.one.iloc[-1] == result.ordinary.iloc[-1] == expected
    default = evaluate_features(h, features)
    assert default.one.iloc[-1] == default.ordinary.iloc[-1] == pytest.approx(112/3)


def test_precise_release_on_resumption_day_beats_date_only_fallback():
    h = sample().iloc[:3].copy()
    h['a'] = [2, 10, 99]
    h['completion_date'] = [None, '2023-04-03', None]
    completed = h.kickoff_at.copy()
    completed.iloc[1] = pd.Timestamp('2023-04-03T12:00Z')
    features = {'binned':replace(PROFILE,bins=FixedBins(())), 'rolling':RollingMean(A)}
    issued = h.kickoff_at.copy()
    for hour, expected in [(11,2),(12,6)]:
        issued.iloc[-1] = pd.Timestamp(f'2023-04-03T{hour}:00Z')
        result = evaluate_features(h, features, cutoffs=issued, available_at=completed)
        assert result.binned.iloc[-1] == result['rolling'].iloc[-1] == expected
    date_only = evaluate_features(h, features, cutoffs=issued)
    assert date_only.binned.iloc[-1] == date_only['rolling'].iloc[-1] == 2


def test_prior_bayesian_opponent_mean_profile():
    # Fixed Bayesian filter on synthetic goals. Independent reference uses league
    # team-match quintiles, a 60-observation gate, and the last 20 focal matches.
    data=score_data(44)
    data.matches['home_score_current']=[i%4 for i in range(44)]
    data.matches['away_score_current']=[(i//3)%3 for i in range(44)]
    h=build_team_history(data)
    by=BayesianRating(side='against',fields=('attack_mean',))
    spec=BinnedAggregate(MatchScore(side='against'),by,QuantileBins(5,'league',60),shrinkage=2)
    diagnostics={}
    actual=evaluate_features(h,{'profile':spec,'lookup':replace(spec,lookup=by)},binned_diagnostics=diagnostics)
    cutoff=h.kickoff_at
    rating=evaluate_features(h,{'r':by},cutoffs=cutoff).r.to_numpy()
    populated=0
    for row in range(len(h)):
        past=(h.kickoff_at<cutoff.iloc[row]).to_numpy()
        if past.sum()<60:
            assert actual.iloc[row].isna().all()
            continue
        cuts=np.percentile(rating[past],[20,40,60,80])
        ix=np.flatnonzero(past & h.team_id.eq(h.team_id.iloc[row]).to_numpy())[-20:]
        goals=h.goals_against.iloc[ix].to_numpy(dtype=float)
        classes=np.digitize(rating[ix],cuts)
        expected=[(goals[classes==k].sum()+2*goals.mean())/((classes==k).sum()+2)
                  if (classes==k).any() else np.nan for k in range(5)]
        np.testing.assert_allclose(actual.iloc[row,:5],expected)
        np.testing.assert_allclose(actual.iloc[row,5],expected[np.digitize(rating[row],cuts)])
        np.testing.assert_allclose(diagnostics['profile'][row]['edges'],cuts)
        populated+=np.isfinite(expected).sum()
    assert populated>30


def test_recipe_and_export_use_selected_operator(monkeypatch):
    import json
    from test_match_score import score_recipe
    from xdiyo_analytics.ui.recipe import catalog_for_ui, prepare_recipe, export_python
    catalogue = catalog_for_ui()
    recipe = score_recipe()
    spec = BinnedAggregate(MatchScore(), Lag(MatchScore()), FixedBins((3,)), aggregation='count')
    recipe['features'] = catalogue.encode({'profile': spec})
    assert catalogue.build(json.loads(json.dumps(recipe['features']))) == {'profile': spec}
    monkeypatch.setattr('xdiyo_analytics.data.load_seasons', lambda **_: score_data())
    prepared = prepare_recipe(recipe)
    assert set(prepared.dataset.X) == {f'{side}::profile::bin_{k}' for side in ('home','away') for k in (1,2)}
    namespace = {}
    exec(export_python(recipe).split('result = run_recipe')[0], namespace)
    pd.testing.assert_frame_equal(prepared.dataset.X, namespace['prepared'].dataset.X)


@pytest.mark.parametrize('exact_release', [False, True])
def test_resumed_game_and_explicit_source_release(exact_release):
    h = sample()
    h['completion_date'] = [None,'2023-04-06',None,None,None,None,None,None]
    if exact_release:
        h['result_available_at'] = pd.to_datetime([None,'2023-04-06T23:00Z',None,None,None,None,None,None], utc=True)
    h['available_at::a'] = h.kickoff_at.copy()
    h.loc[0,'available_at::a'] = h.kickoff_at.iloc[5]
    h['available_at::b'] = h.kickoff_at.copy()
    h.loc[2,'available_at::b'] = pd.NaT
    ds = {}
    evaluate_features(h,{'p':PROFILE},binned_diagnostics=ds)
    assert ds['p'][4]['event_ids'] == [1,3,4]
    assert ds['p'][4]['occupancy'] == [1,1,0,0]
    assert ds['p'][4]['valid_count'] == [0,1,0,0]
    assert 2 not in ds['p'][5]['event_ids'] and 2 in ds['p'][6]['event_ids']
    quantile = replace(PROFILE,bins=QuantileBins(2,'league'))
    evaluate_features(h,{'q':quantile},binned_diagnostics=ds)
    assert ds['q'][4]['edges'] == [3.5]


def test_invalid_identity_and_misaligned_rating_fail():
    from xdiyo_analytics.features import Rating
    h=sample()
    dup=pd.concat([h,h.iloc[:1]],ignore_index=True)
    with pytest.raises(ValueError,match='identities'):
        evaluate_features(dup,{'p':PROFILE})
    class ReversedRun:
        def features(self,history,**kwargs):
            return history[['a']].iloc[::-1]
    with pytest.raises(ValueError,match='align'):
        evaluate_features(h,{'p':replace(PROFILE,by=Rating('r'))},ratings={'r':ReversedRun()})
