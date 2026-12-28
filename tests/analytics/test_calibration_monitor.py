from dataclasses import replace
import numpy as np
import pandas as pd
import pytest

from xdiyo_analytics.reporting import CalibrationMonitorReporter
from xdiyo_analytics.ratings import BayesianModel, BayesianParameters, build_bayesian_ratings
from xdiyo_analytics.histories import build_team_history
from test_match_score import score_data
from test_rating_reporter import sample
from test_ui_workflow import ui_recipe


def input_data(n=15):
    history=build_team_history(score_data(n))
    history['release']=history.kickoff_at+pd.Timedelta(hours=3)
    query=history.loc[history.side.eq('home')].copy()
    query['_rating_cutoff']=query.kickoff_at-pd.Timedelta(hours=1)
    return history, query


def make_run(history, model=None):
    return build_bayesian_ratings(history, model=model, available_at='release')


def monitor(**kw):
    return CalibrationMonitorReporter(min_matches=1, block_days=3, bootstrap_samples=100, **kw)


def test_direct_scores_release_rolling_and_shadow():
    h,q=input_data()
    a=make_run(h)
    b=make_run(h, BayesianModel(parameters=replace(BayesianParameters(),team_discount=.92)))
    r=monitor(baseline='a').study({'a':a,'b':b},q)
    l=r.tables['forecast_ledger']
    assert len(l)==30 and len(r.tables['paired'])==2
    assert l.groupby('source').size().eq(len(q)).all()
    first=l.loc[l.source.eq('a')].iloc[0]
    assert first.log_loss == pytest.approx(-np.log(first.p_away_win))
    assert first.rps == pytest.approx((first.p_home_win**2+(first.p_home_win+first.p_draw)**2)/2)
    assert (l.available_at > l.kickoff_at).all()
    assert r.tables['rolling'].groupby('source').n.max().eq(len(q)).all()
    assert r.tables['paired'].n.eq(len(q)).all()
    assert len(r.artifacts)==10
    assert r.tables['parameter_versions'].parameter_version.nunique()==2
    before=monitor(as_of=q.kickoff_at.iloc[3].isoformat()).study({'a':a},q)
    assert before.tables['coverage'].scored.item()==3


def test_late_release_and_parameter_activation_mutations():
    h,q=input_data()
    # Delay first outcome beyond the next kickoff. Alter only its paired score.
    event=q.event_id.iloc[0]
    mask=h.event_id.eq(event)
    h.loc[mask,'release']=q.kickoff_at.iloc[2]+pd.Timedelta(hours=3)
    changed=h.copy()
    changed.loc[mask & changed.side.eq('home'),'goals_for']=10
    changed.loc[mask & changed.side.eq('away'),'goals_against']=10
    r1=monitor().study({'a':make_run(h)},q).tables['forecast_ledger'].sort_values('cutoff')
    r2=monitor().study({'a':make_run(changed)},q).tables['forecast_ledger'].sort_values('cutoff')
    cols=['p_home_win','p_draw','p_away_win','expected_home_goals','expected_away_goals']
    np.testing.assert_array_equal(r1.iloc[:3][cols],r2.iloc[:3][cols])
    assert not np.allclose(r1.iloc[3:][cols],r2.iloc[3:][cols])
    activation=q._rating_cutoff.iloc[5].isoformat()
    m=BayesianModel(training_cutoff=activation)
    a=make_run(h)
    b=make_run(h,m)
    r=monitor(baseline='a').study({'a':a,'b':b},q)
    assert r.tables['coverage'].set_index('source').loc['b','before_activation']==5
    assert r.tables['paired'].n.eq(len(q)-5).all()
    assert r.tables['forecast_ledger'].loc[lambda d:d.source.eq('b'),'cutoff'].min()==pd.Timestamp(activation)
    pd.testing.assert_frame_equal(r.tables['forecast_ledger'].loc[lambda d:d.source.eq('a')].reset_index(drop=True),
        monitor().study({'a':a},q).tables['forecast_ledger'].reset_index(drop=True))


def test_proxy_and_missing_releases_and_identity():
    h,q=input_data()
    with pytest.raises(ValueError,match='kickoff-proxy'):
        monitor().study({'a':build_bayesian_ratings(h)},q)
    assert monitor(allow_kickoff_proxy=True).study({'a':build_bayesian_ratings(h)},q).tables['coverage'].scored.item()==len(q)
    prefix=h.loc[h.event_id.isin(q.event_id.iloc[:4])]
    r=monitor().study({'a':make_run(prefix)},q)
    assert r.tables['coverage'].scored.item()==4
    assert r.tables['coverage'].missing_observation.item()==len(q)-4
    broken=q.copy()
    broken.loc[broken.index[0],'team_id']=broken.opponent_id.iloc[0]
    with pytest.raises(ValueError,match='identity'):
        monitor().study({'a':make_run(h)},broken)


def test_native_report_scope_and_roundtrip():
    from xdiyo_analytics.analysis import PostTrainingAnalysis
    from xdiyo_analytics.ui.recipe import default_recipe, node, catalog_for_ui, validate_recipe
    training,resources=sample()
    h=resources['history'].copy()
    h['release']=h.kickoff_at+pd.Timedelta(hours=3)
    resources['ratings']={'a':make_run(h)}
    report=PostTrainingAnalysis({'monitor':monitor(pooling='occurrences')}).run(training,resources=resources)
    ledger=report.studies[0].result.tables['forecast_ledger']
    assert len(ledger)==4 and set(ledger.fold)=={'2','8'}
    assert 'Rolling log loss' in report.to_html()
    recipe=default_recipe()
    recipe['post_reporters']={'monitor':node('reporting.CalibrationMonitorReporter',window_days=180)}
    validate_recipe(recipe)
    spec=catalog_for_ui().build(recipe['post_reporters']['monitor'])
    assert spec.window_days==180
def test_native_recipe_saved_runs_and_report_only_reuse(ui_recipe, tmp_path, monkeypatch):
    from xdiyo_analytics.ui import prepare_recipe, run_recipe
    from xdiyo_analytics.ui.recipe import node, export_python
    from sklearn.linear_model import Ridge
    history=prepare_recipe(ui_recipe).outputs['history']
    history=history.assign(release=history.kickoff_at+pd.Timedelta(hours=3))
    path=tmp_path/'bayes'
    make_run(history).save(path)
    ui_recipe['feature_options']={'ratings':{'incumbent':node('input.BayesianRatingRun',path=str(path))}}
    ui_recipe['post_reporters']={'Monitor':node('reporting.CalibrationMonitorReporter',min_matches=1)}
    compile(export_python(ui_recipe),'<export>','exec')
    result=run_recipe(ui_recipe)
    table=result.post_report.studies[0].result.tables['forecast_ledger']
    assert len(table)>0 and table.source.eq('incumbent').all()
    monkeypatch.setattr(Ridge,'fit',lambda *a,**k: pytest.fail('Reporter change refit'))
    ui_recipe['post_reporters']['Monitor']['params']['window_days']=180
    after=run_recipe(ui_recipe)
    assert after.reused
    pd.testing.assert_frame_equal(table,after.post_report.studies[0].result.tables['forecast_ledger'])


def test_native_standalone_html_and_group_controls(tmp_path):
    api=pytest.importorskip('playwright.sync_api')
    h,q=input_data()
    report=monitor().report({'incumbent':make_run(h)},q)
    path=tmp_path/'monitor.html'
    report.to_html(path)
    errors=[]
    with api.sync_playwright() as pw:
        browser=pw.chromium.launch(headless=True)
        page=browser.new_page()
        page.on('pageerror',lambda e:errors.append(str(e)))
        page.goto(path.as_uri())
        page.wait_for_selector('.js-plotly-plot')
        assert page.get_by_text('Rolling log loss',exact=False).count()
        page.locator("details.artifact > summary").filter(has_text="H/D/A reliability").click()
        page.wait_for_function("Array.from(document.querySelectorAll('.js-plotly-plot')).some(g=>g.layout?.updatemenus?.length)")
        value=page.evaluate("""() => {const g=Array.from(document.querySelectorAll('.js-plotly-plot')).find(g=>g.layout?.updatemenus?.length);return g.layout.updatemenus[0].buttons.length}""")
        assert value>=2
        # Exercise the actual Plotly menu, not just serialized configuration.
        page.locator(".updatemenu-header").click()
        page.locator(".updatemenu-dropdown-button").nth(1).click()
        page.wait_for_function("""() => {const g=Array.from(document.querySelectorAll('.js-plotly-plot')).find(g=>g.layout?.updatemenus?.length);return g.layout.updatemenus[0].active===1}""")
        assert not errors
        browser.close()
