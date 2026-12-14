import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from xdiyo_analytics.experiments import ExperimentStore
from xdiyo_analytics.reporting import (AnalysisReport, Artifact, StudyRun, StudyResult, SavedResults,
                                        load_saved_results, report_config, report_from_saved)
from xdiyo_analytics.reporting.saved import VERSION
from xdiyo_analytics.reporting.table_view import table_payload
from xdiyo_analytics.training import TrainingResult, FoldResult


def publish(root, name, *, legacy=False):
    store = ExperimentStore(root / "experiments", "Demo")
    meta = pd.DataFrame({"event_id": [1701], "issuance_at": ["2024-01-01T00:00:00Z"]})
    pred = pd.DataFrame({"p": [.63]})
    fold = FoldResult(1, None, np.array([0]), np.array([1]), np.array([1]), ("x",), ("y",),
                      {"probabilities": pred}, pd.DataFrame({"y": [1]}), meta, {})
    training = TrainingResult([fold], "match", ("event_id",), ("event_id",), "home")
    result = StudyResult(name, [Artifact("table", pred, "Retained probabilities")], {"raw": pred})
    report = AnalysisReport([StudyRun("Prediction", "overall", "test", None, "match", np.array([1]), 1, result)], name)
    record = store.save_run(training, report, name=name, config={}, save_html=legacy,
                            recovery=None if legacy else {"kind": "test"})
    return store.path / "runs" / record["run_id"]


def test_read_only_load_and_multiple_runs(tmp_path, monkeypatch):
    first = publish(tmp_path, "One")
    second = publish(tmp_path, "Two", legacy=True)
    import xdiyo_analytics.training.persistence as persistence
    monkeypatch.setattr(persistence, "load_model", lambda *args: pytest.fail("No models"))
    saved = load_saved_results(first)
    assert saved.table("fold/1/prediction/probabilities").iloc[0, 0] == .63
    assert saved.report().title == "One"
    assert "Retained probabilities" in report_from_saved(second).to_html()
    joined = report_from_saved([first, second])
    assert len({s.name for s in joined.studies}) == 2
    assert "One" in joined.to_html() and "Two" in joined.to_html()
    cfg = dict(schema_version=VERSION, blocks=[dict(id="extra", data="fold/1/observed")])
    assert len(saved.report(cfg).studies) == 2
    with pytest.raises(ValueError, match="Missing saved table.*ticket_stakes"):
        saved.report(dict(schema_version=VERSION, blocks=[dict(id="missing", data="ticket_stakes")]))
    with pytest.raises(ValueError, match="Repeated run id"):
        load_saved_results([first, first])


def test_legacy_bets_revalidate_without_discarding_original_html(tmp_path):
    store = ExperimentStore(tmp_path / "experiments", "Legacy")
    bets = pd.DataFrame({"odds": [2.], "take": [True], "profit": [1.]})
    result = StudyResult("Bets", [Artifact("table", bets, "Original bets")], {"ledger": bets})
    run = StudyRun("Accounts", "overall", "legacy", None, "match", np.array([0]), 1, result)
    record = store.save_run(TrainingResult([], "match", (), (), "home"), AnalysisReport([run]),
                            name="Saved bets", config={}, save_html=True, recovery=None)
    folder = store.path / "runs" / record["run_id"]
    saved = load_saved_results(folder)
    assert saved.report().to_html() == (folder / record["artifacts"]["report"]).read_bytes().decode()
    assert not saved.table("Accounts/overall/ledger")["comparison_eligible"].any()
    with pytest.raises(ValueError, match="preset conflicts"):
        report_from_saved(folder, dict(schema_version=VERSION, preset="evidence"), preset="saved")


def test_typed_table_and_additive_overrides():
    source = pd.DataFrame(dict(id=[2**54 + 1, 2**54 + 2], value=[np.pi, np.nan], name=["</script>", "A"]))
    options = dict(key="id", columns=[dict(field="id"), dict(field="value", digits=1, unit="u"), dict(field="name")])
    payload = table_payload(source, options)
    assert payload["data"]["id"][0] == str(2**54 + 1)
    assert payload["data"]["value"] == [str(np.pi), None]
    saved = SavedResults("Demo", {"points": source}, blocks=[dict(id="Result", data="points", **options)])
    cfg = dict(schema_version=VERSION, blocks=[dict(id="Result", page_size=1)])
    report = saved.report(cfg)
    assert report.studies[0].result.artifacts[0].options["key"] == "id"
    assert 'page_size' not in saved.blocks[0]
    assert r"\u003c/script>" in report.to_html()
    with pytest.raises(ValueError, match="unique"):
        table_payload(source.assign(id=0), options)
    with pytest.raises(ValueError, match="schema_version"):
        report_config({"schema_version":"v0"})
    with pytest.raises(ValueError, match="Unknown report operation"):
        saved.analyze([dict(id="x", operation="exec")])
    with pytest.raises(ValueError, match="Unknown table"):
        saved.report(dict(schema_version=VERSION, blocks=[dict(id="Result", script="eval()")]))


def test_fixed_contribution_and_fresh_native_replay_are_different(monkeypatch):
    from xdiyo_analytics.evaluation.staking_recipe import StakingReplay
    times = pd.date_range("2023-01-01", periods=2, freq="370D", tz="UTC")
    forecast = pd.DataFrame(dict(event_id=[1,2], query_id=["a","b"], decision_at=times,
        kickoff_at=times+pd.Timedelta(hours=1), p_H=.7, p_D=.1, p_A=.2, o_H=2., o_A=3., season=["a","b"]))
    outcomes = pd.DataFrame(dict(event_id=[1,2], outcome=["H","H"], available_at=times+pd.Timedelta(hours=4)))
    results = SavedResults("Demo", dict(ledger=forecast.assign(net_pnl=[10.,11.]), forecasts=forecast, results=outcomes))
    policy = dict(component="evaluation.FixedFraction", params=dict(fraction=.1, currency="u"))
    variant = dict(component="evaluation.StakingVariant", params=dict(policy=policy))
    recipe = dict(kind="staking_replay", version=1, name="Native", replay=dict(component="evaluation.StakingReplay",
        params=dict(forecasts_path="", outcomes_path="", initial_capital=100, variants={"10 percent":variant})))
    ops = [dict(id="Fixed", operation="exclude_contributions", data="ledger"),
           dict(id="Replay", operation="replay_without", data="forecasts", outcomes="results", recipe=recipe)]
    with pytest.raises(ValueError, match="Missing saved table.*results"):
        SavedResults("Demo", {"forecasts": forecast}).analyze(ops[1:])
    prepared = results.analyze(ops)
    assert prepared.table("Fixed").net_pnl.tolist() == [11,10]
    assert prepared.table("Replay").net_pnl.tolist() == [10,10]
    monkeypatch.setattr(StakingReplay, "run_tables", lambda *a: pytest.fail("Display reran replay"))
    assert "Later stakes may change" in prepared.report(dict(schema_version=VERSION, analysis=ops, title="Second")).to_html()
    assert "Later stakes stay fixed" in prepared.report().to_html()


def archive(tmp_path):
    rows = pd.DataFrame(dict(key=[f"item-{i}" for i in range(251)], policy="Flat",
                             series=[f"Model {i}" for i in range(251)], cohort=["A"]*249+["B"]*2,
                             pnl=[None] + [i + .123456789 for i in range(1,251)]))
    rows.to_parquet(tmp_path / "results.parquet")
    rows[["key","pnl"]].assign(time="2024-02-01T00:00:00Z").to_parquet(tmp_path / "paths.parquet")
    manifest = dict(schema_version="xdiyo.evidence/v1", tables={"results":"results.parquet","daily":"paths.parquet"})
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    return dict(schema_version=VERSION, preset="evidence", blocks=[
        dict(id="results", key="key", filters=["cohort"], page_size=10,
             columns=[dict(field="series"), dict(field="pnl", label="Profit", digits=2)],
             curve=dict(data="daily", series="series", policy="policy"))])


def test_archive_missing_path_and_exports(tmp_path):
    cfg = archive(tmp_path)
    saved = load_saved_results(tmp_path, preset="evidence")
    assert len(saved.report(cfg).studies) == 2
    saved.tables["daily"] = saved.tables["daily"].iloc[1:]
    with pytest.raises(ValueError, match="Missing retained path.*item-0"):
        saved.report(cfg)
    export = dict(run_id="old", tables=[dict(name="table", file="results.parquet", study="Study", fold_id=1)])
    (tmp_path / "manifest.json").write_text(json.dumps(export))
    assert len(load_saved_results(tmp_path, preset="evidence").table("Study/1/table")) == 251


def test_leaderboard_separates_issuances_and_unknown_clocks():
    saved = SavedResults("Comparison")
    for i, day in enumerate([1, 1, 2, None]):
        run = f"r{i}"
        frame = pd.DataFrame({"event_id": [42]})
        if day:
            frame["decision_at"] = f"2023-05-0{day}T00:00:00Z"
        saved.tables[f"{run}/folds"] = pd.DataFrame({"fold": [0]})
        saved.tables[f"{run}/fold/0/metadata"] = frame
        metric = dict(metric="mae", type="overall", value=4-i, sample_hash="same", status="ok", direction="minimize")
        saved.records.append(dict(run_id=run, name=run, config_hash="test", metrics=[metric], status="complete"))
    rows = saved.analyze([dict(id="Ranks", operation="leaderboard", weights={"mae":1})]).table("Ranks")
    rows = rows.set_index("run_id")
    assert rows.loc[["r0", "r1", "r2"], "rank"].tolist() == [2,1,1]
    assert rows.loc["r0", "forecast_clock_group"] != rows.loc["r2", "forecast_clock_group"]
    assert pd.isna(rows.loc["r3", "rank"])


def test_default_staking_comparison_keeps_policy_blocks_and_timestamp_order(tmp_path):
    store = ExperimentStore(tmp_path / "experiments", "Bankroll")
    training = TrainingResult([], "match", (), (), "home")
    paths = []
    for name in ["A", "B"]:
        studies = []
        for policy in ["Flat", "Kelly"]:
            ledger = pd.DataFrame(dict(time=pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-02"], utc=True),
                                       realized_net_pnl=[0.,50.,0.]))
            item = StudyResult(policy, tables={"bankroll_ledger": ledger})
            studies.append(StudyRun(policy, "overall", "archive", None, "match", np.arange(2), 2, item))
        record = store.save_run(training, AnalysisReport(studies, name), name=name, config={}, recovery={})
        paths.append(store.path / "runs" / record["run_id"])
    saved = load_saved_results(paths)
    view = saved.report().studies[0].result
    assert [a.title for a in view.artifacts[1:]] == ["Flat", "Kelly"]
    assert all(y.tolist() == [0.,0.] for x,y in saved.paths["pnl"].values())
    assert all(len(keys) == 2 for keys in view.artifacts[0].options["link"]["policies"].values())


def test_hidden_numeric_sort_and_missing_input_error():
    data = pd.DataFrame(dict(label=["b", "a"], profit=[100, 9]))
    payload = table_payload(data, dict(columns=[{"field":"label"}], sort=[{"field":"profit"}]))
    assert payload["columns"][1]["type"] == "integer"
    with pytest.raises(ValueError, match="Missing inputs.*recipe"):
        SavedResults("No ledger").analyze([dict(id="n", operation="replay_without")])


def test_builder_saved_config_sort_link_and_offline_export(tmp_path):
    from xdiyo_analytics.ui.server import launch_ui
    pw = pytest.importorskip("playwright.sync_api")
    (tmp_path / "data/xDiyo_data").mkdir(parents=True)
    publish(tmp_path, "One")
    publish(tmp_path, "Two")
    cfg = archive(tmp_path)
    ui = launch_ui(tmp_path, open_browser=False)
    try:
        with pw.sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width":1500,"height":900})
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(ui.url)
            page.locator("#reports-link").click()
            page.wait_for_selector("#choices input")
            for box in page.locator("#choices input").all():
                box.check()
            page.locator("#build").click()
            viewer = page.frame_locator("#document")
            viewer.locator(".study").first.wait_for()
            assert viewer.locator(".study").count() == 2
            page.select_option("#preset", "evidence")
            page.fill("#sources", str(tmp_path))
            page.get_by_text("Optional report configuration", exact=True).click()
            page.fill("#config", json.dumps(cfg))
            with page.expect_download() as d:
                page.click("#save")
            config_file = Path(d.value.path())
            assert json.loads(config_file.read_text()) == cfg
            page.click("#reset")
            page.set_input_files("#file", config_file)
            page.wait_for_function("document.querySelector('#config').value.includes('curve')")
            page.click("#build")
            viewer.locator(".result-table").first.wait_for()
            with page.expect_download() as d:
                page.click("#export")
            offline = tmp_path / "offline.html"
            d.value.save_as(offline)
            page.context.set_offline(True)
            page.goto(offline.as_uri())
            table = page.locator(".result-table").first
            assert table.locator("tbody tr").count() == 10
            assert "—" in table.locator("tbody tr").first.inner_text()
            table.get_by_text("Profit", exact=True).click(click_count=2)
            first = table.locator("tbody tr").first
            assert first.get_attribute("data-row-key") == "item-250"
            assert "250.12" in first.inner_text()
            first.click()
            plot = page.locator("[data-linked-policy]")
            plot.locator(".legend").wait_for()
            assert plot.evaluate("el => el.data.map(t=>[t.name,t.y[0]])") == [["Model 250", 250.123456789]]
            table.locator("select").select_option(label="B")
            assert table.locator("tbody tr").count() == 2
            page.wait_for_function("document.querySelector('[data-linked-policy]').data.length===2")
            legend = plot.locator(".legendtoggle").first
            for expected in ("legendonly", True):
                legend.click()
                page.wait_for_function("v=>document.querySelector('[data-linked-policy]')._fullData[0].visible===v",
                                       arg=expected, timeout=4000)
            with page.expect_download() as d:
                page.locator("a.download").first.click()
            values = pd.read_csv(d.value.path(),float_precision="round_trip")
            assert len(values) == 251 and values.pnl.iloc[-1] == 250.123456789 and pd.isna(values.pnl.iloc[0])
            assert not errors
            browser.close()
    finally:
        ui.close()
