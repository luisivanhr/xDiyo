"""Explicit report calculations. Layout changes cannot reach these operations."""
import pandas as pd


def _columns(table, name, *fields):
    if missing := set(fields) - set(table):
        raise ValueError(f"Missing {name} columns: {sorted(missing)}")


def _ranking(saved, op):
    from .leaderboard import ExperimentLeaderboardReporter
    from ..experiments import configuration_hash

    if not saved.records:
        raise ValueError("Leaderboard requires persisted run records with metrics and sample hashes.")
    # sample_hash identifies scored observations. Also isolate differences in the
    # retained forecast clock, including absence of an identifiable clock.
    groups = {}
    for record in saved.records:
        prefix = record["run_id"] + "/" if len(saved.records) > 1 else ""
        clocks = []
        for fold in saved.table(prefix + "folds").get("fold", []):
            name = f"{prefix}fold/{fold}/metadata"
            meta = saved.table(name)
            fields = [k for k in ("issuance_at", "decision_at", "prediction_cutoff", "forecast_as_of") if k in meta]
            if not fields or "event_id" not in meta or meta[["event_id", *fields]].isna().any().any():
                clocks = []
                break
            clocks.append((str(fold), fields, meta[["event_id", *fields]].astype(str).values.tolist()))
        key = configuration_hash({"folds": clocks}) if clocks else "unknown/" + record["run_id"]
        groups.setdefault(key, []).append(record)
    reporter = ExperimentLeaderboardReporter(weights=op["weights"], selectors=op.get("selectors", {}))
    tables = []
    for clock, records in groups.items():
        frame = reporter.from_records(records).tables["leaderboard"].copy()
        frame["forecast_clock_group"] = clock
        if clock.startswith("unknown/"):
            frame["status"] = "unranked_missing_clock"
            frame[["rank", "score"]] = float("nan")
        tables.append(frame)
    saved.notes.append("Compare ranks only within matching forecast clock and comparison groups.")
    return pd.concat(tables, ignore_index=True)


def _omission(saved, op):
    column = op.get("season", "season")
    replay = op["operation"] == "replay_without"
    source = op["data"]
    frame = saved.table(source)
    pnl = op.get("pnl", "net_pnl")
    _columns(frame, source, column, "event_id" if replay else pnl)
    if frame[column].isna().any() or frame.empty:
        raise ValueError(f"Expected complete season identities in {source}.{column}.")
    if replay:
        from ..ui.recipe import catalog_for_ui
        from ..ui.staking import validate_staking_recipe

        outcomes = saved.table(op["outcomes"])
        _columns(outcomes, op["outcomes"], "event_id", "outcome", "available_at")
        spec = validate_staking_recipe(op["recipe"])
        if spec["kind"] != "staking_replay":
            raise ValueError("Expected a native staking_replay recipe.")
        engine = catalog_for_ui().build(spec["replay"])
        if any(v.replay_setting != "native" or v.initial_scale or v.review for v in engine.variants.values()):
            raise ValueError("Use fixed native policies without recalibration or adaptive reviews.")
        if not set(frame.event_id) <= set(outcomes.event_id):
            raise ValueError("Missing outcomes for one or more forecast event IDs.")
        _columns(frame, source, "query_id", "kickoff_at", "decision_at", "p_H", "p_D", "p_A", "o_H", "o_A")
        if frame.groupby("event_id")[column].nunique().gt(1).any():
            raise ValueError("Conflicting season identities for the same saved fixture.")
    elif not pd.api.types.is_numeric_dtype(frame[pnl]):
        raise ValueError(f"Expected numeric saved contributions in {source}.{pnl}.")
    rows = []
    for season in frame[column].drop_duplicates():
        retained = frame.loc[frame[column] != season].copy()
        if replay:
            if retained.empty:
                raise ValueError("Replay requires retained forecasts after omission.")
            results = outcomes.loc[outcomes.event_id.isin(retained.event_id)].copy()
            report = engine.run_tables(op["id"], retained, results)
            for study in report.studies:
                summary = study.result.tables["bankroll_summary"].iloc[0]
                rows.append(dict(excluded=season, policy=study.name, net_pnl=summary.realized_profit))
        else:
            rows.append(dict(excluded=season, net_pnl=retained[pnl].sum(min_count=1, skipna=False)))
    saved.notes.append(op["id"] + (" recomputes funding with each season removed. Later stakes may change."
                                   if replay else " subtracts saved contributions. Later stakes stay fixed."))
    return pd.DataFrame(rows)


def calculate(saved, op):
    required = {"leaderboard": {"weights"}, "exclude_contributions": {"data"},
                "replay_without": {"data", "recipe", "outcomes"}}
    optional = {"leaderboard": {"selectors"}, "exclude_contributions": {"season", "pnl"},
                "replay_without": {"season"}}
    kind = op.get("operation")
    if kind not in required:
        raise ValueError(f"Unknown report operation {kind!r}.")
    if missing := required[kind] - set(op):
        raise ValueError(f"Missing inputs for {kind}: {sorted(missing)}")
    if set(op) - required[kind] - optional[kind] - {"id", "operation"}:
        raise ValueError(f"Unknown inputs for {kind}.")
    saved.tables[op["id"]] = _ranking(saved, op) if kind == "leaderboard" else _omission(saved, op)
    saved.blocks.append(dict(id=op["id"], data=op["id"]))
