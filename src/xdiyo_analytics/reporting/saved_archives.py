"""Data-only adapters for two versioned development archives and explicit table exports."""
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import json

import pandas as pd

from .saved import SavedResults
from .templates.common import json_read


def _local(root, name):
    file = (root / name).resolve()
    if not file.is_relative_to(root) or not file.is_file():
        raise ValueError(f"Missing or unsafe saved evidence file: {name}")
    return file


def evidence(path):
    """Read an ArtifactExport or a named, relative CSV/Parquet table manifest."""
    if path.is_dir():
        path /= "manifest.json"
    spec = json_read(path.read_text(encoding="utf-8-sig"))
    saved = SavedResults(spec.get("title", "Archived evidence"), preset="evidence")
    tables = spec["tables"]
    if isinstance(tables, list) and "run_id" in spec:
        entries = [("/".join(str(s[k]) for k in ("study", "fold_id", "name") if k in s), s["file"])
                   for s in tables]
    elif spec.get("schema_version") == "xdiyo.evidence/v1" and isinstance(tables, dict):
        entries = tables.items()
    else:
        raise ValueError("Expected an ArtifactExport or xdiyo.evidence/v1 table manifest.")
    for name, filename in entries:
        if not name or name in saved.tables:
            raise ValueError(f"Duplicate or empty evidence table name: {name}")
        file = _local(path.parent, filename)
        if file.suffix.lower() == ".csv":
            frame = pd.read_csv(file, float_precision="round_trip", keep_default_na=False, na_values=[""])
        elif file.suffix.lower() == ".parquet":
            frame = pd.read_parquet(file)
        else:
            raise ValueError(f"Unsupported table file: {filename}. Use CSV or Parquet.")
        saved.tables[name] = frame
        saved.blocks.append(dict(id=name, data=name))
    if not saved.tables:
        raise ValueError("No retained tables in manifest.")
    saved.notes.append("Imported tables retain their source conventions. Cohort compatibility is unverified.")
    return saved


def _column(field, label, kind="number", digits=4, unit=None):
    return dict(field=field, label=label, type=kind, digits=digits, unit=unit)


def _check(raw, pin, name):
    if sha256(raw).hexdigest() != pin:
        raise ValueError(f"Development evidence hash mismatch: {name}")
    return raw


def euro13(root):
    """Recover the archived leaderboard and the recorded daily paths without evaluating scripts."""
    from ..evaluation.staking_euro13 import PINS

    with (ZipFile(root) if root.is_file() else nullcontext(None)) as archive:
        def read(name):
            if archive is None:
                return _local(root, name).read_bytes()
            if archive.namelist().count(name) != 1 or archive.getinfo(name).file_size > 32_000_000:
                raise ValueError(f"Missing, duplicate or oversized Euro 13 evidence: {name}")
            return archive.read(name)

        sums = _check(read("SHA256SUMS"), "7709e46d331fe9902c9d46c57c7b74517cce1df0e46c2d2cb105ffdafe7967a2",
                      "Euro 13 SHA256SUMS")
        pins = {name: digest for digest, name in (line.split("  ", 1) for line in sums.decode().splitlines())}

        def data(file, prefix):
            name = "data/" + file + ".js"
            raw = _check(read(name), pins[name], name)
            if name in PINS:
                _check(raw, PINS[name], name)
            if not raw.startswith(prefix.encode()):
                raise ValueError(f"Unexpected archive data assignment: {name}")
            return json.loads(raw[len(prefix):].strip().removesuffix(b";"))

        index = data("index", "window.E13=")
        fixtures = data("fixtures", "window.E13.fixture=")
        fixture_table = pd.DataFrame(fixtures["rows"], columns=fixtures["columns"])
        if len(fixture_table) != 18474 or not fixture_table.event_id.is_unique:
            raise ValueError("Unexpected Euro 13 forecast cohort.")
        board = pd.DataFrame(data("leaderboard", "window.E13Leaderboard="), columns=[
            "variant", "veto", "method", "tickets", "wins", "pnl", "roi", "drawdown_u", "drawdown_pct",
            "staked", "minimum_external_cash", "log_loss"])
        board["account"] = board.variant + "/" + board.veto + "/" + board.method
        board["model"] = board.variant.map(index["labels"])
        board["policy"] = board.method.map(index["mode"])
        board["win_rate"] = board.wins.div(board.tickets.where(board.tickets.ne(0)))
        days = index["days"]
        metrics, paths = [], {}
        for variant, label in index["labels"].items():
            values = data(variant, f"window.E13.variants['{variant}']=")
            stats = values["metrics"]["All"]
            if stats[0] != len(fixture_table) or len(values["probs"]) != len(fixture_table):
                raise ValueError(f"Unexpected prediction population for {variant}")
            metrics.append([variant, label, *stats])
            for veto, methods in values["daily"].items():
                for method, amounts in methods.items():
                    if len(amounts) != len(days):
                        raise ValueError(f"Incomplete path for {variant}/{veto}/{method}")
                    paths[f"{variant}/{veto}/{method}"] = (days, amounts)
            del values
    if len(board) != 4368 or not board.account.is_unique or set(paths) != set(board.account):
        raise ValueError("Euro 13 account and path keys differ.")
    scores = pd.DataFrame(metrics, columns=["variant", "model", "fixtures", "log_loss", "accuracy_pct",
                                            "brier", "forced_side_accuracy_pct"])
    columns = [dict(field="model", label="Model"), dict(field="veto", label="Draw veto", unit="%"),
               dict(field="policy", label="Policy"), _column("pnl", "Net PnL", digits=2, unit="u"),
               _column("roi", "ROI", "percent", 2), _column("tickets", "Tickets", "integer", 0),
               _column("win_rate", "Win rate", "percent", 2), _column("wins", "Wins", "integer", 0),
               _column("drawdown_u", "Drawdown", digits=2, unit="u"),
               _column("drawdown_pct", "Drawdown", "percent", 2), _column("staked", "Turnover", digits=2, unit="u"),
               _column("minimum_external_cash", "Minimum external cash", digits=2, unit="u"),
               _column("log_loss", "Log loss", digits=6)]
    return SavedResults("Euro 13 Model Leaderboard", {"leaderboard": board, "scores": scores}, {"daily": paths},
        [dict(id="Leaderboard", data="leaderboard", key="account", columns=columns,
              filters=["model", dict(field="veto", label="Draw veto (%)"), "policy"], sort=[dict(field="pnl", direction="desc")],
              curve=dict(data="daily", series="model", policy="policy", overlay_by="veto")),
         dict(id="Forecast metrics", data="scores", key="variant")],
        ["18,474 development fixtures · 2022/23–2025/26. Archived decisions precede simultaneous settlements. "
         "Daily paths are continuous and keep the archived result releases.",
         "Home on a side tie. Positive EV at opening odds and draw probability strictly below the selected veto "
         "when enabled. Historical quote availability is unverified.",
         "PnL order is descriptive across different funding rules. Select a row for its path or open a policy to compare models.",
         "Summary and daily path figures are retained independently. The largest archived endpoint difference "
         "is 0.25u on a roughly 941 trillion unit uncapped ladder loss."],
        preset="euro13")


def gat_heads(root):
    if root.name == "analysis":
        root = root.parent
    base = root / "analysis"
    receipt = json.loads(_check(_local(base, "COMPLETE.json").read_bytes(),
        "7070960398749e348b1ea83b2aa141ab56a341417808f447cec85cf0d39cdaee", "GAT development COMPLETE.json"))
    protocol = json.loads(_check(_local(root, "BETTING_PROTOCOL.json").read_bytes(),
                                 receipt["betting_protocol_sha256"], "BETTING_PROTOCOL.json"))

    def read(name, columns=None):
        filename = name + ".parquet"
        path = _local(base, filename)
        _check(path.read_bytes(), receipt["files"][filename], filename)
        return pd.read_parquet(path, columns=columns)

    stream = ["profile", "head", "scheme"]
    forecasts = read("prediction_scores", stream + ["event_id", "fold", "issuance_at", "result_available_at",
                                                     "class_index", "season_year"])
    if (forecasts.duplicated(stream + ["event_id"]).any() or forecasts.isna().any().any()
            or forecasts.event_id.nunique() != receipt["fixtures_per_stream"]
            or len(forecasts) != receipt["fixtures_per_stream"] * receipt["streams"]
            or len(forecasts.drop(columns=stream).drop_duplicates()) != receipt["fixtures_per_stream"]):
        raise ValueError("GAT forecasts do not share a complete cohort, clock, labels and folds.")
    financial, daily, scores = read("financial_metrics"), read("daily"), read("predictive_metrics")
    pooled = scores.loc[scores.scope == "Pooled"].copy()
    account = stream + ["policy", "account_id"]
    if (not financial.account_id.is_unique or len(financial) != receipt["accounts"]
            or daily.duplicated(["account_id", "day"]).any()
            or set(map(tuple, daily[account].drop_duplicates().values)) != set(map(tuple, financial[account].values))
            or pooled.duplicated(stream).any() or len(pooled) != receipt["streams"]):
        raise ValueError("GAT account, score or path keys differ.")
    paths = {}
    for identity, frame in daily.groupby("account_id", sort=False):
        if not frame.day.is_monotonic_increasing:
            raise ValueError(f"Unordered archived account {identity}")
        paths[identity] = (frame.day.dt.strftime("%Y-%m-%d").tolist(), frame.cumulative_profit.to_numpy())
    financial["strategy"] = financial[stream].agg(" · ".join, axis=1)
    financial["color"] = financial.profile.map({"BN": "#48cfbd", "CE1": "#ffbe68", "CD10": "#ad9bff"})
    financial["dash"] = financial["head"].map({"CE": "solid", "ORD": "dash"})
    financial.loc[financial.scheme == "rolling", "dash"] = financial.dash.map({"solid":"dot", "dash":"dashdot"})
    score_cols = [dict(field=k) for k in stream + ["fixtures", "log_loss", "brier", "rps"]]
    score_cols += [_column("accuracy", "Accuracy", "percent", 2), dict(field="conditional_log_loss"),
                   dict(field="actual_non_draw_count")]
    return SavedResults("GAT head comparison", {"accounts": financial, "pooled": pooled, "scores": scores},
        {"daily": paths},
        [dict(id="Bankroll comparison", data="accounts", key="account_id", filter_group="heads",
              filters=stream + ["policy"], columns=[dict(field=k) for k in ["strategy", "policy", "tickets"]]
              + [_column("profit", "Net PnL", digits=2, unit="u"), _column("roi", "ROI", "percent", 2),
                 _column("total_stake", "Turnover", digits=2, unit="u"),
                 _column("max_drawdown_units", "Drawdown", digits=2, unit="u"),
                 _column("max_drawdown_fraction", "Drawdown", "percent", 2)],
              curve=dict(data="daily", series="strategy", policy="policy", color="color", dash="dash")),
         dict(id="Pooled forecasts", data="pooled", columns=score_cols, filters=stream, filter_group="heads"),
         dict(id="Forecast breakdown", data="scores", filters=stream + ["scope", "league", "season"],
              filter_group="heads")],
        ["18,287 development fixtures per stream · 12 streams · four folds. Compare within a scope only.",
         protocol["selector"], "UTC kickoff-day opening cash, simultaneous stakes and day-end settlement. "
         "Flat 1u allows external funding. Kelly accounts start at 250u and scale pro rata. "
         "Historical opening-quote availability is unverified."], preset="gat_heads")
