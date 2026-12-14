"""Reconcile both saved-report presets against extracted development archives offline."""

import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


def tables(path):
    html = path.read_text(encoding="utf-8")
    pattern = r'<div class="result-table"[^>]*><script type="application/json">(.*?)</script>'
    return [json.loads(match) for match in re.findall(pattern, html)]


def check_cells(table, source):
    checked = 0
    for field, values in table["data"].items():
        if field not in source:
            raise ValueError(f"Unexpected field {field}")
        column = source[field]
        if pd.api.types.is_numeric_dtype(column):
            np.testing.assert_array_equal(np.asarray(values, dtype=float), column.to_numpy(dtype=float, na_value=np.nan))
        else:
            np.testing.assert_equal(values, [str(v) if pd.notna(v) else None for v in column])
        checked += len(values)
    return checked


def check_curve(link, account, days, values):
    trace = link["traces"][account]
    np.testing.assert_equal(link["calendars"][trace["calendar"]], days)
    steps = np.diff(trace["positions"] + [len(days)])
    np.testing.assert_array_equal(np.repeat(trace["values"], steps), values)
    return len(days)


def check_heads(root, html):
    panel, pooled, breakdown = tables(html)
    base = root / "analysis"
    financial = pd.read_parquet(base / "financial_metrics.parquet")
    daily = pd.read_parquet(base / "daily.parquet")
    scores = pd.read_parquet(base / "predictive_metrics.parquet")
    financial["strategy"] = financial[["profile", "head", "scheme"]].agg(" · ".join, axis=1)
    count = check_cells(panel, financial) + check_cells(pooled, scores[scores.scope == "Pooled"])
    count += check_cells(breakdown, scores)
    link = panel["link"]
    points = sum(check_curve(link, account, series.day.dt.strftime("%Y-%m-%d").tolist(),
                             series.cumulative_profit.to_numpy())
                 for account, series in daily.groupby("account_id"))
    np.testing.assert_equal([len(link["policies"]), len(link["traces"]), points], [4, 48, 68016])
    return {"table_entries": count, "path_points": points}


def check_euro(root, html):
    board, metrics = tables(html)
    base = root / "data"

    def read(name):
        text = (base / (name + ".js")).read_text(encoding="utf-8")
        return json.loads(text.split("=", 1)[1].strip().removesuffix(";"))

    index = read("index")
    # Use the source CSVs for the leaderboard instead of the adapter's JS summary.
    files = ["flat-kelly-summary.csv", "ladder-summary.csv"]
    rows = pd.concat([pd.read_csv(base / name, dtype={"model": str, "window": str, "veto": str},
                                  float_precision="round_trip") for name in files], ignore_index=True)
    rows["variant"] = rows.model + "-" + rows.window + "-" + rows.representation + "-" + rows.goal_diff
    rows["account"] = rows.variant + "/" + rows.veto + "/" + rows.method
    rows = rows.set_index("account", drop=False).loc[board["data"]["account"]].copy()
    rows["model"] = rows.variant.map(index["labels"])
    rows["policy"] = rows.method.map(index["mode"])
    rows["win_rate"] = rows.wins.div(rows.tickets.where(rows.tickets.ne(0)))
    # The leaderboard marks external contribution as inapplicable for funded variants.
    rows.loc[rows.method.str.endswith("funded"), "minimum_external_cash"] = np.nan
    link, points, gaps, scores = board["link"], 0, [], []
    for variant, label in index["labels"].items():
        data = read(variant)
        scores.append([variant, label, *data["metrics"]["All"]])
        for veto, methods in data["daily"].items():
            for method, values in methods.items():
                account = "/".join((variant, veto, method))
                points += check_curve(link, account, index["days"], values)
                gaps.append(abs(float(rows.loc[account, "pnl"]) - values[-1]))
    raw = pd.DataFrame(scores, columns=["variant", "model", "fixtures", "log_loss", "accuracy_pct",
                                        "brier", "forced_side_accuracy_pct"])
    rows["log_loss"] = rows.variant.map(raw.set_index("variant").log_loss)
    count = check_cells(board, rows) + check_cells(metrics, raw)
    np.testing.assert_equal([len(link["policies"]), len(link["traces"]), points], [13, 4368, 6193824])
    return {"table_entries": count, "path_points": points, "max_archive_endpoint_gap": max(gaps),
            "nonzero_endpoint_differences": sum(gap > 0 for gap in gaps)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("euro_root", "euro_html", "heads_root", "heads_html"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps({"euro13": check_euro(args.euro_root, args.euro_html),
                      "gat_heads": check_heads(args.heads_root, args.heads_html)}, indent=2))
