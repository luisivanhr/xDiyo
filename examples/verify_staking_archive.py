"""Check the development-only Compact46 paths in the December report's packed tables."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from xdiyo_analytics.evaluation.bankroll import replay_bankroll
from xdiyo_analytics.evaluation.staking import DiscreteLadder
from xdiyo_analytics.evaluation.staking_stream import SideSelection, select_tickets, ticket_settlements


def unpack(values):
    if isinstance(values, list):
        return np.array(values)
    expanded = []
    runs = values["runs"]
    for value, end in zip(runs[::2], runs[1::2]):
        expanded.extend([value] * (end - len(expanded)))
    return np.array(expanded)


def archive_tables(path):
    with ZipFile(path) as archive:
        script_hash = hashlib.sha256(archive.read("technical/replay.py")).hexdigest()
        assert script_hash == "c667a025c7d6c49bdaaf03d54c59b91f93a39b59df8532a9b27cc03000acae6a"

        def read(member):
            return json.loads(archive.read(member).split(b"=", 1)[1].strip().removesuffix(b";"))

        fixtures = read("data/fixtures.js")
        data = read("data/46-0-plain-with.js")
        days = read("data/index.js")["days"]
    frame = pd.DataFrame(fixtures["rows"], columns=fixtures["columns"])
    assert set(frame.source_season) == {"2022/23", "2023/24", "2024/25", "2025/26"}
    forecasts = frame[["event_id", "decision_at", "kickoff_at", "o_H", "o_A"]].copy()
    forecasts["query_id"] = "46-0-plain-with/" + forecasts.event_id.astype(str)
    forecasts[["p_H", "p_D", "p_A"]] = data["probs"]
    outcomes = frame[["event_id", "result_available_at", "label_hda"]].rename(
        columns={"result_available_at": "available_at", "label_hda": "outcome"}
    )
    return forecasts, outcomes, data, days, script_hash


def verify(path):
    forecasts, outcomes, data, days, script_hash = archive_tables(path)
    offers = select_tickets(forecasts, SideSelection(draw_veto=0.24))
    settlements = ticket_settlements(offers, outcomes)
    expected = data["bets"]["24"]
    keys = forecasts.iloc[expected["rows"]].query_id
    assert keys.tolist() == offers.frame.index.tolist() and len(keys) == 2279
    receipts = []
    for name, packed in expected.items():
        if not name.startswith("ladder_"):
            continue
        funded = name.endswith("_funded")
        result = replay_bankroll(
            offers,
            settlements,
            DiscreteLadder(cap=64 if "_64_" in name else None, stepback="_stepback" in name),
            currency="u",
            initial_capital=250,
            replay_setting="archive_discrete_funded" if funded else "archive_discrete_unconstrained",
        )
        actual = result.allocations.loc[keys]
        stake, target = unpack(packed[0]), unpack(packed[1])
        np.testing.assert_array_equal(actual.desired_stake, target, err_msg=name)
        np.testing.assert_array_equal(actual.actual_stake, stake, err_msg=name)
        expected_pnl = np.array(expected["_unit"]) * stake
        for i, value in packed[2]:
            expected_pnl[i] = value
        net = (
            result.ledger.query("kind == 'settle'")
            .set_index("ticket_id")
            .amount.reindex(keys, fill_value=0)
        )
        np.testing.assert_array_equal(net, expected_pnl, err_msg=name)
        # Reconstruct the release trace from packed per-ticket PnL and fixture clocks.
        released = pd.Series(expected_pnl, index=pd.DatetimeIndex(settlements.loc[keys, "available_at"]))
        reference_trace = released.groupby(level=0).sum().cumsum()
        trace = result.ledger.groupby("time").realized_net_pnl.last()
        np.testing.assert_allclose(
            trace.reindex(reference_trace.index, method="ffill"),
            reference_trace,
            atol=1e-7,
            rtol=1e-12,
            err_msg=name,
        )
        daily = result.ledger.groupby(result.ledger.time.dt.floor("D")).realized_net_pnl.last()
        trace = daily.reindex(pd.to_datetime(days, utc=True)).ffill().fillna(0)
        np.testing.assert_allclose(trace, data["daily"]["24"][name], atol=1e-7, rtol=1e-12, err_msg=name)
        receipts.append(
            dict(
                policy=name,
                eligible=len(keys),
                funded=int((stake > 0).sum()),
                net_pnl=result.summary["realized_profit"],
                daily_marks=len(trace),
                settlement_timestamps=len(reference_trace),
            )
        )
    return dict(reference_sha256=script_hash, paths=receipts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    print(json.dumps(verify(parser.parse_args().zip), indent=2))
