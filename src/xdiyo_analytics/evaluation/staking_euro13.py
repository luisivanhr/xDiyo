"""Read the identity-aligned development arrays in the frozen December report."""

import hashlib
import json
from zipfile import ZipFile

import pandas as pd


PINS = {
    "data/fixtures.js": "aa3d27ad9fd343feb4a859014456f778cfb5396819de163e8632ed602b712bac",
    "data/46-0-plain-with.js": "94904435f3fb8c1d1fe5bd80a6d4d4a9ec6162212fc4a51c367e36f1c72d4d22",
}


def pinned_json(archive, member):
    if archive.namelist().count(member) != 1 or archive.getinfo(member).file_size > 32_000_000:
        raise ValueError(f"Missing, duplicate or oversized Euro13 member: {member}")
    payload = archive.read(member)
    if hashlib.sha256(payload).hexdigest() != PINS[member]:
        raise ValueError(f"Euro13 archive differs from the pinned development source: {member}")
    return json.loads(payload.split(b"=", 1)[1].strip().removesuffix(b";"))


def read_compact46(path):
    with ZipFile(path) as archive:
        fixtures = pinned_json(archive, "data/fixtures.js")
        probs = pinned_json(archive, "data/46-0-plain-with.js")["probs"]
    frame = pd.DataFrame(fixtures["rows"], columns=fixtures["columns"])
    if (
        set(frame.source_season) != {"2022/23", "2023/24", "2024/25", "2025/26"}
        or not frame.event_id.is_unique
    ):
        raise ValueError("Unexpected Euro13 development fixture population.")
    forecasts = frame[["event_id", "source_season", "decision_at", "kickoff_at", "o_H", "o_A"]].copy()
    forecasts["query_id"] = "46-0-plain-with/" + forecasts.event_id.astype(str)
    forecasts[["p_H", "p_D", "p_A"]] = probs
    results = frame[["event_id", "result_available_at", "label_hda"]].rename(
        columns={"result_available_at": "available_at", "label_hda": "outcome"}
    )
    return forecasts, results
