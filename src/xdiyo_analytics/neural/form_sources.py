"""Read only raw xDiyo season publications and optional missing-statistic observations."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ..data import iter_statistics_overlay, regulation_minutes, regulation_scores
from ..data._source import _open_source
from ..data.availability import DEFAULT_RESULT_DELAY_MINUTES, delayed_results

DAY = 86_400_000_000_000
# Model input order. Split competitions use the native annual league name.
LEAGUES = (
    "La_Liga Premier_League Championship Serie_A Ligue_1 Bundesliga Premiership "
    "Eredivisie Pro_League Bundesliga_2 Serie_B La_Liga_2 Ligue_2 A_League "
    "Allsvenskan Austrian_Bundesliga Brazil_Serie_A Brazil_Serie_B Chile_Primera_Division "
    "Chinese_Super_League Colombia_Primera_A Czech_First_League Danish_Superliga "
    "Eerste_Divisie Egyptian_Premier_League Ekstraklasa Eliteserien Greek_Super_League "
    "HNL J1 J2 LigaPro Liga_MX Liga_Portugal Liga_Portugal_2 Liga_Profesional MLS "
    "Parva_Liga Peru_Liga_1 PrvaLiga Romanian_Superliga Russian_Premier_League "
    "Saudi_Pro_League Scottish_Championship Serbian_Superliga Super_Lig Swiss_Super_League Ukrainian_Premier_League"
).split()
PHASES = ("regular", "Apertura", "Clausura", "Verano", "First stage", "Second stage", "transition")
MOVEMENTS = {"retained": 0, "promoted": 1, "relegated": 2, "other_entry": 3}
CORE = ("totalShotsOnGoal", "shotsOffGoal", "cornerKicks")
OBSERVED = (
    *CORE,
    "shotsOnGoal",
    "ballPossession",
    "finalThirdEntries",
    "totalShotsInsideBox",
    "bigChanceCreated",
    "passes",
    "accuratePasses",
    "accurateLongBalls",
    "accurateCross",
    "redCards",
)
TOTALS = ("accurateLongBalls", "accurateCross")
STAT_FIELDS = (*OBSERVED, *(key + "__total" for key in TOTALS))
TABLES = ["matches", "team_seasons", "statistics", "incidents"]
OVERLAY_SHA = "82871f845767583a564b974a506a645644f5677cd87340020a387cf16cb199d5"


def overlay_options():
    return dict(
        manifest_path="data/statistics_backfill/2026-11-27/manifest.json",
        manifest_sha256=OVERLAY_SHA,
        keys=list(CORE),
    )


def select_sources(root, population):
    """Freeze the selected source identities, not their feature values."""
    publications = []
    names = LEAGUES[:population]
    for path in sorted(Path(root).glob("*.manifest.json")):
        calendar = json.loads(path.read_bytes()).get("season_calendar")
        if not calendar or calendar.get("annual_league") not in names:
            continue
        label = calendar["annual_season"]
        if not 2017 <= int(label[:4]) <= 2026 or label == "2026/2027":
            continue
        stem = path.name.removesuffix(".manifest.json")
        item = _open_source(root, stem)
        if item.manifest.get("season_calendar") != calendar:
            raise ValueError(f"Native calendar mismatch for {stem}")
        publications.append((stem, item))
    if len(publications) != {13: 117, 48: 461}[population]:
        raise ValueError(
            f"Expected the complete 2017–May 2026 native {population}-league calendar, found {len(publications)} seasons"
        )
    return publications


def _read(source, name, columns, filters=None):
    import pyarrow.parquet as pq

    path = source.table_path(name)
    if source.manifest["tables"][name]["bytes"] != path.stat().st_size:
        raise ValueError(f"Incomplete native {name} table")
    if name == "matches":
        names = pq.read_schema(path).names
        for field in ("result_available_at", "completion_date"):
            if field in names and field not in columns.split():
                columns += " " + field
    return pq.read_table(path, columns=columns.split(), filters=filters, use_threads=False).to_pandas(
        use_threads=False
    )


def _observations(source, matches):
    # Keep native-only fields separate from the augmented graph history.
    values = np.full((len(matches), 2, len(STAT_FIELDS)), np.nan)
    graph = np.full((len(matches), 2, len(CORE)), np.nan)
    if "statistics" not in source.manifest["tables"]:
        return values, graph
    frame = _read(
        source,
        "statistics",
        "event_id team_id side key source_key value total",
        [
            ("period", "=", "ALL"),
            ("event_id", "in", matches.event_id.tolist()),
            ("key", "in", list(OBSERVED)),
        ],
    )
    frame = frame[frame.value.notna()]
    rows = pd.Index(matches.event_id).get_indexer(frame.event_id)
    sides = pd.Index(["home", "away"]).get_indexer(frame.side)
    keys = pd.Index(OBSERVED).get_indexer(frame.key)
    if (
        np.any(rows < 0)
        or np.any(sides < 0)
        or np.any(keys < 0)
        or not np.array_equal(
            matches[["home_id", "away_id"]].to_numpy()[rows, sides], frame.team_id.to_numpy()
        )
    ):
        raise ValueError("Statistic does not belong to the specified team and fixture")
    native = frame.source_key.str.startswith("sofascore|", na=False).to_numpy(bool)
    numeric = frame.value.to_numpy(float)

    def assign(dest, mask, field, v):
        loc = rows[mask], sides[mask], field[mask]
        dest[loc] = v[mask]
        if not np.array_equal(dest[loc], v[mask], equal_nan=True):
            raise ValueError("Conflicting full-time statistic aliases")

    # Euro 13 uses the original published and imported box-score observations.
    # Exclude later player-total reconstructions and URL-only replacement attempts.
    allowed = frame.source_key.str.startswith(("sofascore|", "imported_statistics|"), na=False).to_numpy(
        bool
    )
    strict = (matches.league.iat[0] <= 13) & (keys == 0)
    assign(graph, (keys < len(CORE)) & (~strict | allowed), keys, numeric)
    assign(values, native, keys, numeric)
    for key in TOTALS:
        use = native & (keys == OBSERVED.index(key))
        total = frame.total.to_numpy(float, na_value=np.nan)
        if not (total[use] >= numeric[use]).all():
            raise ValueError(f"Invalid attempts for {key}")
        assign(values, use, np.full_like(keys, STAT_FIELDS.index(key + "__total")), total)
    return values, graph


def _season(pair):
    stem, source = pair
    m = source.manifest
    cal = m["season_calendar"]
    league = LEAGUES.index(cal["annual_league"]) + 1
    year = int(cal["annual_season"][:4])
    roster = _read(source, "team_seasons", "team_id movement")
    scores = " ".join(
        side + "_score_" + k
        for side in ("home", "away")
        for k in ("current", "penalties", "period1", "period2", "overtime", "extra1", "extra2")
    )
    matches = _read(
        source,
        "matches",
        "competition_id season_id event_id tournament_id round kickoff_utc status status_code "
        "is_awarded home_id away_id home_name away_name " + scores,
        [("kickoff_utc", ">=", 1483228800), ("kickoff_utc", "<", 1780272000)],
    )
    if (
        matches.empty
        or not matches.event_id.is_unique
        or not matches.competition_id.eq(cal["competition_id"]).all()
        or not matches.season_id.eq(cal["season_id"]).all()
        or not roster.team_id.is_unique
    ):
        raise ValueError(f"Invalid native membership or fixtures in {stem}")
    start = int(matches.kickoff_utc.min() // 86400) * DAY
    # The German seasons with explicit historical boundaries open on July 1 CEST.
    if league in (6, 10) and 2020 <= year <= 2024:
        start = int(np.datetime64(f"{year}-06-30T22:00", "ns").astype(np.int64))
    members = [
        (start, int(t), league, MOVEMENTS[role], year)
        for t, role in roster.itertuples(index=False, name=None)
    ]
    invalid = {
        v["event_id"]
        for v in m.get("native_integration", {}).get("rulings", [])
        if v.get("is_awarded") or v.get("play_status") == "played_annulled"
    }
    use = (
        matches.status.eq("finished")
        & matches.status_code.isin([100, 120])
        & ~matches.is_awarded.eq(True).fillna(False)
        & ~matches.event_id.isin(invalid)
    )
    if league in (7, 9):
        use &= matches.tournament_id.eq({7: 54, 9: 38}[league])
    matches = matches.loc[use].reset_index(drop=True)
    if not set(matches.home_id).union(matches.away_id).issubset(roster.team_id):
        raise ValueError(f"Fixture outside native season roster in {stem}")
    if not len(matches):
        return matches, members, None
    matches["league"] = league
    matches["year"] = year
    phases = cal.get("tournaments")
    stages = [phases[str(int(t))] if phases else cal for t in matches.tournament_id]
    matches["phase"] = [PHASES.index(p["phase"]) * 4 + (p["half"] or 0) for p in stages]
    goals = regulation_scores(matches)
    values, graph = _observations(source, matches)
    incidents = _read(
        source,
        "incidents",
        "event_id source_key source_order incident_type incident_class source_item_json",
        [
            ("event_id", "in", matches.event_id.tolist()),
            ("incident_type", "in", ["goal", "period", "substitution", "card"]),
        ],
    )
    minutes = regulation_minutes(incidents, matches, goals, values[:, :, OBSERVED.index("redCards")])
    return matches, members, (goals, values, graph, minutes)


def _fill(matches, graph, options):
    """Apply only raw missing cells to the three event-history channels."""
    config = dict(options)
    keys = config.pop("keys")
    if keys != list(CORE):
        raise ValueError("Event history requires total attempts, off-target shots and corners")
    pos = {event: i for i, event in enumerate(matches.event_id)}
    identities = matches[["competition_id", "season_id", "home_id", "away_id"]].to_numpy()
    for (competition, season, event, team, period, key), item in iter_statistics_overlay(config, keys, pos):
        if period != "ALL":
            continue
        i = pos[event]
        cid, sid, h, a = identities[i]
        side = int(team == a)
        if (
            team not in (h, a)
            or (competition, season) != (cid, sid)
            or item.get("home_id", h) != h
            or item.get("away_id", a) != a
            or item.get("side", ("home", "away")[side]) != ("home", "away")[side]
        ):
            raise ValueError("Inconsistent xDiyo statistics backfill")
        loc = i, side, keys.index(key)
        if matches.league.iat[i] > 13 and np.isnan(graph[loc]):
            graph[loc] = item["value"]


def read_tables(publications, population, overlay, result_delay_minutes=DEFAULT_RESULT_DELAY_MINUTES):
    with ThreadPoolExecutor(max_workers=3) as pool:
        collection = list(pool.map(_season, publications))
    matches = pd.concat([frame for frame, _, _ in collection if len(frame)], ignore_index=True)
    if not matches.event_id.is_unique:
        raise ValueError("Duplicate event in the annual league calendar")
    sort = (
        ["kickoff_utc", "event_id"]
        if population == 48
        else ["year", "kickoff_utc", "competition_id", "event_id"]
    )
    ix = matches.sort_values(sort).index.to_numpy()
    matches = matches.iloc[ix].reset_index(drop=True)
    goals, values, graph, minutes = [
        np.concatenate(pieces)[ix]
        for pieces in zip(*(a for _, _, a in collection if a is not None), strict=True)
    ]
    if overlay is not None:
        _fill(matches, graph, overlay)
    roster = {}
    for start, club, league, role, year in sorted(t for _, mm, _ in collection for t in mm):
        previous = roster.setdefault((club, league, year), (start, role))
        if previous[1] != role:
            raise ValueError("Inconsistent movement within the annual calendar")
    members = np.array(sorted((when, t, l, r, y) for (t, l, y), (when, r) in roster.items()), np.int64)
    d = dict(
        event=matches.event_id.to_numpy(np.int64),
        kick=matches.kickoff_utc.to_numpy(np.int64) * 10**9,
        league=matches.league.to_numpy(np.int64),
        year=matches.year.to_numpy(np.int64),
        teams=matches[["home_id", "away_id"]].to_numpy(np.int64),
        membership=members[:, :4].copy(),
        member_year=members[:, 4],
        goals=goals,
        raw=np.column_stack((goals, graph.transpose(0, 2, 1).reshape(-1, 6))),
        phase=matches.phase.to_numpy(np.int64),
        rounds=matches["round"].fillna(-1).to_numpy(np.int64),
        competition=matches.competition_id.to_numpy(np.int64),
        season=matches.season_id.to_numpy(np.int64),
    )
    d["issue"] = d["kick"] // DAY * DAY
    kickoff = pd.to_datetime(matches.kickoff_utc, unit="s", utc=True)
    release = delayed_results(matches, kickoff, result_delay_minutes)
    if "completion_date" in matches:
        from ..features.history import completed_history_availability

        release = completed_history_availability(matches.assign(kickoff_at=kickoff), release, None)
    d["release"] = release.astype("datetime64[ns, UTC]").to_numpy(dtype="int64")
    return matches, d, {k: values[:, :, j] for j, k in enumerate(STAT_FIELDS)}, minutes
