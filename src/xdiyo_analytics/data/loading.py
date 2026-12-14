"""Load experiment tables; selection and basic checks stay behind the API."""

from dataclasses import dataclass
import hashlib
from numbers import Integral
from pathlib import Path
import re
from typing import TYPE_CHECKING
import warnings

from ._source import _open_source

if TYPE_CHECKING:
    import pandas as pd


@dataclass
class SeasonData:
    """Requested DataFrames plus a small source record. Tables remain separate."""

    tables: dict[str, "pd.DataFrame"]
    provenance: dict

    def __getitem__(self, name: str) -> "pd.DataFrame":
        return self.tables[name]

    @property
    def matches(self):
        return self.tables.get("matches")

    @property
    def statistics(self):
        return self.tables.get("statistics")

    @property
    def pregame(self):
        return self.tables.get("pregame")

    @property
    def shots(self):
        return self.tables.get("shots")


def _read_table(source, name, verify_hashes):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = source.table_path(name)
    info = source.manifest["tables"][name]
    with path.open("rb") as stream:
        stream.seek(0, 2)
        if stream.tell() != info["bytes"]:
            raise ValueError(f"File size does not match the export: {name}")
        stream.seek(0)
        reader = stream
        if verify_hashes:
            payload = stream.read()
            if hashlib.sha256(payload).hexdigest() != str(info.get("sha256", "")).lower():
                raise ValueError(f"File fingerprint does not match the export: {name}")
            reader = pa.BufferReader(payload)
        try:
            with pq.ParquetFile(reader) as parquet:
                table = parquet.read()
        except pa.ArrowException as exc:
            raise ValueError(f"Cannot read Parquet table {name}") from exc
    if table.num_rows != info["rows"]:
        raise ValueError(f"Row count does not match the export: {name}")
    if len(set(table.column_names)) != len(table.column_names):
        raise ValueError(f"Repeated column names in {name}")
    return table.to_pandas(types_mapper=pd.ArrowDtype, ignore_metadata=True)


def _require(frame, columns, label):
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing columns: {', '.join(sorted(missing))}")


def _event_membership(values, candidates):
    """Compare exact IDs without Arrow inferring a signed membership array."""
    import pandas as pd

    candidates = set(candidates)
    return pd.Series([False if pd.isna(event) else event in candidates for event in values.tolist()],
                     index=values.index, dtype=bool)


def _check_matches(frame, scope):
    import pandas as pd

    ids = ("event_id", "home_id", "away_id", "competition_id", "season_id")
    _require(frame, (*ids, "kickoff_utc"), "matches")
    for key in ids:
        if frame[key].isna().any() or (len(frame) and (
            not pd.api.types.is_integer_dtype(frame[key].dtype) or frame[key].le(0).any()
        )):
            raise ValueError(f"matches.{key} must contain positive integer IDs")
    if frame.event_id.duplicated().any() or frame.home_id.eq(frame.away_id).any():
        raise ValueError("Matches need unique event IDs and different home/away teams")
    if not frame.competition_id.eq(scope["league_id"]).all() or not frame.season_id.eq(scope["season_id"]).all():
        raise ValueError("Match rows belong to a different competition or season")
    bad_time = pd.to_datetime(frame.kickoff_utc, unit="s", errors="coerce", utc=True).isna().sum()
    if bad_time:
        warnings.warn(f"{bad_time} matches have missing or unreadable kickoff times; rows retained.",
                    UserWarning, stacklevel=3)


def _check_statistics(frame, matches=None):
    import pandas as pd

    grain = ["event_id", "period", "group_name", "key", "side"]
    _require(frame, [*grain, "value"], "statistics")
    if frame[grain].isna().any().any() or frame.duplicated(grain).any():
        raise ValueError("Statistics have missing identities or duplicate match/period/group/key/side entries")
    if frame.empty:
        return
    if len(frame) and (not pd.api.types.is_integer_dtype(frame.event_id.dtype) or frame.event_id.le(0).any()):
        raise ValueError("Statistics need positive integer match IDs")
    if not frame.side.isin(["home", "away"]).all():
        raise ValueError("Statistics side must be home or away")
    for key in ("period", "group_name", "key"):
        if not frame[key].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
            raise ValueError(f"statistics.{key} must contain nonempty labels")
    if matches is None:
        return
    teams = {event: {"home": home, "away": away} for event, home, away in
            matches[["event_id", "home_id", "away_id"]].itertuples(index=False, name=None)}
    if not _event_membership(frame.event_id, teams).all():
        raise ValueError("Statistics reference matches outside the loaded season")
    if "team_id" in frame:
        for event, side, team in frame[["event_id", "side", "team_id"]].itertuples(index=False, name=None):
            if pd.notna(team) and (isinstance(team, bool) or not isinstance(team, Integral) or team != teams[event][side]):
                raise ValueError("A statistics team ID does not match its home/away team")


def load_season(data_root, season_stem, *, tables=("matches",), record_path=None,
                verify_hashes=False, include_awarded=False, allow_missing_statistics=False) -> SeasonData:
    """Load selected tables from one season version; no joins or normalization.

    Pass a table name or a list/tuple of names. Returns separate DataFrames with
    exact nullable Arrow types. Essential match/statistic checks run internally;
    cross-table references are checked when both tables are requested. Missing
    values remain missing. Unrequested convenience properties return None.

    Optional record_path saves/reuses the existing selection-record format, only
    after a successful load. Records belong outside data_root; existing ones are
    never overwritten. Full-file SHA256 checking is opt-in with verify_hashes=True;
    readable files, sizes, counts and basic structure are always checked.
    Unavailable tables raise KeyError; missing files FileNotFoundError; invalid
    selections or unusable data ValueError. Source exports are never written.

    include_awarded=False excludes rows explicitly flagged is_awarded=True and
    their event-linked rows in every requested table. Missing flags stay unknown
    and are retained. This may read matches internally even when not requested;
    include_awarded=True retains the original selected-tables-only loading path.
    Request team_seasons to load separately fingerprinted movement enrichment
    when available. Existing exports and selection records remain unchanged;
    the extra fingerprint is recorded only when this table is requested.
    """
    if not isinstance(include_awarded, bool):
        raise TypeError("include_awarded must be True or False.")
    if isinstance(tables, str):
        tables = [tables]
    if not isinstance(tables, (list, tuple)) or not tables or any(not isinstance(n, str) or not n.strip() for n in tables):
        raise ValueError("Choose a table name or a nonempty list of table names")
    if len(set(tables)) != len(tables):
        raise ValueError("Choose each table only once")
    source = _open_source(data_root, season_stem, record_path)
    enrichment = None
    missing_statistics = allow_missing_statistics and 'statistics' in tables and 'statistics' not in source.manifest['tables']
    for name in tables:
        if name == 'statistics' and missing_statistics:
            continue
        if name == 'team_seasons' and name not in source.manifest['tables']:
            from .movements import _read_movements
            enrichment = _read_movements(data_root, season_stem, source)
        else:
            source.table_path(name)
    def read_requested(name):
        if name == 'statistics' and missing_statistics:
            import pandas as pd
            import pyarrow as pa
            from .statistics_backfill import statistics_schema
            return pa.Table.from_batches([], schema=statistics_schema()).to_pandas(types_mapper=pd.ArrowDtype)
        return enrichment[0] if name == 'team_seasons' and enrichment is not None else _read_table(source, name, verify_hashes)
    frames = {name: read_requested(name) for name in tables}
    if "matches" in frames:
        _check_matches(frames["matches"], source.manifest["scope"])
    if "statistics" in frames:
        _check_statistics(frames["statistics"], frames.get("matches"))
    excluded = []
    integration = source.manifest.get('native_integration')
    if integration:
        from .native_integration import attach_integration, validate_integration
        validate_integration(integration, source.manifest['scope'])
        if 'matches' in frames:
            frames['matches'] = attach_integration(frames['matches'], integration)
    matches = frames.get("matches")
    if not include_awarded:
        if matches is None and any("event_id" in frame and not frame.empty for frame in frames.values()):
            matches = _read_table(source, "matches", verify_hashes)
            _check_matches(matches, source.manifest["scope"])
            if integration:
                matches = attach_integration(matches, integration)
        if matches is not None and "is_awarded" in matches:
            excluded = matches.loc[matches.is_awarded.eq(True).fillna(False), "event_id"].tolist()
            if excluded:
                frames = {name: frame.loc[~_event_membership(frame.event_id, excluded)].reset_index(drop=True)
                          if "event_id" in frame else frame for name, frame in frames.items()}
    provenance = {"season": season_stem, "version": source.manifest["version"],
                "manifest_path": str(source.path), "tables": tuple(tables),
                "include_awarded": include_awarded, "excluded_awarded_event_ids": excluded,
                "awarded_flag_available": matches is not None and "is_awarded" in matches}
    if allow_missing_statistics:
        provenance["missing_statistics_table"] = missing_statistics
    if integration:
        provenance['native_integration'] = {k:integration[k] for k in
            ('policy','competition','season','rules','coverage','availability') if k in integration}
        provenance['native_integration']['manifest_sha256'] = source.record['manifest_sha256']
    if '/_tables/cohorts/' in source.path.as_posix():
        provenance['shared_provider_identity'] = True
    if enrichment is not None:
        provenance['team_seasons'] = enrichment[1]
    if 'season_calendar' in source.manifest:
        from .season_calendar import attach_calendar, validate_calendar
        calendar = source.manifest['season_calendar']
        validate_calendar(calendar, source.manifest['scope'])
        provenance['season_calendar'] = calendar
        if 'matches' in frames:
            frames['matches'] = attach_calendar(frames['matches'], calendar)
    from .season_convention import attach_season_convention, POLICY as SEASON_POLICY
    if "matches" in frames:
        frames["matches"] = attach_season_convention(frames["matches"], source.manifest["scope"])
    provenance["season_convention"] = SEASON_POLICY
    for name, frame in frames.items():
        frame.attrs["source"] = {**provenance, "table": name}
    source.save()
    return SeasonData(frames, provenance)


def load_season_table(data_root, season_stem, *, table="matches", record_path=None,
                    verify_hashes=False, include_awarded=False):
    """Compatibility shortcut: return one DataFrame using the same loading path."""
    return load_season(data_root, season_stem, tables=table, record_path=record_path,
                    verify_hashes=verify_hashes, include_awarded=include_awarded)[table]


def _validate_season_options(seasons, leagues, tables, include_awarded):
    if not isinstance(include_awarded, bool):
        raise TypeError("include_awarded must be True or False.")
    if isinstance(seasons, str):
        seasons = [seasons]
    if (not isinstance(seasons, (list, tuple)) or not seasons
            or any(not isinstance(s, str) or not re.fullmatch(r"[0-9]{2}_[0-9]{2}", s)
                   or int(s[3:]) not in (int(s[:2]), (int(s[:2]) + 1) % 100) for s in seasons)):
        raise ValueError("Choose seasons such as ['22_23', '23_24', '24_25']")
    if len(set(seasons)) != len(seasons):
        raise ValueError("Choose each season only once")
    if isinstance(leagues, str):
        leagues = [leagues]
    if leagues is not None and (not isinstance(leagues, (list, tuple)) or not leagues
            or any(not isinstance(n, str) or not n.strip() for n in leagues)
            or len(set(leagues)) != len(leagues)):
        raise ValueError("Choose distinct league names or leave leagues=None for all available")
    if isinstance(tables, str):
        tables = [tables]
    if (not isinstance(tables, (list, tuple)) or not tables
            or any(not isinstance(n, str) or not n.strip() for n in tables)
            or len(set(tables)) != len(tables)):
        raise ValueError("Choose a table name or a nonempty list of distinct table names")

    return seasons, leagues, tables


def _discover_seasons(root, seasons, leagues):
    selected = []
    for path in root.glob("*.manifest.json"):
        stem = path.name.removesuffix(".manifest.json")
        parts = stem.rsplit("_", 2)
        if len(parts) != 3:
            continue
        league, start, end = parts
        season = f"{start}_{end}"
        if season in seasons and (leagues is None or league in leagues):
            selected.append((season, league, stem))
    missing_seasons = set(seasons) - {s for s, _, _ in selected}
    missing_leagues = set(leagues or ()) - {league for _, league, _ in selected}
    if missing_seasons or missing_leagues:
        raise ValueError(f"No publications for seasons {sorted(missing_seasons)} or leagues {sorted(missing_leagues)}")
    selected.sort(key=lambda item: (seasons.index(item[0]), item[1]))

    return selected


def load_seasons(data_root, seasons=None, *, leagues=None, tables=("matches",),
                 record_dir=None, verify_hashes=False, include_awarded=False,
                 query=None, native_selection=None, allow_missing_statistics=False) -> SeasonData:
    """Load available league-season publications and combine each table separately.

    seasons is a label or list/tuple such as ['22_23', '23_24', '24_25'].
    leagues=None discovers all available leagues; otherwise supply exact league
    names such as 'Premier_League'. Each requested season and league must have a
    matching publication, but absent league-season combinations are not invented.
    Failed/incomplete publications raise rather than silently disappearing.

    Uses load_season for each partition, in season order then league-name order.
    Adds source_league and source_season to every row; rejects existing columns
    with those names instead of overwriting them. Concatenates matching tables
    with a fresh index, retaining source row order and missing optional columns.
    Does not join tables or create features. Explicit shared-provider cohorts
    coalesce identical team-season evidence only; fixture rows remain separate.

    Optional record_dir holds one compatible selection record per publication.
    Records pin versions, not discovery membership: new matching publications may
    be discovered on future calls. Each successful partition may save its record
    even if a later partition fails. The returned provenance lists the exact
    population loaded. No source tables are changed; coverage is never required.
    """
    if query is not None or native_selection is not None:
        if seasons is not None or leagues is not None:
            raise ValueError('Use either a SofaScore query or legacy seasons/leagues, not both.')
        from .native_query import NativeLibrary
        return NativeLibrary(data_root).load(query=query, selection=native_selection, tables=tables,
            record_dir=record_dir, verify_hashes=verify_hashes, include_awarded=include_awarded,
            allow_missing_statistics=allow_missing_statistics)

    seasons, leagues, tables = _validate_season_options(seasons, leagues, tables, include_awarded)

    root = Path(data_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Data directory does not exist: {root}")
    records = Path(record_dir).resolve() if record_dir is not None else None
    if records is not None and records.is_relative_to(root):
        raise ValueError("Save selection records outside the source data directory")
    selected = _discover_seasons(root, seasons, leagues)

    return _load_selected(root, selected, tables=tables, record_dir=records,
                          verify_hashes=verify_hashes, include_awarded=include_awarded,
                          seasons=seasons, allow_missing_statistics=allow_missing_statistics)


def _load_selected(root, selected, *, tables, record_dir=None, verify_hashes=False,
                   include_awarded=False, seasons=None, allow_missing_statistics=False):
    """Shared physical loading, with discovery/resolution performed by the caller."""
    import pandas as pd
    if isinstance(tables, str):
        tables = [tables]
    records = Path(record_dir).resolve() if record_dir is not None else None
    if records is not None and records.is_relative_to(root):
        raise ValueError('Save selection records outside the source data directory')
    seasons = list(dict.fromkeys(s for s,_,_ in selected)) if seasons is None else seasons

    pieces = {name: [] for name in tables}
    sources = []
    for season, league, stem in selected:
        loaded = load_season(root, stem, tables=tables,
                             record_path=records / f"{stem}.json" if records else None,
                             verify_hashes=verify_hashes, include_awarded=include_awarded,
                             allow_missing_statistics=allow_missing_statistics)
        for name, frame in loaded.tables.items():
            if {"source_league", "source_season"} & set(frame.columns):
                raise ValueError(f"{stem}/{name} already contains reserved source_league/source_season columns")
            frame = frame.copy(deep=False)
            frame.attrs = {}
            frame["source_league"] = pd.Series(league, index=frame.index, dtype="string[pyarrow]")
            frame["source_season"] = pd.Series(season, index=frame.index, dtype="string[pyarrow]")
            pieces[name].append(frame)
        sources.append(loaded.provenance)
    combined = {name: pd.concat(parts, ignore_index=True, sort=False) for name, parts in pieces.items()}
    if 'team_seasons' in combined:
        combined['team_seasons'] = _coalesce_shared_movements(combined['team_seasons'], sources)
    provenance = {"seasons": tuple(seasons), "leagues": tuple(sorted({l for _, l, _ in selected})),
                  "tables": tuple(tables), "sources": sources, "include_awarded": include_awarded}
    return SeasonData(combined, provenance)


def _coalesce_shared_movements(frame, sources):
    """Resolve explicitly declared cohort copies, never general duplicate IDs.

    The full list of publications stays in SeasonData.provenance. The first
    copy supplies its source labels; every substantive evidence field must agree.
    """
    keys = ['competition_id', 'season_id', 'team_id']
    if not set(keys).issubset(frame.columns):
        return frame
    duplicate = frame.duplicated(keys, keep=False)
    if not duplicate.any():
        return frame
    authorized = {s['season'] for s in sources if s.get('shared_provider_identity') is True}
    fields = [c for c in frame.columns if c not in ('season_stem', 'source_league', 'source_season')]
    remove = []
    for _, group in frame.loc[duplicate].groupby(keys, sort=False):
        stems = (group.source_league + '_' + group.source_season).tolist()
        if len(set(stems)) != len(stems) or not set(stems).issubset(authorized):
            # Preserve the existing strict downstream handling for ordinary data.
            continue
        first = group.iloc[:1][fields].reset_index(drop=True)
        if any(not first.equals(group.iloc[i:i+1][fields].reset_index(drop=True))
               for i in range(1, len(group))):
            raise ValueError('Conflicting movement evidence across shared-provider cohorts')
        remove.extend(group.index[1:])
    return frame.drop(index=remove).reset_index(drop=True)
