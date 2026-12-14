"""Report plans over retained evidence. Loading, optional analysis and layout are distinct."""
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from .contracts import AnalysisReport, Artifact, StudyResult, StudyRun
from .table_view import linked_plots, table_payload
from .templates.common import json_read, timestamp

VERSION = "xdiyo.report/v1"
PRESETS = ("saved", "evidence", "euro13", "gat_heads")


def report_config(config=None):
    """Load a separate, versioned report document without invoking recipe execution."""
    if isinstance(config, (str, Path)):
        config = json_read(Path(config).read_text(encoding="utf-8-sig"))
    if config is None:
        return {"schema_version": VERSION}
    if not isinstance(config, dict) or config.get("schema_version") != VERSION:
        raise ValueError(f"Expected schema_version {VERSION}.")
    if set(config) - {"schema_version", "title", "preset", "analysis", "blocks"}:
        raise ValueError("Unknown report configuration fields.")
    if config.get("preset", "saved") not in PRESETS:
        raise ValueError(f"Expected a preset from {PRESETS}.")
    for key in ("blocks", "analysis"):
        items = config.get(key, [])
        if not isinstance(items, list) or any(not isinstance(i, dict) or not isinstance(i.get("id"), str)
                                             or not i["id"].strip() for i in items):
            raise ValueError(f"Expected named {key} with a nonempty id.")
        if len({i["id"] for i in items}) != len(items):
            raise ValueError(f"Duplicate report {key} id.")
    return deepcopy(config)


def _study(name, result, rows, matches=0):
    return StudyRun(name, "overall", "saved", None, "retained", np.arange(rows), matches,
                    result, scope_label="saved evidence")


def _merge(default, changes):
    result = deepcopy(default)
    for key, value in changes.items():
        if key == "columns" and key in result and isinstance(value, list):
            by_field = {item["field"]: item for item in result[key]}
            if len({item["field"] for item in value}) != len(value):
                raise ValueError("Duplicate report column override.")
            for column in value:
                by_field.setdefault(column["field"], {}).update(column)
            result[key] = list(by_field.values())
        elif isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def _paths(frame, spec, key):
    fields = [spec.get("key", key), spec.get("x", "time"), spec.get("y", "pnl")]
    if missing := set(fields) - set(frame):
        raise ValueError(f"Missing path columns in {spec['data']}: {sorted(missing)}")
    if frame[fields[:2]].isna().any().any():
        raise ValueError("Missing path identity or time.")
    paths = {}
    for identity, group in frame.groupby(fields[0], sort=False, observed=True):
        # Ties retain ledger order. The display layer never sorts settlements.
        labels = [str(t) for t in group[fields[1]]]
        instants = [timestamp(t, fields[1]) for t in labels]
        if instants != sorted(instants) or str(identity) in paths:
            raise ValueError(f"Ambiguous path order or duplicate identity for {identity}.")
        paths[str(identity)] = (labels, group[fields[2]].to_numpy(dtype=float, na_value=np.nan))
    return paths


@dataclass
class SavedResults:
    title: str
    tables: dict = field(default_factory=dict)
    paths: dict = field(default_factory=dict)
    blocks: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    studies: list = field(default_factory=list)
    records: list = field(default_factory=list)
    original: AnalysisReport | None = None
    analysis: list = field(default_factory=list)
    preset: str = "saved"

    def table(self, name):
        if name not in self.tables:
            raise ValueError(f"Missing saved table {name!r}. Available tables: {', '.join(self.tables)}")
        return self.tables[name]

    def analyze(self, requests):
        """Compute only explicitly named operations, once per prepared report."""
        from .saved_analysis import calculate
        if self.analysis:
            raise ValueError("Analyze the original saved inputs, not a prior analysis.")
        out = replace(self, analysis=deepcopy(requests), tables=self.tables.copy(), blocks=self.blocks.copy(),
                      notes=self.notes.copy(), studies=self.studies.copy())
        for op in requests:
            if op["id"] in out.tables or op["id"] in {b["id"] for b in out.blocks}:
                raise ValueError(f"Analysis name already in use: {op['id']}")
            calculate(out, op)
        return out

    def report(self, config=None):
        """Render a layout over saved or already analyzed inputs. Never runs an analysis."""
        cfg = report_config(config)
        if cfg.get("preset", self.preset) != self.preset or cfg.get("analysis", self.analysis) != self.analysis:
            raise ValueError("Changed analyses or preset require loading the requested inputs first.")
        if self.original and not (cfg.get("blocks") or cfg.get("title") or self.analysis):
            return self.original
        defaults = {b["id"]: b for b in self.blocks}
        for item in cfg.get("blocks", []):
            defaults[item["id"]] = _merge(defaults.get(item["id"], {}), item)
        studies = []
        for block in defaults.values():
            options = dict(block)
            name = options.pop("id")
            if options.pop("type", "table") != "table":
                raise ValueError("Use table blocks with an optional linked curve.")
            title = options.pop("title", name)
            source = options.pop("data", None)
            frame = self.table(source)
            if set(options) - {"columns", "key", "filters", "sort", "page_size", "curve", "filter_group"}:
                raise ValueError(f"Unknown table options in {name}.")
            options.setdefault("page_size", 50)
            options["label"] = title
            table_payload(frame, options)
            artifacts = [Artifact("table", frame, title, options)]
            if curve := options.get("curve"):
                if not options.get("key") or not {"data", "series", "policy"} <= curve.keys():
                    raise ValueError("A linked curve requires a table key, path data, series and policy.")
                paths = self.paths.get(curve["data"])
                if paths is None:
                    paths = _paths(self.table(curve["data"]), curve, options["key"])
                artifacts.extend(linked_plots(frame, options, paths))
            studies.append(_study(name, StudyResult(title, artifacts, {source: frame}, list(self.notes)), len(frame)))
        if set(defaults) & {s.name for s in self.studies}:
            raise ValueError("A custom block would hide a retained study. Choose a different id.")
        return AnalysisReport(studies + self.studies, cfg.get("title", self.title))


def _paginate(study):
    """Replace capped previews without changing pre-existing specialized artifact options."""
    artifacts = []
    for artifact in study.result.artifacts:
        frame = artifact.data
        if (artifact.kind == "table" and not artifact.options and isinstance(frame, pd.DataFrame)
                and len(frame) > 200 and frame.columns.is_unique and len(frame.columns)
                and all(isinstance(c, str) for c in frame)):
            artifact = replace(artifact, options={"page_size": 50})
        artifacts.append(artifact)
    return replace(study, result=replace(study.result, artifacts=artifacts))


def _native(folders):
    from ..experiments.store import ExperimentStore
    from ..experiments.football import FootballExperiment
    from ..experiments.legacy import StoredHTMLReport
    from ..evaluation.temporal_provenance import revalidate_report

    result = SavedResults("Saved run comparison")
    accounts, paths, known, timelines = [], {}, [], {}
    for folder in folders:
        loaded = ExperimentStore.load_results(folder)
        record = loaded["record"]
        run_id = record["run_id"]
        if any(r["run_id"] == run_id for r in result.records):
            raise ValueError(f"Repeated run id: {run_id}")
        result.records.append(record)
        report = loaded["report"]
        if loaded["extra"].get("kind") == "football_experiment":
            report = FootballExperiment._from_saved(loaded, folder).report
        # The legacy wrapper requires its original HTML argument. Validate the
        # numerical studies separately so dataclass replacement cannot lose it.
        document = report.document if isinstance(report, StoredHTMLReport) else None
        report = revalidate_report(AnalysisReport(report.studies, report.title))
        if document is None:
            report = replace(report, studies=[_paginate(s) for s in report.studies])
        if len(folders) == 1:
            result.title = report.title
            if document is not None:
                result.original = StoredHTMLReport(report.studies, report.title, document)
            elif report.studies:
                result.original = report
        prefix = f"{run_id}/" if len(folders) > 1 else ""
        folds = []
        for fold in getattr(loaded["training"], "folds", ()):
            label = f"{prefix}fold/{fold.fold_id}/"
            predictions = fold.predictions or {}
            for field_name, frame in [("metadata", fold.metadata), ("observed", fold.y_true),
                                      ("training_history", fold.training_history),
                                      *((f"prediction/{k}", v) for k, v in predictions.items())]:
                if isinstance(frame, pd.DataFrame):
                    result.tables[label + field_name] = frame
            folds.append(dict(run_id=run_id, name=record["name"], fold=fold.fold_id,
                              rows=len(fold.metadata), predictions=", ".join(predictions) or "Not retained"))
        result.tables[prefix + "folds"] = pd.DataFrame(folds)
        if not report.studies and folds:
            result.blocks.append(dict(id=prefix+"folds", title="Saved folds", data=prefix+"folds"))
        for s in report.studies:
            label = f"{record['name']} · {run_id}/{s.name}" if prefix else s.name
            result.studies.append(replace(s, name=label))
            scope = f"{prefix}{s.name}/{s.fold_id if s.fold_id is not None else 'overall'}"
            for name, frame in s.result.tables.items():
                full_name = f"{scope}/{name}"
                if full_name in result.tables:
                    raise ValueError(f"Duplicate saved table {full_name}")
                result.tables[full_name] = frame
            bets = s.result.tables.get("ledger")
            timeline = next((a.data for a in s.result.artifacts
                             if a.kind == "plotly" and a.title == "Profit timeline"), None)
            if timeline is not None and bets is not None and {"bet", "cumulative_known_profit"} <= set(bets):
                clock = timeline.layout.xaxis.title.text
                if clock in bets:
                    for bet, values in bets.groupby("bet", sort=False, observed=True):
                        identity = f"{scope}/{bet}"
                        if identity in timelines:
                            raise ValueError(f"Duplicate retained profit path {identity}")
                        timelines[identity] = (values[clock].astype(str).tolist(),
                                               values.cumulative_known_profit.to_numpy())
                        known.append(dict(account=identity, run=run_id, bet=str(bet), clock=clock,
                                          strategy=f"{record['name']} · {s.name} · {s.fold_id} · {bet}",
                                          profit=values.cumulative_known_profit.iloc[-1]))
            ledger = s.result.tables.get("bankroll_ledger")
            if ledger is not None and not ledger.empty and {"time", "realized_net_pnl"} <= set(ledger):
                if not ledger.time.is_monotonic_increasing:
                    raise ValueError(f"Out-of-order retained ledger {scope}")
                end = ledger.drop_duplicates("time", keep="last")
                policy = s.name
                if "allocation_audit" in s.result.tables:
                    audit = s.result.tables["allocation_audit"]
                    if "policy" in audit and audit.policy.nunique() == 1:
                        policy = str(audit.policy.iloc[0])
                paths[scope] = (end.time.astype(str).tolist(), end.realized_net_pnl.to_numpy())
                accounts.append(dict(account=scope, run=run_id, strategy=f"{record['name']} · {s.name} · {s.fold_id}",
                                     policy=policy, pnl=end.realized_net_pnl.iloc[-1]))
    if known and len(folders) > 1:
        result.tables["known_profit"] = pd.DataFrame(known)
        result.paths["profit_timeline"] = timelines
        result.blocks.append(dict(id="Cumulative known profit", data="known_profit", key="account",
                                  filters=["run", "bet"], curve=dict(data="profit_timeline", series="strategy",
                                  policy="clock", x_label="Saved timeline", y_label="Known profit (stake units)")))
        result.notes.append("Known profit follows each saved timeline. It does not measure funded bankroll wealth.")
    if accounts and (len(folders) > 1 or not any(a.kind == "plotly" for s in result.studies
                                                for a in s.result.artifacts)):
        result.tables["accounts"] = pd.DataFrame(accounts)
        result.paths["pnl"] = paths
        result.blocks.insert(0, dict(id="Bankroll comparison", data="accounts", key="account",
                                      filters=["policy", "run"], curve=dict(data="pnl", series="strategy",
                                                                          policy="policy", x_label="Ledger time")))
        result.original = None
        result.notes.append("Descriptive only. Each saved account retains its own cohort, clock and funding rules.")
    if not result.blocks and not result.studies and not result.original:
        raise ValueError("No saved studies, fold predictions or ledgers in the selected runs.")
    return result


def load_saved_results(inputs, *, preset="saved"):
    """Select complete native run directories or explicitly import a development archive."""
    if isinstance(inputs, (str, Path)):
        inputs = [inputs]
    paths = [Path(path).resolve() for path in inputs]
    if not paths:
        raise ValueError("Select at least one saved run.")
    if preset == "saved":
        return _native(paths)
    if len(paths) != 1 or preset not in PRESETS:
        raise ValueError("Select a single evidence archive and a known preset.")
    from .saved_archives import euro13, gat_heads, evidence
    return {"euro13": euro13, "gat_heads": gat_heads, "evidence": evidence}[preset](paths[0])


def report_from_saved(inputs, config=None, *, preset=None):
    cfg = report_config(config)
    if preset is not None and cfg.get("preset", preset) != preset:
        raise ValueError("The requested preset conflicts with the report configuration.")
    saved = load_saved_results(inputs, preset=preset or cfg.get("preset", "saved"))
    if cfg.get("analysis"):
        saved = saved.analyze(cfg["analysis"])
    return saved.report(cfg)
