"""Small local experiment/run store; JSON metadata and Parquet predictions."""

from dataclasses import is_dataclass
from datetime import date, datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from uuid import uuid4

import numpy as np
import pandas as pd


_ARTIFACT_ENCODING = "xdiyo.data-only.v1"
_CONFIG_TAGS = {"__native_timedelta__", "__numpy_temporal__", "__numpy_temporal_array__",
                "__datetime__", "__type__", "__literal_config__"}


def _plain_metadata(value):
    """Whether JSON preserves this runtime metadata without erasing its types."""
    if value is None or type(value) in (str, bool, int):
        return True
    if type(value) is float:
        return np.isfinite(value)
    if type(value) is list:
        return all(_plain_metadata(item) for item in value)
    if type(value) is dict:
        return all(isinstance(key, str) and _plain_metadata(item) for key, item in value.items())
    return False


def _plain_table_cell(value):
    """JSON-native cells, allowing the existing NumPy scalar normalization."""
    if isinstance(value, (np.datetime64, np.timedelta64)):
        return False
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (str, bool, int)):
        return True
    if isinstance(value, float):
        return np.isfinite(value)
    if isinstance(value, list):
        return all(_plain_table_cell(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(key, str) and _plain_table_cell(item) for key, item in value.items())
    return False


def _plain_table_column(values):
    """Whether table JSON retains a column's supported dtype and cell types."""
    from .recovery import _reject_numpy_dtype
    dtype = values.dtype
    _reject_numpy_dtype(dtype)
    if isinstance(dtype, pd.SparseDtype):
        raise TypeError(f"Unsupported sparse table dtype {dtype}; convert to dense data before saving.")
    if dtype.kind == "c":
        raise TypeError(f"Unsupported complex table dtype {dtype}; use real-valued data-only artifacts.")
    # Duration JSON cannot be read; datetime JSON loses units/sub-ms precision.
    if dtype.kind in "mM":
        return False
    if isinstance(dtype, pd.CategoricalDtype):
        categories = dtype.categories
        # The enum retains values/order, but not the category-index dtype/name.
        return (_plain_table_column(pd.Series(categories))
                and categories.identical(pd.Index(categories.tolist(), tupleize_cols=False)))
    if isinstance(dtype, pd.StringDtype):
        # The table schema stores the dtype name, but omits string storage.
        return dtype == pd.api.types.pandas_dtype(str(dtype))
    if dtype.kind == "O":
        # Top-level nulls normalize to NaN, and homogeneous scalar columns may
        # be inferred as numeric/string/bool. Nested JSON nulls remain literal.
        return (all(value is not None and _plain_table_cell(value) for value in values)
                and pd.Series(values.tolist(), dtype=None).dtype == dtype)
    if dtype.kind == "f" and np.isinf(values).any():
        return False
    if isinstance(dtype, np.dtype) and dtype.kind in "biuf":
        # Unlike nullable extension dtypes, NumPy widths/signs are not in the
        # table schema. Preserve ordinary bool/int64/float64 JSON and rounding.
        return dtype in (np.dtype("bool"), np.dtype("int64"), np.dtype("float64"))
    return True


def _table_document(table):
    """Keep ordinary table JSON when it can preserve the axes and typed cells."""
    from .recovery import _reject_numpy_dtype
    for dtype in (*table.dtypes, table.index.dtype, table.columns.dtype):
        _reject_numpy_dtype(dtype)
        if isinstance(dtype, pd.SparseDtype):
            raise TypeError(f"Unsupported sparse table dtype {dtype}; convert to dense data before saving.")
    for dtype in table.dtypes:
        if dtype.kind == "c":
            raise TypeError(f"Unsupported complex table dtype {dtype}; use real-valued data-only artifacts.")
    columns, index = table.columns, table.index
    # Table JSON uses columns/index names as record keys. Duplicate or typed
    # labels can silently collapse, change type, or make pandas' reader fail.
    plain_columns = type(columns) is pd.Index or (isinstance(columns, pd.RangeIndex) and not len(columns))
    # Reuse column dtype checks for index fields. Keep pandas' working period
    # schema and RangeIndex for compatibility with existing numerical artifacts.
    # Float labels need exact identity, unlike rounded numerical table values.
    plain_index = ((type(index) is pd.Index or isinstance(index, (pd.RangeIndex, pd.PeriodIndex)))
                   and (isinstance(index, pd.PeriodIndex) or _plain_table_column(pd.Series(index, dtype=index.dtype)))
                   and all(pd.api.types.is_scalar(label)
                           and not isinstance(label, (date, timedelta, np.datetime64, np.timedelta64,
                                                      float, np.floating))
                           for label in index))
    plain_axes = (plain_columns and columns.name is None and columns.is_unique
                  and all(isinstance(label, str) for label in columns)
                  and not isinstance(index, pd.MultiIndex) and index.is_unique
                  and plain_index
                  and (index.name is None or (isinstance(index.name, str) and index.name != "index"))
                  and (index.name if index.name is not None else "index") not in columns)
    # pandas table JSON omits attrs even when every axis and cell is ordinary.
    if table.attrs or not plain_axes or not all(_plain_table_column(table.iloc[:, i]) for i in range(len(columns))):
        from .recovery import pack
        return {"encoding": _ARTIFACT_ENCODING, "value": pack(table)}
    return json.loads(table.to_json(orient="table", date_format="iso"))


def _json(value, *, missing=False, temporal_descriptors=True, escape_literals=True):
    """Normalize raw configuration once, distinguishing typed values from literals.

    Artifact writers disable literal escaping: configs there are already encoded,
    while ordinary diagnostic mappings retain their historical JSON shape.
    """
    sub = lambda item: _json(item, missing=missing, temporal_descriptors=temporal_descriptors,
                             escape_literals=escape_literals)
    if isinstance(value, (np.generic, np.ndarray)):
        from .recovery import _reject_numpy_value
        _reject_numpy_value(value)
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (np.datetime64, np.timedelta64)):
        if not temporal_descriptors:
            raise TypeError("NumPy temporal summaries require data-only encoding.")
        return {"__numpy_temporal__": {"dtype": str(value.dtype), "ticks": int(value.astype("int64"))}}
    if type(value) is timedelta:
        if not temporal_descriptors:
            raise TypeError("Native timedelta summaries require data-only encoding.")
        return {"__native_timedelta__": {"days": value.days, "seconds": value.seconds,
                                         "microseconds": value.microseconds}}
    if isinstance(value, np.generic):
        return sub(value.item())
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "mM":
            if not temporal_descriptors:
                raise TypeError("NumPy temporal summaries require data-only encoding.")
            return {"__numpy_temporal_array__": {"dtype": str(value.dtype), "shape": list(value.shape),
                                                 "ticks": value.astype("int64").tolist()}}
        return sub(value.tolist())
    if isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if np.isfinite(value):
            return value
        if missing:
            return None
        raise ValueError("Configuration numbers must be finite.")
    if isinstance(value, (pd.Timestamp, datetime)):
        return {"__datetime__": value.isoformat()}
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value) and not isinstance(value, type):
        return {"__type__": f"{type(value).__module__}.{type(value).__qualname__}",
                "fields": {key: sub(getattr(value, key)) for key in value.__dataclass_fields__}}
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Configuration dictionary keys must be strings.")
        encoded = {key: sub(item) for key, item in value.items()}
        if escape_literals and temporal_descriptors and _CONFIG_TAGS.intersection(value):
            return {"__literal_config__": encoded}
        return encoded
    if isinstance(value, (tuple, list)):
        return [sub(item) for item in value]
    raise TypeError(f"Cannot record {type(value).__name__}; provide a descriptive configuration mapping.")


def configuration_hash(config):
    """Digest original configuration inputs, including typed-value provenance.

    A stored descriptor mapping is a literal mapping if supplied as a new input;
    it cannot transparently stand in for its original typed value.
    """
    payload = json.dumps(_json(config), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(_json(value, missing=True, escape_literals=False), stream, ensure_ascii=False, indent=2, allow_nan=False)


def _publish(stage, destination):
    """Publish by directory rename, retrying only Windows access/sharing errors.

    Six attempts allow brief locks to clear, with 1.55 seconds total backoff.
    Persistent errors retain the original exception and the unpublished stage;
    there is no copy fallback that could expose a partially published run.
    """
    for delay in (0.05, 0.1, 0.2, 0.4, 0.8, None):
        try:
            stage.rename(destination)
            return
        except OSError as error:
            if getattr(error, "winerror", None) not in {5, 32, 33} or delay is None:
                error.add_note(f"Run publication failed; unpublished artifacts remain at {stage}")
                raise
            time.sleep(delay)


def _report_data(report):
    tables, metrics = [], []
    for study in report.studies:
        if study.partition == "experiment":
            continue
        for table_name, table in study.result.tables.items():
            tables.append(dict(study=study.name, fold_id=study.fold_id, name=table_name,
                               table=_table_document(table)))
        if "metrics" in study.result.tables:
            for metric in study.result.tables["metrics"].to_dict("records"):
                metrics.append(dict(metric, study=study.name, type=study.type,
                                    partition=study.partition, fold_id=study.fold_id,
                                    scope_label=study.scope_label, layout=study.layout))
    return tables, metrics


class ExperimentStore:
    """Named local experiment with distinct run IDs and automatic config hashes.

    root is the parent experiments directory. Names resolve to a safe slug plus
    a short name hash; opening an existing name reuses its experiment UUID.
    Model persistence is optional here and enabled by FootballExperiment.
    save_run requires the caller's configuration
    mapping (including model/feature/seed choices as applicable); arbitrary model
    internals cannot be inferred reliably. The digest is a configuration identity,
    not a proof that data, software or stochastic results are identical.
    """

    def __init__(self, root, name):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Experiments need a nonempty display name.")
        slug = re.sub(r"[^a-z0-9_-]+", "-", name.lower()).strip("-")[:70] or "experiment"
        self.path = Path(root) / f"{slug}--{hashlib.sha256(name.encode()).hexdigest()[:8]}"
        self.path.mkdir(parents=True, exist_ok=True)
        manifest = self.path / "experiment.json"
        if not manifest.exists():
            try:
                _write(manifest, dict(schema=1, experiment_id=str(uuid4()), name=name))
            except FileExistsError:
                pass
        self.manifest = json.loads(manifest.read_text(encoding="utf-8"))
        if self.manifest.get("schema") != 1 or self.manifest.get("name") != name:
            raise ValueError("Experiment manifest does not match this name/schema.")
        (self.path / "runs").mkdir(exist_ok=True)
        (self.path / "run-groups").mkdir(exist_ok=True)

    def start_run(self, name, *, config=None):
        """Create an experiment-run group before storing optional search trials.

        Returns an automatically generated ID. Pass it as run_group to trial
        saves and to the single final result. This records identity only; it
        neither launches search nor decides which trial wins.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Run groups need a nonempty display name.")
        group = str(uuid4())
        record = dict(run_group=group, experiment_id=self.manifest["experiment_id"], name=name,
                      config=_json(config), created_at=datetime.now(timezone.utc).isoformat())
        _write(self.path / "run-groups" / f"{group}.json", record)
        return group

    def _start(self, name, config, status, *, role="final", run_group=None, selected_trial_id=None):
        if role not in {"final", "trial"}:
            raise ValueError("Run role must be final or trial.")
        if role == "trial" and run_group is None:
            raise ValueError("Search trials require a run_group created by start_run().")
        records = self.read_runs()
        if run_group is not None:
            # Resolve only an existing manifest ID; never interpolate an unchecked path.
            known = {path.stem for path in (self.path / "run-groups").glob("*.json")}
            if run_group not in known:
                raise ValueError("Unknown run_group; call start_run() first.")
            if role == "final" and any(item.get("run_group") == run_group and item.get("role", "final") == "final" for item in records):
                raise ValueError("This experiment run already has a final result.")
        if selected_trial_id is not None:
            trial = next((item for item in records if item["run_id"] == selected_trial_id), None)
            if (role != "final" or run_group is None or trial is None or trial.get("role") != "trial" or
                    trial.get("run_group") != run_group or trial["status"] != "complete"):
                raise ValueError("selected_trial_id must identify a successful trial in the same run_group.")
        run_id = str(uuid4())
        record = dict(schema=1, experiment_id=self.manifest["experiment_id"], run_id=run_id,
                      name=name, config=_json(config), config_hash=configuration_hash(config),
                      created_at=datetime.now(timezone.utc).isoformat(), status=status, metrics=[],
                      role=role, run_group=run_group or run_id, selected_trial_id=selected_trial_id)
        stage = self.path / "runs" / f".pending-{run_id}"
        stage.mkdir()
        return stage, record

    def save_run(self, training, report, *, name, config, save_predictions=True, save_html=False, renderers=None,
                 role="final", run_group=None, selected_trial_id=None, recovery=None, recovery_key=None,
                 display_report=None, save_models=False, model_serializer=None, _finalize_report=None):
        """Persist computed numerical studies and optional predictions/HTML.

        A successful run is published only after its artifacts are written.
        Incomplete .pending directories are ignored by read_runs. Metrics retain
        study/fold/target/output/settings, evaluated-sample fingerprint and scope.
        Tables are stored as JSON table documents; predictions/y/metadata are
        Parquet with original indexes. No model is rerun to save. The private
        FootballExperiment finalizer adds experiment-report snapshots after the
        numerical record is assembled, before HTML/recovery and publication.
        Other callers save their already computed report without running reporters.
        renderers supplies custom artifact HTML callbacks when save_html is true.
        Publication retries brief Windows access/sharing failures up to six
        attempts (1.55 seconds backoff); persistent errors propagate and leave
        artifacts in the unpublished .pending directory.

        role='final' is the default: one displayed result per experiment run.
        Optional search trials use role='trial' and a start_run() group. Save the
        final held-out evaluation separately, linking selected_trial_id if useful;
        a link does not copy tuning metrics or establish evaluation independence.
        Writes to a given run group must be serialized by the caller.
        """
        stage, record = self._start(name, config, "complete", role=role, run_group=run_group,
                                    selected_trial_id=selected_trial_id)
        record.update(layout=training.layout, target_perspective=training.target_perspective,
                      identity_columns=list(training.identity_columns), match_columns=list(training.match_columns), artifacts={})
        tables, record["metrics"] = _report_data(report)
        _write(stage / "tables.json", tables)
        record["artifacts"]["tables"] = "tables.json"
        diagnostics = []
        for fold in training.folds:
            fit = fold.fit_positions if fold.fit_positions is not None else fold.train_positions
            validation = fold.validation_positions if fold.validation_positions is not None else []
            diagnostic = dict(fold_id=fold.fold_id, train_positions=list(fold.train_positions),
                              fit_positions=list(fit), validation_positions=list(validation),
                              feature_columns=list(fold.feature_columns), target_columns=list(fold.target_columns),
                              fold_metadata=fold.fold_metadata, summary=fold.training_summary,
                              calibration_positions=[] if fold.calibration_positions is None else list(fold.calibration_positions),
                              history=_table_document(fold.training_history))
            if not _plain_metadata(fold.fold_metadata):
                from .recovery import pack
                diagnostic["fold_metadata"] = pack(fold.fold_metadata)
                diagnostic["fold_metadata_encoding"] = _ARTIFACT_ENCODING
            try:
                # Keep the historical summary shape and null handling whenever
                # the existing JSON conversion accepts it.
                _json(fold.training_summary, missing=True, temporal_descriptors=False)
            except (TypeError, ValueError):
                from .recovery import pack
                diagnostic["summary"] = pack(fold.training_summary)
                diagnostic["summary_encoding"] = _ARTIFACT_ENCODING
            diagnostics.append(diagnostic)
        _write(stage / "training.json", diagnostics)
        record["artifacts"]["training"] = "training.json"
        if save_predictions:
            saved = []
            for fold in training.folds:
                folder = stage / f"fold-{fold.fold_id}"
                folder.mkdir()
                files = {}
                for i, (output, frame) in enumerate(fold.predictions.items()):
                    path = folder / f"output-{i}.parquet"
                    frame.to_parquet(path)
                    files[output] = str(path.relative_to(stage)).replace("\\", "/")
                fold.y_true.to_parquet(folder / "targets.parquet")
                fold.metadata.to_parquet(folder / "metadata.parquet")
                saved.append(dict(fold_id=fold.fold_id, outputs=files,
                                  targets=f"fold-{fold.fold_id}/targets.parquet",
                                  metadata=f"fold-{fold.fold_id}/metadata.parquet",
                                  train_positions=fold.train_positions.tolist(), score_positions=fold.score_positions.tolist(),
                                  test_positions=fold.test_positions.tolist(), feature_columns=list(fold.feature_columns),
                                  target_columns=list(fold.target_columns)))
            record["artifacts"]["folds"] = saved
        if _finalize_report is not None:
            display_report = _finalize_report(_json(record, missing=True, escape_literals=False))
        if save_html:
            options = {} if renderers is None else {"renderers": renderers}
            (display_report if display_report is not None else report).to_html(stage / "report.html", spatial_limit=100, **options)
            record["artifacts"]["report"] = "report.html"
        if recovery is not None:
            from .recovery import dump_bundle
            dump_bundle(stage / "recovery.json", dict(training=training, report=report, extra=recovery))
            record["artifacts"]["recovery"] = "recovery.json"
            record["recovery_key"] = recovery_key
        if save_models:
            from ..training.persistence import save_model, JoblibSerializer
            serializer = model_serializer or JoblibSerializer()
            models = []
            for i, fold in enumerate(training.folds):
                if fold.model is None:
                    continue
                relative = f"models/fold-{i}"
                save_model(training, stage / relative, fold_id=fold.fold_id, serializer=serializer)
                models.append(dict(fold_id=fold.fold_id, path=relative))
            record["artifacts"]["models"] = models
            refit = None if recovery is None else recovery.get("refit")
            if refit is not None and refit.model is not None:
                save_model(refit, stage / "models/refit", serializer=serializer)
                record["artifacts"]["refit_model"] = "models/refit"
        _write(stage / "run.json", record)
        _publish(stage, self.path / "runs" / record["run_id"])
        return _json(record, missing=True, escape_literals=False)

    def open_run(self, name, recovery_key, *, reuse=True):
        """Reopen a matching execution group, or allocate a new one.

        Names alone never identify reusable computations. Calls/writes to the
        same experiment must be serialized, as with save_run.
        """
        if reuse:
            groups = [json.loads(path.read_text(encoding="utf-8"))
                      for path in (self.path / "run-groups").glob("*.json")]
            matches = [group for group in groups if group["experiment_id"] == self.manifest["experiment_id"]
                       and (group.get("config") or {}).get("recovery_key") == recovery_key]
            if matches:
                return max(matches, key=lambda group: group["created_at"])["run_group"]
        return self.start_run(name, config={"recovery_key": recovery_key})

    def find_completed(self, recovery_key, *, role="final", run_group=None):
        """Return the latest exact completed recovery record; ignore failed/partial runs."""
        if role not in {None, 'final', 'trial'}:
            raise ValueError('role must be final, trial or None.')
        return self._index().read(role, run_group, key=recovery_key, completed=True)

    def _index(self):
        from .run_index import RunIndex
        # No loaded index is trusted; each instance builds from manifest bytes.
        if not hasattr(self, '_run_index'):
            self._run_index = RunIndex(self.path, self.manifest['experiment_id'])
        return self._run_index

    def load_run(self, run_id, *, load_models=False, model_serializer=None):
        """Load retained results without fitting or predicting.

        Requires a recovery bundle saved by FootballExperiment or resumable
        ModelSelection. Legacy numerical records remain readable with read_runs.
        Data-only by default. load_models=True restores trusted saved fold/refit
        adapters and their fitted preprocessing. Native optimizer checkpoints
        remain a separate contract. Legacy runs have no saved model artifacts.
        """
        record = next((item for item in self.read_runs() if item["run_id"] == run_id), None)
        if record is None:
            raise KeyError(f"Unknown run {run_id!r}.")
        if record["status"] != "complete":
            raise ValueError("This run is not complete.")
        # Resolve paths from the manifest only within this published run.
        folder = (self.path / "runs" / record["run_id"]).resolve()
        if not folder.is_relative_to((self.path / "runs").resolve()):
            raise ValueError("Run escapes its experiment directory.")
        return self._restore(folder, record, load_models, model_serializer)

    @staticmethod
    def load_results(folder):
        """Read one published local run without creating directories, updating indexes or loading models."""
        folder = Path(folder).resolve()
        record = json.loads((folder / "run.json").read_text(encoding="utf-8"))
        if (record.get("schema") != 1 or record.get("run_id") != folder.name
                or folder.name.startswith(".pending-") or record.get("status") != "complete"):
            raise ValueError(f"Expected a complete published run in {folder}.")
        if folder.parent.name == "runs":
            experiment = json.loads((folder.parent.parent / "experiment.json").read_text(encoding="utf-8"))
            if record.get("experiment_id") != experiment.get("experiment_id"):
                raise ValueError("Saved run and experiment identities differ.")
        return ExperimentStore._restore(folder, record, False, None)

    @staticmethod
    def _restore(folder, record, load_models, model_serializer):
        from .recovery import load_bundle

        if "recovery" not in record.get("artifacts", {}):
            from .legacy import load_legacy
            return dict(record=record, **load_legacy(folder, record))
        path = (folder / record["artifacts"]["recovery"]).resolve()
        if not path.is_relative_to(folder):
            raise ValueError("Recovery artifact escapes its run directory.")
        loaded = dict(record=record, **load_bundle(path))
        if load_models:
            from ..training.persistence import load_model
            def restore(relative):
                location = (folder / relative).resolve()
                if not location.is_relative_to(folder):
                    raise ValueError("Model artifact escapes its run directory.")
                return load_model(location, serializer=model_serializer)
            folds = {fold.fold_id: fold for fold in loaded["training"].folds}
            for model in record["artifacts"].get("models", []):
                folds[model["fold_id"]].model = restore(model["path"]).model
            if "refit_model" in record["artifacts"]:
                loaded["extra"]["refit"] = restore(record["artifacts"]["refit_model"])
        return loaded

    def refresh_report(self, run_id, report, *, display_report=None, renderers=None, analysis_signature=None):
        """Publish refreshed analysis without replacing fitted/prediction artifacts.

        Keep one leaderboard entry. The manifest switches only after all new
        analysis files exist; older analyses remain recoverable on disk.
        """
        from .recovery import dump_bundle
        loaded = self.load_run(run_id)
        record = loaded.pop("record")
        folder = self.path / "runs" / run_id
        relative = Path("analyses") / str(uuid4())
        destination = folder / relative
        destination.mkdir(parents=True)
        tables, record["metrics"] = _report_data(report)
        _write(destination / "tables.json", tables)
        loaded["report"] = report
        dump_bundle(destination / "recovery.json", loaded)
        (display_report if display_report is not None else report).to_html(destination / "report.html", spatial_limit=100, renderers=renderers)
        for key, filename in (("tables", "tables.json"), ("recovery", "recovery.json"), ("report", "report.html")):
            record["artifacts"][key] = (relative / filename).as_posix()
        if analysis_signature is not None:
            record["config"]["post_analysis"] = analysis_signature
        record["analysis_updated_at"] = datetime.now(timezone.utc).isoformat()
        pending = folder / f".run-{uuid4()}.json"
        _write(pending, record)
        pending.replace(folder / "run.json")
        return _json(record, missing=True, escape_literals=False)

    def save_failure(self, *, name, config, error, role="final", run_group=None):
        """Record a failed candidate explicitly; no exception swallowing in runners."""
        stage, record = self._start(name, config, "failed", role=role, run_group=run_group)
        record["error"] = str(error)
        _write(stage / "run.json", record)
        _publish(stage, self.path / "runs" / record["run_id"])
        return record

    def read_runs(self, *, role=None, run_group=None):
        """Read published records, optionally filtered by role/run group.

        No filters returns all records, including trials. Legacy records without
        roles are final results; their run_id serves as their run group.
        Corrupt/incompatible records raise visibly.
        """
        if role not in {None, "final", "trial"}:
            raise ValueError("role must be final, trial or None.")
        return self._index().read(role, run_group)
