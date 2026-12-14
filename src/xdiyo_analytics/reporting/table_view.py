"""Presentation contract for full-result tables and their linked Plotly traces."""

from html import escape
import json
import math
from numbers import Integral, Real

import numpy as np
import pandas as pd


def _value(value, kind, field):
    if value is None or value is pd.NA or value is pd.NaT or (np.isscalar(value) and pd.isna(value)):
        return None
    if kind == "text":
        return str(value)
    if kind == "date":
        stamp = pd.Timestamp(value)
        if pd.isna(stamp):
            raise ValueError(f"{field}: invalid date {value!r}")
        return stamp.isoformat()
    if kind == "integer":
        if isinstance(value, Integral) or (isinstance(value, Real) and float(value).is_integer()):
            return str(int(value))
        if isinstance(value, str) and value.lstrip("+-").isdigit():
            return str(int(value))
        raise ValueError(f"{field}: expected an integer, got {value!r}")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field}: expected a number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field}: expected a finite number or a missing value")
    return str(value) if isinstance(value, Integral) else str(number)


def column_specs(frame, requested, *, require_visible=True):
    if not frame.columns.is_unique or not all(isinstance(c, str) for c in frame):
        raise ValueError("Configurable tables require unique named columns.")
    columns = []
    seen = set()
    for item in requested or [{"field": c} for c in frame]:
        if not isinstance(item, dict) or set(item) - {"field", "label", "type", "digits", "unit", "hidden"}:
            raise ValueError(f"Invalid table column specification: {item!r}")
        name = item["field"]
        if name not in frame or name in seen:
            raise ValueError(f"Missing or repeated table column: {name}")
        seen.add(name)
        dtype = frame[name].dtype
        kind = "text"
        if pd.api.types.is_integer_dtype(dtype):
            kind = "integer"
        elif pd.api.types.is_float_dtype(dtype):
            kind = "number"
        elif pd.api.types.is_datetime64_any_dtype(dtype):
            kind = "date"
        spec = {"type": kind, "label": name, **item}
        if spec["type"] not in {"text", "number", "percent", "integer", "date"}:
            raise ValueError(f"Unsupported type for {name}: {spec['type']}")
        digits = spec.setdefault("digits", 0 if spec["type"] == "integer" else 4)
        if type(digits) is not int or not 0 <= digits <= 20:
            raise ValueError(f"Expected 0 to 20 display digits for {name}")
        columns.append(spec)
    if require_visible and not any(not c.get("hidden") for c in columns):
        raise ValueError("Show at least one table column.")
    return columns


def table_payload(frame, options):
    columns = column_specs(frame, options.get("columns"))
    fields = {c["field"] for c in columns}
    filters = []
    for binding in options.get("filters", []):
        spec = {"field": binding} if isinstance(binding, str) else dict(binding)
        if set(spec) - {"field", "label", "value"} or spec.get("field") not in frame:
            raise ValueError(f"Unknown filter or missing filter column: {spec}")
        filters.append(spec)
    key = options.get("key")
    needed = [f["field"] for f in filters]
    if key is not None:
        needed.append(key)
    for sort in options.get("sort", []):
        if (set(sort) - {"field", "direction"} or sort.get("field") not in frame
                or sort.get("direction", "asc") not in ("asc", "desc")):
            raise ValueError(f"Invalid table sort: {sort}")
        needed.append(sort["field"])
    for field in dict.fromkeys(needed):
        if field not in frame:
            raise ValueError(f"Missing table field {field}")
        if field not in fields:
            columns.extend(column_specs(frame, [{"field": field, "hidden": True}], require_visible=False))
    page = options.get("page_size", 50)
    if type(page) is not int or not 1 <= page <= 1000:
        raise ValueError("page_size must be between 1 and 1000.")
    data = {c["field"]: [_value(v, c["type"], c["field"]) for v in frame[c["field"]]]
            for c in columns}
    if key is not None:
        keys = data[key]
        if any(k is None or not k.strip() for k in keys) or len(set(keys)) != len(keys):
            raise ValueError(f"Row key {key} must be complete and unique.")
        if options.get("curve") and keys != frame[key].astype(str).tolist():
            raise ValueError("The curve key's display type must preserve the original identifiers.")
    for spec in filters:
        if spec.get("value") is not None and str(spec["value"]) not in data[spec["field"]]:
            raise ValueError(f"Unknown filter value {spec['value']!r} for {spec['field']}")
    return dict(columns=columns, data=data, key=key, filters=filters, sort=options.get("sort", []),
                page=page, group=options.get("filter_group"), link=options.get("link"))


def render_table(frame, options):
    spec = json.dumps(table_payload(frame, options), ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).replace("<", "\\u003c")
    label = escape(options.get("label", "Results"), quote=True)
    return (f'<div class="result-table" role="region" aria-label="{label}">'
            f'<script type="application/json">{spec}</script></div>')


def linked_plots(frame, options, paths):
    """Keep one copy of each calendar. Encode runs of identical values without rounding."""
    import plotly.graph_objects as go
    from .contracts import Artifact
    from .studies import _style

    spec = options["curve"]
    if set(spec) - {"data", "key", "x", "y", "series", "policy", "overlay_by", "x_label", "y_label", "color", "dash"}:
        raise ValueError("Unknown curve setting.")
    key = options["key"]
    fields = [key, spec["series"], spec["policy"]]
    fields.extend(spec[k] for k in ("overlay_by", "color", "dash") if k in spec)
    missing = set(fields) - set(frame)
    if missing:
        raise ValueError(f"Missing curve fields: {sorted(missing)}")
    if frame[fields].isna().any().any() or frame[key].astype(str).duplicated().any():
        raise ValueError("Linked rows require unique keys and complete trace identifiers.")
    calendars, traces, policies = {}, {}, {}
    for row in frame[list(dict.fromkeys(fields))].to_dict("records"):
        identity = str(row[key])
        if identity not in paths:
            raise ValueError(f"Missing retained path for {key}={identity}")
        x, y = paths[identity]
        if len(x) != len(y) or not len(y):
            raise ValueError(f"Missing or misaligned path points for {identity}")
        calendar = tuple(x)
        index = calendars.setdefault(calendar, len(calendars))
        policy = str(row[spec["policy"]])
        values = pd.Series(y, copy=False).to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(values).any():
            raise ValueError(f"Non-finite path value for {identity}")
        changes = np.flatnonzero(np.r_[True, values[1:] != values[:-1]])
        trace = dict(name=str(row[spec["series"]]), calendar=index, positions=changes.tolist(),
                     values=[None if np.isnan(v) else v for v in values[changes]])
        for field in ("overlay_by", "color", "dash"):
            if field in spec:
                trace[field] = str(row[spec[field]])
        traces[identity] = trace
        policies.setdefault(policy, []).append(identity)
    options["link"] = {"calendars": list(calendars), "traces": traces, "policies": policies,
                       "overlay": spec.get("overlay_by")}
    plots = []
    for policy in policies:
        fig = _style(go.Figure(), policy, spec.get("x_label", "UTC day"), spec.get("y_label", "Cumulative PnL (u)"))
        fig.update_layout(height=510, margin=dict(l=72, r=22, t=55, b=58), hovermode="closest",
                          legend=dict(orientation="v", x=1.02, y=1, itemclick="toggle", itemdoubleclick="toggleothers"))
        fig.update_yaxes(zeroline=True, zerolinecolor="#9eb0c5", zerolinewidth=1.4)
        plots.append(Artifact("plotly", fig, policy, {"linked_policy": policy}))
    return plots
