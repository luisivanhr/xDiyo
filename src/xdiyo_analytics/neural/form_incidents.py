"""Regulation exposure inferred from xDiyo's native incident timeline."""

import json
from collections import defaultdict

import numpy as np


class IncompleteTimeline(ValueError):
    """The appearance must not contribute to context histories."""


def _require(valid):
    if not valid:
        raise IncompleteTimeline


def _time(event):
    minute, added = event.get("time"), event.get("addedTime", 0)
    _require(type(minute) is int and 1 <= minute <= 90)
    _require(type(added) is int and 0 <= added < 90 and (added == 0 or minute in (45, 90)))
    return minute, added


def _side(event):
    _require(type(event.get("isHome")) is bool)
    return int(not event["isHome"])


def _person(event, key):
    return (event.get(key) or {}).get("id")


def _score(event):
    pair = [event.get("homeScore"), event.get("awayScore")]
    _require(all(type(v) is int and v >= 0 for v in pair))
    return pair


def exposure(rows, goals, cards=None):
    """Return [leading, player down] × [home, away] in nominal minutes.

    Validate the HT/FT checkpoints, every scoring transition and any published
    full-time red-card totals. Stoppage time changes state at 45 or 90.
    """
    rows = sorted(rows, key=lambda item: item[0])
    _require(len(rows) == len({k for k, _ in rows}))
    marks = [(i, j) for i, j in rows if j["incidentType"] == "period"]
    _require(len(marks) == 2)
    (ht, half), (ft, final) = marks
    _require(half.get("text") == "HT" and half.get("time") == 45)
    _require(final.get("text") == "FT" and final.get("time") == 90)
    state, count = [0, 0], [0, 0]
    seen, dismissed = set(), set()
    subs = [(i, j) for i, j in rows if j["incidentType"] == "substitution"]
    previous = (0, 0)
    lead, deficit = np.zeros((2, 90), dtype=int)
    for i, j in rows:
        kind = j["incidentType"]
        if kind == "period":
            _require(_score(j) == state)
        elif kind == "goal":
            key = j.get("id")
            _require(type(key) is int and key not in seen and not j.get("rescinded"))
            seen.add(key)
            t = _time(j)
            _require(i < ft and ((i < ht and t[0] <= 45) or (i > ht and t[0] >= 46)))
            _require(t >= previous)
            previous = t
            side = _side(j)
            state[side] += 1
            _require(_score(j) == state)
            lead[t[0] :] += 1 - 2 * side
        elif kind == "card" and j.get("incidentClass") in ("red", "yellowRed"):
            if j.get("rescinded") is True or j.get("manager") is not None:
                continue
            person = _person(j, "player")
            side = _side(j)
            _require(j.get("rescinded") is False and type(person) is int and person not in dismissed)
            dismissed.add(person)
            if any(
                (k < i and _person(sub, "playerOut") == person)
                or (k > i and _person(sub, "playerIn") == person)
                for k, sub in subs
            ):
                continue
            minute, _ = _time(j)
            _require(i < ft and ((i < ht and minute <= 45) or (i > ht and minute >= 45)))
            _require(not any(k > i and _person(sub, "playerOut") == person for k, sub in subs))
            count[side] += 1
            deficit[minute:] += 1 - 2 * side
    _require(tuple(state) == tuple(goals))
    _require(cards is None or tuple(count) == tuple(cards))
    return [[(v > 0).sum(), (v < 0).sum()] for v in (lead, deficit)]


def regulation_minutes(records, matches, goals, reds):
    events = defaultdict(list)
    for event, source, order, kind, category, payload in records.itertuples(index=False, name=None):
        if kind == "card" and category not in ("red", "yellowRed"):
            continue
        row = json.loads(payload)
        if not source.startswith("sofascore|") or row["incidentType"] != kind:
            raise ValueError("Inconsistent native incident identity")
        events[event].append((-int(order), row))
    minutes = np.full((len(matches), 2, 2), -1, dtype=np.int8)
    for i, (event, code) in enumerate(zip(matches.event_id, matches.status_code, strict=True)):
        if code == 120:
            continue
        try:
            minutes[i] = exposure(events[event], goals[i], None if np.isnan(reds[i]).all() else reds[i])
        except IncompleteTimeline:
            continue
    return minutes
