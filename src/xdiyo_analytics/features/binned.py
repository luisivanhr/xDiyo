"""Causal, scalar A-by-B profiles on native team history."""
from dataclasses import dataclass
from math import isfinite
from numbers import Integral, Real

import numpy as np
import pandas as pd

from .expressions import Expr
from .history import availability_times
from .inspector import release_mask


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f'{name} must be a positive integer')


@dataclass(frozen=True)
class FixedBins:
    """Ordered interior cut points. The outer bins extend to infinity."""
    edges: tuple

    def __post_init__(self):
        cuts = tuple(self.edges)
        if any(isinstance(x, bool) or not isinstance(x, Real) or not isfinite(x) for x in cuts):
            raise ValueError('Fixed bin edges must be finite numbers')
        if any(a >= b for a, b in zip(cuts, cuts[1:])):
            raise ValueError('Fixed bin edges must increase strictly')
        object.__setattr__(self, 'edges', cuts)

    @property
    def count(self):
        return len(self.edges) + 1


@dataclass(frozen=True)
class QuantileBins:
    """Linear empirical quantiles of finite B in the window or prior league team rows."""
    count: int
    population: str
    min_reference: int = 1

    def __post_init__(self):
        _positive(self.count, 'count')
        _positive(self.min_reference, 'min_reference')
        if self.population not in ('window', 'league'):
            raise ValueError('Quantile population must be window or league')


REDUCERS = {'mean': np.mean, 'median': np.median, 'count': len, 'sum': np.sum}


@dataclass(frozen=True)
class BinnedAggregate(Expr):
    """Reduce one numeric observation within classes of another in prior matches."""
    source: Expr
    by: Expr
    bins: FixedBins | QuantileBins
    aggregation: str = 'mean'
    window: int = 20
    venue: str = 'all'
    lookup: Expr | None = None
    shrinkage: float = 0.0

    def __post_init__(self):
        if not isinstance(self.bins, (FixedBins, QuantileBins)):
            raise TypeError('Choose FixedBins or QuantileBins')
        if self.aggregation not in REDUCERS:
            raise ValueError(f'Unknown binned aggregation: {self.aggregation}')
        _positive(self.window, 'window')
        if self.venue not in ('all', 'home', 'away'):
            raise ValueError('Binned history venue must be all, home or away')
        if (isinstance(self.shrinkage, bool) or not isinstance(self.shrinkage, Real)
                or not isfinite(self.shrinkage) or self.shrinkage < 0):
            raise ValueError('Shrinkage must be a finite nonnegative weight')
        if self.shrinkage and self.aggregation != 'mean':
            raise ValueError('Shrinkage is available only for mean')


def _scalar(frame, index):
    if not frame.index.equals(index):
        raise ValueError("Binned operands must align with the history index")
    if frame.shape[1] != 1:
        raise ValueError('Each binned operand must select exactly one scalar field and perspective')
    return frame.iloc[:, 0].to_numpy(dtype=float, na_value=np.nan)


def _quantiles(values, bins):
    values = values[np.isfinite(values)]
    if len(values) < bins.min_reference:
        return None
    return np.quantile(values, np.arange(1, bins.count) / bins.count, method='linear')


class _LeagueQuantiles:
    """Index released finite team observations once; retain only cuts per snapshot."""
    def __init__(self, history, by, available_at, bins, bounds):
        from .history import aligned_times
        kickoff = aligned_times(history, None, default='kickoff_at')
        available = availability_times(history, available_at)
        valid = (history.status.eq('finished').fillna(False) & kickoff.notna() & available.notna()).to_numpy(dtype=bool)
        # Left-open kickoff and right-closed completion at the query instant.
        kick_ns = kickoff.astype('datetime64[ns, UTC]').astype('int64').to_numpy()
        release_ns = available.astype('datetime64[ns, UTC]').astype('int64').to_numpy()
        starts = np.maximum(kick_ns + 1, release_ns)
        for release, known in bounds:
            valid &= known
            starts = np.maximum(starts, release)
        self.groups = {}
        for cid, positions in history.groupby('competition_id', sort=False).indices.items():
            rows = positions[valid[positions] & np.isfinite(by[positions])]
            rows = rows[np.argsort(starts[rows], kind='stable')]
            self.groups[cid] = starts[rows], by[rows]
        self.bins = bins
        self.cache = {}

    def edges(self, cid, cutoff):
        times, values = self.groups[cid]
        end = times.searchsorted(cutoff, side='right')
        key = cid, end
        if key not in self.cache:
            self.cache[key] = _quantiles(values[:end], self.bins)
        return self.cache[key]


def binned_values(history, node, source, by, lookup, candidates, available_at, diagnostics, bounds):
    keys = [c for c in ('source_league','source_season','competition_id','season_id','event_id','team_id') if c in history]
    if history[keys].isna().any().any() or history.duplicated(keys).any():
        raise ValueError('Binned profiles require unique, nonmissing fixture/team identities')
    a, b = _scalar(source, history.index), _scalar(by, history.index)
    query = None if lookup is None else _scalar(lookup, history.index)
    bins = node.bins
    league = None
    if isinstance(bins, QuantileBins) and bins.population == 'league':
        league = _LeagueQuantiles(history, b, available_at, bins, bounds[1])
    competitions = history.competition_id.to_numpy()
    output = np.full((len(history), bins.count if query is None else 1), np.nan)
    reduce = REDUCERS[node.aggregation]
    for row in range(len(history)):
        window = candidates.window(row, node.window)
        cutoff = candidates.cutoffs[row]
        known_b = release_mask(cutoff, window, bounds[1], values=b[window])
        classified = window[known_b]
        if isinstance(bins, FixedBins):
            edges = bins.edges
        elif league is not None:
            edges = league.edges(competitions[row], candidates.cutoffs[row])
        else:
            edges = _quantiles(b[classified], bins)
        occupied = np.zeros(bins.count, dtype=int)
        valid = occupied.copy()
        values = np.full(bins.count, 0.0 if edges is not None and node.aggregation == 'count' else np.nan)
        raw_means = np.full(bins.count, np.nan) if diagnostics is not None and node.shrinkage else None
        if edges is not None:
            rows = classified
            assignments = np.searchsorted(edges, b[rows], side='right')
            occupied = np.bincount(assignments, minlength=bins.count)
            usable = release_mask(cutoff, rows, bounds[0], values=a[rows])
            valid = np.bincount(assignments[usable], minlength=bins.count)
            if node.shrinkage and valid.any():
                prior = np.mean(a[window][release_mask(cutoff, window, bounds[0], values=a[window])])
            for k in np.flatnonzero(valid):
                sample = a[rows[usable & (assignments == k)]]
                values[k] = reduce(sample)
                if raw_means is not None:
                    raw_means[k] = values[k]
                if node.shrinkage:
                    values[k] = (sample.sum() + node.shrinkage * prior) / (len(sample) + node.shrinkage)
        if query is None:
            output[row] = values
        elif edges is not None and np.isfinite(query[row]):
            output[row, 0] = values[np.searchsorted(edges, query[row], side='right')]
        if diagnostics is not None:
            diagnostics.append(dict(edges=None if edges is None else list(edges), occupancy=occupied.tolist(),
                                    valid_count=valid.tolist(), aggregates=values.tolist(),
                                    event_ids=history.event_id.iloc[window].tolist()))
            if raw_means is not None:
                diagnostics[-1]["raw_mean"] = raw_means.tolist()
    columns = ['lookup'] if query is not None else [f'bin_{i + 1}' for i in range(bins.count)]
    return pd.DataFrame(output, index=history.index, columns=columns)
