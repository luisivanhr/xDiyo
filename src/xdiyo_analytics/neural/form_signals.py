"""Pregame expectations and league evidence for the two residual-based models.

Every block gets its own ridge estimates from earlier days. A result can only
affect a later club appearance or a later Monday. No issued probabilities are
part of the input package.
"""

from dataclasses import dataclass

import numpy as np


def inner_windows(days, train):
    """Keep one third of dates for warm-up, followed by four expanding prefixes."""
    distinct = np.unique(days[train])
    for dates in np.array_split(distinct[len(distinct) // 3:], 4):
        yield train[days[train] < dates.min()], train[(days[train] >= dates.min()) & (days[train] <= dates.max())]


def _regressors(d, fields):
    stage = np.where(d["standing"][:, None], fields["stage"], np.nan)
    quality = np.c_[fields["counts"].mean((1, 2)) / d["appearance_window"], d["context"], d["standing"]]
    side = np.concatenate((fields["means20"], np.log(d["means"]), fields["pri"], stage[:, :, None]), 2)
    diff = side[:, 0] - side[:, 1]
    gap = fields["gap"]
    fixed = np.c_[np.nan_to_num(side).mean(1), abs(diff), ~np.isfinite(diff), abs(gap), abs(gap)**2, quality]
    return fixed, np.c_[diff, gap]


def _design(d, regressors, train, ids, n):
    fixed, diff = regressors
    count = np.maximum(1, np.isfinite(fixed[train]).sum(0))
    mu = np.nansum(fixed[train], 0) / count
    sd = np.sqrt(np.nansum((fixed[train] - mu)**2, 0) / count)
    rms = np.sqrt(np.nansum(diff[train]**2, 0) / np.maximum(1, np.isfinite(diff[train]).sum(0)))
    v = np.nan_to_num((fixed[ids] - mu) / np.where(sd < 0.0001, 1.0, sd))
    x = np.nan_to_num(diff[ids] / np.where(rms < 0.0001, 1.0, rms))
    first = np.column_stack((np.ones(len(ids)), np.eye(n)[d["league"][ids] - 1], np.clip(v, -4.0, 4.0)))
    return np.c_[first, np.clip(x, -4.0, 4.0)], first.shape[1]


def _covariance(error, league, n):
    """Pool 160 pseudo-fixtures and shrink the pooled matrix toward its diagonal."""
    z = np.nan_to_num(error)
    ok = np.isfinite(error)
    counts = ok.sum(0)
    cov = (z.T @ z) / np.sqrt(np.outer(np.maximum(1, counts), np.maximum(1, counts)))
    np.fill_diagonal(cov, np.maximum(0.01, cov.diagonal()))
    cov = 0.85 * cov + 0.15 * np.diag(cov.diagonal())
    out = np.empty((n, 5, 5))
    for k in range(n):
        sub = z[league == k]
        count = ok[league == k].sum(0)
        out[k] = (sub.T @ sub + 160 * cov) / np.sqrt(np.outer(160.0 + count, 160.0 + count))
    return out


def _forecast(d, fields, regressors, train, test, n):
    if d["days"][train].max() >= d["days"][test].min():
        raise ValueError("The indicator reference must precede its evaluation dates.")
    x, fixed = _design(d, regressors, train, np.r_[train, test], n)
    home, away = fields["recorded"][train].transpose(1, 0, 2)
    z = np.c_[home + away, abs(home - away), home - away]
    coef = np.zeros((x.shape[1], 15))
    usable = np.zeros(15, bool)
    for j in range(15):
        ok = np.isfinite(z[:, j])
        if ok.sum() < 80:
            continue
        penalty = np.full(x.shape[1], 0.008 * ok.sum())
        penalty[0] = 0.0
        penalty[1:n+1] = 40.0
        xx = x[:len(train)][ok]
        coef[:, j] = np.linalg.solve(xx.T @ xx + np.diag(penalty), xx.T @ z[ok, j])
        usable[j] = True
    error = z - x[:len(train)] @ coef
    error[:, ~usable] = np.nan
    sd = np.maximum(0.1, np.sqrt(np.nansum(error**2, axis=0) / np.maximum(1, np.isfinite(error).sum(0))))
    pred = x[len(train):] @ coef
    pred[:, ~usable] = np.nan
    pred[:, :10] = np.maximum(0.0, pred[:, :10])
    aspect = pred[:, 10:] - x[len(train):, :fixed] @ coef[:fixed, 10:]
    cov = _covariance(error[:, 10:] / sd[10:], d["league"][train] - 1, n)
    return pred, aspect, np.tile(sd, (len(test), 1)), cov


@dataclass
class Ledger:
    ids: np.ndarray
    part: np.ndarray
    days: np.ndarray
    league: np.ndarray
    recorded: np.ndarray
    expected: np.ndarray
    strength: np.ndarray
    sd: np.ndarray
    cov: np.ndarray


def ledger(d, n, train, test=None):
    fields = d["signals"]
    regressors = _regressors(d, fields)
    pairs = list(inner_windows(d["days"], train))
    if test is not None:
        pairs.append((train, test))
    chunks = [b for _, b in pairs]
    ids = np.concatenate(chunks)
    part = np.repeat(np.arange(len(chunks)), list(map(len, chunks)))
    blocks = [_forecast(d, fields, regressors, a, b, n) for a, b in pairs]
    pred, aspect, sd, cov = zip(*blocks)
    return Ledger(ids, part, d["days"][ids], d["league"][ids], fields["recorded"][ids],
                  np.vstack(pred), np.vstack(aspect), np.vstack(sd), np.stack(cov))


def _log_ratio(mean, shift, cov, count):
    """Student t with five degrees of freedom. Compare only observed dimensions."""
    good = np.isfinite(mean) & np.isfinite(shift) & (count > 0)
    result = np.full(len(mean), np.nan)
    masks, group = np.unique(good, axis=0, return_inverse=True)
    for i, mask in enumerate(masks):
        if not mask.any():
            continue
        rows = np.flatnonzero(group.ravel() == i)
        ix = np.ix_(rows, np.flatnonzero(mask))
        block = cov[rows][:, mask][:, :, mask]
        factor = np.linalg.cholesky(block)
        residual = np.stack((mean[ix], mean[ix] - shift[ix]), axis=1)
        rhs = (residual * np.sqrt(count[ix])[:, None, :]).swapaxes(1, 2)
        whitened = np.linalg.solve(factor, rhs)
        mahal = np.einsum("bdk,bdk->bk", whitened, whitened)
        score = -0.5 * (5 + residual.shape[-1]) * np.log1p(mahal / 3.0)
        result[rows] = score[:, 1] - score[:, 0]
    return result


def weekly_evidence(t, direction):
    monday = t.days - (t.days - 4) % 7
    keys, inverse = np.unique(np.c_[t.league, monday], axis=0, return_inverse=True)
    ix = inverse.reshape(-1)
    league, week = keys.T
    direction = np.where(direction == 0, np.nan, direction)
    observed = t.recorded[:, 0] - t.recorded[:, 1]
    err = (observed - t.expected[:, 10:]) / t.sd[:, 10:] * direction[:, None]
    delta = -0.5 * t.strength * direction[:, None] / t.sd[:, 10:]
    valid = np.isfinite(err)

    def aggregate(a):
        return np.column_stack([np.bincount(ix, weights=v, minlength=len(keys)) for v in a.T])

    count = aggregate(valid)
    mean = aggregate(np.nan_to_num(err)) / np.maximum(1, count)
    shift = aggregate(np.where(valid, delta, 0.0)) / np.maximum(1, count)
    first = np.full(len(keys), 5)
    np.minimum.at(first, ix, t.part)
    # If a week straddles a split, keep the earliest forecast covariance.
    cov = t.cov[first, league - 1].copy()
    overlap = aggregate((valid[:, :, None] & valid[:, None, :]).reshape(len(valid), -1))
    cov *= overlap.reshape(-1, 5, 5) / np.sqrt(
        np.maximum(1, count[:, :, None]) * np.maximum(1, count[:, None, :]))
    ll = _log_ratio(mean, shift, cov, count)
    ll[week < t.days.min()] = np.nan
    return ix, league, week, ll


def alarm(league, evidence, threshold=8.0):
    """An entire UTC week must close before its evidence can change the flag."""
    flags = np.zeros(len(evidence), bool)
    for i, value in enumerate(evidence):
        if not i or league[i] != league[i - 1]:
            high, low, active = 0.0, 0.0, False
        flags[i] = active
        if np.isfinite(value):
            high, low = max(0.0, high + value), max(0.0, low - value)
            if (low if active else high) >= threshold:
                active = not active
                high = low = 0.0
    return flags
