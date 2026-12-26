"""Three residual specialists and the support-masked, constant mixing weights."""

from math import erf, sqrt

import numpy as np
import torch

from .form_sources import DAY

_EPS = 1e-12


def _past(d, t):
    """Positions of the last 60 club appearances in the same spell, newest first."""
    spell = np.empty(len(d["last"]), dtype=int)
    for i, block in enumerate(d["blocks"]):
        spell[block] = i
    spell = spell.reshape(-1, 2)[t.ids].ravel()
    dates = np.repeat(t.days, 2)
    order = np.lexsort((dates, spell))
    starts = np.r_[True, np.diff(spell[order]) != 0]
    if not (np.diff(dates[order])[~starts[1:]] > 0).all():
        raise ValueError("Club history has two games at the same issue time.")
    first = np.maximum.accumulate(np.where(starts, np.arange(len(order)), 0))
    past = np.empty((len(order), 60), np.int32)
    for i in range(0, len(order), 4096):
        end = min(i + 4096, len(order))
        h = np.arange(i, end)[:, None] - np.arange(1, 61)
        past[order[i:end]] = np.where(h >= first[i:end, None], order[np.maximum(h, 0)], -1)
    # Most prefixes are contiguous. Refill the full window only when
    # an earlier date contains an unreleased result.
    release = np.repeat(t.release, 2)
    issue = dates * DAY
    affected = ((past >= 0) & (release[past] > issue[:, None])).any(axis=1)
    for pos in np.flatnonzero(affected[order]):
        row = order[pos]
        prefix = order[first[pos]:pos][::-1]
        valid = prefix[release[prefix] <= issue[row]][:60]
        past[row] = -1
        past[row, :len(valid)] = valid
    return past


def _residual(t, direction):
    total, absolute, diff = np.split(t.expected, 3, axis=1)
    capped = np.clip(diff, -total, total)
    counts = np.stack((total + capped, total - capped), axis=1) * 0.5
    margin = t.recorded[:, 0] - t.recorded[:, 1]
    sign = np.where(direction == 0, np.nan, direction)

    def six(values, goals, advantage):
        own = values[:, :, [4, 2]]
        pair = np.stack([own, own[:, ::-1]], axis=3).reshape(len(values), 2, 4)
        common = np.repeat(np.stack([goals, advantage], 1)[:, None], 2, 1)
        return np.concatenate([pair, common], 2)

    raw = six(t.recorded, abs(margin[:, 4]), sign * margin[:, 2])
    expected = six(counts, absolute[:, 4], sign * diff[:, 2])
    return (raw - expected).reshape(-1, 6)


def _lookup(x, positions):
    return np.where((positions >= 0)[..., None], x[np.maximum(positions, 0)], np.nan)


def _paired(x):
    return np.where(np.isfinite(x).all(axis=1, keepdims=True), x, np.nan)


def _weights(valid, base):
    weights = valid * base
    return weights / np.maximum(weights.sum(2, keepdims=True), np.finfo(float).tiny)


def _indicators(residual, past):
    """Form the line once at its own update, issue it at the next appearance."""
    size = len(residual)
    decay = np.log1p(-2.0 / (np.array([5.0, 20.0, 7.0]) + 1.0))
    fast, slow, signal = np.exp(decay[:, None, None] * np.arange(60)[None, :])
    z, ratio, line, slow_mean, hist, frac, fast_sd, slow_sd = (
        np.full_like(residual, np.nan) for _ in range(8)
    )
    spread_weights = [(1 - 2 / (span + 1))**np.arange(60) for span in (5, 20)]
    for i in range(0, size, 1536):
        end = min(i + 1536, size)
        j = slice(i, end)
        ix = np.column_stack([np.arange(i, end), past[j, :59]])
        v = _lookup(residual, ix).transpose(0, 2, 1)
        valid = np.isfinite(v)
        obs = np.where(valid, v, 0.0)
        prior, ok = obs[:, :, 1:21], valid[:, :, 1:21]
        count = ok.sum(2)
        mu = prior.sum(2) / np.maximum(count, 1)
        sd = np.sqrt(np.where(ok, (prior - mu[..., None])**2, 0.0).sum(2) / np.maximum(count - 1, 1))
        enough = (count >= 10) & (sd >= 1e-8)
        z[j] = (residual[j] - mu) / np.where(enough, sd, np.nan)
        ready = enough & valid[:, :, 0]
        wf, ws = _weights(valid, fast), _weights(valid, slow)
        mf, ms = (wf * obs).sum(2), (ws * obs).sum(2)
        slow_mean[j] = np.where(ready, ms, np.nan)
        vf = np.sqrt((wf * (obs - mf[..., None])**2).sum(2))
        vs = np.sqrt((ws * (obs - ms[..., None])**2).sum(2))
        ratio[j] = np.log(np.where(ready & (vf >= 1e-8), vf, np.nan)
                          / np.where(ready & (vs >= 1e-8), vs, np.nan))
        u = sd * np.sqrt(((wf - ws)**2).sum(2))
        normalized = (mf - ms) / np.where(ready & (u >= 1e-8), u, np.nan)
        cdf = np.fromiter(map(erf, (normalized / sqrt(2)).ravel()), float, count=normalized.size)
        line[j] = 50 * cdf.reshape(normalized.shape)
        # Volatility at issue time uses the last 60 slots even before the
        # indicator itself has enough history to be defined.
        prior = _lookup(residual, past[j])
        use = np.isfinite(prior)
        frac[j] = use[:, :20].sum(1) / 20.0
        for weight, out in zip(spread_weights, (fast_sd, slow_sd)):
            q = weight[None, :, None] * use
            q /= np.maximum(_EPS, q.sum(1, keepdims=True))
            x = np.where(use, prior, 0.0)
            mean = (q * x).sum(1)
            out[j] = np.sqrt((q * (x - mean[:, None])**2).sum(1))
    for i in range(0, size, 1536):
        end = min(i + 1536, size)
        j = slice(i, end)
        ix = np.column_stack([np.arange(i, end), past[j, :59]])
        values = _lookup(line, ix).transpose(0, 2, 1)
        valid = np.isfinite(values)
        center = (np.where(valid, values, 0.0) * _weights(valid, signal)).sum(2)
        hist[j] = np.where(valid.sum(2) >= 5, line[j] - center, np.nan)
    prev = past[:, 0]

    def issue(v):
        return _lookup(v, prev).reshape(-1, 2, 6)

    return (issue(z), issue(ratio), issue(line), issue(hist), issue(_lookup(hist, prev)),
            issue(slow_mean), issue(residual), *(x.reshape(-1, 2, 6) for x in (frac, fast_sd, slow_sd)))


def observations(d, t, direction):
    past = _past(d, t)
    z, ratio, line, hist, lag, slow, latest, frac, sd_fast, sd_slow = _indicators(_residual(t, direction), past)
    prev, before = past[:, 0], past[:, 1]
    gap = np.where(before >= 0, t.days[prev // 2] - t.days[before // 2], np.inf).reshape(-1, 2)
    previous_ratio = _lookup(ratio.reshape(-1, 6), prev).reshape(-1, 2, 6)
    z, ratio, line, hist, lag = map(_paired, (z, ratio, line, hist, lag))
    ok = np.isfinite(z) & (frac >= 0.5) & np.isfinite(latest)

    def use(a):
        return _paired(np.where(ok, a, np.nan))

    disagreement = z[:, :, :2] - z[:, :, 2:4]
    reversal = np.concatenate((z, use(latest - slow), disagreement), axis=2)
    volatility = np.concatenate((use(sd_fast), use(sd_slow), ratio, use(ratio - previous_ratio),
                                 use(frac), abs(disagreement)), axis=2)
    return dict(hist=hist, lag=lag, line=line, gap=gap, reversal=reversal, volatility=volatility)


def _rms(x, fit):
    a = x[fit].reshape(-1, x.shape[-1])
    return np.sqrt(np.nansum(a*a, 0) / np.maximum(1, np.isfinite(a).sum(0)))


def designs(obs, fit):
    """All RMS scales and column eligibility are local to the earlier prefix."""
    h, lag = obs["hist"], obs["lag"]
    rms = _rms(h, fit)
    valid = (obs["gap"][..., None] <= 60) & np.isfinite(h + lag)

    def signal(v):
        return 0.5 + 0.5 * np.tanh(2 * v / np.where(rms > _EPS, rms, 1.0))

    def crossing(a, b):
        return _paired(np.where(valid, np.where(rms > _EPS, signal(a)*signal(b) - 0.25, 0.0), np.nan))

    momentum = np.concatenate((obs["line"], h, lag, h-lag, crossing(-lag, h), crossing(lag, -h)), 2)
    for raw in (momentum, obs["reversal"], obs["volatility"]):
        scale = _rms(raw, fit)
        mask = np.isfinite(raw) & np.isfinite(raw[fit]).any((0, 1))
        values = np.divide(raw, scale, where=mask & (scale > _EPS), out=np.zeros_like(raw))
        yield values, mask[:, 0].any(-1)


def _read(x, theta, base, ok, volatility):
    home, away = x.unbind(1)
    diff = home - away
    common = torch.cat((home + away, diff.abs()), 1)
    first = common if volatility else diff
    h, d, a = base.T
    w, v = h.log() - a.log(), d.log() - (h + a).log()
    r = first @ theta[:first.shape[1]]
    s = common @ theta[first.shape[1]:]
    w = w * (0.25 * r.tanh()).exp() if volatility else w + 0.5 * r.tanh()
    v = v + 0.5 * s.tanh()

    def logtail(q):
        return -torch.logaddexp(torch.zeros_like(q), -q)

    mass = logtail(-v)
    p = torch.stack((mass + logtail(w), logtail(v), mass + logtail(-w)), 1).exp()
    return torch.where(ok[:, None], p, base)


def _fit(param, predict, penalty, y):
    opt = torch.optim.AdamW([param], lr=0.01, weight_decay=0.001, foreach=False)
    for _ in range(110):
        opt.zero_grad(set_to_none=True)
        p = predict()
        cost = -p.gather(1, y[:, None]).log().mean() + 0.002 * penalty()
        cost.backward()
        opt.step()
    if not torch.isfinite(cost):
        raise ArithmeticError("Non-finite residual specialist loss.")


def _experts(obs, parts, base, step, *, y=None, state=None, ledger=None):
    """Fit on parts 1..step-1. Evaluate only on the following part."""
    device = base.device
    train = (parts >= 1) & (parts < step)
    test = parts == step
    if ledger is not None and step < 4:
        train &= ledger.release <= ledger.days[test].min() * DAY
    predictions, available = [base[test]], [torch.ones(int(test.sum()), dtype=torch.bool, device=device)]
    saved = []
    for i, (values, mask) in enumerate(designs(obs, train)):
        vol = i == 2
        if state is None:
            active = bool(mask[train].any())
            theta = torch.zeros(values.shape[-1] * (4 if vol else 3), dtype=torch.float64,
                                device=device, requires_grad=True)
            if active:
                x = torch.as_tensor(values[train], device=device)
                ok = torch.as_tensor(mask[train], device=device)
                p = base[train]
                _fit(theta, lambda: _read(x, theta, p, ok, vol), lambda: theta.square().sum(), y[train])
            saved.append((active, theta.detach().cpu().numpy()))
        else:
            active, coef = state[i]
            theta = torch.as_tensor(coef, device=device)
        if test.any():
            with torch.no_grad():
                x = torch.as_tensor(values[test], device=device)
                ok = torch.as_tensor(mask[test] & active, device=device)
                predictions.append(_read(x, theta, predictions[0], ok, vol))
                available.append(ok)
    return torch.stack(predictions, 1), torch.stack(available, 1), saved


def _mix(bank, ok, theta):
    intercept = torch.ones((len(bank), 1), device=bank.device, dtype=bank.dtype) @ theta
    weights = intercept.masked_fill(~ok, -torch.inf).softmax(1)
    p = (weights[..., None] * bank).sum(1)
    return torch.where(ok[:, 1:].any(1, keepdim=True), p, bank[:, 0, :])


def _gate_penalty(theta):
    """Leave the baseline intercept free and penalize the three specialists."""
    return theta[:, 1:].square().sum()


def fit(obs, ledger, parent, y):
    """The gate sees out-of-fold specialists from the last two training blocks."""
    parts = ledger.part
    first, second, final = [_experts(obs, parts, parent, step, y=y, ledger=ledger) for step in (2, 3, 4)]
    bank = torch.cat([first[0], second[0]])
    ok = torch.cat([first[1], second[1]])
    theta = torch.zeros((1, 4), device=bank.device, dtype=torch.float64, requires_grad=True)
    _fit(theta, lambda: _mix(bank, ok, theta), lambda: _gate_penalty(theta), y[(parts >= 2) & (parts < 4)])
    return dict(gate=theta.detach().cpu().numpy(), experts=final[2])


def predict(obs, parts, p, state):
    # Only the held buffer is read by the restored experts. Do not supply
    # original training labels or probabilities to the prediction call.
    base = p.new_zeros((len(parts), 3))
    base[parts == 4] = p
    bank, ok, _ = _experts(obs, parts, base, 4, state=state["experts"])
    return _mix(bank, ok, torch.as_tensor(state["gate"], device=p.device))
