"""Rebuild both team memories from strict match prefixes, with fold-local scaling."""

from math import exp2
import numpy as np

from .form_data import DAY


HALF_LIVES = (60, 180, 540)


def _buckets(day):
    order = np.argsort(day, kind="stable")
    cuts = np.flatnonzero(np.diff(day[order])) + 1
    return dict(zip(np.unique(day), np.split(order, cuts), strict=True))


def sweep(d, observations, n):
    """Read A. Apply entries, release yesterday's records, then read today's states."""
    entered, team, league, role = d["membership"].T
    days = d["days"][:n]
    entries = _buckets((entered - 1) // DAY + 1)
    issue = _buckets(days)
    releases = _buckets(np.repeat(days + 1, 2))
    kicks = np.repeat(d["kick"][:n], 2)
    receiver = d["teams"][:n].ravel()
    mass = np.zeros((d["n"], 3))
    sums = np.zeros((d["n"], 13, 3))
    current = np.zeros(d["n"], int)
    count = np.zeros_like(current)
    reset = np.zeros_like(current)
    levels = np.empty((n, 2, 13, 3), np.float32)
    support = np.empty((n, 2, 3))
    timeline = sorted(set(entries) | set(issue) | set(releases))
    last = timeline[0]
    final_issue = days.max()  # postponed fixtures can interrupt storage order
    for day in timeline:
        if day > final_issue:
            break
        decay = np.array([exp2(-int(day - last) / t) for t in HALF_LIVES])
        mass *= decay
        sums *= decay
        last = day
        for j in entries.get(day, ()):
            i = team[j]
            leave = count[i] and (league[j] != current[i] or role[j] in (1, 2))
            if leave:
                reset[i] = entered[j]
            mass[i] *= 0.0 if leave else 0.5
            sums[i] *= 0.0 if leave else 0.5
            current[i] = league[j]
            count[i] += 1
        if day in releases:
            j = releases[day]
            i = receiver[j]
            changes = count[i] - d["step"][j]
            if (changes < 0).any() or (kicks[j] >= day * DAY).any():
                raise ValueError("Historical membership or release after issue.")
            age = (day * DAY - kicks[j]) / DAY
            weight = np.stack([np.exp2(-age / t) for t in HALF_LIVES], 1)
            weight *= (np.power(0.5, changes) * (kicks[j] >= reset[i]))[:, None]
            mass[i] += weight
            sums[i] += observations[j, :, None] * weight[:, None, :]
        if day in issue:
            j = issue[day]
            i = d["teams"][j]
            support[j] = mass[i]
            levels[j] = sums[i] / (5 + mass[i])[..., None, :]
    return levels, support


def pack(d, values, ids):
    """Read B. Prefix-sum padded club spells, looking up the last completed event."""
    rows = (2 * ids[:, None] + [0, 1]).reshape(-1)
    last = d["last"][rows]
    used = last >= 0
    need = np.zeros(len(d["last"]), bool)
    need[last[used]] = True
    blocks = []
    for block in d["blocks"]:
        hit = np.flatnonzero(need[block])
        if len(hit):
            blocks.append(block[:hit[-1] + 1])
    grids = []
    for lo, hi in ((0, 128), (128, len(values))):
        part = [block for block in blocks if lo < len(block) <= hi]
        if not part:
            continue
        grid = np.full((max(map(len, part)), len(part)), -1, int)
        for j, block in enumerate(part):
            grid[:len(block), j] = block
        grids.append(grid)
    if not grids:
        grids = [np.full((1, 1), -1, int)]
    flat = np.concatenate([g.ravel() for g in grids])
    valid = flat >= 0
    pos = np.full(len(values), len(flat), int)
    pos[flat[valid]] = np.flatnonzero(valid)
    event = np.where(valid[:, None], d["clock_event"][flat], 0.0)
    source = np.column_stack((values[flat], np.ones((len(flat), 4))))
    source[~valid] = 0.0
    return dict(event=event, query=d["query"][rows], source=source.astype("f"),
                look=np.where(used, pos[last], len(flat)), sizes=[g.shape for g in grids])


def _drivers(z, m, fit):
    """Remove the part of short/long disagreement explained by sample depth."""
    g = m / (5.0 + m)
    means = np.divide(z[..., :10, :].astype(float), g[..., None, :],
                      out=np.zeros_like(z[..., :10, :], float), where=g[..., None, :] > 0)

    def rms(a):
        return np.sqrt((a * a).mean(-1))

    raw = np.stack((rms(means[..., 0] - means[..., 2]), rms(means[..., 1])), axis=-1)
    active = g[..., 1] > 0
    if fit is None:
        x, y = g[active], raw[active]
        design = np.column_stack((np.ones(len(x)), x))
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
        fit = (x[:, 1].mean(), x[:, 1].std(), coef, (y - design @ coef).std(0))
    avg, std, coef, sd = fit
    resid = raw - (coef[0] + g @ coef[1:])
    a = np.concatenate(((g[..., 1:2] - avg) / std, resid / sd), -1)
    a[~active] = 0.0
    return a[..., :2].astype("f"), fit


def _moments(values):
    data = values.astype(float, copy=False).reshape(-1, values.shape[-1])
    center = np.nanmean(data, axis=0)
    sd = np.nanstd(data, axis=0)
    if not np.isfinite(center + sd).all():
        raise ValueError("No complete training history for at least one team-form field.")
    return center, np.where(sd < 1e-8, 1.0, sd)


def fit_scales(d, train, population, *, outer=True):
    """Only observations available strictly before the last training issue set the scale."""
    use = d["days"] < d["days"][train].max()
    prior = d["views"][np.repeat(use, 2)]
    if population == 13 and outer:
        # Match build_team_history's stable order and GraphPreprocessor's
        # column-major MaskedScale reductions, including the 2020 overlap.
        from ..graphs.preprocessing import MaskedScale
        from .form_sources import LEAGUES

        league = np.asarray(LEAGUES)[d["league"][use] - 1]
        order = np.lexsort((d["event"][use], d["season"][use], league, d["kick"][use]))
        rows = (2 * order[:, None] + [1, 0]).ravel()  # side sorts away before home
        fitted = MaskedScale().fit(np.asfortranarray(prior[rows]))
        core = fitted.mean, fitted.scale
    else:
        core = np.nanmean(prior, 0), np.nanstd(prior, 0)
    shots = np.zeros((len(train), 8))
    shots[:, 2:4] = d["shots"][train]
    rms = np.sqrt(np.nansum(shots**2, 0) / np.maximum(np.isfinite(shots).sum(0), 1))
    rms[rms <= 1e-12] = 1.0
    means = d["means"][train].reshape(-1, 2)
    keys = ["access", "pass"] if population == 13 else ["mask", "access", "p", "pass"]
    extra = {k: _moments(d[k][train]) for k in keys}
    context = d["summary"][train[d["context"][train]]].reshape(-1, 8)
    sd = context.std(0)
    sd[sd < 1e-8] = 1.0
    return dict(core=core, rms=rms, means=(means.mean(0), means.std(0)), extra=extra,
                context=(context.mean(0), sd), driver=None)


def _standardize(x, fit):
    avg, sd = fit
    a = np.nan_to_num(np.clip((x - avg) / sd, -5.0, 5.0), nan=0.0)
    return (a / np.sqrt(len(sd))).astype("f")


def batch_arrays(d, ids, scales, *, fitting):
    """Create unlabelled examples. Only the fit path reads the auxiliary targets."""
    n = int(ids.max()) + 1
    # Never stage later fixtures. The final day supplies no source events.
    x = d["views"][:2*n].copy()
    x[np.repeat(d["days"][:n] >= d["days"][ids].max(), 2)] = 0.0
    center, sd = scales["core"]
    margin = x[:, 0] - x[:, 1]
    values = np.column_stack((np.nan_to_num((x - center) / sd), np.sign(margin),
                              np.sign(margin) * np.sqrt(abs(margin)), np.tile([1.0, -1.0], n),
                              np.isnan(x[:, 2:4])))
    bank, mass = sweep(d, values, n)
    if not fitting and scales["driver"] is None:
        raise ValueError("Fit the memory drivers on training data first.")
    driver, state = _drivers(bank[ids], mass[ids], scales["driver"])
    if fitting:
        scales["driver"] = state
    shots = np.zeros((len(ids), 8))
    shots[:, 2:4] = d["shots"][ids]
    shots = np.nan_to_num(shots / scales["rms"], nan=0.0).astype("f")
    avg, std = scales["means"]
    means = np.clip((d["means"][ids] - avg) / np.where(std < 1e-12, 1.0, std), -5.0, 5.0)
    extra = np.concatenate([_standardize(d[k][ids], fit) for k, fit in scales["extra"].items()], 2)
    valid = d["context"][ids]
    ctx = np.zeros((len(ids), 2, 8), "f")
    ctx[valid] = _standardize(d["summary"][ids[valid]], scales["context"])
    arrays = dict(
        roles=d["roles"][ids], comp=d["league"][ids], mass=mass[ids], z=bank[ids],
        driver=driver, shots=shots, means=means.astype("f"), extra=extra,
        lift=(d["walk"][ids] / np.r_[sd[::2], 1.0, 1.0]).astype("f"),
        ctx=ctx, race=d["race"][ids], context=valid, standing=d["standing"][ids],
        **pack(d, values, ids),
    )
    if fitting:
        arrays["goals"] = d["goals"][ids].astype("f")
    return arrays


def upload(data, device):
    """Move the fold to the chosen CUDA device once, before optimization."""
    import torch

    x = {k: torch.as_tensor(np.ascontiguousarray(v), device=device)
         for k, v in data.items() if k != "sizes"}
    if "goals" in x:
        x["y"] = 1 - (x["goals"][:, 0] - x["goals"][:, 1]).sign().long()
    flags = torch.stack((x["roles"] == 1, x["roles"] == 2, x["roles"] >= 0), 2).float()
    x["flags"] = flags.view(-1, 3)
    prior = (5.0 / (5.0 + x["mass"])).float()
    x["bank"] = torch.cat((x.pop("z"), flags[..., None] * prior.unsqueeze(2)), 2)
    q = x["lift"] * 0.5
    half = q[:, :, :4] * 0.5
    x["correction"] = torch.cat((torch.stack((half, -half), -1).flatten(2), q[:, :, 4:]), 2)
    families = np.eye(4)[[0, 0, 1, 1, 1, 1, 2, 2, 0, 0, 3, 1, 1]]
    x["membership"] = torch.tensor(np.vstack((families, np.full((3, 4), 0.25))),
                                   dtype=torch.float32, device=device)
    x["maps"] = torch.tensor(np.column_stack((families.T, np.eye(4))),
                             dtype=torch.float32, device=device)
    x["lower"] = [torch.ones((t, t), device=device).tril() for t, _ in data["sizes"]]
    x["lengths"] = [t * count for t, count in data["sizes"]]
    x["zero"] = torch.zeros((1, 17), device=device)
    return x
