"""Rebuild both team memories from strict match prefixes, with fold-local scaling."""

import numpy as np

from ..graphs import decayed_team_history
from ..graphs.preprocessing import MaskedScale
from .form_sources import DAY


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
    fitted = MaskedScale().fit(data)
    center, sd = fitted.mean, fitted.scale
    if not np.isfinite(data).any(axis=0).all() or not np.isfinite(center + sd).all():
        raise ValueError("No complete training history for at least one team-form field.")
    return center, np.where(sd < 1e-8, 1.0, sd)


def fit_scales(d, train, population, *, outer=True):
    """Only observations available strictly before the last training issue set the scale."""
    use = d["admission"] <= d["days"][train].max() * DAY
    prior = d["views"][np.repeat(use, 2)]
    if population == 13 and outer:
        # Match build_team_history's stable order and GraphPreprocessor's
        # column-major MaskedScale reductions, including the 2020 overlap.
        from .form_sources import LEAGUES

        league = np.asarray(LEAGUES)[d["league"][use] - 1]
        order = np.lexsort((d["event"][use], d["season"][use], league, d["kick"][use]))
        rows = (2 * order[:, None] + [1, 0]).ravel()  # side sorts away before home
        fitted = MaskedScale().fit(np.asfortranarray(prior[rows]))
        core = fitted.mean, fitted.scale
    else:
        fitted = MaskedScale().fit(prior)
        core = fitted.mean, fitted.scale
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
    x[np.repeat(d["admission"][:n] > d["days"][ids].max() * DAY, 2)] = 0.0
    center, sd = scales["core"]
    margin = x[:, 0] - x[:, 1]
    values = np.column_stack((np.nan_to_num((x - center) / sd), np.sign(margin),
                              np.sign(margin) * np.sqrt(abs(margin)), np.tile([1.0, -1.0], n),
                              np.isnan(x[:, 2:4])))
    bank, mass = decayed_team_history(d, values)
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
