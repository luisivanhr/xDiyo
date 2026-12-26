"""Cross-fitted corrections. All first-stage probabilities are refitted on CUDA."""

import numpy as np
import torch

from . import form_specialists as specialists
from .form_history import batch_arrays, fit_scales, upload
from .form_network import FormNet, probabilities
from .form_signals import inner_windows, ledger, weekly_evidence
from ..features import lagged_cusum as alarm
from .form_training import fit_start
from .team_form import STARTS


def _shrink(p, flag, m):
    """Keep draw mass fixed. Preserve the original exactly neutral first step."""
    h, d, a = p.unbind(1)
    w = (h / a).log()
    updated = w + (m - 1.0) * w
    shifted = torch.stack(((h + a)*updated.sigmoid(), d, (h + a)*(-updated).sigmoid()), 1)
    return torch.where(((flag == 0) | (m == 1.0))[:, None], p, p + flag[:, None]*(shifted - p))


def fit_multiplier(p, y, flag):
    m = p.new_ones((), requires_grad=True)
    if not bool(((flag != 0) & (y != 1) & (p[:, 0] != p[:, 2])).any()):
        return 1.0
    opt = torch.optim.AdamW([m], lr=0.01, weight_decay=0.001, fused=True)
    for _ in range(110):
        opt.zero_grad(set_to_none=True)
        updated = _shrink(p, flag, m)
        objective = -updated.gather(1, y[:, None]).log().mean() + 0.002*(m - 1.0).square()
        objective.backward()
        opt.step()
        with torch.no_grad():
            m.clamp_(0.0001, 1.0)
    if not torch.isfinite(m):
        raise ArithmeticError("Invalid CUSUM multiplier.")
    return float(m.detach())


def _ordinary(n):
    # Same O/C/Y components as the CUSUM parent. Euro uses J on overlap.
    return "joint" if n == 13 else "fitcus"


def _inner_probabilities(spec, d, n, train, device):
    """Refit each inner prefix. Block 0 initializes histories only."""
    seeds = STARTS[:spec.starts]
    short = spec.key == "blend"
    rows, ordinary, limited = [], [], []
    for j, (earlier, following) in enumerate(inner_windows(d["days"], train, d["release"])):
        scales = fit_scales(d, earlier, n, outer=False)
        fit = upload(batch_arrays(d, earlier, scales, fitting=True), device)
        test = upload(batch_arrays(d, following, scales, fitting=False), device)
        p, x = [], []
        for seed in seeds:
            parent, _ = fit_start(_ordinary(n), n, seed, fit, cuda_graphs=spec.cuda_graphs)
            with torch.no_grad():
                p.append(probabilities(parent, test).cpu().numpy())
            if short and j:
                branch, _ = fit_start("blend", n, seed, fit, cuda_graphs=spec.cuda_graphs)
                with torch.no_grad():
                    x.append(probabilities(branch, test).cpu().numpy())
        rows.append(following)
        ordinary.append(np.stack(p))
        limited.append(np.stack(x if x else p))
        del fit, test
    return np.concatenate(rows), np.concatenate(ordinary, axis=1), np.concatenate(limited, axis=1)


def fit_response(key, d, t, p, short, device):
    """Consume strictly out-of-fold predictions on the training rows only."""
    if np.any(t.part >= 4):
        raise ValueError("Outer test rows are forbidden in correction fitting.")
    y = torch.as_tensor(1 - np.sign(d["goals"][t.ids, 0] - d["goals"][t.ids, 1]),
                        dtype=torch.long, device=device)
    direction = np.sign(p[:, 0] - p[:, 2]).astype(np.int8)
    if key == "fitcus":
        ix, league, _, ll = weekly_evidence(t, direction)
        use = t.part > 0
        parent = torch.as_tensor(p[use], device=device)
        flag = torch.as_tensor(alarm(league, ll)[ix[use]], dtype=torch.float64, device=device)
        return dict(direction=direction, multiplier=fit_multiplier(parent, y[use], flag))
    obs = specialists.observations(d, t, direction)
    state = specialists.fit(obs, t, torch.as_tensor(short, device=device), y)
    return dict(direction=direction, **state)


def predict_response(key, d, t, state, p, ordinary):
    """Earlier test games may update later features, never the fitted parameters."""
    direction = np.r_[state["direction"], np.sign(ordinary[:, 0] - ordinary[:, 2])]
    if key == "fitcus":
        ix, league, _, ll = weekly_evidence(t, direction)
        flag = alarm(league, ll)[ix[t.part == 4]]
        return _shrink(p, torch.as_tensor(flag, device=p.device, dtype=p.dtype), state["multiplier"])
    obs = specialists.observations(d, t, direction)
    return specialists.predict(obs, t.part, p, state)


def fit_corrections(spec, d, n, train, device, outer):
    t = ledger(d, n, train)
    idx, ordinary, limited = _inner_probabilities(spec, d, n, train, device)
    if not np.array_equal(idx, t.ids):
        raise ValueError("Cross-fitted forecasts do not match the chronological ledger.")
    responses = []
    for j, seed in enumerate(STARTS[:spec.starts]):
        state = fit_response(spec.key, d, t, ordinary[j], limited[j], device)
        if spec.key == "blend":
            # Residuals use the original parent's favorite, even when correcting
            # the shorter-memory prediction. Store weights, never future outputs.
            parent, _ = fit_start(_ordinary(n), n, seed, outer, cuda_graphs=spec.cuda_graphs)
            state["reference"] = {k: {name: v.detach().cpu().numpy().copy()
                                      for name, v in m.state_dict().items()} for k, m in parent.items()}
        responses.append(state)
    return responses


def adjust(spec, state, d, t, n, seed, p, x):
    ordinary = p
    if spec.key == "blend":
        models = {}
        for name, saved in state["reference"].items():
            m = FormNet(seed, n, _ordinary(n), name, p.device)
            m.load_state_dict({k: torch.as_tensor(v) for k, v in saved.items()})
            models[name] = m.eval()
        ordinary = probabilities(models, x)
    return predict_response(spec.key, d, t, state, p, ordinary.cpu().numpy())
