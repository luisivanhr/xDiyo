"""CUDA fitting rules for the historical team-form models."""

from copy import deepcopy
from functools import cache
from math import fsum, sqrt

import torch
from torch.nn import functional as F

from .form_network import FormNet, components


def _poisson(rates, goals):
    return sum((v - goals * v.log()).sum(1).mean() for v in rates) / len(rates)


def _share(rates, goals):
    def branch(rate):
        total = rate.sum(1)
        return -(goals * (rate.log() - total.log()[:, None])).sum(1).mean()
    return (branch(rates[0]) + branch(rates[1])) / 2


def _covariance(pre):
    def branch(u):
        x = u.double().flatten(0, 1)
        v = x - x.mean(0)
        sd = (v.square().mean(0) + 1e-6).sqrt()
        short = (0.1 - sd).relu().square().mean()
        corr = (v / sd).T @ (v / sd) / len(x)
        off = corr - torch.diag_embed(corr.diagonal())
        return short + off.square().sum() / (len(sd) * (len(sd) - 1))
    return sum(branch(v.tanh()) for v in pre) / 2


def _grad2(loss, shared):
    grads = torch.autograd.grad(loss, shared, retain_graph=True, allow_unused=True)
    return torch.stack([g.detach().double().square().sum() for g in grads if g is not None]).sum()


def _separate_gradients(primary, auxiliary, params, weights):
    """Scale each auxiliary gradient after differentiating the two losses."""
    main = torch.autograd.grad(primary, params, retain_graph=True, allow_unused=True)
    aux = torch.autograd.grad(auxiliary, params, allow_unused=True)
    for p, h, q, weight in zip(params, main, aux, weights, strict=True):
        extra = None if q is None or weight is None else q * weight
        p.grad = h if extra is None else extra if h is None else h + extra


def _backward(model, x, *, share=None, cov=None, short=False, probe=None, measure_only=False):
    model.zero_grad(set_to_none=True)
    logits, rates, pre = model(x)
    h = (F.cross_entropy if model.direct else F.nll_loss)(logits, x["y"])
    q = _poisson(rates, x["goals"]) if share is None else _share(rates, x["goals"])
    if probe is not None:
        shared = model.shared_parameters()
        pair = (q, _share(rates, x["goals"])) if share is None else (h, _covariance(pre))
        probe.append(torch.stack([_grad2(loss, shared) for loss in pair]))
        if measure_only:
            return
    if share is None and not short:
        total = model.penalty(0.1 * q + h)
        total.backward()
    else:
        primary = model.penalty(h, short=short)
        if cov is not None:
            primary = primary + cov * _covariance(pre)
        blocked = {id(v) for v in model.clocks()} if short else set()
        params = tuple(model.parameters())
        multiplier = 0.1 if short else share
        _separate_gradients(primary, q, params,
                            [None if id(p) in blocked else multiplier for p in params])
        total = primary.detach() + multiplier * q.detach()
    return total.detach()


def _calibrate(template, x, share=None):
    """Match shared-gradient RMS at steps 0, 5 and 20, using the training prefix only."""
    model = deepcopy(template)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.001)
    probe = []
    for j in range(21):
        _backward(model, x, share=share, probe=probe if j in (0, 5, 20) else None, measure_only=j == 20)
        if j < 20:
            opt.step()
    a, b = torch.stack(probe).T.cpu().tolist()
    if not fsum(a) > 0 or not fsum(b) > 0:
        raise ArithmeticError("Degenerate gradient scale in team-form calibration.")
    coefficient = 0.1 * sqrt(fsum(a)) / sqrt(fsum(b))
    return coefficient if share is None else min(coefficient, 10.0)


@cache
def _capture_stream(device):
    # The adapter serializes CUDA sessions. Reuse the stream's BLAS workspace
    # across folds, while each fit creates its own graph and model buffers.
    return torch.cuda.Stream(device=device)


def _trajectory(backward, optimizer, device, cuda_graphs):
    """The batch stays fixed. Capture only forward and backward, never an AdamW update."""
    if not cuda_graphs:
        losses = []
        for _ in range(110):
            losses.append(backward())
            optimizer.step()
        return torch.stack(losses)
    stream = _capture_stream(device)
    current = torch.cuda.current_stream(device)
    stream.wait_stream(current)
    try:
        with torch.cuda.stream(stream):
            losses = []
            for _ in range(5):
                losses.append(backward())
                optimizer.step()
            graph = torch.cuda.CUDAGraph()
            # Backward assigns fresh gradient buffers during capture. Their
            # addresses must stay fixed for every replay, including step six.
            with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
                loss = backward()
            for _ in range(105):
                graph.replay()
                losses.append(loss.clone())
                optimizer.step()
            return torch.stack(losses)
    finally:
        current.wait_stream(stream)


def fit_component(key, n, seed, name, x, *, cuda_graphs=True):
    model = FormNet(seed, n, key, name, x["y"].device)
    uses_share = key in ("share", "ext", "mask", "cov")
    share = _calibrate(model, x) if uses_share else None
    cov = _calibrate(model, x, share) if key == "cov" else None
    opt = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.001)
    losses = _trajectory(lambda: _backward(model, x, share=share, cov=cov, short=key == "blend"),
                         opt, x["y"].device, cuda_graphs)
    if not torch.isfinite(losses).all():
        raise ArithmeticError("Non-finite loss during team-form training.")
    return model, dict(share=share, covariance=cov, first=float(losses[0]), last=float(losses[-1]),
                       parameters=sum(p.numel() for p in model.parameters()))


def continue_fit(models, info, x, rows, *, positive_mask):
    """Reset AdamW for 30 steps, keeping each original component's share scale."""
    params = [p for m in models.values() for p in m.parameters()]
    weights = [info[k]["share"] for k, m in models.items() for _ in m.parameters()]
    opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0.001, foreach=False, fused=False)
    lab, goals = x["y"][rows], x["goals"][rows]
    c, y = x["context"], x["standing"]
    masks = torch.stack((c == y, c, y), 1).double()[rows]
    for _ in range(30):
        opt.zero_grad(set_to_none=True)
        bases, regs, auxiliary = [], [], []
        for model in models.values():
            z, rates, _ = model(x)
            p = z.exp().double()
            bases.append(p / p.sum(1, keepdim=True))
            q = _share([rate.index_select(0, rows) for rate in rates], goals)
            auxiliary.append(q)
            regs.append(model.penalty(q.new_zeros(())))
        if positive_mask:
            loss = torch.stack([-u.index_select(0, rows).gather(1, lab[:, None]).squeeze(1).log()
                                for u in bases], dim=1)
            main = (loss * masks).sum(1).mean()
        else:
            o, a, b = bases
            mixed = torch.where(c[:, None], torch.where(y[:, None], a*b/o, a),
                                torch.where(y[:, None], b, o))
            mixed = mixed / mixed.sum(1, keepdim=True)
            main = -mixed.index_select(0, rows).gather(1, lab[:, None]).log().mean()
        _separate_gradients(main + sum(regs), sum(auxiliary), params, weights)
        opt.step()
    if not torch.isfinite(main):
        raise ArithmeticError("Non-finite continuation loss.")


def fit_start(key, n, seed, x, keep=None, *, cuda_graphs=True):
    models, info = {}, {}
    for name in components(key, n):
        models[name], info[name] = fit_component(key, n, seed, name, x, cuda_graphs=cuda_graphs)
    if key in ("ext", "mask"):
        rows = torch.as_tensor(keep, dtype=torch.long, device=x["y"].device)
        continue_fit(models, info, x, rows, positive_mask=key == "mask")
    return models, info
