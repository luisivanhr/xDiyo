"""Direct and Split AB, including the context, calendar and joint heads.

Imported by the adapter only after the user asks for a fit. Features for each
branch come from the same history, with independent clocks for each family.
"""

import torch
from torch import nn
from torch.nn import functional as F


def _memory(model, x):
    """A mixes fixed half-lives using the club's depth and recent disagreement."""
    v = x["driver"]
    u = v[..., 0] * model.tilt[0] + v[..., 1] * model.tilt[1]
    tilt = (2 * torch.tanh(u * 0.5)).unsqueeze(-1)
    short, long = model.ends[:, 0] + tilt, model.ends[:, 1] - tilt
    gates = torch.stack((short, torch.zeros_like(short), long), -1).softmax(-1)
    weights = gates.transpose(-1, -2).reshape(-1, 4) @ x["membership"].T
    bank = x["bank"]
    weights = weights.view(*bank.shape[:2], 3, 16).transpose(-1, -2)
    mid = bank[..., 1]
    return mid + weights[..., 0] * (bank[..., 0] - mid) + weights[..., 2] * (bank[..., 2] - mid)


def _prefix(x, tau, rho):
    """Factor the exponential kernel into event and query multipliers."""
    rate = torch.stack((tau.reciprocal(), -rho.log2()))
    event = torch.exp2(x["event"] @ rate).float()
    weighted = x["source"] * (event @ x["maps"])
    parts = weighted.split(x["lengths"])
    prefix = [(lower @ v.view(len(lower), -1)).view(-1, 17)
              for lower, v in zip(x["lower"], parts, strict=True)]
    sums = torch.cat([*prefix, x["zero"]]).index_select(0, x["look"])
    return sums, rate


def _boundary(model, x):
    """B learns four half-lives and retention rates. Direct separates support."""
    tau = 180.0 * torch.pow(3.0, model.log_clock.double().tanh())
    rho = 0.5 + 0.375 * model.log_retain.double().tanh()
    sums, rate = _prefix(x, tau, rho)
    if model.direct:
        mass, rate = _prefix(x, tau, torch.full_like(rho, 1.0))
    else:
        mass = sums
    q = torch.exp2(-(x["query"] @ rate)).float()
    total = 5.0 + mass[:, 13:] * q
    coeff = q / total
    if model.direct:
        coeff = (mass[:, 13:] / sums[:, 13:].clamp_min(1.0)) * coeff
    level = sums[:, :13] * (coeff @ x["maps"][:, :13])
    prior = (5.0 / total).mean(1, keepdim=True)
    return torch.cat((level, prior * x["flags"]), 1).view(-1, 2, 16)


def _split(branches, win=None, draw=None):
    a, b = branches
    pair = torch.stack((a[:, 0], a[:, 2]), 1)
    middle = b[:, 1] - torch.logaddexp(b[:, 0], b[:, 2])
    if win is not None:
        pair = pair + torch.stack((0.5 * win, -0.5 * win), -1)
        middle = middle + draw
    ends = pair.log_softmax(1) + F.logsigmoid(-middle).unsqueeze(1)
    return torch.stack((ends[:, 0], F.logsigmoid(middle), ends[:, 1]), 1)


class FormNet(nn.Module):
    """One component. O is the parent, C adds context, Y season, J both."""

    def __init__(self, seed, population, key, component, device):
        super().__init__()
        self.direct = key in ("direct", "lite")
        self.component = component
        width = 2 if self.direct else 12
        # Reproduce the original 13-league initialization even for pooled fits.
        # Never alter the host application's RNG state.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.projection = nn.Linear(16, 12)
            self.entry = nn.Embedding(4, 12, padding_idx=0)
            self.league = nn.Embedding(14, 2, padding_idx=0)
            nn.init.zeros_(self.league.weight)
            nn.init.zeros_(self.entry.weight)
            with torch.no_grad():
                self.projection.weight[:, [11, 12]] = 0
            self.readout = nn.Linear(12, 2, bias=False)
            self.base = nn.Parameter(torch.tensor([0.18, -0.30]))
            self.curve = nn.Parameter(torch.tensor(0.0))
            self.goal_base = nn.Parameter(torch.tensor([1.25, 0.82]))
            self.goal_slope = nn.Parameter(torch.tensor(1.0))
            self.to(device)
            if self.direct:
                # Fold the initial linear projection and readout into two rows.
                with torch.no_grad():
                    r = self.readout.weight
                    w, bias = self.projection.weight, self.projection.bias
                    entry = self.entry.weight
                    self.projection = nn.Linear(16, 2).to(device)
                    self.projection.weight.copy_(r @ w)
                    self.projection.bias.copy_(r @ bias)
                    self.entry = nn.Embedding.from_pretrained(entry @ r.T, freeze=False, padding_idx=0)
                    self.readout = nn.Identity()
        if population != 13:
            self.league = nn.Embedding.from_pretrained(
                self.base.new_zeros(population + 1, 2), freeze=False, padding_idx=0)

        def zeros(*shape):
            return nn.Parameter(self.base.new_zeros(*shape))

        if not self.direct:
            self.ends = zeros(4, 2)
            self.tilt = zeros(2)
        self.signed = zeros(8)
        self.log_clock, self.log_retain = zeros(4), zeros(4)
        self.ratings = zeros(2 * width)
        self.strength = zeros(population + 1, 1)
        self.extra = None if key in ("direct", "core13", "core48") else zeros(width, 12 if population == 13 else 25)
        self.context = zeros(12, 8) if component in ("C", "J") else None
        self.season = zeros(7, 9) if component in ("Y", "J") else None

    def shared_parameters(self):
        """Parameters reached by H/D/A and the auxiliary head, excluding clocks."""
        return [p for p in (self.projection.weight, self.projection.bias, self.entry.weight,
                            getattr(self.readout, "weight", None), self.ratings, self.extra, self.context)
                if p is not None]

    def clocks(self):
        clocks = (self.log_clock, self.log_retain)
        return clocks if self.direct else (self.ends, self.tilt, *clocks)

    def penalty(self, loss, *, short=False):
        loss = loss + 0.001 * (self.league.weight.square().sum() + self.entry.weight.square().sum())
        loss = loss + 0.01 * self.signed.square().sum() + 0.002 * self.strength.square().sum()
        if self.season is not None:
            loss = loss + 0.002 * self.season.square().sum()
        if short:
            center = (self.ends[:2, 0] - self.ends[:2, 1]) / 2
            loss = loss + 0.0002 * (center - 0.5).square().sum()
        return loss

    def _encode(self, x):
        levels = (_boundary(self, x),) if self.direct else (_memory(self, x), _boundary(self, x))
        ratings = x["means"] / (2**0.5) if self.direct else x["means"]
        add = F.linear(ratings, self.ratings.view(-1, 2))
        extra = F.linear(x["extra"], self.extra) if self.extra is not None else None
        states = []
        for i, level in enumerate(levels):
            adjusted = torch.cat((level[:, :, :10] + x["correction"], level[:, :, 10:]), 2)
            state = self.projection(adjusted) + self.entry(x["roles"])
            state = state + add
            if extra is not None:
                state = state + extra
            if i == 0 and self.context is not None:
                state = state + F.linear(x["ctx"], self.context)
            states.append(state)
        return states

    def _decode(self, x, states):
        # Each decoder pass has its own tanh in the reference computation.
        # Sharing the activated tensor would add gradients before applying its
        # derivative and change float32 updates in the season models.
        factors = states if self.direct else [self.readout(torch.tanh(v)) for v in states]
        code = x["comp"]
        k = 1.0 + 0.5 * torch.tanh(2.0 * F.embedding(code, self.strength, padding_idx=0).squeeze(-1))
        branches, rates = [], []
        for value in factors:
            bias = self.league(code) + self.base
            ability = value[:, 0, 0] - value[:, 1, 0]
            pace = value[:, :, 1].sum(1)
            margin = bias[:, 0] + k * ability
            middle = bias[:, 1] + (-0.2) * pace + self.curve * margin.square() / (1 + margin.square())
            d = x["shots"] @ self.signed
            branches.append(torch.stack((margin, middle, -margin), 1)
                            + torch.stack((d, torch.zeros_like(d), -d), 1))
            delta = ability * self.goal_slope
            rates.append(F.softplus(torch.stack((pace + delta, pace - delta), 1) + self.goal_base) + 1e-6)
        return branches, rates

    def forward(self, x):
        pre = self._encode(x)
        branches, rates = self._decode(x, pre)
        if self.direct:
            return branches[0], rates, pre
        logp = _split(branches)
        if self.season is not None:
            v, p = x["race"], self.season
            u = v[:, 0] - v[:, 1]
            z = 0.5 * (v[:, 0] + v[:, 1])
            t = u.abs()
            s = torch.tanh(0.5 * (logp[:, 0] - logp[:, 2]))
            win = (u * p[0] + z * p[1] + t * p[2]).sum(1)
            win = win + s * (z * p[3] + t * p[4]).sum(1)
            draw = (z * p[5] + t * p[6]).sum(1)
            # Keep the score path through the first reading of the season head.
            # The original joint head decodes its adjusted states independently.
            branches, rates = self._decode(x, pre)
            logp = _split(branches, win, draw)
        return logp, rates, pre


def components(key, population):
    if key == "context":
        return "OC"
    if key in ("joint", "j48") or (key == "blend" and population == 13):
        return "OCYJ"
    if key in ("share", "ext", "mask", "cov", "blend", "fitcus"):
        return "OCY"
    return "O"


def combine(parts, context, standing):
    """Use the supported component on each row. Product applies only on overlap."""
    base = parts["O"]
    if "C" not in parts:
        return base
    c = context[:, None]
    a = torch.where(c, parts["C"], base)
    if "Y" not in parts:
        return a
    y = standing[:, None]
    both = parts.get("J")
    if both is None:
        both = parts["C"] * parts["Y"] / base
        both = both / both.sum(1, keepdim=True)
    return torch.where(y, torch.where(c, both, parts["Y"]), a)


def probabilities(models, x):
    parts = {}
    for name, model in models.items():
        z = model(x)[0]
        parts[name] = (z.softmax(1) if model.direct else z.exp()).double()
    p = combine(parts, x["context"], x["standing"])
    return p / p.sum(1, keepdim=True)
