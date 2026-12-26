"""Lagged regime flags from a stream of log likelihood ratios."""

import numpy as np


def lagged_cusum(league, evidence, threshold=8.0):
    """Return the state before each observation, in grouped chronological order.

    Evidence is a signed log likelihood ratio for switching on vs off. Each
    contiguous league block starts off. A nonfinite value supplies no evidence.
    The crossing affects the next row, so send one observation per closed bin.
    """
    league = np.asarray(league)
    evidence = np.asarray(evidence, dtype=float)
    if league.shape != evidence.shape or league.ndim != 1:
        raise ValueError("Expected aligned league and evidence vectors")
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("Expected a positive CUSUM threshold")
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
