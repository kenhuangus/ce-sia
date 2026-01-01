"""
Security utilities for CE-SIA: Byzantine-resistant aggregation.
"""

from __future__ import annotations

import statistics
from typing import List, Tuple

import numpy as np


def weighted_median(values: List[float], weights: List[float]) -> float:
    if len(values) == 0 or len(values) != len(weights):
        raise ValueError("values and weights must be same non-zero length.")
    pairs = sorted(zip(values, weights), key=lambda x: x[0])
    total = float(sum(max(0.0, w) for _, w in pairs))
    if total <= 0.0:
        # fall back to plain median
        return float(statistics.median(values))
    cum = 0.0
    for v, w in pairs:
        cum += max(0.0, w)
        if cum >= 0.5 * total:
            return float(v)
    return float(pairs[-1][0])
