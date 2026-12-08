# Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
# Laboratory of Sensing and Networking Systems (SENS).
# SPDX-License-Identifier: Apache-2.0

"""Learned input distributions (Section 4.2, "Learned distribution").

When a random variable cannot be measured directly (e.g., the processing time
inside a closed UE modem), its distribution parameters are learned from
latency measurements: for every candidate value on a grid, the model
computes the latency distribution of the measured traffic, and the
candidate with the smallest Wasserstein distance to the measurement wins.
"""

from __future__ import annotations

import itertools
from typing import Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np
from scipy.stats import wasserstein_distance

from .params import Params


def grid_search(
    base: Mapping,
    grid: Mapping[str, Sequence],
    compute_latency: Callable[[Params, int], np.ndarray],
    measured: np.ndarray,
    seed: int = 0,
) -> Tuple[Dict, float, List[Tuple[Dict, float]]]:
    """Search ``grid`` (YAML key -> candidate values) around the parameters ``base``.

    ``compute_latency(params, seed)`` returns the model latencies for one candidate;
    the same seed is used for every candidate (common random numbers).
    Returns the best parameter values, their distance and all evaluated
    candidates.
    """
    measured = np.asarray(measured, dtype=float)
    keys = list(grid)
    results = []
    for values in itertools.product(*(grid[k] for k in keys)):
        cand = dict(zip(keys, values))
        p = Params.from_dict({**base, **cand})
        latencies = compute_latency(p, seed)
        dist = float(wasserstein_distance(latencies[np.isfinite(latencies)], measured))
        results.append((cand, dist))
    best, best_dist = min(results, key=lambda x: x[1])
    return best, best_dist, results


def frange(start: float, stop: float, step: float) -> List[float]:
    """Inclusive range of floats, rounded to avoid accumulation error."""
    n = int(np.floor((stop - start) / step + 1e-9)) + 1
    return [round(start + i * step, 10) for i in range(max(n, 0))]
