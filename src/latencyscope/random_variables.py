# Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
# Laboratory of Sensing and Networking Systems (SENS).
# SPDX-License-Identifier: Apache-2.0

"""Sampling of the nondeterministic model inputs (Section 4.2)."""

from __future__ import annotations

from typing import Optional

import numpy as np

from .params import Params


def _lognormal(rng: np.random.Generator, median: float, sigma: float, n: int) -> np.ndarray:
    if median <= 0:
        return np.zeros(n)
    return rng.lognormal(mean=np.log(median), sigma=sigma, size=n)


def sample_l_1(p: Params, n: int, rng: np.random.Generator) -> np.ndarray:
    """UE preparation time before the SR can be sent."""
    return rng.normal(loc=p.l_1_mean, scale=p.l_1_std, size=n)


def sample_p_4(p: Params, n: int, rng: np.random.Generator) -> np.ndarray:
    """gNB processing of received UL data, from L1 up to SDAP."""
    return _lognormal(rng, p.p_4_mean, p.p_4_std, n) + p.p_4_loc


def sample_p_5(p: Params, n: int, rng: np.random.Generator) -> np.ndarray:
    """gNB processing of DL data, from SDAP down to RLC."""
    return _lognormal(rng, p.p_5_mean, p.p_5_std, n)


def sample_l_3(p: Params, n: int, rng: np.random.Generator) -> np.ndarray:
    """UE processing of received DL data, from PHY up to the application."""
    return _lognormal(rng, p.l_3_mean, p.l_3_std, n) + p.l_3_loc


def sample_wired_delay(p: Params, n: int, rng: np.random.Generator) -> np.ndarray:
    """Delay outside the RAN (core network and Internet), approximated as Gaussian."""
    if p.wired_delay_mean == 0 and p.wired_delay_std == 0:
        return np.zeros(n)
    return rng.normal(loc=p.wired_delay_mean, scale=p.wired_delay_std, size=n)


def get_rng(seed: Optional[int] = None, rng: Optional[np.random.Generator] = None) -> np.random.Generator:
    if rng is not None:
        return rng
    return np.random.default_rng(seed)
