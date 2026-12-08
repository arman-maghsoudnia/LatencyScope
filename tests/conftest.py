# Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
# Laboratory of Sensing and Networking Systems (SENS).
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from latencyscope.frame import sr_opportunities
from latencyscope.params import Params


def random_params(rng: np.random.Generator, duplex: str = "tdd") -> Params:
    """A random, valid configuration (at least one SR opportunity and one PUSCH slot).

    ``duplex`` is "tdd", "fdd" or "mini-slot" (TDD with the mini-slot format).
    """
    if duplex == "mini-slot":
        dl = int(rng.integers(1, 8))
        first = int(rng.integers(dl, 13))
        end = int(rng.integers(first + 1, 15))
        pucch_st = int(rng.integers(first, end))
        return Params(
            duplex="tdd", slot_format="mini-slot", ms_dl_sym=dl, ms_ul_first_sym=first, ms_ul_end_sym=end,
            S=float(rng.choice([0.125, 0.25, 0.5, 1.0])), sr_period=int(rng.choice([1, 2, 4, 5, 8, 10, 20])),
            sr_offset=int(rng.integers(0, 20)), pucch_st_sym=pucch_st, pucch_nof_sym=int(rng.integers(1, end - pucch_st + 1)),
            pdcch_st_sym=0, pdcch_nof_sym=int(rng.integers(1, min(3, dl) + 1)), k2=int(rng.integers(1, 9)),
            a_1=int(rng.integers(0, 9)), p_1=float(rng.uniform(0, 1.2)), l_2=float(rng.uniform(0, 1.5)),
            l_2_prime=float(rng.uniform(0, 1.5)), g_I=512, bi_ul=int(rng.integers(300, 9000)),
            bi_dl=int(rng.integers(300, 9000)),
        )
    while True:
        T = int(rng.choice([2, 3, 4, 5, 8, 10, 20]))
        d = int(rng.integers(0, T))
        no_mixed = bool(rng.integers(0, 2))
        sr_period = int(rng.choice([1, 2, 4, 5, 8, 10, 20, 40]))
        sr_offset = int(rng.integers(0, max(T, sr_period)))
        pucch_st = int(rng.integers(0, 14))
        p = Params(
            duplex=duplex, S=float(rng.choice([0.25, 0.5, 1.0])), T=T, d=d, no_mixed_slot=no_mixed,
            sr_period=sr_period, sr_offset=sr_offset, pucch_st_sym=pucch_st,
            pucch_nof_sym=int(rng.integers(1, 15 - pucch_st)), pdcch_nof_sym=int(rng.integers(1, 4)),
            k2=int(rng.integers(1, 9)), a_1=int(rng.integers(0, 9)), p_1=float(rng.uniform(0, 1.2)),
            l_2=float(rng.uniform(0, 1.5)), l_2_prime=float(rng.uniform(0, 1.5)), g_I=512, bi_ul=int(rng.integers(300, 9000)),
            bi_dl=int(rng.integers(300, 9000)),
        )
        if duplex == "fdd":
            return p
        if sr_opportunities(T, d, sr_offset, sr_period) and p.ul_slots_per_period >= 1:
            return p


@pytest.fixture
def rng():
    return np.random.default_rng(12345)
