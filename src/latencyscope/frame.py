# Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
# Laboratory of Sensing and Networking Systems (SENS).
# SPDX-License-Identifier: Apache-2.0

"""Frame-structure helpers: SR opportunities and slot arithmetic.

Slot indices are counted from the gNB time reference (slot 0 starts at
time 0 and is the first slot of a TDD period). Within a TDD period of T slots,
slots 0..d-1 are DL, slot d is the mixed slot, and slots d+1..T-1 are UL.
"""

from __future__ import annotations

import math
from typing import List, Sequence

import numpy as np

from .params import Params


def sr_opportunities(T: int, d: int, sr_offset: int, sr_period: int) -> List[int]:
    """Set A of Section 4.1.

    Returns the k in {1, ..., T} for which slot SR_O + k * SR_P falls in an UL
    slot {d+1, ..., T-1} of the TDD period. Proposition 1 gives this set in closed
    form; it is enumerated here because T is small.
    """
    return [k for k in range(1, T + 1) if (sr_offset + k * sr_period) % T > d]


def sr_opportunities_closed_form(T: int, d: int, sr_offset: int, sr_period: int) -> List[int]:
    """Set A in closed form (Proposition 1), using Euler's theorem.

    With n = gcd(SR_P, T) and m = T / n, the SR lands in UL slot
    y = SR_O + n * j for every integer j in [L, U], where
    L = ceil((d + 1 - SR_O) / n) and U = floor((T - 1 - SR_O) / n); the set of
    such j is empty only when L > U. Each j gives the n solutions
    x = (j * (SR_P / n)^(phi(m) - 1) mod m) + m * i, i = 0, ..., n - 1, of
    SR_O + x * SR_P = y (mod T). A solution x = 0 is the same slot as x = T.
    """
    n = math.gcd(sr_period, T)
    m = T // n
    lo = math.ceil((d + 1 - sr_offset) / n)
    hi = math.floor((T - 1 - sr_offset) / n)
    inverse = pow(sr_period // n, _totient(m) - 1, m) if m > 1 else 0
    out = set()
    for j in range(lo, hi + 1):
        for i in range(n):
            x = (j * inverse) % m + m * i
            out.add(x if x != 0 else T)
    return sorted(out)


def _totient(m: int) -> int:
    return sum(1 for k in range(1, m + 1) if math.gcd(k, m) == 1)


def sr_set(p: Params) -> List[int]:
    """Set A for the configuration ``p``. In FDD and in the mini-slot format every slot is an UL slot."""
    if p.every_slot_dl_and_ul:
        return [1]
    return sr_opportunities(p.T, p.d, p.sr_offset, p.sr_period)


def _cycle(p: Params) -> int:
    return p.sr_period if p.every_slot_dl_and_ul else p.T * p.sr_period


def next_sr_slot(t_ready: np.ndarray, p: Params, A: Sequence[int]) -> np.ndarray:
    """Index of the first SR opportunity after the UE becomes ready (w_1, Section 4.1).

    ``t_ready`` is the time at which the UE is ready to send the SR
    (o_1 + l_1). An SR opportunity in the slot in which the UE becomes ready
    is missed; the SR goes in the next opportunity.
    """
    if len(A) == 0:
        raise ValueError("no SR opportunity falls in an UL slot (set A is empty)")
    T = 1 if p.every_slot_dl_and_ul else p.T
    cycle = _cycle(p)
    ready = np.floor(np.asarray(t_ready, dtype=float) / p.S) - p.sr_offset   # SR_ready
    q = np.floor(ready / cycle)                                              # q and r
    r = ready - q * cycle
    A_arr = np.asarray(A, dtype=float)
    idx = np.searchsorted(A_arr, r / p.sr_period, side="right")
    k = np.where(idx < len(A_arr), A_arr[np.minimum(idx, len(A_arr) - 1)], A_arr[0] + T)
    return p.sr_offset + k * p.sr_period + q * cycle


def next_dl_slot(n: np.ndarray, p: Params) -> np.ndarray:
    """Earliest slot >= n that can carry PDCCH/PDSCH (a DL or the mixed slot)."""
    if p.every_slot_dl_and_ul:
        return n
    re = np.mod(n, p.T)
    return n + np.where(re <= p.d, 0, p.T - re)


def next_ul_data_slot(n: np.ndarray, p: Params) -> np.ndarray:
    """Earliest slot >= n that can carry PUSCH."""
    if p.every_slot_dl_and_ul:
        return n
    if p.ul_slots_per_period < 1:
        raise ValueError("the TDD pattern has no slot that can carry PUSCH")
    re = np.mod(n, p.T)
    u0 = p.first_ul_data_slot
    return n + np.where(re >= u0, 0, u0 - re)
