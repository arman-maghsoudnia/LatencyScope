# Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
# Laboratory of Sensing and Networking Systems (SENS).
# SPDX-License-Identifier: Apache-2.0

"""Uplink latency under multi-UE contention with round-robin scheduling (Appendix E.8).

1. Every UE is first modeled on its own (no contention). This gives, for each
   packet, its baseline latency, the time it waits before its data
   transmission starts, and the window in which it is transmitted.
2. Resource sharing. While a packet is transmitted, every other UE that
   transmits at the same time takes a share of the UL resources: a segment
   of length L shared with k other UEs adds k * L. The sum over the
   packet's window is rounded to the nearest whole TDD period (T * S),
   since UL slots come once per period. This gives the stretched latency.
3. Missed turns. With N UEs and U UL slots per period, a UE that keeps
   contending misses its turn in N - U out of N periods. For each packet,
   t is the time during which its stretched window [start, start +
   stretched latency] overlaps the stretched window of another UE (rounded
   to whole periods), minus the time the packet waits before its
   transmission. The packet misses x = t / (N * T * S) turns: floor(x)
   whole turns, plus one more with probability x - floor(x). Each missed
   turn adds (N - U) * T * S.

Final latency = stretched latency + missed-turn delay. The model is defined
for the TDD common slot format.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

import numpy as np

from .params import Params


def transmission_windows(o_1: np.ndarray, components: dict) -> np.ndarray:
    """Start and end of the data transmission of each packet, shape (n, 2).

    ``components`` is the output of :func:`latencyscope.uplink.grant_based`.
    The window covers the transmissions that need dedicated UL resources:
    for a packet larger than the initial grant, from the start of the
    transmission granted after the BSR to the end of its last slot. A packet
    that fits in the initial grant uses part of a single slot and has an
    empty window.
    """
    o_1 = np.asarray(o_1, dtype=float)
    end = o_1 + components.get("total_ran", components["total"]) - components["w_7"]
    start = (o_1 + components["w_1"] + components["w_3"] + components["w_5"] + components["w_6"]
             + components["w_3_prime"] + components["w_5_prime"])
    return np.stack([np.minimum(start, end), end], axis=1)


def _round_to_periods(x: float, period: float) -> float:
    """Nearest multiple of ``period`` (halves round down)."""
    return math.ceil(x / period - 0.5) * period


def _covered(a: float, b: float, others: np.ndarray) -> float:
    """Length of [a, b] covered by at least one interval of ``others`` (m, 2)."""
    lo = np.maximum(others[:, 0], a)
    hi = np.minimum(others[:, 1], b)
    keep = hi > lo
    if not np.any(keep):
        return 0.0
    iv = np.stack([lo[keep], hi[keep]], axis=1)
    iv = iv[np.argsort(iv[:, 0], kind="stable")]
    total, cur_a, cur_b = 0.0, iv[0, 0], iv[0, 1]
    for s, e in iv[1:]:
        if s <= cur_b:
            cur_b = max(cur_b, e)
        else:
            total += cur_b - cur_a
            cur_a, cur_b = s, e
    return total + (cur_b - cur_a)


def round_robin(p: Params, baselines: Sequence[np.ndarray], windows: Sequence[np.ndarray],
                waits: Sequence[np.ndarray], rng: Optional[np.random.Generator] = None) -> List[np.ndarray]:
    """Latency of every packet of every UE under round-robin contention.

    ``baselines[u]`` holds the single-UE latencies of UE u (without the wired
    delay), ``windows[u]`` its transmission windows (see
    :func:`transmission_windows`) and ``waits[u]`` the time each packet waits
    before its transmission starts. Packets of the same UE do not contend with
    each other.
    """
    if not (len(baselines) == len(windows) == len(waits)):
        raise ValueError("one baseline, window and wait array per UE are needed")
    if p.every_slot_dl_and_ul:
        raise ValueError("the contention model is defined for the TDD common slot format")
    rng = rng if rng is not None else np.random.default_rng()
    period = p.T * p.S
    n_ue = len(baselines)
    U = p.ul_slots_per_period
    base = [np.asarray(b, dtype=float) for b in baselines]
    win = [np.asarray(w, dtype=float).reshape(-1, 2) for w in windows]
    wait = [np.asarray(w, dtype=float) for w in waits]
    empty = np.zeros((0, 2))

    def others_of(ws, u):
        rest = [ws[v] for v in range(n_ue) if v != u]
        return np.concatenate(rest) if rest else empty

    # Resource sharing: overlap with every packet of the other UEs, rounded to whole periods.
    stretched = []
    for u in range(n_ue):
        others = others_of(win, u)
        s = base[u].copy()
        if others.size:
            for i, (a, b) in enumerate(win[u]):
                shared = np.clip(np.minimum(others[:, 1], b) - np.maximum(others[:, 0], a), 0.0, None).sum()
                s[i] += _round_to_periods(float(shared), period)
        stretched.append(s)

    # Missed turns, from the overlap of the stretched windows.
    new_win = [np.stack([win[u][:, 0], win[u][:, 0] + stretched[u]], axis=1) for u in range(n_ue)]
    out = []
    for u in range(n_ue):
        others = others_of(new_win, u)
        final = stretched[u].copy()
        for i, (a, b) in enumerate(new_win[u]):
            overlap = _round_to_periods(_covered(a, b, others), period) if others.size else 0.0
            x = (overlap - wait[u][i]) / (n_ue * period)
            turns = math.floor(x)
            if rng.random() < x - turns:
                turns += 1
            if n_ue > U:
                final[i] += max(0.0, turns * (n_ue - U) * period)
        out.append(final)
    return out
