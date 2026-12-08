# Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
# Laboratory of Sensing and Networking Systems (SENS).
# SPDX-License-Identifier: Apache-2.0

"""Uplink latency for packets processed independently of each other.

TDD, grant-based access (Section 4.1 and Appendix E.1):
    total = w_1 + w_3 + w_5 + w_6 + w_7 for packets that fit in the initial
    grant g_I and, for larger packets, the BSR round w'_3 + w'_5 + w'_6 and
    the remaining TDD periods. When the grant for the SR arrives after the
    next SR opportunity, the UE sends an SR at every opportunity until the
    grant arrives, and each SR brings an initial grant (Appendix E.2).

FDD and the TDD mini-slot format, grant-based access (Appendices E.6, E.7):
every slot carries both DL and UL.

Grant-free access (Appendix E.4): the UE transmits in preconfigured UL slots
whose offset and periodicity are given by ``sr_offset`` and ``sr_period``.

Every function is vectorized over packets. A packet is described by its
arrival time o_1 (ms, relative to the gNB time reference) and size (bytes).
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .frame import next_dl_slot, next_sr_slot, next_ul_data_slot, sr_set
from .params import Params


def _as_array(x, n: int) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim == 0:
        a = np.full(n, float(a))
    if a.shape != (n,):
        raise ValueError(f"expected {n} values, got shape {a.shape}")
    return a


def grant_based(p: Params, o_1, sizes, l_1, p_4) -> Dict[str, np.ndarray]:
    """UL latency with grant-based access (TDD, TDD mini-slot or FDD).

    ``l_1`` and ``p_4`` are the per-packet samples of the UE preparation time
    and the gNB processing time. Returns every latency component and
    ``total``. Components that do not apply to a packet are zero.
    """
    o_1 = np.asarray(o_1, dtype=float)
    n = o_1.shape[0]
    sizes = _as_array(sizes, n)
    l_1 = _as_array(l_1, n)
    w_7 = _as_array(p_4, n)
    S = p.S

    # w_1: wait for the first SR opportunity.
    A = sr_set(p)
    n_sr = next_sr_slot(o_1 + l_1, p, A)
    w_1 = n_sr * S - o_1

    # w_3: SR slot start -> start of the DL slot carrying the grant.
    n_grant = next_dl_slot(n_sr + math.ceil((p.w_2 + p.p_1) / S) + p.a_1 + 1, p)
    w_3 = (n_grant - n_sr) * S

    # w_5: grant slot start -> start of the UL slot carrying the data.
    n_data = next_ul_data_slot(n_grant + p.k2_initial, p)
    w_5 = (n_data - n_grant) * S

    # Size-2 packets: BSR, new grant and the remaining transmissions.
    remaining = sizes - p.g_I
    large = remaining > 0

    # w_6: transmission of the data in the initial grant. In the mini-slot format the
    # data ends with the UL symbols; a BSR sent with it is processed after the slot.
    w_6 = np.where(large, S, p.ul_data_end)
    w_3p = np.zeros(n)
    w_5p = np.zeros(n)
    w_6p = np.zeros(n)
    w_rest = np.zeros(n)
    if np.any(large):
        n_end = n_data + 1  # the BSR is processed after the data slot
        n_grant2 = next_dl_slot(n_end + math.ceil(p.p_1 / S) + p.a_1 + 1, p)            # w'_3
        n_data2 = next_ul_data_slot(n_grant2 + p.k2_bsr, p)                              # w'_5
        if p.every_slot_dl_and_ul:
            # FDD and mini-slot: every slot after the new grant carries Bi_UL bytes.
            n_slots = np.ceil(np.maximum(remaining, 0) / p.bi_ul)
            w_6p_all = (n_slots - 1) * S + p.ul_data_end
            w_rest_all = np.zeros(n)
        else:
            # TDD: N_UL,slots slots in the first period, then whole periods.
            U = p.ul_slots_per_period
            first = np.minimum(np.ceil(np.maximum(remaining, 0) / p.bi_ul), U)
            w_6p_all = first * S
            left = remaining - first * p.bi_ul
            full = np.floor(np.maximum(left, 0) / (U * p.bi_ul))
            rest = left - full * U * p.bi_ul
            w_rest_all = np.where(
                left > 0,
                full * p.T * S + np.where(rest > 0, (p.T - U) * S + np.ceil(np.maximum(rest, 0) / p.bi_ul) * S, 0.0),
                0.0,
            )
        w_3p = np.where(large, (n_grant2 - n_end) * S, 0.0)
        w_5p = np.where(large, (n_data2 - n_grant2) * S, 0.0)
        w_6p = np.where(large, w_6p_all, 0.0)
        w_rest = np.where(large, w_rest_all, 0.0)

        if not p.every_slot_dl_and_ul:
            # Appendix E.2: the next SR opportunity comes before the grant, so the UE
            # sends more SRs, and each of them brings an initial grant.
            repeated = large & (next_sr_slot(n_sr * S, p, A) < n_grant)
            for i in np.flatnonzero(repeated):
                done = _repeated_sr_completion(p, A, int(n_sr[i]), int(n_grant[i]), int(n_data[i]),
                                               int(n_grant2[i]), int(n_data2[i]), int(sizes[i]))
                if done < n_data2[i]:
                    # sent before the transmission granted after the BSR
                    w_3p[i] = w_5p[i] = w_6p[i] = 0.0
                    w_rest[i] = (done + 1 - n_end[i]) * S
                else:
                    w_6p[i] = (done + 1 - n_data2[i]) * S
                    w_rest[i] = 0.0

    total = w_1 + w_3 + w_5 + w_6 + w_3p + w_5p + w_6p + w_rest + w_7
    return {
        "o_1": o_1,
        "w_1": w_1,
        "w_2": np.full(n, p.w_2),
        "w_3": w_3,
        "w_4": np.full(n, p.w_4),
        "w_5": w_5,
        "w_6": w_6,
        "w_3_prime": w_3p,
        "w_5_prime": w_5p,
        "w_6_prime": w_6p,
        "w_rest": w_rest,
        "w_7": w_7,
        "total": total,
    }


def _big_grant_slots(p: Params, n_data2: int, reported: int) -> List[int]:
    """UL slots granted after a BSR that reports ``reported`` bytes (TDD, Appendix E.1)."""
    U = p.ul_slots_per_period
    k = min(math.ceil(reported / p.bi_ul), U)
    slots = list(range(n_data2, n_data2 + k))
    reported -= k * p.bi_ul
    end = n_data2 + k
    while reported > 0:
        start = end + (p.T - U)
        k = min(math.ceil(reported / p.bi_ul), U)
        slots.extend(range(start, start + k))
        reported -= k * p.bi_ul
        end = start + k
    return slots


def _repeated_sr_completion(p: Params, A: Sequence[int], n_sr: int, n_grant: int, n_data: int,
                            n_grant2: int, n_data2: int, size: int) -> int:
    """Slot in which the last byte of a packet is sent when the UE repeats the SR (Appendix E.2).

    The UE sends an SR at every opportunity before the grant for its first SR
    arrives; each SR is answered with an initial grant of g_I bytes. The BSR
    sent with the first initial grant brings the larger grant (Appendix E.1).
    The packet is sent in the earliest granted slots.
    """
    S = p.S
    sr_to_mac = math.ceil((p.w_2 + p.p_1) / S)
    grants: List[Tuple[int, int]] = [(n_data, p.g_I)]
    n = n_sr
    while True:
        n = int(next_sr_slot(np.array(n * S), p, A))
        if n >= n_grant:
            break
        g = int(next_dl_slot(np.array(n + sr_to_mac + p.a_1 + 1), p))
        grants.append((int(next_ul_data_slot(np.array(g + p.k2_initial), p)), p.g_I))
    grants.extend((slot, p.bi_ul) for slot in _big_grant_slots(p, n_data2, size - p.g_I))
    grants.sort(key=lambda g: g[0])
    sent = 0
    for slot, nbytes in grants:
        sent += nbytes
        if sent >= size:
            return slot
    raise RuntimeError("granted bytes do not cover the packet")  # pragma: no cover


def grant_free(p: Params, o_1, sizes, l_1, p_4) -> Dict[str, np.ndarray]:
    """UL latency with grant-free access (Appendix E.4).

    The first transmission takes w_1 + w_6 + w_7. If the packet does not fit
    in one preconfigured slot (Bi_UL bytes), the UE uses the following
    preconfigured slots until the packet is sent.
    """
    o_1 = np.asarray(o_1, dtype=float)
    n = o_1.shape[0]
    sizes = _as_array(sizes, n)
    l_1 = _as_array(l_1, n)
    w_7 = _as_array(p_4, n)
    S = p.S
    A = sr_set(p)

    n_tx = next_sr_slot(o_1 + l_1, p, A)
    w_1 = n_tx * S - o_1
    extra = np.ceil(np.maximum(sizes - p.bi_ul, 0) / p.bi_ul).astype(int)
    last = n_tx.copy()
    for j in range(int(extra.max()) if n else 0):
        pending = extra > j
        last[pending] = next_sr_slot(last[pending] * S, p, A)
    w_6 = np.full(n, p.ul_data_end)
    total = last * S + p.ul_data_end - o_1 + w_7
    return {"o_1": o_1, "w_1": w_1, "w_6": w_6, "w_7": w_7, "total": total}
