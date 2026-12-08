# Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
# Laboratory of Sensing and Networking Systems (SENS).
# SPDX-License-Identifier: Apache-2.0

"""Slot-by-slot reference implementations written directly from the paper's
pseudocode. They search slots one at a time instead of using modular
arithmetic and do not use the package's helpers, so they are independent of
the vectorized implementation."""

import math

from latencyscope.params import Params


def every_slot(p: Params) -> bool:
    return p.duplex == "fdd" or p.slot_format == "mini-slot"


def next_sr_slot(p: Params, t_ready: float) -> int:
    n = math.floor(t_ready / p.S) + 1          # an SR opportunity in the ready slot is missed
    while True:
        in_period = (n - p.sr_offset) % p.sr_period == 0
        ul = True if every_slot(p) else n % p.T > p.d
        if in_period and ul:
            return n
        n += 1


def first_dl_slot_from(p: Params, n: int) -> int:
    while not every_slot(p) and n % p.T > p.d:
        n += 1
    return n


def first_ul_data_slot_from(p: Params, n: int) -> int:
    while not every_slot(p) and n % p.T < (p.d + 1 if p.no_mixed_slot else p.d):
        n += 1
    return n


def k2(p: Params, l_2: float) -> int:
    """Smallest K2 >= the configured one that leaves the UE l_2 after the PDCCH."""
    pdcch_end = (p.pdcch_st_sym + p.pdcch_nof_sym) / 14 * p.S
    k = p.k2
    while k * p.S < pdcch_end + l_2:
        k += 1
    return k


def ul_end(p: Params) -> float:
    """End of the UL data within its slot."""
    return p.ms_ul_end_sym / 14 * p.S if p.slot_format == "mini-slot" else p.S


def ul_grant_based(p: Params, o_1: float, size: int, l_1: float, p_4: float) -> float:
    """Section 4.1 for packets that fit in the initial grant; Appendix E.1 (TDD),
    E.2 (repeated SRs), E.6 (mini-slot) or E.7 (FDD) for larger packets."""
    S = p.S
    pucch_end = (p.pucch_st_sym + p.pucch_nof_sym) / 14 * S
    sr_to_mac = math.ceil((pucch_end + p.p_1) / S)
    n_sr = next_sr_slot(p, o_1 + l_1)
    n_grant = first_dl_slot_from(p, n_sr + sr_to_mac + p.a_1 + 1)
    n_data = first_ul_data_slot_from(p, n_grant + k2(p, p.l_2))
    remaining = size - p.g_I
    if remaining <= 0:
        return n_data * S + ul_end(p) + p_4 - o_1
    n_end = n_data + 1                                      # the BSR is processed after the slot
    n_grant2 = first_dl_slot_from(p, n_end + math.ceil(p.p_1 / S) + p.a_1 + 1)
    n_data2 = first_ul_data_slot_from(p, n_grant2 + k2(p, p.l_2_prime))
    time = n_data2 * S
    if every_slot(p):
        while True:                                         # FDD and mini-slot: one slot at a time
            remaining -= p.bi_ul
            if remaining <= 0:
                return time + ul_end(p) + p_4 - o_1
            time += S
    U = p.T - (p.d + 1 if p.no_mixed_slot else p.d)
    # Appendix E.2: SRs at every opportunity before the first grant arrives,
    # each answered with an initial grant; then the grants that follow the BSR.
    grants = [(n_data, p.g_I)]
    n = n_sr
    while True:
        n = next_sr_slot(p, n * S)
        if n >= n_grant:
            break
        g = first_dl_slot_from(p, n + sr_to_mac + p.a_1 + 1)
        grants.append((first_ul_data_slot_from(p, g + k2(p, p.l_2)), p.g_I))
    if len(grants) > 1:
        reported, slot = size - p.g_I, n_data2
        k = min(math.ceil(reported / p.bi_ul), U)
        big = list(range(slot, slot + k))
        reported -= k * p.bi_ul
        while reported > 0:
            start = big[-1] + 1 + (p.T - U)
            k = min(math.ceil(reported / p.bi_ul), U)
            big += list(range(start, start + k))
            reported -= k * p.bi_ul
        sent = 0
        for slot, nbytes in sorted(grants + [(b, p.bi_ul) for b in big]):
            sent += nbytes
            if sent >= size:
                return (slot + 1) * S + p_4 - o_1
    n_ul = min(math.ceil(remaining / p.bi_ul), U)          # TDD: one period at a time
    remaining -= n_ul * p.bi_ul
    time += n_ul * S
    if remaining <= 0:
        return time + p_4 - o_1
    while True:
        time += (p.T - U) * S
        n_ul = min(math.ceil(remaining / p.bi_ul), U)
        remaining -= n_ul * p.bi_ul
        time += n_ul * S
        if remaining <= 0:
            return time + p_4 - o_1


def ul_grant_free(p: Params, o_1: float, size: int, l_1: float, p_4: float) -> float:
    """Grant-free access, Appendix E.4."""
    n = next_sr_slot(p, o_1 + l_1)
    remaining = size - p.bi_ul
    while remaining > 0:
        n = next_sr_slot(p, n * p.S)
        remaining -= p.bi_ul
    return n * p.S + ul_end(p) + p_4 - o_1


def dl(p: Params, o_1: float, size: int, p_5: float, l_3: float) -> float:
    """Downlink, Appendix E.5 (TDD), E.6 (mini-slot) and E.7 (FDD)."""
    S = p.S
    n_sched = math.ceil((o_1 + p_5) / S)
    n_tx = first_dl_slot_from(p, n_sched + p.a_1 + 1)
    time = n_tx * S
    remaining = size
    if every_slot(p):
        dl_end = p.ms_dl_sym / 14 * S if p.slot_format == "mini-slot" else S
        while True:
            remaining -= p.bi_dl
            if remaining <= 0:
                return time + dl_end + l_3 - o_1
            time += S
    n_dl = min(math.ceil(remaining / p.bi_dl), p.d)
    remaining -= n_dl * p.bi_dl
    time += n_dl * S
    while remaining > 0:
        time += (p.T - p.d) * S
        n_dl = min(math.ceil(remaining / p.bi_dl), p.d)
        remaining -= n_dl * p.bi_dl
        time += n_dl * S
    return time + l_3 - o_1
