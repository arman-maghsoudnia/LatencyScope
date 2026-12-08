# Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
# Laboratory of Sensing and Networking Systems (SENS).
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from latencyscope import Params, compute_uplink_latency
from latencyscope.uplink import grant_based, grant_free

from conftest import random_params
import reference


def fig2_params(**kw):
    base = dict(S=0.5, T=4, d=2, no_mixed_slot=True, sr_period=4, sr_offset=3, pucch_st_sym=13, pucch_nof_sym=1,
                pdcch_nof_sym=1, k2=2, a_1=3, p_1=0.1, l_2=0.6)
    base.update(kw)
    return Params(**base)


def test_worked_example():
    p = fig2_params()
    r = grant_based(p, [10.2], [64], [1.0], [0.4])
    # SR in slot 23 (11.5 ms), grant in slot 29 (14.5 ms), data in slot 31 (15.5-16.0 ms)
    assert r["w_1"][0] == pytest.approx(1.3)
    assert r["w_3"][0] == pytest.approx(3.0)
    assert r["w_5"][0] == pytest.approx(1.0)
    assert r["w_6"][0] == pytest.approx(0.5)
    assert r["total"][0] == pytest.approx(6.2)


def test_k2_of_each_grant():
    p = fig2_params(k2=1, l_2=0.3, l_2_prime=1.5)
    assert p.k2_initial == 1          # the UE needs 0.3 ms after the PDCCH
    assert p.k2_bsr == 4              # the UE needs 1.5 ms after the PDCCH
    small = grant_based(p, [10.2], [64], [1.0], [0.4])
    assert small["w_5"][0] == pytest.approx(1.0)   # slot 30 is the mixed slot, data in slot 31


def test_grant_postponed_to_next_dl_slot():
    # with a_1 = 5 the grant would fall in the UL slot 31: it moves to slot 32
    r = grant_based(fig2_params(a_1=5), [10.2], [64], [1.0], [0.4])
    assert r["w_3"][0] == pytest.approx(4.5)


def test_mixed_slot_carries_the_grant():
    # with a_1 = 4 the grant falls in the mixed slot 30, which carries PDCCH
    r = grant_based(fig2_params(a_1=4), [10.2], [64], [1.0], [0.4])
    assert r["w_3"][0] == pytest.approx(3.5)


@pytest.mark.parametrize("duplex", ["tdd", "fdd", "mini-slot"])
def test_grant_based_matches_reference(rng, duplex):
    for _ in range(300):
        p = random_params(rng, duplex)
        n = 40
        o_1 = np.cumsum(rng.integers(1, 200 * 1024, n) / 1024)
        sizes = rng.choice([40, 300, 512, 513, 1500, 5000, 20000, 40960, 60000], n)
        l_1 = rng.integers(0, 4 * 1024, n) / 1024
        p_4 = rng.uniform(0.1, 2.0, n)
        got = grant_based(p, o_1, sizes, l_1, p_4)["total"]
        want = [reference.ul_grant_based(p, *args) for args in zip(o_1, sizes, l_1, p_4)]
        np.testing.assert_allclose(got, want, atol=1e-9, rtol=0)


def test_large_packet_exact_multiple_of_a_period():
    # after the first BSR grant, exactly two TDD periods of data are left
    p = fig2_params(T=10, d=6, sr_period=20, sr_offset=7, k2=3, bi_ul=1000)
    size = 512 + 3 * 1000 + 2 * 3 * 1000
    got = grant_based(p, [3.0], [size], [1.0], [0.5])["total"][0]
    assert got == pytest.approx(reference.ul_grant_based(p, 3.0, size, 1.0, 0.5))


@pytest.mark.parametrize("duplex", ["tdd", "fdd", "mini-slot"])
def test_grant_free_matches_reference(rng, duplex):
    for _ in range(200):
        p = random_params(rng, duplex)
        n = 30
        o_1 = np.cumsum(rng.uniform(0.1, 50, n))
        sizes = rng.choice([64, 1000, 5000, 20000], n)
        l_1 = rng.uniform(0, 2, n)
        p_4 = rng.uniform(0.1, 1, n)
        got = grant_free(p, o_1, sizes, l_1, p_4)["total"]
        want = [reference.ul_grant_free(p, *args) for args in zip(o_1, sizes, l_1, p_4)]
        np.testing.assert_allclose(got, want, atol=1e-9, rtol=0)


def test_grant_free_small_packet_is_w1_w6_w7():
    p = fig2_params()
    r = grant_free(p, [10.2], [64], [1.0], [0.4])
    assert r["total"][0] == pytest.approx(r["w_1"][0] + r["w_6"][0] + r["w_7"][0])


def test_wired_delay_is_additive():
    p = fig2_params(wired_delay_mean=5.5, wired_delay_std=0.8)
    t = np.arange(1, 1001) * 101.0
    r = compute_uplink_latency(p, t, 64, seed=3)
    np.testing.assert_allclose(r["total"] - r["total_ran"], r["wired_delay"])
    assert r["wired_delay"].mean() == pytest.approx(5.5, abs=0.1)


def test_seed_makes_runs_reproducible():
    p = fig2_params(l_1_mean=1.5, l_1_std=0.2, p_4_mean=0.2, p_4_std=0.4)
    t = np.arange(1, 501) * 101.0
    a = compute_uplink_latency(p, t, 64, seed=7)["total"]
    b = compute_uplink_latency(p, t, 64, seed=7)["total"]
    np.testing.assert_array_equal(a, b)


def test_repeated_sr_worked_example():
    # SR in slot 23; its grant only comes in slot 29, after the next SR opportunity (slot 27).
    # The SR in slot 27 brings a second initial grant (slot 33, data in slot 35), so a
    # 600-byte packet is sent by the end of slot 35 instead of waiting for the grant
    # that follows the BSR (data in slot 39).
    p = fig2_params()
    r = grant_based(p, [10.2], [600], [1.0], [0.4])
    assert r["total"][0] == pytest.approx(36 * 0.5 - 10.2 + 0.4)
    r = grant_based(p, [10.2], [5000], [1.0], [0.4])
    assert r["total"][0] == pytest.approx(reference.ul_grant_based(p, 10.2, 5000, 1.0, 0.4))


def test_mini_slot_worked_example():
    # Mini-slot: 4 DL symbols, UL symbols 8..11; every slot carries DL and UL.
    p = Params(S=0.5, slot_format="mini-slot", ms_dl_sym=4, ms_ul_first_sym=8, ms_ul_end_sym=12,
               sr_period=2, sr_offset=0, pucch_st_sym=10, pucch_nof_sym=2, pdcch_nof_sym=1,
               p_1=0.1, a_1=1, k2=1, l_2=0.2)
    r = grant_based(p, [1.2], [64], [0.5], [0.4])
    # ready in slot 3 -> SR in slot 4; grant in slot 8; data in slot 9, ending at symbol 12
    assert r["w_1"][0] == pytest.approx(0.8)
    assert r["w_3"][0] == pytest.approx(2.0)
    assert r["w_5"][0] == pytest.approx(0.5)
    assert r["w_6"][0] == pytest.approx(12 / 14 * 0.5)
    assert r["total"][0] == pytest.approx(9 * 0.5 + 12 / 14 * 0.5 + 0.4 - 1.2)


def test_mini_slot_symbols_are_checked():
    with pytest.raises(ValueError):
        Params(slot_format="mini-slot", ms_dl_sym=8, ms_ul_first_sym=6, ms_ul_end_sym=14)
    with pytest.raises(ValueError):
        Params(slot_format="mini-slot", ms_dl_sym=4, ms_ul_first_sym=8, ms_ul_end_sym=14, pucch_st_sym=2)
