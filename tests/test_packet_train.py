# Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
# Laboratory of Sensing and Networking Systems (SENS).
# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest

from latencyscope import Params
from latencyscope.frame import next_dl_slot, next_sr_slot, sr_set
from latencyscope.packet_train import packet_train
from latencyscope.uplink import grant_based

from conftest import random_params


def test_sparse_traffic_matches_independent_model(rng):
    # when every packet finds an empty buffer, the state machine reduces to the independent model
    for _ in range(100):
        p = random_params(rng)
        n = 60
        o_1 = np.cumsum(rng.integers(200 * 1024, 400 * 1024, n) / 1024)
        sizes = rng.integers(20, 500, n)
        l_1 = rng.integers(0, 2 * 1024, n) / 1024
        p_4 = rng.uniform(0.1, 1.5, n)
        np.testing.assert_allclose(packet_train(p, o_1, sizes, l_1, p_4),
                                   grant_based(p, o_1, sizes, l_1, p_4)["total"], atol=1e-9, rtol=0)


def test_sparse_large_packets_match_independent_model(rng):
    # a single packet that needs one SR and one BSR grant: same as Appendix E.1
    checked = 0
    for _ in range(100):
        p = random_params(rng)
        n = 60
        o_1 = np.cumsum(rng.integers(200 * 1024, 400 * 1024, n) / 1024)
        sizes = rng.integers(600, p.g_I + p.ul_slots_per_period * p.bi_ul + 1, n)
        l_1 = rng.integers(0, 2 * 1024, n) / 1024
        p_4 = rng.uniform(0.1, 1.5, n)
        A = sr_set(p)
        n_sr = next_sr_slot(o_1 + l_1, p, A)
        n_grant = next_dl_slot(n_sr + math.ceil((p.w_2 + p.p_1) / p.S) + p.a_1 + 1, p)
        single_sr = next_sr_slot(n_sr * p.S, p, A) > n_grant
        np.testing.assert_allclose(packet_train(p, o_1, sizes, l_1, p_4)[single_sr],
                                   grant_based(p, o_1, sizes, l_1, p_4)["total"][single_sr], atol=1e-9, rtol=0)
        checked += int(single_sr.sum())
    assert checked > 1000


def test_bursty_traffic_every_packet_gets_one_latency(rng):
    for _ in range(100):
        p = random_params(rng)
        n = 200
        gaps = np.where(rng.random(n) < 0.2, rng.uniform(20, 120, n), rng.uniform(0, 2, n))
        o_1 = np.cumsum(gaps)
        o_1[5] = o_1[4]   # two packets with the same timestamp
        sizes = rng.choice([60, 200, 1200, 3000, 9000, 25000], n)
        l_1 = rng.uniform(0, 3, n)
        p_4 = rng.uniform(0.1, 1.5, n)
        lat = packet_train(p, o_1, sizes, l_1, p_4)
        assert np.all(np.isfinite(lat))
        # a packet is never delivered before its own data slot and the gNB processing
        assert np.all(lat >= p.S + p_4 - 1e-9)


def test_fifo_order_of_delivery():
    # back-to-back packets in one buffer are delivered in arrival order
    p = Params(S=0.5, T=10, d=6, sr_period=20, sr_offset=7, k2=3, a_1=7, bi_ul=4100)
    o_1 = np.array([0.0, 0.1, 0.2, 0.3, 0.4])
    sizes = np.array([3000, 3000, 3000, 3000, 3000])
    lat = packet_train(p, o_1, sizes, np.full(5, 1.0), np.zeros(5))
    delivered = o_1 + lat
    assert np.all(np.diff(delivered) >= 0)


def test_requires_tdd_common_slot_format():
    with pytest.raises(ValueError):
        packet_train(Params(duplex="fdd"), [0.0], [100], [1.0], [0.1])
    with pytest.raises(ValueError):
        packet_train(Params(slot_format="mini-slot", pucch_st_sym=13), [0.0], [100], [1.0], [0.1])
