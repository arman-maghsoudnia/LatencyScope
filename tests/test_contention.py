# Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
# Laboratory of Sensing and Networking Systems (SENS).
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from latencyscope import Params, compute_contention_latency, compute_uplink_latency
from latencyscope.contention import round_robin


P = Params(S=0.5, T=10, d=6, no_mixed_slot=True)   # 3 UL slots per period, period 5 ms
PERIOD = P.T * P.S


class ConstRng:
    """Stand-in for np.random.Generator whose draws are always ``c``."""

    def __init__(self, c):
        self.c = c

    def random(self):
        return self.c


def rr(base, win, wait, c=0.5):
    return round_robin(P, [np.asarray(b, float) for b in base], [np.asarray(w, float) for w in win],
                       [np.asarray(w, float) for w in wait], rng=ConstRng(c))


def test_no_overlap_no_extra_delay():
    out = rr([[5.0], [6.0]], [[[0.0, 2.0]], [[20.0, 21.0]]], [[0.0], [0.0]])
    np.testing.assert_allclose(out[0], [5.0])
    np.testing.assert_allclose(out[1], [6.0])


def test_shared_time_is_rounded_to_whole_periods():
    # 2 ms shared: rounds to 0 periods; 3 ms shared: rounds to one period (5 ms)
    out = rr([[10.0], [10.0]], [[[0.0, 4.0]], [[2.0, 4.0]]], [[0.0], [0.0]])
    np.testing.assert_allclose(out[0], [10.0])
    out = rr([[10.0], [10.0]], [[[0.0, 4.0]], [[1.0, 4.0]]], [[0.0], [0.0]])
    np.testing.assert_allclose(out[0], [10.0 + PERIOD])


def test_packets_of_one_ue_do_not_contend():
    out = rr([[10.0, 10.0]], [[[0.0, 4.0], [1.0, 3.0]]], [[0.0, 0.0]])
    np.testing.assert_allclose(out[0], [10.0, 10.0])


def test_no_missed_turns_with_at_most_u_ues():
    # 2 UEs and 3 UL slots per period: only the resource sharing applies
    out = rr([[0.0], [0.0]], [[[0.0, 20.0]], [[0.0, 20.0]]], [[0.0], [0.0]], c=0.0)
    np.testing.assert_allclose(out[0], [20.0])


def test_missed_turns_with_more_ues_than_ul_slots():
    # 4 UEs, all transmitting in [0, 20]: each is stretched by 3 * 20 = 60 ms (12 periods).
    # The stretched windows [0, 60] overlap for 60 ms, so x = 60 / (4 * 5) = 3 missed turns,
    # each adding (4 - 3) periods.
    out = rr([[0.0]] * 4, [[[0.0, 20.0]]] * 4, [[0.0]] * 4, c=0.99)
    for o in out:
        np.testing.assert_allclose(o, [60.0 + 3 * PERIOD])


def test_fractional_turn_taken_with_its_probability():
    # x = (60 - 10) / 20 = 2.5 turns: 2 or 3 depending on the draw
    low = rr([[0.0]] * 4, [[[0.0, 20.0]]] * 4, [[10.0]] * 4, c=0.6)[0]
    high = rr([[0.0]] * 4, [[[0.0, 20.0]]] * 4, [[10.0]] * 4, c=0.4)[0]
    np.testing.assert_allclose(low, [60.0 + 2 * PERIOD])
    np.testing.assert_allclose(high, [60.0 + 3 * PERIOD])


def test_rejects_fdd():
    with pytest.raises(ValueError):
        round_robin(Params(duplex="fdd"), [np.zeros(1)], [np.zeros((1, 2))], [np.zeros(1)])


def test_single_ue_equals_uplink_model():
    p = Params(S=0.5, T=10, d=6, sr_period=20, sr_offset=7, k2=3, a_1=3, l_1_mean=1.0, l_1_std=0.0,
               p_4_mean=0.3, p_4_std=0.0)
    t = np.arange(1, 101) * 101.0
    one = compute_contention_latency(p, [t], [np.full(100, 20000)], seed=1)[0]
    ref = compute_uplink_latency(p, t, 20000, seed=1)["total"]
    np.testing.assert_allclose(one, ref)
