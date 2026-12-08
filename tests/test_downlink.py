# Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
# Laboratory of Sensing and Networking Systems (SENS).
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest

from latencyscope import Params, compute_downlink_latency
from latencyscope.downlink import downlink

from conftest import random_params
import reference


@pytest.mark.parametrize("duplex", ["tdd", "fdd", "mini-slot"])
def test_downlink_matches_reference(rng, duplex):
    for _ in range(300):
        p = random_params(rng, duplex)
        if duplex == "tdd" and p.d < 1:
            continue
        n = 40
        o_1 = np.cumsum(rng.uniform(0.1, 200, n))
        sizes = rng.choice([64, 300, 4000, 20000, 60000], n)
        p_5 = rng.uniform(0, 2, n)
        l_3 = rng.uniform(0.05, 1, n)
        got = downlink(p, o_1, sizes, p_5, l_3)["total"]
        want = [reference.dl(p, *args) for args in zip(o_1, sizes, p_5, l_3)]
        np.testing.assert_allclose(got, want, atol=1e-9, rtol=0)


def test_downlink_worked_example():
    p = Params(S=0.5, T=4, d=2, a_1=3)
    r = downlink(p, [10.2], [300], [0.3], [0.25])
    # scheduling in slot 21 (10.5 ms); 21 + 4 = 25 is a DL slot; transmission ends at 13.0 ms
    assert r["u_1"][0] == pytest.approx(0.3)
    assert r["u_2"][0] == pytest.approx(2.0)
    assert r["u_3"][0] == pytest.approx(0.5)
    assert r["total"][0] == pytest.approx(3.05)


def test_downlink_wired_delay_before_the_gnb():
    p = Params(S=0.5, T=4, d=2, a_1=3, p_5_mean=0.3, l_3_mean=0.25, wired_delay_mean=1.0, wired_delay_std=0.0)
    r = compute_downlink_latency(p, [9.2], [300])
    # the packet reaches the gNB at 10.2 ms, as in the worked example, plus 1 ms on the wire
    assert r["total"][0] == pytest.approx(4.05)


def test_downlink_mini_slot_worked_example():
    p = Params(S=0.5, slot_format="mini-slot", ms_dl_sym=4, ms_ul_first_sym=8, ms_ul_end_sym=14, a_1=3)
    r = downlink(p, [10.2], [300], [0.3], [0.25])
    # scheduling in slot 21, transmission in slot 25, ending after the 4 DL symbols
    assert r["u_2"][0] == pytest.approx(2.0)
    assert r["u_3"][0] == pytest.approx(4 / 14 * 0.5)
    assert r["total"][0] == pytest.approx(0.3 + 2.0 + 4 / 14 * 0.5 + 0.25)
