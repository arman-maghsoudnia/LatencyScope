# Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
# Laboratory of Sensing and Networking Systems (SENS).
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from latencyscope.frame import next_sr_slot, sr_opportunities, sr_opportunities_closed_form
from latencyscope.params import Params


def test_proposition1_closed_form_matches_enumeration():
    for T in range(2, 41):
        for d in range(T):
            for sr_period in (1, 2, 4, 5, 8, 10, 16, 20, 40, 80):
                for sr_offset in range(T):
                    assert sr_opportunities_closed_form(T, d, sr_offset, sr_period) == \
                        sr_opportunities(T, d, sr_offset, sr_period)


def test_proposition1_single_element_case():
    # L == U: exactly one UL slot, so set A is not empty
    assert sr_opportunities_closed_form(2, 0, 0, 1) == [1]


def test_sr_opportunity_in_the_ready_slot_is_missed():
    p = Params(S=0.5, T=4, d=2, sr_period=4, sr_offset=3)
    A = sr_opportunities(p.T, p.d, p.sr_offset, p.sr_period)
    assert A == [1, 2, 3, 4]                     # every SR opportunity (slots 3, 7, 11, ...) is in the UL slot
    assert next_sr_slot(np.array(11.2), p, A) == 23
    assert next_sr_slot(np.array(11.5), p, A) == 27   # ready at the start of slot 23: next one
    assert next_sr_slot(np.array(11.49), p, A) == 23


def test_sr_skips_dl_slots():
    # SR period of 1 slot, but SRs can only go in the UL slots 3 and 4 of a 5-slot period
    p = Params(S=0.5, T=5, d=2, sr_period=1, sr_offset=0)
    A = sr_opportunities(p.T, p.d, p.sr_offset, p.sr_period)
    slots = [int(next_sr_slot(np.array(t), p, A)) for t in np.arange(0, 5, 0.5)]
    assert all(s % 5 in (3, 4) for s in slots)
    assert slots[:6] == [3, 3, 3, 4, 8, 8]
