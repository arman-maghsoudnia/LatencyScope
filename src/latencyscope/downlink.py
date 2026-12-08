# Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
# Laboratory of Sensing and Networking Systems (SENS).
# SPDX-License-Identifier: Apache-2.0

"""Downlink latency (Appendix E.5 for TDD, E.6 for the TDD mini-slot format, E.7 for FDD).

    u_1: arrival at the gNB -> start of the scheduling slot
    u_2: scheduling slot -> start of the DL transmission
    u_3: DL transmission, Bi_DL bytes per DL slot
    u_4: UE processing up to the application, l_3

Packets larger than what one TDD period can carry continue in the DL slots
of the following periods. In FDD and in the mini-slot format every slot
carries DL data; in the mini-slot format the data ends with the DL symbols.
"""

from __future__ import annotations

from typing import Dict

import numpy as np

from .frame import next_dl_slot
from .params import Params
from .uplink import _as_array


def downlink(p: Params, o_1, sizes, p_5, l_3) -> Dict[str, np.ndarray]:
    o_1 = np.asarray(o_1, dtype=float)
    n = o_1.shape[0]
    sizes = _as_array(sizes, n)
    p_5 = _as_array(p_5, n)
    u_4 = _as_array(l_3, n)
    S = p.S

    n_sched = np.ceil((o_1 + p_5) / S)
    u_1 = n_sched * S - o_1
    n_tx = next_dl_slot(n_sched + p.a_1 + 1, p)
    u_2 = (n_tx - n_sched) * S

    n_slots = np.ceil(np.maximum(sizes, 1) / p.bi_dl)
    if p.every_slot_dl_and_ul:
        u_3 = (n_slots - 1) * S + p.dl_data_end
    else:
        if p.d < 1:
            raise ValueError("downlink needs at least one DL slot (nof_dl_slots >= 1)")
        first = np.minimum(n_slots, p.d)
        left = sizes - first * p.bi_dl
        full = np.floor(np.maximum(left, 0) / (p.d * p.bi_dl))
        rest = left - full * p.d * p.bi_dl
        u_3 = first * S + np.where(
            left > 0,
            full * p.T * S + np.where(rest > 0, (p.T - p.d) * S + np.ceil(np.maximum(rest, 0) / p.bi_dl) * S, 0.0),
            0.0,
        )

    total = u_1 + u_2 + u_3 + u_4
    return {"o_1": o_1, "u_1": u_1, "u_2": u_2, "u_3": u_3, "u_4": u_4, "total": total}
