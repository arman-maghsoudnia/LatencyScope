# Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
# Laboratory of Sensing and Networking Systems (SENS).
# SPDX-License-Identifier: Apache-2.0

"""Entry points: compute latency distributions for a configuration."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from . import random_variables as rv
from .contention import round_robin, transmission_windows
from .downlink import downlink
from .packet_train import packet_train
from .params import Params
from .uplink import grant_based, grant_free

UL_MODES = ("independent", "packet-train")
UL_ACCESS = ("grant-based", "grant-free")


def compute_uplink_latency(
    p: Params,
    arrival_times,
    sizes,
    mode: str = "independent",
    access: str = "grant-based",
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
    samples: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """One-way UL latency (ms) of each packet.

    ``mode="independent"`` evaluates every packet on its own (Section 4.1,
    Appendices E.1, E.4, E.7). ``mode="packet-train"`` lets packets share the
    UE buffer (Appendix E.3). ``samples`` may hold pre-drawn values of the
    random variables ``l_1``, ``p_4`` and ``wired_delay``.
    """
    if mode not in UL_MODES:
        raise ValueError(f"mode must be one of {UL_MODES}")
    if access not in UL_ACCESS:
        raise ValueError(f"access must be one of {UL_ACCESS}")
    o_1 = np.asarray(arrival_times, dtype=float)
    n = o_1.shape[0]
    rng = rv.get_rng(seed, rng)
    samples = dict(samples or {})
    l_1 = samples.get("l_1", None)
    l_1 = rv.sample_l_1(p, n, rng) if l_1 is None else l_1
    p_4 = samples.get("p_4", None)
    p_4 = rv.sample_p_4(p, n, rng) if p_4 is None else p_4
    wired = samples.get("wired_delay", None)
    wired = rv.sample_wired_delay(p, n, rng) if wired is None else wired

    if access == "grant-free":
        if mode != "independent":
            raise ValueError("grant-free access is modeled for independent packets")
        out = grant_free(p, o_1, sizes, l_1, p_4)
    elif mode == "packet-train":
        out = {"o_1": o_1, "total": packet_train(p, o_1, sizes, l_1, p_4)}
    else:
        out = grant_based(p, o_1, sizes, l_1, p_4)
    out["wired_delay"] = np.asarray(wired, dtype=float)
    out["total_ran"] = out["total"]
    out["total"] = out["total_ran"] + out["wired_delay"]
    return out


def compute_downlink_latency(
    p: Params,
    arrival_times,
    sizes,
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
    samples: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """One-way DL latency (ms) of each packet (Appendices E.5 and E.7).

    ``arrival_times`` are the times at which packets enter the network. With
    a wired delay (commercial networks), a packet reaches the gNB that much
    later and the delay is added to its latency.
    """
    o_1 = np.asarray(arrival_times, dtype=float)
    n = o_1.shape[0]
    rng = rv.get_rng(seed, rng)
    samples = dict(samples or {})
    p_5 = samples.get("p_5", None)
    p_5 = rv.sample_p_5(p, n, rng) if p_5 is None else p_5
    l_3 = samples.get("l_3", None)
    l_3 = rv.sample_l_3(p, n, rng) if l_3 is None else l_3
    wired = samples.get("wired_delay", None)
    wired = rv.sample_wired_delay(p, n, rng) if wired is None else np.asarray(wired, dtype=float)

    out = downlink(p, o_1 + wired, sizes, p_5, l_3)
    out["o_1"] = o_1
    out["wired_delay"] = wired
    out["total_ran"] = out["total"]
    out["total"] = out["total_ran"] + wired
    return out


def compute_contention_latency(
    p: Params,
    arrival_times: Sequence,
    sizes: Sequence,
    per_ue_params: Optional[Sequence[Params]] = None,
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
) -> list:
    """UL latency of several UEs that share one gNB (Appendix E.8).

    ``arrival_times[u]`` and ``sizes[u]`` describe the traffic of UE u.
    ``per_ue_params[u]`` may override the timing parameters of UE u; the
    frame structure must be the same for all UEs.
    """
    rng = rv.get_rng(seed, rng)
    n_ue = len(arrival_times)
    per_ue_params = list(per_ue_params) if per_ue_params is not None else [p] * n_ue
    if len(per_ue_params) != n_ue or len(sizes) != n_ue:
        raise ValueError("arrival_times, sizes and per_ue_params need one entry per UE")
    baselines, windows, waits, wired = [], [], [], []
    for pu, t, s in zip(per_ue_params, arrival_times, sizes):
        if (pu.duplex, pu.slot_format, pu.S, pu.T, pu.d, pu.no_mixed_slot) != \
                (p.duplex, p.slot_format, p.S, p.T, p.d, p.no_mixed_slot):
            raise ValueError("all UEs must use the same frame structure")
        res = compute_uplink_latency(pu, t, s, rng=rng)
        ran = res.get("total_ran", res["total"])
        win = transmission_windows(res["o_1"], res)
        baselines.append(ran)
        windows.append(win)
        waits.append(win[:, 0] - res["o_1"])
        wired.append(res["total"] - ran)
    out = round_robin(p, baselines, windows, waits, rng=rng)
    return [o + w for o, w in zip(out, wired)]
