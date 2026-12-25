# Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
# Laboratory of Sensing and Networking Systems (SENS).
# SPDX-License-Identifier: Apache-2.0

import itertools
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from latencyscope import analyzer
from latencyscope.frame import sr_opportunities

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _valid_by_brute_force(cfg, min_dl_share=0.0):
    S, T, d = cfg["slot_duration"], cfg["dl_ul_tx_period"], cfg["nof_dl_slots"]
    if d >= T or d + 1 < min_dl_share * T or not analyzer.tdd_period_is_valid(T, S):
        return False
    if cfg["pucch_st_sym"] + cfg["pucch_nof_sym"] > 14:
        return False
    if not analyzer.a1_is_feasible(cfg["in_advance_submission"], S, cfg["mac_scheduling_time"],
                                   cfg["gnb_phy_processing_time"], cfg["radio_preparation_time"]):
        return False
    if not 0 <= cfg["sr_offset"] < cfg["sr_period"]:
        return False
    return bool(sr_opportunities(T, d, cfg["sr_offset"], cfg["sr_period"]))


def small_space():
    cfg = yaml.safe_load((CONFIGS / "analyzer_min_latency.yaml").read_text())["parameters"]
    cfg["slot_duration"]["discrete_values"] = [0.25, 0.5, 1.0, 0.3]
    cfg["dl_ul_tx_period"]["discrete_values"] = [2, 4, 5, 10, 40]
    cfg["nof_dl_slots"]["discrete_values"] = list(range(0, 12))
    cfg["sr_period"]["discrete_values"] = [1, 2, 3, 4, 20]
    cfg["sr_offset"]["discrete_values"] = [0, 1, 3, 7, 39, 45]
    cfg["pucch_st_sym"]["discrete_values"] = [0, 12, 13, 14]
    cfg["pucch_nof_sym"]["discrete_values"] = [1, 2, 3]
    cfg["pdcch_nof_sym"]["discrete_values"] = [1, 4]
    cfg["k2"]["discrete_values"] = [1, 3]
    cfg["in_advance_submission"]["discrete_values"] = [0, 1, 2, 3, 4]
    return cfg


@pytest.mark.parametrize("min_dl_share", [0.0, 0.5])
def test_enumerate_mode_keeps_exactly_the_valid_configurations(min_dl_share):
    fixed, choices = analyzer.load_search_space(small_space())
    pruned = analyzer.prune_per_parameter(fixed, choices)
    got = {tuple(sorted(c.items())) for c in analyzer.iter_configurations(fixed, pruned, "enumerate", min_dl_share)}
    keys = list(pruned)
    want = set()
    for values in itertools.product(*(pruned[k] for k in keys)):
        cfg = dict(fixed)
        cfg.update(zip(keys, values))
        if _valid_by_brute_force(cfg, min_dl_share):
            want.add(tuple(sorted(cfg.items())))
    assert got == want and len(got) > 0


def test_phase1_uses_3gpp_ranges():
    fixed, choices = analyzer.load_search_space(small_space())
    pruned = analyzer.prune_per_parameter(fixed, choices)
    assert 0.3 not in pruned["slot_duration"]
    assert 3 not in pruned["sr_period"]
    assert 14 not in pruned["pucch_st_sym"]
    assert 4 not in pruned["pdcch_nof_sym"]


def test_appendix_c_search_space_sizes():
    cfg = yaml.safe_load((CONFIGS / "analyzer_min_latency.yaml").read_text())
    fixed, choices = analyzer.load_search_space(cfg["parameters"])
    assert analyzer.count(choices) == 32_707_584_000
    assert cfg["analyzer"]["min_dl_share"] == 0.0          # the search covers every TDD pattern
    pruned = analyzer.fix_monotonic(analyzer.prune_per_parameter(fixed, choices))
    # min_dl_share: (after the frame, timing, PUCCH and SR offset checks, with an SR opportunity in an UL slot)
    for min_dl_share, (frame, sr) in {0.0: (561_792, 267_632), 0.5: (357_504, 110_640)}.items():
        stats = analyzer.PruneStats()
        for _ in analyzer.iter_configurations(fixed, pruned, "minimize", min_dl_share, stats=stats):
            pass
        assert (stats.phase3_frame, stats.phase3_sr) == (frame, sr)


def test_sr_offset_stays_within_the_sr_period():
    fixed, choices = analyzer.load_search_space(small_space())
    pruned = analyzer.prune_per_parameter(fixed, choices)
    for mode in ("minimize", "enumerate"):
        cfgs = list(analyzer.iter_configurations(fixed, analyzer.fix_monotonic(pruned) if mode == "minimize" else pruned, mode))
        assert cfgs and all(c["sr_offset"] < c["sr_period"] for c in cfgs)


def test_an_sr_offset_of_one_period_or_more_is_the_same_configuration():
    from latencyscope import Params, compute_uplink_latency
    arrival = np.cumsum(np.random.default_rng(3).uniform(100.0, 101.0, 500))
    base = dict(S=0.5, T=10, d=6, sr_period=4, k2=3, a_1=3, l_1_mean=1.464, l_1_std=0.175, l_2=0.3, p_1=0.1, p_2=0.1,
                p_3=0.01, r_1=0.5, p_4_mean=0.13, p_4_std=0.40, p_4_loc=0.27, pucch_st_sym=13, pucch_nof_sym=1,
                pdcch_nof_sym=1)
    ref = compute_uplink_latency(Params(sr_offset=3, **base), arrival, sizes=64, seed=1)["total"]
    for offset in (7, 11, 43):
        same = compute_uplink_latency(Params(sr_offset=offset, **base), arrival, sizes=64, seed=1)["total"]
        assert np.array_equal(ref, same)
    assert not analyzer.sr_offset_is_valid(7, 4) and analyzer.sr_offset_is_valid(3, 4)


def test_minimize_on_a_small_space():
    space = small_space()
    res = analyzer.run(space, {"mode": "minimize", "seed": 1, "workers": 2, "num_packets_fine": 200}, verbose=False)
    assert res.best is not None and math.isfinite(res.best_value)
    assert _valid_by_brute_force({**{k: v["value"] for k, v in space.items()}, **res.best})


def test_enumerate_counts_are_monotonic():
    res = analyzer.run(small_space(), {"mode": "enumerate", "seed": 1, "workers": 2, "num_packets": 200}, verbose=False)
    c = res.counts
    assert np.all(np.diff(c, axis=1) <= 0)      # stricter reliability, fewer configurations
    assert np.all(np.diff(c, axis=2) >= 0)      # looser latency target, more configurations
    assert np.all(c[:, :, :] <= res.after_phase3)
