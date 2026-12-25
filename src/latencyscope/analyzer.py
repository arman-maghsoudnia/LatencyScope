# Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
# Laboratory of Sensing and Networking Systems (SENS).
# SPDX-License-Identifier: Apache-2.0

"""Configuration analyzer (Section 4.3).

The search space is given in the format of Appendix C: every parameter has a
``value`` and, if ``optimize`` is true, a list of ``discrete_values``. The
analyzer prunes the Cartesian product in three phases and then evaluates
the remaining configurations with the latency model.

Phase 1  per-parameter checks against the 3GPP value ranges.
Phase 2  (``minimize`` only) parameters with a monotonic effect on latency
         are fixed to their best value: the PUCCH start symbol and length and
         the PDCCH length are set to their minimum, and a_1 to the smallest
         value that satisfies the constraints of Section 4.1.
Phase 3  cross-parameter checks: valid TDD period for the numerology,
         a_1 feasible, PUCCH within the slot, SR offset smaller than the SR
         period, at least one SR opportunity in an UL slot (set A not empty),
         and the optional restriction to patterns with
         nof_dl_slots + 1 >= min_dl_share * dl_ul_tx_period.

Two modes:
  * ``minimize``: coarse pass with few packets, keep the best
    ``top_fraction``, fine pass with more packets, return the best one.
  * ``enumerate``: evaluate every remaining configuration and count those
    that meet each latency-reliability target, for grant-based and
    grant-free access.
"""

from __future__ import annotations

import itertools
import math
import os
import time
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import random_variables as rv
from .arrivals import synthetic
from .frame import sr_opportunities
from .params import YAML_KEYS, Params
from .uplink import grant_based, grant_free

STANDARD_SLOT_DURATIONS = (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625)   # ms, mu = 0..6
STANDARD_SR_PERIODS = (1, 2, 4, 5, 8, 10, 16, 20, 40, 80, 160, 320, 640)       # slots
STANDARD_TDD_PERIODS = (0.5, 0.625, 1, 1.25, 2, 2.5, 3, 4, 5, 10)               # ms
PDCCH_LENGTHS = (1, 2, 3)

STRUCTURAL = ("slot_duration", "dl_ul_tx_period", "nof_dl_slots", "in_advance_submission",
              "sr_period", "sr_offset", "pucch_st_sym", "pucch_nof_sym", "pdcch_nof_sym", "k2")


# ----------------------------------------------------------------------------
# Search space
# ----------------------------------------------------------------------------
def load_search_space(parameters: Mapping[str, Mapping]) -> Tuple[Dict, Dict[str, List]]:
    """Split an Appendix-C style mapping into fixed values and candidate lists."""
    fixed, choices = {}, {}
    for key, spec in parameters.items():
        if key not in YAML_KEYS:
            raise KeyError(f"unknown parameter {key!r}")
        if not isinstance(spec, Mapping):
            fixed[key] = spec
        elif spec.get("optimize", False):
            if "discrete_values" not in spec:
                raise ValueError(f"{key}: optimize is true but no discrete_values are given")
            choices[key] = list(spec["discrete_values"])
        else:
            fixed[key] = spec["value"]
    for key in STRUCTURAL:
        if key not in fixed and key not in choices:
            raise ValueError(f"search space is missing {key!r}")
    return fixed, choices


def count(choices: Mapping[str, Sequence]) -> int:
    return math.prod(len(v) for v in choices.values())


def _get(key, fixed, choices) -> List:
    return list(choices[key]) if key in choices else [fixed[key]]


def prune_per_parameter(fixed: Mapping, choices: Mapping[str, List]) -> Dict[str, List]:
    """Phase 1: drop candidate values that are outside the 3GPP ranges."""
    c = {k: list(v) for k, v in choices.items()}
    if "slot_duration" in c:
        c["slot_duration"] = [v for v in c["slot_duration"] if v in STANDARD_SLOT_DURATIONS]
    s_min = min(_get("slot_duration", fixed, c))
    if "dl_ul_tx_period" in c:
        c["dl_ul_tx_period"] = [v for v in c["dl_ul_tx_period"] if v * s_min <= 10]
    t_max = max(_get("dl_ul_tx_period", fixed, c))
    if "nof_dl_slots" in c:
        c["nof_dl_slots"] = [v for v in c["nof_dl_slots"] if v < t_max]
    if "sr_period" in c:
        c["sr_period"] = [v for v in c["sr_period"] if v in STANDARD_SR_PERIODS]
    if "sr_offset" in c:
        c["sr_offset"] = [v for v in c["sr_offset"] if v < t_max]
    if "pucch_st_sym" in c:
        c["pucch_st_sym"] = [v for v in c["pucch_st_sym"] if 0 <= v < 14]
    if "pucch_nof_sym" in c:
        c["pucch_nof_sym"] = [v for v in c["pucch_nof_sym"] if 1 <= v <= 14]
    if "pdcch_nof_sym" in c:
        c["pdcch_nof_sym"] = [v for v in c["pdcch_nof_sym"] if v in PDCCH_LENGTHS]
    empty = [k for k, v in c.items() if not v]
    if empty:
        raise ValueError(f"no valid value left for {', '.join(empty)}")
    return c


def fix_monotonic(choices: Mapping[str, List]) -> Dict[str, List]:
    """Phase 2: parameters whose increase can only increase latency are set to their minimum."""
    c = {k: list(v) for k, v in choices.items()}
    for key in ("pucch_st_sym", "pucch_nof_sym", "pdcch_nof_sym"):
        if key in c:
            c[key] = [min(c[key])]
    return c


def a1_is_feasible(a_1: int, S: float, p_2: float, p_3: float, r_1: float) -> bool:
    """MAC and PHY finish before the radio starts, and the radio has time to prepare (Section 4.1)."""
    if a_1 < math.ceil((p_2 + p_3) / S) - 1:
        return False
    if a_1 <= (r_1 + p_2 + p_3) / S - 1:
        return False
    return True


def tdd_period_is_valid(T: int, S: float) -> bool:
    """dl-UL-TransmissionPeriodicity of one pattern that divides the 10 ms frame."""
    period = T * S
    return 10 % period == 0 and period in STANDARD_TDD_PERIODS


def sr_offset_is_valid(sr_offset: int, sr_period: int) -> bool:
    """The SR offset lies within one SR period (periodicityAndOffset in TS 38.331).

    An offset of SR_P or more gives the same SR slots as the offset modulo
    SR_P, so it is the same configuration and must not be counted again.
    """
    return 0 <= sr_offset < sr_period


@dataclass
class PruneStats:
    phase3_frame: int = 0      # after frame, timing and PUCCH checks
    phase3_sr: int = 0         # ... and with at least one SR opportunity in an UL slot


def iter_configurations(fixed: Mapping, choices: Mapping[str, List], mode: str,
                        min_dl_share: float = 0.0, stats: Optional[PruneStats] = None) -> Iterator[Dict]:
    """Phase 3: yield every configuration (YAML keys) that passes the cross-parameter checks.

    ``min_dl_share`` > 0 restricts the search to patterns with
    nof_dl_slots + 1 >= min_dl_share * dl_ul_tx_period.
    """
    if mode not in ("minimize", "enumerate"):
        raise ValueError("mode must be 'minimize' or 'enumerate'")
    other = [k for k in choices if k not in STRUCTURAL]
    for other_vals in itertools.product(*(choices[k] for k in other)):
        base = dict(fixed)
        base.update(zip(other, other_vals))
        if base.get("ue_preparation_time_sr_mean", 0) < 0 or base.get("ue_preparation_time_sr_std", 0) < 0:
            continue
        g = lambda k: _get(k, base, choices)  # noqa: E731
        pucch = [(a, b) for a in g("pucch_st_sym") for b in g("pucch_nof_sym") if a + b <= 14]
        n_tail = len(pucch) * len(g("pdcch_nof_sym")) * len(g("k2"))
        for S in g("slot_duration"):
            a1_ok = [a for a in sorted(g("in_advance_submission"))
                     if a1_is_feasible(a, S, base["mac_scheduling_time"], base["gnb_phy_processing_time"],
                                       base["radio_preparation_time"])]
            if not a1_ok:
                continue
            if mode == "minimize":
                a1_ok = a1_ok[:1]
            for T in g("dl_ul_tx_period"):
                if not tdd_period_is_valid(T, S):
                    continue
                for d in g("nof_dl_slots"):
                    if d >= T or d + 1 < min_dl_share * T:
                        continue
                    for srp in g("sr_period"):
                        for sro in g("sr_offset"):
                            if not sr_offset_is_valid(sro, srp):
                                continue
                            n = n_tail * len(a1_ok)
                            if stats is not None:
                                stats.phase3_frame += n
                            if not sr_opportunities(T, d, sro, srp):
                                continue
                            if stats is not None:
                                stats.phase3_sr += n
                            for a_1 in a1_ok:
                                for (pst, pno), pd, k2 in itertools.product(pucch, g("pdcch_nof_sym"), g("k2")):
                                    cfg = dict(base)
                                    cfg.update(slot_duration=S, dl_ul_tx_period=T, nof_dl_slots=d,
                                               in_advance_submission=a_1, sr_period=srp, sr_offset=sro,
                                               pucch_st_sym=pst, pucch_nof_sym=pno, pdcch_nof_sym=pd, k2=k2)
                                    yield cfg


# ----------------------------------------------------------------------------
# Evaluation
# ----------------------------------------------------------------------------
OBJECTIVES = ("mean", "min", "max")


def _objective(x: np.ndarray, objective: str) -> float:
    if objective == "mean":
        return float(np.mean(x))
    if objective == "min":
        return float(np.min(x))
    if objective == "max":
        return float(np.max(x))
    if objective.startswith("p"):
        return float(np.percentile(x, float(objective[1:])))
    raise ValueError(f"unknown objective {objective!r}")


@dataclass
class _Workload:
    arrival: np.ndarray
    sizes: np.ndarray
    samples: Dict[str, np.ndarray]


def make_workload(traffic: Mapping, num_packets: int, template: Params, rng: np.random.Generator) -> _Workload:
    """Packets and random-variable samples shared by all configurations (common random numbers)."""
    t = dict(traffic)
    kind = t.pop("type", "uniform")
    size = t.pop("packet_size", 64)
    arrival, sizes = synthetic(kind, num_packets, size, rng, **t)
    samples = {"l_1": rv.sample_l_1(template, num_packets, rng), "p_4": rv.sample_p_4(template, num_packets, rng)}
    return _Workload(arrival, sizes, samples)


_WORK: Optional[_Workload] = None


def _init_worker(work: _Workload) -> None:
    global _WORK
    _WORK = work


def _evaluate(cfg: Mapping, work: _Workload, objective: str, percentiles: Sequence[float]):
    p = Params.from_dict(cfg)
    gb = grant_based(p, work.arrival, work.sizes, work.samples["l_1"], work.samples["p_4"])["total"]
    out = {"objective": _objective(gb, objective) if objective else None,
           "grant_based": np.percentile(gb, percentiles) if percentiles else None}
    if percentiles:
        gf = grant_free(p, work.arrival, work.sizes, work.samples["l_1"], work.samples["p_4"])["total"]
        out["grant_free"] = np.percentile(gf, percentiles)
    return out


def _eval_minimize(batch):
    cfgs, objective = batch
    return [(_evaluate(c, _WORK, objective, ())["objective"], c) for c in cfgs]


def _eval_enumerate(batch):
    cfgs, percentiles, targets = batch
    counts = np.zeros((2, len(percentiles), len(targets)), dtype=np.int64)
    for c in cfgs:
        r = _evaluate(c, _WORK, None, percentiles)
        for a, key in enumerate(("grant_based", "grant_free")):
            counts[a] += r[key][:, None] < np.asarray(targets)[None, :]
    return counts, len(cfgs)


def _batches(it: Iterator, size: int, *extra):
    while True:
        chunk = list(itertools.islice(it, size))
        if not chunk:
            return
        yield (chunk, *extra)


def _pool(workers: Optional[int], backend: str, work: _Workload):
    if backend == "ray":
        from ray.util.multiprocessing import Pool as RayPool  # optional dependency
        return RayPool(processes=workers, initializer=_init_worker, initargs=(work,))
    if backend != "local":
        raise ValueError("backend must be 'local' or 'ray'")
    import multiprocessing as mp
    return mp.get_context("spawn").Pool(processes=workers or os.cpu_count(), initializer=_init_worker, initargs=(work,))


@dataclass
class AnalyzerResult:
    total: int
    after_phase1: int
    after_phase2: int
    after_phase3_frame: int
    after_phase3: int
    best: Optional[Dict] = None
    best_value: Optional[float] = None
    counts: Optional[np.ndarray] = None   # [access (grant-based, grant-free), percentile, target]
    percentiles: Sequence[float] = ()
    targets: Sequence[float] = ()
    seconds: float = 0.0
    log: List[str] = field(default_factory=list)


def run(parameters: Mapping, settings: Mapping, verbose: bool = True) -> AnalyzerResult:
    """Run the analyzer. ``parameters`` is the Appendix-C mapping, ``settings`` the ``analyzer`` section."""
    t0 = time.time()
    mode = settings.get("mode", "minimize")
    seed = settings.get("seed", None)
    rng = np.random.default_rng(seed)
    min_dl_share = float(settings.get("min_dl_share", 0.0))
    workers = settings.get("workers", None)
    backend = settings.get("backend", "local")
    batch = int(settings.get("batch_size", 2000))
    traffic = settings.get("traffic", {"type": "uniform", "a": 100, "b": 101, "packet_size": 64})

    def say(msg):
        res.log.append(msg)
        if verbose:
            print(msg, flush=True)

    fixed, choices = load_search_space(parameters)
    res = AnalyzerResult(total=count(choices), after_phase1=0, after_phase2=0, after_phase3_frame=0, after_phase3=0)
    say(f"Search space: {res.total:,} configurations")
    choices = prune_per_parameter(fixed, choices)
    res.after_phase1 = count(choices)
    say(f"Phase 1 (3GPP value ranges): {res.after_phase1:,}")
    if mode == "minimize":
        choices = fix_monotonic(choices)
        res.after_phase2 = count(choices) // len(_get("in_advance_submission", fixed, choices))
        say(f"Phase 2 (monotonic parameters fixed): {res.after_phase2:,}")
    else:
        res.after_phase2 = res.after_phase1
    stats = PruneStats()
    for _ in iter_configurations(fixed, choices, mode, min_dl_share, stats):
        pass
    res.after_phase3_frame, res.after_phase3 = stats.phase3_frame, stats.phase3_sr
    say(f"Phase 3 (cross-parameter checks): {res.after_phase3_frame:,}; "
        f"with an SR opportunity in an UL slot: {res.after_phase3:,}")
    if res.after_phase3 == 0:
        raise ValueError("no configuration is left after pruning")

    # The random variables are drawn once and shared by all configurations,
    # so their parameters must be fixed (optimize: false).
    for key in ("ue_preparation_time_sr_mean", "ue_preparation_time_sr_std", "gnb_processing_time_l1_up_mean",
                "gnb_processing_time_l1_up_std", "gnb_processing_time_l1_up_loc"):
        if key in choices:
            raise ValueError(f"{key} must not be optimized by the analyzer")
    template = Params(l_1_mean=fixed.get("ue_preparation_time_sr_mean", 0.0),
                      l_1_std=fixed.get("ue_preparation_time_sr_std", 0.0),
                      p_4_mean=fixed.get("gnb_processing_time_l1_up_mean", 0.0),
                      p_4_std=fixed.get("gnb_processing_time_l1_up_std", 0.0),
                      p_4_loc=fixed.get("gnb_processing_time_l1_up_loc", 0.0))

    if mode == "minimize":
        objective = settings.get("objective", "mean")
        n_coarse = int(settings.get("num_packets_coarse", 10))
        n_fine = int(settings.get("num_packets_fine", 1000))
        top = float(settings.get("top_fraction", 0.1))
        work = make_workload(traffic, n_coarse, template, rng)
        scored = []
        with _pool(workers, backend, work) as pool:
            jobs = _batches(iter_configurations(fixed, choices, mode, min_dl_share), batch, objective)
            for part in pool.imap_unordered(_eval_minimize, jobs):
                scored.extend(part)
        scored.sort(key=lambda x: x[0])
        keep = [c for _, c in scored[: max(1, math.ceil(len(scored) * top))]]
        say(f"Coarse pass ({n_coarse} packets): kept the best {len(keep):,}")
        work = make_workload(traffic, n_fine, template, rng)
        with _pool(workers, backend, work) as pool:
            jobs = _batches(iter(keep), max(1, batch // 10), objective)
            fine = [x for part in pool.imap_unordered(_eval_minimize, jobs) for x in part]
        res.best_value, res.best = min(fine, key=lambda x: x[0])
        say(f"Fine pass ({n_fine} packets): best {objective} latency = {res.best_value:.3f} ms")
    else:
        res.percentiles = tuple(float(x) for x in settings.get("reliability", (50, 90, 99.99)))
        res.targets = tuple(float(x) for x in settings.get("latency_targets_ms", (0.5, 1, 2)))
        n = int(settings.get("num_packets", 1000))
        work = make_workload(traffic, n, template, rng)
        res.counts = np.zeros((2, len(res.percentiles), len(res.targets)), dtype=np.int64)
        done = 0
        with _pool(workers, backend, work) as pool:
            jobs = _batches(iter_configurations(fixed, choices, mode, min_dl_share), batch, res.percentiles, res.targets)
            for counts, k in pool.imap_unordered(_eval_enumerate, jobs):
                res.counts += counts
                done += k
        say(f"Evaluated {done:,} configurations with {n} packets each")
    res.seconds = time.time() - t0
    return res


def format_counts(res: AnalyzerResult) -> str:
    """Table in the layout of Table 1."""
    head = "".join(f"{p:>10g}%" for p in res.percentiles)
    lines = [f"{'':14}{'grant-based':^{11 * len(res.percentiles)}}{'grant-free':^{11 * len(res.percentiles)}}",
             f"{'latency':14}{head}{head}"]
    for j, tgt in enumerate(res.targets):
        row = "".join(f"{res.counts[0, i, j]:>11,}" for i in range(len(res.percentiles)))
        row += "".join(f"{res.counts[1, i, j]:>11,}" for i in range(len(res.percentiles)))
        lines.append(f"< {tgt:g} ms".ljust(14) + row)
    return "\n".join(lines)
