# Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
# Laboratory of Sensing and Networking Systems (SENS).
# SPDX-License-Identifier: Apache-2.0

"""Command-line interface.

    latencyscope run      configs/ul_tdd_small_packets.yaml   [--out latencies.csv] [--plot latency.pdf]
    latencyscope analyze  configs/analyzer_min_latency.yaml
    latencyscope fit      configs/fit_ue_processing.yaml --measured measured.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from typing import Mapping

import numpy as np
import yaml

from . import analyzer, arrivals
from .fit import frange, grid_search
from .model import compute_contention_latency, compute_downlink_latency, compute_uplink_latency
from .params import Params


def _load_yaml(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def _compute_latency(cfg: Mapping, p: Params, rng: np.random.Generator) -> np.ndarray:
    direction = cfg.get("direction", "uplink")
    if direction == "uplink" and cfg.get("mode") == "contention":
        ues = cfg["ues"]
        times, sizes, per_ue = [], [], []
        for ue in ues:
            t, s = arrivals.from_config(ue["traffic"], rng)
            times.append(t)
            sizes.append(s)
            per_ue.append(Params.from_dict({**cfg["parameters"], **ue.get("parameters", {})}))
        return np.concatenate(compute_contention_latency(p, times, sizes, per_ue, rng=rng))
    t, s = arrivals.from_config(cfg["traffic"], rng)
    if direction == "uplink":
        return compute_uplink_latency(p, t, s, mode=cfg.get("mode", "independent"),
                               access=cfg.get("access", "grant-based"), rng=rng)["total"]
    if direction == "downlink":
        return compute_downlink_latency(p, t, s, rng=rng)["total"]
    raise ValueError("direction must be 'uplink' or 'downlink'")


def _summary(x: np.ndarray) -> str:
    q = np.percentile(x, [5, 50, 95, 99])
    return (f"packets={x.size}  min={x.min():.3f}  p5={q[0]:.3f}  mean={x.mean():.3f}  "
            f"p50={q[1]:.3f}  p95={q[2]:.3f}  p99={q[3]:.3f}  max={x.max():.3f}  [ms]")


def _plot(x: np.ndarray, path: str, measured: np.ndarray = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 4))
    lo = min(x.min(), measured.min()) if measured is not None else x.min()
    hi = max(x.max(), measured.max()) if measured is not None else x.max()
    bins = np.arange(np.floor(lo * 10) / 10, hi + 0.1, 0.05)
    ax.hist(x, bins=bins, density=True, alpha=0.7, label="LatencyScope")
    if measured is not None:
        ax.hist(measured, bins=bins, density=True, alpha=0.5, label="Measured")
    ax.set_xlabel("Latency [ms]")
    ax.set_ylabel("Probability density")
    ax.grid(True)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)


def cmd_run(args) -> int:
    cfg = _load_yaml(args.config)
    p = Params.from_dict(cfg["parameters"])
    rng = np.random.default_rng(cfg.get("seed"))
    lat = _compute_latency(cfg, p, rng)
    print(_summary(lat))
    if args.out:
        np.savetxt(args.out, lat, fmt="%.6f", header="latency_ms", comments="")
    if args.plot:
        _plot(lat, args.plot)
    return 0


def cmd_analyze(args) -> int:
    cfg = _load_yaml(args.config)
    res = analyzer.run(cfg["parameters"], cfg.get("analyzer", {}))
    if res.best is not None:
        print("\nBest configuration:")
        for key in analyzer.STRUCTURAL:
            print(f"  {key}: {res.best[key]}")
    if res.counts is not None:
        print("\nConfigurations meeting each latency-reliability target:")
        print(analyzer.format_counts(res))
    print(f"\nDone in {res.seconds:.1f} s")
    return 0


def _read_measured(path: str) -> np.ndarray:
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if "latency_ms" not in (reader.fieldnames or []):
            raise ValueError(f"{path}: missing column latency_ms")
        return np.asarray([float(r["latency_ms"]) for r in reader])


def cmd_fit(args) -> int:
    cfg = _load_yaml(args.config)
    fit_cfg = cfg["fit"]
    source = args.measured or fit_cfg.get("measured")
    if not source:
        raise SystemExit("fit: give the measured latencies with --measured FILE or fit.measured in the config")
    measured = _read_measured(source)
    grid = {}
    for key, spec in fit_cfg["grid"].items():
        grid[key] = frange(spec["start"], spec["stop"], spec["step"]) if isinstance(spec, Mapping) else list(spec)

    def model_latency(p: Params, seed: int) -> np.ndarray:
        return _compute_latency(cfg, p, np.random.default_rng(seed))

    best, dist, _ = grid_search(cfg["parameters"], grid, model_latency, measured, seed=cfg.get("seed", 0) or 0)
    print("Best parameters:")
    for k, v in best.items():
        print(f"  {k}: {v}")
    print(f"Wasserstein distance: {dist:.4f}")
    if args.plot:
        _plot(model_latency(Params.from_dict({**cfg["parameters"], **best}), cfg.get("seed", 0) or 0), args.plot, measured)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="latencyscope", description="LatencyScope: 5G RAN latency model")
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="compute the latency distribution of one configuration")
    r.add_argument("config")
    r.add_argument("--out", help="write per-packet latencies (ms) to this file")
    r.add_argument("--plot", help="save a histogram to this file")
    r.set_defaults(func=cmd_run)
    a = sub.add_parser("analyze", help="run the configuration analyzer")
    a.add_argument("config")
    a.set_defaults(func=cmd_analyze)
    f = sub.add_parser("fit", help="learn distribution parameters from measured latencies")
    f.add_argument("config")
    f.add_argument("--measured", help="CSV file with a latency_ms column")
    f.add_argument("--plot", help="save model vs. measurement histogram to this file")
    f.set_defaults(func=cmd_fit)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
