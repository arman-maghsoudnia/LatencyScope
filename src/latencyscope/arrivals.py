# Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
# Laboratory of Sensing and Networking Systems (SENS).
# SPDX-License-Identifier: Apache-2.0

"""Packet arrivals: synthetic inter-arrival processes and recorded traces."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping, Tuple, Union

import numpy as np


def _sizes(packet_size, n: int) -> np.ndarray:
    sizes = np.asarray(packet_size)
    if sizes.ndim == 0:
        return np.full(n, int(sizes))
    if sizes.shape != (n,):
        raise ValueError("packet_size must be a scalar or have one value per packet")
    return sizes.astype(int)


def synthetic(kind: str, num_packets: int, packet_size, rng: np.random.Generator,
              **kw) -> Tuple[np.ndarray, np.ndarray]:
    """Arrival times (ms) and sizes (bytes) of a synthetic packet stream.

    The first packet arrives after one inter-arrival time. kind:
      * ``periodic``  -- constant inter-arrival time ``interval``
      * ``uniform``   -- inter-arrival time uniform in [``a``, ``b``]
      * ``gaussian``  -- inter-arrival time Normal(``mean``, ``std``)
      * ``poisson``   -- exponential inter-arrival times, ``rate`` packets per ms
      * ``rayleigh``  -- inter-arrival time Rayleigh(``scale``)
    """
    n = int(num_packets)
    if kind == "periodic":
        gaps = np.full(n, float(kw["interval"]))
    elif kind == "uniform":
        gaps = rng.uniform(kw["a"], kw["b"], n)
    elif kind == "gaussian":
        gaps = rng.normal(kw["mean"], kw["std"], n)
    elif kind == "poisson":
        gaps = rng.exponential(1.0 / kw["rate"], n)
    elif kind == "rayleigh":
        gaps = rng.rayleigh(kw["scale"], n)
    else:
        raise ValueError(f"unknown arrival process {kind!r}")
    if np.any(gaps < 0):
        raise ValueError("negative inter-arrival time drawn; check the distribution parameters")
    times = np.cumsum(gaps)
    return times, _sizes(packet_size, n)


def from_config(cfg: Mapping, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Arrivals described by the ``traffic`` section of a run configuration."""
    cfg = dict(cfg)
    kind = cfg.pop("type")
    if kind == "trace":
        return load_trace(cfg["path"])
    return synthetic(kind, cfg.pop("num_packets"), cfg.pop("packet_size"), rng, **cfg)


def load_trace(path: Union[str, Path]) -> Tuple[np.ndarray, np.ndarray]:
    """Read a packet trace from a CSV file with columns ``time_ms`` and ``size_bytes``.

    ``time_ms`` is the time at which the packet is generated (UL: at the UE;
    DL: at the gNB input), in milliseconds. Times are taken relative to the
    first packet of the trace.
    """
    times, sizes = [], []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        missing = {"time_ms", "size_bytes"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing column(s) {', '.join(sorted(missing))}")
        for row in reader:
            times.append(float(row["time_ms"]))
            sizes.append(int(row["size_bytes"]))
    times = np.asarray(times)
    sizes = np.asarray(sizes, dtype=int)
    order = np.argsort(times, kind="stable")
    times, sizes = times[order], sizes[order]
    if times.size:
        times = times - times[0]
    return times, sizes
