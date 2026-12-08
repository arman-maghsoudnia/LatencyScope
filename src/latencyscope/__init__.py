# Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
# Laboratory of Sensing and Networking Systems (SENS).
# SPDX-License-Identifier: Apache-2.0

"""LatencyScope: a system-level mathematical framework for 5G RAN latency."""

from .model import compute_contention_latency, compute_downlink_latency, compute_uplink_latency
from .params import Params

__all__ = ["Params", "compute_uplink_latency", "compute_downlink_latency", "compute_contention_latency"]
__version__ = "1.0.0"
