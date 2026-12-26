# LatencyScope

LatencyScope is a system-level mathematical framework for one-way uplink and
downlink latency in the 5G radio access network (RAN). It models the
latency sources along the protocol stack (processing, protocol and radio
latency), the dependencies among configuration parameters, and the
nondeterministic delays, and computes the latency distribution of a traffic
pattern for a given configuration. A configuration analyzer searches large
configuration spaces for the settings that minimize latency or meet a
latency-reliability target.

This repository contains the implementation of the models and of the
configuration analyzer described in the paper *LatencyScope: A System-Level
Mathematical Framework for 5G RAN Latency*, accepted to NINeS 2027 (to
appear). The preprint is on [arXiv](https://arxiv.org/abs/2511.21277).

Project page: [sens.epfl.ch/research/latencyscope](https://sens.epfl.ch/research/latencyscope/),
with a latency calculator you can try in your browser.

## Installation

Python 3.9 or newer.

```bash
pip install .            # or: pip install -e ".[plot,test]"
```

Optional extras: `plot` (matplotlib, for `--plot`), `ray` (to run the
analyzer on a Ray cluster), `test` (pytest).

## Quick start

```bash
latencyscope run configs/ul_tdd_small_packets.yaml --plot latency.pdf
```

```
packets=10000  min=...  p5=...  mean=...  p50=...  p95=...  p99=...  max=...  [ms]
```

From Python:

```python
import numpy as np
from latencyscope import Params, compute_uplink_latency

p = Params(S=0.5, T=4, d=2, sr_period=4, sr_offset=3, k2=2, a_1=3,
           l_1_mean=1.464, l_1_std=0.175, p_4_mean=0.13, p_4_std=0.40, p_4_loc=0.27)
arrivals = np.arange(1, 10001) * 101.0          # one 64-byte packet every 101 ms
result = compute_uplink_latency(p, arrivals, sizes=64, seed=1)
latency = result["total"]                        # ms, one value per packet
```

`compute_uplink_latency` also returns every latency component (`w_1` ... `w_7`,
`w_3_prime`, `w_5_prime`, `w_6_prime`, `w_rest`).

## What is modeled

| Case | Paper | Code |
| --- | --- | --- |
| UL, TDD, packets that fit in the initial grant (`w_1` ... `w_7`) | §4.1 | `uplink.grant_based` |
| UL, TDD, larger packets: BSR, new grant, several TDD periods | App. E.1 | `uplink.grant_based` |
| UL, TDD, repeated SRs when the grant arrives after the next SR opportunity | App. E.2 | `uplink.grant_based` |
| UL under congestion, packets sharing the RLC buffer (state machine of Fig. 19) | App. E.3 | `packet_train.packet_train` |
| UL with grant-free access | App. E.4 | `uplink.grant_free` |
| DL in TDD | App. E.5 | `downlink.downlink` |
| UL and DL with the mini-slot format | App. E.6 | `uplink.grant_based`, `downlink.downlink` with `slot_format: mini-slot` |
| UL and DL in FDD | App. E.7 | `uplink.grant_based`, `downlink.downlink` with `duplex: fdd` |
| UL under multi-UE contention, round-robin scheduler (baseline from the independent-packet model) | App. E.8 | `contention.round_robin` |
| Nondeterministic inputs (UE and gNB processing times, arrivals) | §4.2 | `random_variables`, `arrivals` |
| Learned input distributions (Wasserstein fit) | §4.2 | `fit` |
| Configuration analyzer | §4.3 | `analyzer` |
| SR opportunities, set A in closed form (Proposition 1) | §4.1, App. A | `frame.sr_opportunities_closed_form` |
| Wired delay outside the RAN (commercial networks) | §5 | `wired_delay_mean`, `wired_delay_std` |

## Configuration files

A run is described by a YAML file. `configs/` has one example per case.

```yaml
direction: uplink          # uplink | downlink
access: grant-based        # grant-based | grant-free
mode: independent          # independent | packet-train | contention
seed: 1

traffic:
  type: periodic           # periodic | uniform | gaussian | poisson | rayleigh | trace
  num_packets: 10000
  packet_size: 64          # bytes
  interval: 101            # ms

parameters:
  slot_duration: 0.5
  ...
```

### Parameters

All times are in milliseconds and sizes in bytes. The keys follow
Appendix C of the paper. The downlink, FDD, mini-slot and wired-delay keys are
additional.

| Key | Symbol | Meaning |
| --- | --- | --- |
| `duplex` | | `tdd` (default) or `fdd` |
| `slot_format` | | TDD only: `common` (the default, with DL, mixed and UL slots) or `mini-slot` (every slot has DL and UL symbols) |
| `mini_slot_dl_symbols` | Sy_lDL | mini-slot: number of DL symbols at the start of each slot |
| `mini_slot_ul_first_symbol`, `mini_slot_ul_end_symbol` | Sy_fUL, Sy_lUL | mini-slot: the UL symbols are `[first, end)`, and 14 is the end of the slot |
| `slot_duration` | S | slot duration, 1 ms / 2^μ |
| `dl_ul_tx_period` | T | slots per TDD period |
| `nof_dl_slots` | d | DL slots at the start of the period. Slot d is the mixed slot and slots d+1 ... T-1 are UL |
| `no_mixed_slot` | | `true` (default): PUSCH is not scheduled in the mixed slot. `false`: PUSCH may use it |
| `sr_period`, `sr_offset` | SR_P, SR_O | SR periodicity and offset (slots). For grant-free access, the periodicity and offset of the preconfigured UL slots |
| `pucch_st_sym`, `pucch_nof_sym` | UC_st, UC_no | first symbol and length of the PUCCH carrying the SR |
| `pdcch_st_sym`, `pdcch_nof_sym` | DC_st, DC_no | first symbol (default 0) and length of the PDCCH carrying the grant |
| `k2` | k_2 | slots between grant and PUSCH. The model uses max(`k2`, k_2,min) for the initial grant and max(`k2`, k'_2,min) after a BSR |
| `in_advance_submission` | a_1 | slots the MAC schedules in advance |
| `ue_preparation_time_sr_mean`, `_std` | l_1 | UE preparation time before the SR, Normal(mean, std), not truncated |
| `ue_l2_down_processing_time` | l_2 | UE preparation time after a grant |
| `ue_l2_down_processing_time_bsr` | l'_2 | same, after a BSR grant (defaults to l_2) |
| `gnb_processing_time_sr` | p_1 | gNB processing of the SR (and of the BSR) |
| `mac_scheduling_time`, `gnb_phy_processing_time` | p_2, p_3 | MAC and PHY processing (constraints on a_1, §4.1) |
| `radio_preparation_time` | r_1 | radio preparation time (constraint on a_1, §4.1) |
| `gnb_processing_time_l1_up_mean`, `_std`, `_loc` | p_4 | gNB UL processing, loc + LogNormal(ln(mean), std) |
| `gnb_processing_time_down_to_l2_mean`, `_std` | p_5 | gNB DL processing, LogNormal(ln(mean), std) |
| `ue_l1_up_processing_time_mean`, `_std`, `_loc` | l_3 | UE DL processing, loc + LogNormal(ln(mean), std) |
| `initial_grant_size` | g_I | size of the grant that follows an SR (default 512) |
| `max_bytes_per_ul_slot`, `max_bytes_per_dl_slot` | Bi_UL, Bi_DL | payload of one UL / DL slot (default 4100), see App. E.1 and E.5 |
| `wired_delay_mean`, `wired_delay_std` | | Gaussian delay outside the RAN, added to the latency (default 0) |

For the log-normal variables, `*_mean` is the median of the log-normal part
and `*_std` the standard deviation of its logarithm. A `*_std` of 0 makes
the variable deterministic.

### Traffic

Synthetic inter-arrival processes: `periodic` (`interval`), `uniform` (`a`,
`b`), `gaussian` (`mean`, `std`), `poisson` (`rate`, packets per ms) and
`rayleigh` (`scale`). The first packet arrives after one inter-arrival time.
A recorded trace is read from a CSV file with the columns `time_ms` and
`size_bytes`:

```yaml
traffic:
  type: trace
  path: my_trace.csv
```

### Time reference

Arrival times are in milliseconds, relative to the gNB time reference:
time 0 is the start of slot 0, the first slot of a TDD period.

## Configuration analyzer

```bash
latencyscope analyze configs/analyzer_min_latency.yaml
```

The search space follows Appendix C: each parameter has a `value` and, when
`optimize: true`, a list of `discrete_values`. The analyzer prunes the
Cartesian product in three phases and then evaluates the remaining
configurations with the model. The phases check the 3GPP value ranges, fix
the parameters with a monotonic effect to their best value, and apply
cross-parameter constraints such as valid TDD periods, the a_1 constraints
of §4.1, and SR opportunities in UL slots.

* `mode: minimize` finds the configuration with the lowest `objective`
  (`mean`, `min`, `max` or a percentile such as `p99`) with a coarse pass
  over all remaining configurations and a fine pass over the best
  `top_fraction`.
* `mode: enumerate` evaluates every remaining configuration and counts how
  many meet each latency target at each reliability level, for grant-based
  and grant-free access, over the search space of Table 1. A configuration
  meets a target when the latency percentile is strictly below it. The
  percentiles are estimated from `num_packets` packets.

`configs/analyzer_min_latency.yaml` is the search space of Appendix C:
32.7 billion configurations, 561,792 after the frame, timing, PUCCH and
SR offset checks, and 267,632 with an SR opportunity in an UL slot.
`configs/analyzer_reliability_fr1.yaml` enumerates about 282 million
configurations and is meant for a cluster: with `backend: ray`, the analyzer
runs on the Ray cluster the machine is connected to (`ray start`), and
`latencyscope` must be installed on every node. When calling
`latencyscope.analyzer.run` from a script, put the call under
`if __name__ == "__main__":`, since the worker processes import the script.

## Learning distribution parameters

When a processing time cannot be measured directly, its parameters can be
learned from measured latencies (§4.2): the model is run for every point of
a grid, and the point with the smallest Wasserstein distance to the
measurement is kept.

```bash
latencyscope fit configs/fit_ue_processing.yaml --measured measured.csv --plot fit.pdf
```

`measured.csv` has one column, `latency_ms`.

## Traffic generation

Most of the traffic in the paper's measurements was generated or replayed with
[LateFrame](https://github.com/arman-maghsoudnia/LateFrame), the traffic
generator and replayer described in §5 and Appendix B. LateFrame is a Linux UDP
traffic generator that sends packets at precise inter-arrival times. It
generates constant, Poisson and Gaussian traffic, and it replays captured
traces, such as the Zoom and Dota 2 traffic, while keeping their packet timing
and, where possible, their packet sizes. To compare LatencyScope with your own
measurements, generate the traffic with LateFrame and describe the same arrival
process in the `traffic` section of the configuration.

## Tests

```bash
pip install -e ".[test]"
pytest
```

The tests check the vectorized models against slot-by-slot implementations
of the paper's pseudocode, Proposition 1 against enumeration, the analyzer's
pruning against brute force, and the example configurations end to end.

## License

Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
Laboratory of Sensing and Networking Systems (SENS). Licensed under the
[Apache License, Version 2.0](LICENSE).

## Citation

If you use LatencyScope, please cite our NINeS 2027 paper:

```bibtex
@InProceedings{maghsoudnia_et_al:OASIcs.NINeS.2027,
  author    = {Maghsoudnia, Arman and Gong, Aoyu and Cannat{\`a}, Raphael and Dumitriu, Dan Mihai and Hassanieh, Haitham},
  title     = {{LatencyScope: A System-Level Mathematical Framework for 5G RAN Latency}},
  booktitle = {2nd New Ideas in Networked Systems (NINeS 2027)},
  series    = {Open Access Series in Informatics (OASIcs)},
  ISSN      = {2190-6807},
  year      = {2027},
  publisher = {Schloss Dagstuhl -- Leibniz-Zentrum f{\"u}r Informatik},
  address   = {Dagstuhl, Germany},
  note      = {To appear}
}
```
