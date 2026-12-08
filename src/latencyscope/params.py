# Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
# Laboratory of Sensing and Networking Systems (SENS).
# SPDX-License-Identifier: Apache-2.0

"""Model parameters.

All times are in milliseconds, sizes in bytes, and slot counts are integers.
The YAML keys follow Appendix C of the paper; the attribute names follow the
symbols of the formal model (Section 4.1 and Appendix E).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from typing import Any, Mapping, Optional


# YAML key -> attribute name.
YAML_KEYS = {
    # Frame structure
    "duplex": "duplex",
    "slot_format": "slot_format",
    "mini_slot_dl_symbols": "ms_dl_sym",
    "mini_slot_ul_first_symbol": "ms_ul_first_sym",
    "mini_slot_ul_end_symbol": "ms_ul_end_sym",
    "slot_duration": "S",
    "dl_ul_tx_period": "T",
    "nof_dl_slots": "d",
    "no_mixed_slot": "no_mixed_slot",
    # Scheduling request / control channels
    "sr_period": "sr_period",
    "sr_offset": "sr_offset",
    "pucch_st_sym": "pucch_st_sym",
    "pucch_nof_sym": "pucch_nof_sym",
    "pdcch_st_sym": "pdcch_st_sym",
    "pdcch_nof_sym": "pdcch_nof_sym",
    # Scheduling
    "k2": "k2",
    "in_advance_submission": "a_1",
    # UE timing
    "ue_preparation_time_sr_mean": "l_1_mean",
    "ue_preparation_time_sr_std": "l_1_std",
    "ue_l2_down_processing_time": "l_2",
    "ue_l2_down_processing_time_bsr": "l_2_prime",
    "ue_l1_up_processing_time_mean": "l_3_mean",
    "ue_l1_up_processing_time_std": "l_3_std",
    "ue_l1_up_processing_time_loc": "l_3_loc",
    # gNB timing
    "gnb_processing_time_sr": "p_1",
    "mac_scheduling_time": "p_2",
    "gnb_phy_processing_time": "p_3",
    "radio_preparation_time": "r_1",
    "gnb_processing_time_l1_up_mean": "p_4_mean",
    "gnb_processing_time_l1_up_std": "p_4_std",
    "gnb_processing_time_l1_up_loc": "p_4_loc",
    "gnb_processing_time_down_to_l2_mean": "p_5_mean",
    "gnb_processing_time_down_to_l2_std": "p_5_std",
    # Capacity
    "initial_grant_size": "g_I",
    "max_bytes_per_ul_slot": "bi_ul",
    "max_bytes_per_dl_slot": "bi_dl",
    # Delay outside the RAN (commercial networks, Section 5)
    "wired_delay_mean": "wired_delay_mean",
    "wired_delay_std": "wired_delay_std",
}

ATTR_TO_YAML = {v: k for k, v in YAML_KEYS.items()}


@dataclass
class Params:
    """Configuration and timing parameters of the latency model.

    Random variables (Section 4.2):
      * l_1 (UE preparation time for the SR) ~ Normal(l_1_mean, l_1_std)
      * p_4 (gNB uplink processing, L1 up to SDAP) ~ p_4_loc + LogNormal(ln(p_4_mean), p_4_std)
      * p_5 (gNB downlink processing, SDAP down to RLC) ~ LogNormal(ln(p_5_mean), p_5_std)
      * l_3 (UE downlink processing, PHY up to APP) ~ l_3_loc + LogNormal(ln(l_3_mean), l_3_std)
      * wired delay (optional) ~ Normal(wired_delay_mean, wired_delay_std)

    For the log-normal variables, ``*_mean`` is the median of the log-normal
    part and ``*_std`` is the standard deviation of its logarithm. Setting a
    ``*_std`` to 0 makes the variable deterministic.
    """

    # Frame structure
    duplex: str = "tdd"          # "tdd" or "fdd"
    slot_format: str = "common"  # TDD only: "common" (DL, mixed and UL slots) or "mini-slot"
    S: float = 0.5               # slot duration (ms), 1 ms / 2^mu
    T: int = 4                   # slots in the TDD period
    d: int = 2                   # DL slots at the start of the period; slot d is the mixed slot
    no_mixed_slot: bool = True   # True: PUSCH is not scheduled in the mixed slot

    # Mini-slot format: every slot has DL symbols [0, ms_dl_sym), a guard, and UL
    # symbols [ms_ul_first_sym, ms_ul_end_sym)
    ms_dl_sym: int = 6
    ms_ul_first_sym: int = 8
    ms_ul_end_sym: int = 14

    # SR / control channels
    sr_period: int = 4           # SR_P (slots)
    sr_offset: int = 3           # SR_O (slots)
    pucch_st_sym: int = 13       # UC_st
    pucch_nof_sym: int = 1       # UC_no
    pdcch_st_sym: int = 0        # DC_st
    pdcch_nof_sym: int = 1       # DC_no

    # Scheduling
    k2: int = 2                  # configured K2; the model uses max(k2, k2_min)
    a_1: int = 3                 # slots the MAC schedules in advance

    # UE timing (ms)
    l_1_mean: float = 1.2
    l_1_std: float = 0.1
    l_2: float = 0.6             # UE MAC/PHY preparation after a grant
    l_2_prime: Optional[float] = None  # same, for grants after a BSR (defaults to l_2)
    l_3_mean: float = 0.25
    l_3_std: float = 0.0
    l_3_loc: float = 0.0

    # gNB timing (ms)
    p_1: float = 0.1             # SR processing
    p_2: float = 0.1             # MAC scheduling
    p_3: float = 0.01            # PHY processing
    r_1: float = 0.3             # radio preparation time
    p_4_mean: float = 0.13
    p_4_std: float = 0.0
    p_4_loc: float = 0.0
    p_5_mean: float = 0.3
    p_5_std: float = 0.0

    # Capacity (bytes)
    g_I: int = 512               # size of the initial grant that follows an SR
    bi_ul: int = 4100            # Bi_UL, payload of one UL slot
    bi_dl: int = 4100            # Bi_DL, payload of one DL slot

    # Additive delay outside the RAN (ms)
    wired_delay_mean: float = 0.0
    wired_delay_std: float = 0.0

    def __post_init__(self) -> None:
        self.duplex = str(self.duplex).lower()
        if self.duplex not in ("tdd", "fdd"):
            raise ValueError(f"duplex must be 'tdd' or 'fdd', got {self.duplex!r}")
        self.slot_format = str(self.slot_format).lower().replace("_", "-")
        if self.slot_format not in ("common", "mini-slot"):
            raise ValueError(f"slot_format must be 'common' or 'mini-slot', got {self.slot_format!r}")
        if self.slot_format == "mini-slot" and self.duplex != "tdd":
            raise ValueError("the mini-slot format is a TDD slot format")
        if self.l_2_prime is None:
            self.l_2_prime = self.l_2
        for name in ("T", "d", "sr_period", "sr_offset", "pucch_st_sym", "pucch_nof_sym",
                     "pdcch_st_sym", "pdcch_nof_sym", "k2", "a_1", "g_I", "bi_ul", "bi_dl",
                     "ms_dl_sym", "ms_ul_first_sym", "ms_ul_end_sym"):
            value = getattr(self, name)
            if float(value) != int(value):
                raise ValueError(f"{ATTR_TO_YAML.get(name, name)} must be an integer, got {value}")
            setattr(self, name, int(value))
        self.no_mixed_slot = bool(self.no_mixed_slot)
        if self.S <= 0:
            raise ValueError("slot_duration must be positive")
        if self.sr_period <= 0:
            raise ValueError("sr_period must be positive")
        if self.bi_ul <= 0 or self.bi_dl <= 0:
            raise ValueError("max_bytes_per_ul_slot and max_bytes_per_dl_slot must be positive")
        if self.duplex == "tdd" and self.slot_format == "common":
            if not 0 <= self.d < self.T:
                raise ValueError("nof_dl_slots must satisfy 0 <= nof_dl_slots < dl_ul_tx_period")
        if self.mini_slot:
            if not 1 <= self.ms_dl_sym <= self.ms_ul_first_sym < self.ms_ul_end_sym <= 14:
                raise ValueError("mini-slot symbols must satisfy 1 <= mini_slot_dl_symbols <= "
                                 "mini_slot_ul_first_symbol < mini_slot_ul_end_symbol <= 14")
            if self.pdcch_st_sym + self.pdcch_nof_sym > self.ms_dl_sym:
                raise ValueError("the PDCCH must lie in the DL symbols of the mini-slot")
            if self.pucch_st_sym < self.ms_ul_first_sym or self.pucch_st_sym + self.pucch_nof_sym > self.ms_ul_end_sym:
                raise ValueError("the PUCCH must lie in the UL symbols of the mini-slot")

    # ------------------------------------------------------------------
    # Derived quantities
    # ------------------------------------------------------------------
    @property
    def mini_slot(self) -> bool:
        return self.duplex == "tdd" and self.slot_format == "mini-slot"

    @property
    def every_slot_dl_and_ul(self) -> bool:
        """FDD, or TDD with the mini-slot format: every slot carries both DL and UL."""
        return self.duplex == "fdd" or self.mini_slot

    @property
    def ul_data_end(self) -> float:
        """End of the UL data within its slot (ms from the slot start)."""
        return self.ms_ul_end_sym / 14 * self.S if self.mini_slot else self.S

    @property
    def dl_data_end(self) -> float:
        """End of the DL data within its slot (ms from the slot start)."""
        return self.ms_dl_sym / 14 * self.S if self.mini_slot else self.S

    @property
    def first_ul_data_slot(self) -> int:
        """Index (within the TDD period) of the first slot that can carry PUSCH."""
        return self.d + 1 if self.no_mixed_slot else self.d

    @property
    def ul_slots_per_period(self) -> int:
        """Number of slots per TDD period that can carry PUSCH."""
        return self.T - self.first_ul_data_slot

    @property
    def w_2(self) -> float:
        """End of the PUCCH carrying the SR, relative to the start of its slot."""
        return (self.pucch_st_sym + self.pucch_nof_sym) / 14 * self.S

    @property
    def w_4(self) -> float:
        """End of the PDCCH carrying the grant, relative to the start of its slot."""
        return (self.pdcch_st_sym + self.pdcch_nof_sym) / 14 * self.S

    @property
    def k2_initial(self) -> int:
        """K2 of the grant that follows the SR: the configured K2, but at least k_2,min."""
        return max(self.k2, math.ceil((self.w_4 + self.l_2) / self.S))

    @property
    def k2_bsr(self) -> int:
        """K2 of the grant that follows a BSR: the configured K2, but at least k'_2,min."""
        return max(self.k2, math.ceil((self.w_4 + self.l_2_prime) / self.S))

    # ------------------------------------------------------------------
    # YAML helpers
    # ------------------------------------------------------------------
    @classmethod
    def from_dict(cls, cfg: Mapping[str, Any], strict: bool = True) -> "Params":
        """Build from a mapping that uses the YAML keys of the paper.

        Keys that are not model parameters raise an error when ``strict`` is
        True, so that a typo does not silently fall back to a default.
        """
        kwargs = {}
        unknown = []
        for key, value in cfg.items():
            if key in YAML_KEYS:
                kwargs[YAML_KEYS[key]] = value
            elif strict:
                unknown.append(key)
        if unknown:
            raise KeyError(f"unknown parameter(s): {', '.join(sorted(unknown))}")
        return cls(**kwargs)

    def to_dict(self) -> dict:
        return {ATTR_TO_YAML[f.name]: getattr(self, f.name) for f in fields(self)}

    def replace(self, **changes) -> "Params":
        values = {f.name: getattr(self, f.name) for f in fields(self)}
        values.update(changes)
        return Params(**values)

