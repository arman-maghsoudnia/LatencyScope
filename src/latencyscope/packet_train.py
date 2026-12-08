# Copyright (c) 2026 ECOLE POLYTECHNIQUE FEDERALE DE LAUSANNE, Switzerland,
# Laboratory of Sensing and Networking Systems (SENS).
# SPDX-License-Identifier: Apache-2.0

"""Uplink latency under RLC-layer queuing (Appendix E.3, Fig. 19).

Packets that share the UE buffer are no longer independent: a grant carries
whatever bytes are in the buffer, and a BSR reports what is left. Each byte
in the buffer is in one of four states:

    S0  arrived, not yet requested, reported or granted
    S1  present when the UE sent the SR
    S2  present when the UE sent a BSR (reported)
    S3  granted (read for transmission)

The functions below follow the transitions of the finite-state machine in
Fig. 19. Bytes are granted in FIFO order, so in every packet the granted
bytes form a prefix; a packet is therefore stored as its remaining size,
the number of granted bytes, and the state of its other bytes.

This model is for TDD. Packets are given in arrival order.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, List

import numpy as np

from .frame import next_dl_slot, next_sr_slot, next_ul_data_slot, sr_set
from .params import Params
from .uplink import _as_array


@dataclass
class _Packet:
    index: int
    arrival: float
    size: int          # bytes still in the buffer
    granted: int = 0   # leading bytes in state S3
    state: str = "S0"  # state of the bytes that are not granted

    @property
    def fully_granted(self) -> bool:
        return self.granted >= self.size


class _Buffer:
    def __init__(self, o_1: np.ndarray, sizes: np.ndarray):
        self.o_1 = o_1
        self.sizes = sizes
        self.packets: Deque[_Packet] = deque()
        self.next_index = 0

    def add_arrivals_until(self, t: float) -> None:
        """Append every packet that has arrived by time t (state S0)."""
        n = self.o_1.shape[0]
        while self.next_index < n and self.o_1[self.next_index] <= t:
            i = self.next_index
            self.packets.append(_Packet(i, float(self.o_1[i]), int(self.sizes[i])))
            self.next_index += 1

    def has_pending_arrivals(self) -> bool:
        return self.next_index < self.o_1.shape[0]

    def set_state(self, state: str, only: str = None) -> None:
        for pkt in self.packets:
            if pkt.granted == 0 and (only is None or pkt.state == only):
                pkt.state = state

    def grant(self, nbytes: int) -> None:
        """Grant the first ``nbytes`` bytes of the buffer (they move to S3)."""
        for pkt in self.packets:
            if nbytes <= 0:
                break
            take = min(nbytes, pkt.size - pkt.granted)
            pkt.granted += take
            nbytes -= take

    def all_granted(self) -> bool:
        return all(pkt.fully_granted for pkt in self.packets)

    def leading_granted(self) -> List[_Packet]:
        out = []
        for pkt in self.packets:
            if not pkt.fully_granted:
                break
            out.append(pkt)
        return out

    def drop_transmitted(self) -> None:
        """Remove fully granted packets and the granted prefix of the next one."""
        while self.packets and self.packets[0].fully_granted:
            self.packets.popleft()
        if self.packets and self.packets[0].granted:
            self.packets[0].size -= self.packets[0].granted
            self.packets[0].granted = 0

    def bytes_in(self, state: str) -> int:
        return sum(pkt.size - pkt.granted for pkt in self.packets if pkt.state == state)


def packet_train(p: Params, o_1, sizes, l_1, p_4) -> np.ndarray:
    """Per-packet UL latency (ms) when packets share the UE buffer."""
    if p.every_slot_dl_and_ul:
        raise ValueError("the packet-train model is defined for TDD with the common slot format")
    o_1 = np.asarray(o_1, dtype=float)
    n = o_1.shape[0]
    if n == 0:
        return np.zeros(0)
    if np.any(np.diff(o_1) < 0):
        raise ValueError("arrival times must be sorted")
    sizes = _as_array(sizes, n).astype(np.int64)
    l_1 = _as_array(l_1, n)
    p_4 = _as_array(p_4, n)

    S = p.S
    A = sr_set(p)
    U = p.ul_slots_per_period
    bi = p.bi_ul
    w_4 = p.w_4
    sr_to_mac = math.ceil((p.w_2 + p.p_1) / S)   # slots from the SR slot to MAC processing
    bsr_to_mac = math.ceil(p.p_1 / S)            # slots from the end of the BSR slot to MAC processing

    total = np.full(n, np.nan)
    buf = _Buffer(o_1, sizes)

    def finish(pkt: _Packet, t_end: float) -> None:
        total[pkt.index] = t_end + p_4[pkt.index] - pkt.arrival

    def finish_granted_in_slots(n_data: int) -> None:
        # Granted packets are sent back to back from the start of slot n_data.
        sent = 0
        for pkt in buf.leading_granted():
            sent += pkt.size
            if sent > U * bi:
                raise RuntimeError("granted bytes exceed one TDD period")
            finish(pkt, n_data * S + math.ceil(sent / bi) * S)

    def grant_slot_after(n_end: int) -> int:
        return int(next_dl_slot(np.array(n_end + bsr_to_mac + p.a_1 + 1), p))

    def data_slot_after(n_grant: int, k2: int) -> int:
        return int(next_ul_data_slot(np.array(n_grant + k2), p))

    buf.add_arrivals_until(o_1[0])
    now = float(o_1[0])
    state = "sr"
    n_grant = n_end = 0

    while True:
        if state == "sr":
            # Wait w_1 (SR), then w_3 + w_4 (initial grant); the grant covers g_I bytes.
            l1 = l_1[buf.packets[0].index]
            n_sr = int(next_sr_slot(np.array(now + l1), p, A))
            buf.set_state("S1")
            buf.add_arrivals_until(n_sr * S)
            n_grant = int(next_dl_slot(np.array(n_sr + sr_to_mac + p.a_1 + 1), p))
            now = n_grant * S + w_4
            buf.add_arrivals_until(now)
            buf.grant(p.g_I)
            state = "initial_grant_covers_all" if buf.all_granted() else "data_and_bsr"

        elif state == "initial_grant_covers_all":
            # Wait w_5 + w_6 - w_4 - l_1.
            n_data = data_slot_after(n_grant, p.k2_initial)
            l1 = l_1[buf.packets[0].index]
            now = (n_data + 1) * S - l1
            buf.add_arrivals_until(now)
            for pkt in buf.leading_granted():
                finish(pkt, now + l1)
            buf.drop_transmitted()
            state = "next_packet" if not buf.packets else "sr"

        elif state == "data_and_bsr":
            # Data in the initial grant plus a BSR; wait w_5 + w_6 - w_4.
            n_data = data_slot_after(n_grant, p.k2_initial)
            n_end = n_data + 1
            now = n_end * S
            for pkt in buf.leading_granted():
                finish(pkt, now)
            buf.drop_transmitted()
            buf.set_state("S2")
            buf.add_arrivals_until(now)
            state = "bsr_decision"

        elif state == "bsr_decision":
            # Reported bytes need more than one TDD period of UL slots?
            reported = buf.bytes_in("S2")
            state = "grant_one_period" if math.ceil(reported / bi) > U else "grant_all_reported"

        elif state == "grant_one_period":
            # Wait w'_3 + w_4; the grant covers Bi_UL * N_UL bytes.
            n_grant = grant_slot_after(n_end)
            buf.grant(bi * U)
            now = n_grant * S + w_4
            buf.add_arrivals_until(now)
            n_data = data_slot_after(n_grant, p.k2_bsr)
            finish_granted_in_slots(n_data)
            buf.drop_transmitted()
            if buf.bytes_in("S0") == 0:
                # No new BSR: wait w'_5 + w_6 - w_4.
                n_end = n_data + 1
            else:
                # New BSR for the bytes that arrived: wait w'_5 + w'_6 - w_4.
                buf.set_state("S2", only="S0")
                n_end = n_data + U
            now = n_end * S
            buf.add_arrivals_until(now)
            state = "bsr_decision"

        elif state == "grant_all_reported":
            # Wait w'_3 + w_4; the grant covers every reported byte.
            n_grant = grant_slot_after(n_end)
            for pkt in buf.packets:
                if pkt.state == "S0":
                    break
                pkt.granted = pkt.size
            now = n_grant * S + w_4
            buf.add_arrivals_until(now)
            state = "bsr_grant_covers_all" if buf.all_granted() else "bsr_grant_and_new_bsr"

        elif state == "bsr_grant_covers_all":
            # End of the train: wait w'_5 + w_6 - w_4 - l_1.
            n_data = data_slot_after(n_grant, p.k2_bsr)
            l1 = l_1[buf.packets[0].index]
            now = (n_data + 1) * S - l1
            buf.add_arrivals_until(now)
            finish_granted_in_slots(n_data)
            buf.drop_transmitted()
            state = "next_packet" if not buf.packets else "sr"

        elif state == "bsr_grant_and_new_bsr":
            # New BSR for the bytes that arrived: wait w'_5 + w_6 - w_4.
            n_data = data_slot_after(n_grant, p.k2_bsr)
            finish_granted_in_slots(n_data)
            buf.drop_transmitted()
            buf.set_state("S2", only="S0")
            n_end = n_data + 1
            now = n_end * S
            buf.add_arrivals_until(now)
            state = "bsr_decision"

        elif state == "next_packet":
            # Buffer empty: wait for the next packet.
            if not buf.has_pending_arrivals():
                break
            now = float(o_1[buf.next_index])
            buf.add_arrivals_until(now)
            state = "sr"

        else:  # pragma: no cover
            raise RuntimeError(f"unknown state {state}")

    return total
