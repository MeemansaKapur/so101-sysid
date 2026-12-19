"""Feetech STS3215 bus via ``scservo_sdk`` (the SDK LeRobot's Feetech bus wraps).

NOT exercised in this repository's runs (no hardware attached). The register map below is the
STS-series control table as used by LeRobot's ``feetech`` motor table; **verify every address
against the STS3215 datasheet / your firmware version before powering anything**.

Design choices:
* group sync-read of position (and, in a second sync-read, speed/load/temperature/voltage) so a
  cycle is two bus transactions, not 6x5;
* the host monotonic clock is sampled when each sync-read *returns* (that is the measurement time
  the logger stores) and again right after the goal write;
* angles: 4096 ticks/rev, 2048 = model zero (after LeRobot calibration homing offsets).
"""

from __future__ import annotations

import time

import numpy as np

from .bus import MotorBus, Reading

# STS series control table (verify!)
ADDR = {
    "torque_enable": (40, 1),
    "goal_position": (42, 2),
    "present_position": (56, 2),
    "present_speed": (58, 2),
    "present_load": (60, 2),
    "present_voltage": (62, 1),
    "present_temperature": (63, 1),
    "present_current": (69, 2),
}
TICKS_PER_REV = 4096
ZERO_TICK = 2048


def ticks_to_rad(t: np.ndarray) -> np.ndarray:
    return (np.asarray(t, float) - ZERO_TICK) * (2 * np.pi / TICKS_PER_REV)


def rad_to_ticks(q: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.asarray(q) * TICKS_PER_REV / (2 * np.pi) + ZERO_TICK), 0, TICKS_PER_REV - 1).astype(int)


def _signed(v: int, sign_bit: int = 15) -> int:
    """STS registers use sign-magnitude with the sign in bit 15 (verify)."""
    return -(v & ~(1 << sign_bit)) if v & (1 << sign_bit) else v


class FeetechBus(MotorBus):
    def __init__(self, port: str, ids=(1, 2, 3, 4, 5, 6), baudrate: int = 1_000_000):
        self.port_name, self.ids, self.baud = port, list(ids), baudrate
        self.seq = 0

    def connect(self) -> None:
        import scservo_sdk as scs  # optional dependency, only on the hardware machine

        self.scs = scs
        self.port = scs.PortHandler(self.port_name)
        self.ph = scs.PacketHandler(0)
        if not self.port.openPort() or not self.port.setBaudRate(self.baud):
            raise IOError(f"cannot open {self.port_name}")
        a, n = ADDR["present_position"]
        self.pos_reader = scs.GroupSyncRead(self.port, self.ph, a, n)
        a2 = ADDR["present_speed"][0]
        self.aux_reader = scs.GroupSyncRead(self.port, self.ph, a2, ADDR["present_temperature"][0] - a2 + 1)
        for i in self.ids:
            self.pos_reader.addParam(i)
            self.aux_reader.addParam(i)
        a, n = ADDR["goal_position"]
        self.writer = scs.GroupSyncWrite(self.port, self.ph, a, n)

    def disconnect(self) -> None:
        self.set_torque(False)
        self.port.closePort()

    def set_torque(self, enabled: bool) -> None:
        a, _ = ADDR["torque_enable"]
        for i in self.ids:
            self.ph.write1ByteTxRx(self.port, i, a, int(enabled))

    def read(self) -> Reading:
        a, n = ADDR["present_position"]
        ok = self.pos_reader.txRxPacket() == self.scs.COMM_SUCCESS
        t_ns = time.monotonic_ns()
        pos = np.full(len(self.ids), np.nan)
        if ok:
            for k, i in enumerate(self.ids):
                if self.pos_reader.isAvailable(i, a, n):
                    pos[k] = ticks_to_rad(self.pos_reader.getData(i, a, n))
        vel, load, temp, volt = (np.full(len(self.ids), np.nan) for _ in range(4))
        if self.aux_reader.txRxPacket() == self.scs.COMM_SUCCESS:
            for k, i in enumerate(self.ids):
                sp = self.aux_reader.getData(i, ADDR["present_speed"][0], 2)
                ld = self.aux_reader.getData(i, ADDR["present_load"][0], 2)
                vel[k] = ticks_to_rad(_signed(sp) + ZERO_TICK)
                load[k] = _signed(ld, 10)
                volt[k] = self.aux_reader.getData(i, ADDR["present_voltage"][0], 1) / 10.0
                temp[k] = self.aux_reader.getData(i, ADDR["present_temperature"][0], 1)
        self.seq += 1
        return Reading(t_ns, pos, vel, load, temp, float(np.nanmean(volt)), self.seq)

    def write_goal(self, q: np.ndarray) -> int:
        ticks = rad_to_ticks(q)
        self.writer.clearParam()
        for i, t in zip(self.ids, ticks):
            self.writer.addParam(i, [int(t) & 0xFF, (int(t) >> 8) & 0xFF])
        self.writer.txPacket()
        return time.monotonic_ns()
