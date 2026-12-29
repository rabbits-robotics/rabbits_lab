"""モータが出せるトルクの上限を、回る速さに合わせて変える。

速く回るほど、モータの中で電源に逆らう電圧が生まれ、出せるトルクが減る。ここでは直線で近似する。

    出せるトルク = 小さいほう（最大トルク、止まっているときのトルク × (1 − 速さ ÷ 無負荷の速さ)）

「止まっているときのトルク」は、公式の測定曲線に合わせた直線の値で、最大トルクより大きい。
回っている向きと逆（ブレーキ側）には、最大トルクまで出せるとする。
"""

import math
import pathlib

import mujoco
import numpy as np

from models import fivebar_leg

KINDS = ("hip", "wheel")  # 首は遅くしか動かさないので、最大トルクだけで抑える


class SpeedLimits:
    """MuJoCo のモデルの股と車輪のモータに、速さで決まるトルクの上限をかける。"""

    def __init__(self, model: mujoco.MjModel, path: pathlib.Path = fivebar_leg.CONFIG_PATH):
        motor = fivebar_leg.load_config(path)["motor"]
        self.model = model
        kinds = [model.actuator(i).name.split("_")[-1] for i in range(model.nu)]
        self.ids = np.array([i for i, kind in enumerate(kinds) if kind in KINDS])
        chosen = [kinds[i] for i in self.ids]
        self.is_hip = np.array([kind == "hip" for kind in chosen])
        self.peak = np.array([motor[f"{kind}_torque_max"] for kind in chosen])
        self.stall = np.array([motor[f"{kind}_stall_torque"] for kind in chosen])
        self.no_load = np.array([motor[f"{kind}_no_load_speed"] for kind in chosen]) * 2.0 * math.pi / 60.0

    def apply(self, data: mujoco.MjData, hip_limit: float = math.inf) -> None:
        """mj_step の直前に呼ぶ。hip_limit は、股を動かしている向きのトルクに、さらにかける上限 [Nm]。"""
        speed = data.actuator_velocity[self.ids]
        drive = np.clip(self.stall * (1.0 - np.abs(speed) / self.no_load), 0.0, self.peak)
        drive = np.where(self.is_hip, np.minimum(drive, hip_limit), drive)
        self.model.actuator_forcerange[self.ids, 0] = np.where(speed > 0.0, -self.peak, -drive)
        self.model.actuator_forcerange[self.ids, 1] = np.where(speed > 0.0, drive, self.peak)

    def reset(self) -> None:
        """速さによる上限を外して、最大トルクに戻す。"""
        self.model.actuator_forcerange[self.ids] = np.stack([-self.peak, self.peak], axis=1)
