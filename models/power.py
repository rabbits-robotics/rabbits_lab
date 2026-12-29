"""モータの消費電力を見積もる。1 つのモータにつき、次の 2 つを足す。

- 出力: トルク × 回る速さ
- 発熱: 一定の分（idle）＋ 係数（loss）× トルクの 2 乗。止まって支えているだけでも出る

ブレーキ側の出力は負になる。戻ってくる電力は当てにせず、モータごとに 0 で止める。
係数は、モータの公式の測定曲線（入力 − 出力）に合わせたので、モータドライバ、ギアの摩擦、鉄損の分も含む。
ただし、速さによる発熱の変化は入っていない。
"""

import dataclasses
import pathlib

import mujoco
import numpy as np

from models import fivebar_leg


@dataclasses.dataclass(frozen=True)
class PowerLimits:
    peak: float  # [W]
    average: float  # [W]


def load_limits(path: pathlib.Path = fivebar_leg.CONFIG_PATH) -> PowerLimits:
    return PowerLimits(**fivebar_leg.load_config(path)["power"])


class PowerMeter:
    """MuJoCo のモデルにある、すべてのモータの電力を 1 刻みずつ記録する。"""

    def __init__(self, model: mujoco.MjModel, path: pathlib.Path = fivebar_leg.CONFIG_PATH):
        motor = fivebar_leg.load_config(path)["motor"]
        self.dt = model.opt.timestep
        names = [model.actuator(i).name for i in range(model.nu)]
        # 名前の最後の語（hip、wheel）が種類。係数の無い種類があれば、数え漏らさないようにここで止まる
        self.kinds = [name.split("_")[-1] for name in names]
        self.loss_factors = np.array([motor[f"{kind}_loss"] for kind in self.kinds])
        self.idle = np.array([motor[f"{kind}_idle"] for kind in self.kinds])
        self.samples = []

    def record(self, data: mujoco.MjData) -> None:
        """mj_step の直後に呼ぶ。"""
        output = data.actuator_force * data.actuator_velocity
        self.samples.append((output, self.idle + self.loss_factors * data.actuator_force**2))

    def take(self) -> np.ndarray:
        """ここまでの記録を [時刻, 出力か発熱か, モータ] の並びで返して、記録を空にする。"""
        samples, self.samples = np.array(self.samples), []
        return samples

    def summarize(self, samples: np.ndarray) -> dict:
        """平均、1 秒間の平均の最大、山と、山の瞬間の内訳（種類ごとの出力と発熱）を W で返す。"""
        each = np.maximum(samples.sum(axis=1), 0.0)
        total = each.sum(axis=1)
        window = min(round(1.0 / self.dt), len(total))
        moving = np.convolve(total, np.ones(window) / window, mode="valid")
        top = int(total.argmax())
        parts = {}
        for kind in dict.fromkeys(self.kinds):
            chosen = [i for i, name in enumerate(self.kinds) if name == kind]
            heat = samples[top, 1, chosen].sum()
            parts[kind] = (each[top, chosen].sum() - heat, heat)
        return {"mean": total.mean(), "average": moving.max(), "peak": total[top], "parts": parts}
