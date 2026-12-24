"""5 節リンクの脚 2 本で立つ、倒立二輪の機体のモデル（MJCF）。

座標は x 前、y 左、z 上。股の軸の高さで、左右の脚の真ん中を、胴体の原点にする。
寸法と重さは config/wheeled_biped.yaml から読む。首、射撃機構、バッテリーなどは、まとめて 1 つの箱の重さとして胴体に入れる。
"""

import dataclasses
import pathlib

from models import fivebar_leg


@dataclasses.dataclass(frozen=True)
class WheeledBipedParams:
    """機体の寸法、重さ、車輪のモータの上限。長さは m、重さは kg。"""

    leg: fivebar_leg.FivebarLegParams  # この body_mass は脚 1 本だけのモデルの値なので、ここでは使わない
    total_mass: float
    track: float
    body_size: tuple[float, float, float]
    body_com_height: float
    wheel_torque_max: float

    @property
    def body_mass(self) -> float:
        """全体から、脚と車輪を引いた残り。"""
        leg = self.leg
        return self.total_mass - 2.0 * (2.0 * (leg.upper_mass + leg.lower_mass) + leg.wheel_mass)


def load_params(path: pathlib.Path = fivebar_leg.CONFIG_PATH) -> WheeledBipedParams:
    config = fivebar_leg.load_config(path)
    return WheeledBipedParams(
        leg=fivebar_leg.load_params(path),
        total_mass=config["total_mass"],
        track=config["track"],
        body_size=tuple(config["body"]["size"]),
        body_com_height=config["body"]["com_height"],
        wheel_torque_max=config["motor"]["wheel_torque_max"],
    )


SIDES = {"left": 1.0, "right": -1.0}


def build_mjcf(params: WheeledBipedParams, timestep: float = 0.001, ground: bool = True) -> str:
    """機体の MJCF を作る。ground の扱いは fivebar_leg.build_mjcf と同じ。"""
    leg = params.leg
    half = [size / 2.0 for size in params.body_size]
    legs = "".join(
        f"""
      <body name="{side}_leg" pos="0 {sign * params.track / 2.0} 0">{fivebar_leg.leg_bodies(leg, timestep, side + "_")}
      </body>"""
        for side, sign in SIDES.items()
    )
    loops = "".join(fivebar_leg.loop_connect(leg, timestep, side + "_") for side in SIDES)
    hips = "".join(fivebar_leg.hip_actuators(leg, side + "_") for side in SIDES)
    wheels = "".join(
        f"""
    <motor name="{side}_wheel" joint="{side}_wheel" ctrllimited="true"
           ctrlrange="{-params.wheel_torque_max} {params.wheel_torque_max}"/>"""
        for side in SIDES
    )
    return f"""<mujoco model="wheeled_biped">
  <option timestep="{timestep}" integrator="implicitfast"/>
  <default><geom contype="0" conaffinity="0" friction="1 0.005 0.0001"/></default>
  <worldbody>
    {fivebar_leg.GROUND_GEOM if ground else ""}
    <body name="base" pos="0 0 {leg.ref_length + leg.wheel_radius}">
      <freejoint name="root"/>
      <geom name="body" type="box" pos="0 0 {params.body_com_height}" size="{half[0]} {half[1]} {half[2]}"
            mass="{params.body_mass}" contype="1" conaffinity="1"/>
      <!-- 表示用。Newton の画面には、接触用の形が出ない -->
      <geom type="box" pos="0 0 {params.body_com_height}" size="{half[0]} {half[1]} {half[2]}" mass="0"/>{legs}
    </body>
  </worldbody>
  <equality>{loops}
  </equality>
  <actuator>{hips}{wheels}
  </actuator>
</mujoco>
"""
