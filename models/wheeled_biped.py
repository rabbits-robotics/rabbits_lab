"""5 節リンクの脚 2 本で立つ、倒立二輪の機体のモデル（MJCF）。

座標は x 前、y 左、z 上。股の軸の高さで、左右の脚の真ん中を、胴体の原点にする。
寸法と重さは config/wheeled_biped.yaml から読む。首は Yaw と Pitch の 2 軸で、それぞれ 1 つの箱とみなす。
"""

import dataclasses
import math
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
    neck_yaw_size: tuple[float, float, float]
    neck_yaw_height: float
    neck_yaw_mass: float
    neck_pitch_size: tuple[float, float, float]
    neck_pitch_height: float
    neck_pitch_mass: float
    neck_pitch_range: tuple[float, float]  # [度]
    panel_size: float
    panel_thickness: float
    panel_angle: float  # [度]
    panel_mass: float
    panel_radius: float
    panel_height: float
    panel_side_radius: float
    panel_side_height: float
    caster_distance: float
    caster_drop: float
    caster_radius: float
    wheel_torque_max: float
    yaw_torque_max: float
    pitch_torque_max: float
    yaw_armature: float
    pitch_armature: float
    neck_kp: float = 10.0  # 首の位置制御 [Nm/rad]
    neck_kd: float = 0.25  # [Nm s/rad]

    @property
    def body_mass(self) -> float:
        """全体から、脚、車輪、首、パネルを引いた残り。"""
        leg = self.leg
        legs = 2.0 * (2.0 * (leg.upper_mass + leg.lower_mass) + leg.wheel_mass)
        return self.total_mass - legs - self.neck_yaw_mass - self.neck_pitch_mass - len(PANELS) * self.panel_mass


def load_params(path: pathlib.Path = fivebar_leg.CONFIG_PATH) -> WheeledBipedParams:
    config = fivebar_leg.load_config(path)
    return WheeledBipedParams(
        leg=fivebar_leg.load_params(path),
        total_mass=config["total_mass"],
        track=config["track"],
        body_size=tuple(config["body"]["size"]),
        body_com_height=config["body"]["com_height"],
        **{f"neck_{key}": value for key, value in config["neck"].items()},
        **{f"panel_{key}": value for key, value in config["panel"].items()},
        **{f"caster_{key}": value for key, value in config["caster"].items()},
        **{
            key: config["motor"][key]
            for key in ("wheel_torque_max", "yaw_torque_max", "pitch_torque_max", "yaw_armature", "pitch_armature")
        },
    )


SIDES = {"left": 1.0, "right": -1.0}
PANELS = {"front": 0.0, "left": 90.0, "rear": 180.0, "right": 270.0}  # 上から見た向き [度]


def panel_bodies(params: WheeledBipedParams) -> str:
    """前後左右のヒットパネルを作る。各 body の原点は面の中心で、x が面の外向き、y が横、z が面に沿って上。"""
    size, thickness = params.panel_size / 2.0, params.panel_thickness / 2.0
    tilt = math.radians(90.0 - params.panel_angle)  # 面が上を向く角度
    bodies = ""
    for name, degrees in PANELS.items():
        yaw = math.radians(degrees)
        cos, sin = math.cos(yaw), math.sin(yaw)
        side = f"{-sin} {cos} 0"
        if name in SIDES:
            radius, height = params.panel_side_radius, params.panel_side_height
        else:
            radius, height = params.panel_radius, params.panel_height
        shape = f'type="box" pos="{-thickness} 0 0" size="{thickness} {size} {size}"'
        # xyaxes は x と y を指定するので、面の外向きと横を渡す。z は自動で上になる
        normal = f"{math.cos(tilt) * cos} {math.cos(tilt) * sin} {math.sin(tilt)}"
        bodies += f"""
      <body name="{name}_panel" pos="{radius * cos} {radius * sin} {height}"
            xyaxes="{normal} {side}">
        <geom name="{name}_panel" {shape} mass="{params.panel_mass}" contype="1" conaffinity="1"/>
        <!-- 表示用 -->
        <geom {shape} mass="0" rgba="0.1 0.7 0.6 1"/>
      </body>"""
    return bodies


def neck_body(params: WheeledBipedParams) -> str:
    """首を作る。Yaw は回り続けられる。Pitch は、下を向く向きが正。"""
    yaw_half = "{} {} {}".format(*(size / 2.0 for size in params.neck_yaw_size))
    pitch_half = "{} {} {}".format(*(size / 2.0 for size in params.neck_pitch_size))
    low, high = params.neck_pitch_range
    return f"""
      <body name="neck_yaw" pos="0 0 {params.neck_yaw_height}">
        <joint name="neck_yaw" type="hinge" axis="0 0 1" armature="{params.yaw_armature}"/>
        <geom name="neck_yaw" type="box" size="{yaw_half}" mass="{params.neck_yaw_mass}" contype="1" conaffinity="1"/>
        <!-- 表示用 -->
        <geom type="box" size="{yaw_half}" mass="0" rgba="0.85 0.5 0.2 1"/>
        <body name="neck_pitch" pos="0 0 {params.neck_pitch_height - params.neck_yaw_height}">
          <joint name="neck_pitch" type="hinge" axis="0 1 0" armature="{params.pitch_armature}"
                 limited="true" range="{low} {high}"/>
          <geom name="neck_pitch" type="box" size="{pitch_half}" mass="{params.neck_pitch_mass}"
                contype="1" conaffinity="1"/>
          <!-- 表示用。黒い棒が、銃口の向き -->
          <geom type="box" size="{pitch_half}" mass="0" rgba="0.6 0.6 0.65 1"/>
          <geom type="capsule" size="0.006" mass="0" rgba="0.1 0.1 0.1 1"
                fromto="{params.neck_pitch_size[0] / 2.0} 0 0 {params.neck_pitch_size[0] / 2.0 + 0.02} 0 0"/>
        </body>
      </body>"""


def build_mjcf(params: WheeledBipedParams, timestep: float = 0.001, ground: bool = True) -> str:
    """機体の MJCF を作る。ground の扱いは fivebar_leg.build_mjcf と同じ。"""
    leg = params.leg
    half = [size / 2.0 for size in params.body_size]
    legs = "".join(
        f"""
      <body name="{side}_leg" pos="0 {sign * leg.track / 2.0} 0">{
            fivebar_leg.leg_bodies(leg, timestep, side + "_", sign * (params.track - leg.track) / 2.0)}
      </body>"""
        for side, sign in SIDES.items()
    )
    caster_z = params.caster_radius - params.caster_drop
    # 向きを変えながら転がる代わりに、滑る球で表す。priority で、床より球の摩擦を優先する
    casters = "".join(
        f"""
      <geom name="{name}_caster" type="sphere" pos="{sign * params.caster_distance} 0 {caster_z}"
            size="{params.caster_radius}" mass="0" contype="1" conaffinity="1" priority="1" friction="0.01 0 0"/>
      <!-- 表示用。球と、胴体につなぐ支柱 -->
      <geom type="sphere" pos="{sign * params.caster_distance} 0 {caster_z}" size="{params.caster_radius}" mass="0"/>
      <geom type="capsule" size="0.004" mass="0"
            fromto="{sign * params.caster_distance} 0 {caster_z} {sign * half[0]} 0 {params.body_com_height - half[2]}"/>"""
        for name, sign in (("front", 1.0), ("rear", -1.0))
    )
    loops = "".join(fivebar_leg.loop_connect(leg, timestep, side + "_") for side in SIDES)
    hips = "".join(fivebar_leg.hip_actuators(leg, side + "_") for side in SIDES)
    wheels = "".join(
        f"""
    <motor name="{side}_wheel" joint="{side}_wheel" ctrllimited="true"
           ctrlrange="{-params.wheel_torque_max} {params.wheel_torque_max}"
           forcerange="{-params.wheel_torque_max} {params.wheel_torque_max}"/>"""
        for side in SIDES
    )
    necks = "".join(
        f"""
    <position name="neck_{axis}" joint="neck_{axis}" kp="{params.neck_kp}" kv="{params.neck_kd}"
              forcerange="{-limit} {limit}"/>"""
        for axis, limit in (("yaw", params.yaw_torque_max), ("pitch", params.pitch_torque_max))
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
      <geom type="box" pos="0 0 {params.body_com_height}" size="{half[0]} {half[1]} {half[2]}" mass="0"/>{casters}{neck_body(params)}{panel_bodies(params)}{legs}
    </body>
  </worldbody>
  <equality>{loops}
  </equality>
  <actuator>{hips}{wheels}{necks}
  </actuator>
</mujoco>
"""
