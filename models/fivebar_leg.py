"""5 節リンクの脚 1 本のモデル（MJCF）と幾何。

座標は x 前、z 上。股の 2 軸の中点を原点にする。脚は x-z 面内で動き、車輪の軸は股の中点の真下にある。
関節の角度は、脚の長さが ref_length のときを 0 とする。
"""

import dataclasses
import math


@dataclasses.dataclass(frozen=True)
class FivebarLegParams:
    """脚 1 本の寸法、重さ、モータの上限。長さは m、重さは kg。"""

    upper: float = 0.060  # 上リンク（股の軸 → 膝）
    lower: float = 0.130  # 下リンク（膝 → 車輪の軸）
    hip_spacing: float = 0.060  # 股の 2 軸の間隔
    wheel_radius: float = 0.050
    wheel_width: float = 0.020
    ref_length: float = 0.130  # 角度 0 での脚の長さ（股の中点 → 車輪の軸）
    body_mass: float = 2.5  # 脚 1 本が支える胴体の重さ
    upper_mass: float = 0.03
    lower_mass: float = 0.05
    wheel_mass: float = 0.25
    hip_kp: float = 60.0  # 股の位置制御 [Nm/rad]
    hip_kd: float = 1.0  # [Nm s/rad]
    hip_torque_max: float = 10.0  # [Nm]
    # モータの回転子の慣性を、減速比の 2 乗を掛けて出力軸に直した値 [kg m^2]。仮の値。
    # 0 にすると、軽いリンクだけを強い力で動かすことになり、ループが数 mm 開く
    hip_armature: float = 0.005


def knee_offset(params: FivebarLegParams, length: float) -> tuple[float, float]:
    """脚の長さから、前側の股の軸から見た膝の位置 (x, z) を求める。膝は外向き。"""
    half = params.hip_spacing / 2.0
    reach = math.hypot(half, length)
    cos_hip = (params.upper**2 + reach**2 - params.lower**2) / (2.0 * params.upper * reach)
    if not -1.0 <= cos_hip <= 1.0:
        raise ValueError(f"脚の長さ {length} m には届かない")
    # 股から車輪の軸への向き（真下から後ろへ振れる）を、外向きに開く
    angle = math.acos(cos_hip) - math.atan2(half, length)
    return params.upper * math.sin(angle), -params.upper * math.cos(angle)


def hip_angle(params: FivebarLegParams, length: float) -> float:
    """脚の長さから、前側の股の角度を求める（ref_length で 0、膝が上がる向きが正）。後ろ側は符号が逆。"""

    def raw(value: float) -> float:
        x, z = knee_offset(params, value)
        return math.atan2(x, -z)

    return raw(length) - raw(params.ref_length)


def build_mjcf(params: FivebarLegParams, timestep: float = 0.002, ground: bool = True) -> str:
    """縦のレールに載せた脚 1 本の MJCF を作る。前後の下リンクを、車輪の軸の点でつなぐ。

    ground を False にすると床を入れない。Newton では、同じ MJCF に入れた床と脚は
    自己衝突として扱われるので、床は別に足す。
    """
    half = params.hip_spacing / 2.0
    knee_x, knee_z = knee_offset(params, params.ref_length)
    # 膝から車輪の軸へのベクトル（前側）
    foot_x, foot_z = -half - knee_x, -params.ref_length - knee_z
    base_z = params.ref_length + params.wheel_radius
    wheel_half = params.wheel_width / 2.0
    time_constant = 2.0 * timestep  # 拘束と接触の時定数。刻みの 2 倍が下限
    ground_geom = '<geom name="ground" type="plane" size="0 0 1" contype="1" conaffinity="1"/>' if ground else ""

    def chain(side: str, sign: float, tip: str) -> str:
        return f"""
      <body name="{side}_upper" pos="{sign * half} 0 0">
        <joint name="{side}_hip" type="hinge" axis="0 -1 0" armature="{params.hip_armature}"/>
        <geom type="capsule" size="0.005" mass="{params.upper_mass}" fromto="0 0 0 {sign * knee_x} 0 {knee_z}"/>
        <body name="{side}_lower" pos="{sign * knee_x} 0 {knee_z}">
          <joint name="{side}_knee" type="hinge" axis="0 -1 0"/>
          <geom type="capsule" size="0.005" mass="{params.lower_mass}" fromto="0 0 0 {sign * foot_x} 0 {foot_z}"/>{tip}
        </body>
      </body>"""

    wheel = f"""
          <body name="wheel" pos="{-foot_x} 0 {foot_z}">
            <joint name="wheel" type="hinge" axis="0 1 0" damping="0.001"/>
            <geom type="cylinder" size="{params.wheel_radius} {wheel_half}" mass="{params.wheel_mass}"
                  quat="0.7071068 0.7071068 0 0" contype="1" conaffinity="1"
                  priority="1" solref="{time_constant} 1"/>
            <!-- 表示用。Newton の画面には、接触用の形が出ない。棒は、車輪の回転を見るため -->
            <geom type="cylinder" size="{params.wheel_radius} {wheel_half * 0.5}" mass="0" quat="0.7071068 0.7071068 0 0"/>
            <geom type="box" size="{params.wheel_radius * 0.9} {wheel_half * 0.6} 0.004" mass="0"/>
          </body>"""
    actuators = "".join(
        f"""
    <position name="{side}_hip" joint="{side}_hip" kp="{params.hip_kp}" kv="{params.hip_kd}"
              forcerange="{-params.hip_torque_max} {params.hip_torque_max}"/>"""
        for side in ("front", "rear")
    )
    return f"""<mujoco model="fivebar_leg">
  <option timestep="{timestep}" integrator="implicitfast"/>
  <default><geom contype="0" conaffinity="0" friction="1 0.005 0.0001"/></default>
  <worldbody>
    {ground_geom}
    <body name="base" pos="0 0 {base_z}">
      <joint name="rail" type="slide" axis="0 0 1"/>
      <geom type="box" size="0.05 0.03 0.02" mass="{params.body_mass}"/>{chain("front", 1.0, "")}{chain("rear", -1.0, wheel)}
    </body>
  </worldbody>
  <equality>
    <connect name="loop" body1="front_lower" body2="rear_lower" anchor="{foot_x} 0 {foot_z}"
             solref="{time_constant} 1" solimp="0.99 0.999 0.001"/>
  </equality>
  <actuator>{actuators}
  </actuator>
</mujoco>
"""


def loop_anchors(params: FivebarLegParams) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """ループを閉じる点を、前と後ろの下リンクの座標で返す。"""
    half = params.hip_spacing / 2.0
    knee_x, knee_z = knee_offset(params, params.ref_length)
    foot_x, foot_z = -half - knee_x, -params.ref_length - knee_z
    return (foot_x, 0.0, foot_z), (-foot_x, 0.0, foot_z)
