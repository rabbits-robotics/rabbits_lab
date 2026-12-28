"""5 節リンクの脚 1 本のモデル（MJCF）と幾何。寸法と重さは config/wheeled_biped.yaml から読む。

座標は x 前、z 上。股の 2 軸の中点を原点にする。脚は x-z 面内で動き、車輪の軸は股の中点の真下にある。
関節の角度は、脚の長さが ref_length のときを 0 とする。
"""

import dataclasses
import math
import pathlib

import yaml

CONFIG_PATH = pathlib.Path(__file__).resolve().parents[1] / "config" / "wheeled_biped.yaml"
TIRE_PIECES = 32  # タイヤの見た目を作るカプセルの数
GROUND_GEOM = '<geom name="ground" type="plane" size="0 0 1" contype="1" conaffinity="1"/>'


@dataclasses.dataclass(frozen=True)
class FivebarLegParams:
    """脚 1 本の寸法、重さ、モータの上限。長さは m、重さは kg。値の意味は config/wheeled_biped.yaml を見る。"""

    track: float  # 左右の脚の面の間隔。脚 1 本のモデルでは使わない
    upper: float
    lower: float
    hip_spacing: float
    length_min: float
    length_max: float
    length_jump: float
    ref_length: float  # 普段立つ長さ。角度 0 での脚の長さ（股の中点 → 車輪の軸）
    hip_stop: tuple[float, float]  # 股のメカスト。上リンクが水平から下へ開いた角度 [度]。縮む側、伸びる側
    upper_mass: float
    lower_mass: float
    wheel_radius: float
    wheel_width: float
    wheel_mass: float
    hip_torque_max: float
    hip_armature: float
    wheel_armature: float
    body_mass: float  # 脚 1 本だけのモデルで、脚が支える重さ
    hip_kp: float = 60.0  # 股の位置制御 [Nm/rad]
    hip_kd: float = 1.0  # [Nm s/rad]


def load_config(path: pathlib.Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_params(path: pathlib.Path = CONFIG_PATH) -> FivebarLegParams:
    config = load_config(path)
    motor = config["motor"]
    return FivebarLegParams(
        **config["leg"],
        **{f"wheel_{key}": value for key, value in config["wheel"].items()},
        hip_torque_max=motor["hip_torque_max"],
        hip_armature=motor["hip_armature"],
        wheel_armature=motor["wheel_armature"],
        body_mass=config["total_mass"] / 2.0,
    )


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


def hip_range(params: FivebarLegParams) -> tuple[float, float]:
    """メカストの位置を、前側の股の角度で返す [度]。伸びる側（負）、縮む側（正）の順。後ろ側は符号が逆。"""
    x, z = knee_offset(params, params.ref_length)
    ref = math.degrees(math.atan2(-z, x))
    folded, extended = params.hip_stop
    return ref - extended, ref - folded


def leg_bodies(params: FivebarLegParams, timestep: float, prefix: str = "", wheel_y: float = 0.0) -> str:
    """股の中点を原点とする、脚 1 本の body の並びを作る。輪は閉じていないので、loop_connect と組で使う。

    wheel_y は、リンクの面から見た車輪の横の位置。
    """
    half = params.hip_spacing / 2.0
    knee_x, knee_z = knee_offset(params, params.ref_length)
    (foot_x, _, foot_z), _ = loop_anchors(params)
    wheel_half = params.wheel_width / 2.0
    # 接触用の形は楕円体。外周の丸みが、断面の半円と同じになる厚さにする。床に着くのは外周の近くだけなので、
    # 実際の車輪より厚くてよい
    contact_half = math.sqrt(params.wheel_radius * wheel_half)
    # 重さと慣性は、同じ半径と幅の円柱とみなす
    spin = params.wheel_mass * params.wheel_radius**2 / 2.0
    tumble = params.wheel_mass * (3.0 * params.wheel_radius**2 + params.wheel_width**2) / 12.0
    # 見た目は、短いカプセルを輪に並べて、丸いタイヤにする
    rim = params.wheel_radius - wheel_half
    corners = [
        (rim * math.cos(2.0 * math.pi * k / TIRE_PIECES), rim * math.sin(2.0 * math.pi * k / TIRE_PIECES))
        for k in range(TIRE_PIECES + 1)
    ]
    tire = "".join(
        f"""
            <geom name="{prefix}wheel_tire_{k}" type="capsule" size="{wheel_half}" rgba="0.25 0.25 0.28 1"
                  fromto="{x0} 0 {z0} {x1} 0 {z1}"/>"""
        for k, ((x0, z0), (x1, z1)) in enumerate(zip(corners, corners[1:]))
    )

    low, high = hip_range(params)

    def chain(side: str, sign: float, tip: str) -> str:
        hip_low, hip_high = sorted((sign * low, sign * high))
        return f"""
      <body name="{prefix}{side}_upper" pos="{sign * half} 0 0">
        <joint name="{prefix}{side}_hip" type="hinge" axis="0 -1 0" armature="{params.hip_armature}"
               limited="true" range="{hip_low} {hip_high}" solreflimit="{2.0 * timestep} 1"/>
        <geom type="capsule" size="0.005" mass="{params.upper_mass}" fromto="0 0 0 {sign * knee_x} 0 {knee_z}"/>
        <body name="{prefix}{side}_lower" pos="{sign * knee_x} 0 {knee_z}">
          <joint name="{prefix}{side}_knee" type="hinge" axis="0 -1 0"/>
          <geom type="capsule" size="0.005" mass="{params.lower_mass}" fromto="0 0 0 {sign * foot_x} 0 {foot_z}"/>{tip}
        </body>
      </body>"""

    wheel = f"""
          <body name="{prefix}wheel" pos="{-foot_x} {wheel_y} {foot_z}">
            <joint name="{prefix}wheel" type="hinge" axis="0 1 0" damping="0.001" armature="{params.wheel_armature}"/>
            <inertial pos="0 0 0" mass="{params.wheel_mass}" diaginertia="{tumble} {spin} {tumble}"/>
            <geom type="ellipsoid" size="{params.wheel_radius} {params.wheel_radius} {contact_half}"
                  quat="0.7071068 0.7071068 0 0" contype="1" conaffinity="1"
                  priority="1" solref="{2.0 * timestep} 1"/>
            <!-- 表示用。Newton の画面には、接触用の形が出ない。中の板の棒は、車輪の回転を見るため -->{tire}
            <geom type="cylinder" size="{rim} {wheel_half * 0.5}" quat="0.7071068 0.7071068 0 0" rgba="0.9 0.8 0.2 1"/>
            <geom type="box" size="{rim} {wheel_half * 0.8} 0.004" rgba="0.9 0.3 0.3 1"/>
          </body>"""
    return chain("front", 1.0, "") + chain("rear", -1.0, wheel)


def loop_connect(params: FivebarLegParams, timestep: float, prefix: str = "") -> str:
    """前後の下リンクを、車輪の軸の点でつなぐ拘束を作る。時定数は、刻みの 2 倍が下限。"""
    (foot_x, _, foot_z), _ = loop_anchors(params)
    return f"""
    <connect name="{prefix}loop" body1="{prefix}front_lower" body2="{prefix}rear_lower" anchor="{foot_x} 0 {foot_z}"
             solref="{2.0 * timestep} 1" solimp="0.99 0.999 0.001"/>"""


def hip_actuators(params: FivebarLegParams, prefix: str = "") -> str:
    """股の位置制御を作る。"""
    return "".join(
        f"""
    <position name="{prefix}{side}_hip" joint="{prefix}{side}_hip" kp="{params.hip_kp}" kv="{params.hip_kd}"
              forcerange="{-params.hip_torque_max} {params.hip_torque_max}"/>"""
        for side in ("front", "rear")
    )


def build_mjcf(params: FivebarLegParams, timestep: float = 0.002, ground: bool = True) -> str:
    """縦のレールに載せた脚 1 本の MJCF を作る。

    ground を False にすると床を入れない。Newton では、同じ MJCF に入れた床と脚は
    自己衝突として扱われるので、床は別に足す。
    """
    base_z = params.ref_length + params.wheel_radius
    return f"""<mujoco model="fivebar_leg">
  <option timestep="{timestep}" integrator="implicitfast"/>
  <default><geom contype="0" conaffinity="0" friction="1 0.005 0.0001"/></default>
  <worldbody>
    {GROUND_GEOM if ground else ""}
    <body name="base" pos="0 0 {base_z}">
      <joint name="rail" type="slide" axis="0 0 1"/>
      <geom type="box" size="0.05 0.03 0.02" mass="{params.body_mass}"/>{leg_bodies(params, timestep)}
    </body>
  </worldbody>
  <equality>{loop_connect(params, timestep)}
  </equality>
  <actuator>{hip_actuators(params)}
  </actuator>
</mujoco>
"""


def loop_anchors(params: FivebarLegParams) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """ループを閉じる点を、前と後ろの下リンクの座標で返す。"""
    half = params.hip_spacing / 2.0
    knee_x, knee_z = knee_offset(params, params.ref_length)
    foot_x, foot_z = -half - knee_x, -params.ref_length - knee_z
    return (foot_x, 0.0, foot_z), (-foot_x, 0.0, foot_z)
