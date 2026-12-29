"""IMU とモータの値から、胴体の姿勢と進む速さを求める。実機のファームウェアの計算を、同じ順番で写したもの。

座標は x 前、y 左、z 上。姿勢は、機体の軸から地面の軸への回転行列か、クォータニオン (w, x, y, z) で持つ。
"""

import dataclasses
import math

import numpy as np

from models import fivebar_leg


@dataclasses.dataclass(frozen=True)
class ImuNoise:
    """CoreP4X の IMU（LSM6DS3TR-C）の、止まっているときの実測。動いているときの振動は入っていない。"""

    gyro_std: float = math.radians(0.16)  # [rad/s]
    accel_std: float = 3.5e-3 * 9.80665  # [m/s^2]
    # 引かれていないジャイロのずれ [rad/s]。左右の軸（前後の傾き）が、いちばん大きい
    gyro_bias: tuple[float, float, float] = (math.radians(1.27), math.radians(-2.86), math.radians(-0.42))


class AttitudeFilter:
    """ジャイロを積分し、加速度から分かる傾きへ時定数で引き寄せる相補フィルタ。rabcl の AttitudeFilter と同じ式。"""

    def __init__(self, time_constant: float):
        self.time_constant, self.q = time_constant, None

    def update(self, gyro, accel, dt: float) -> None:
        ax, ay, az = accel
        norm = math.sqrt(ax * ax + ay * ay + az * az)
        if self.q is None:
            roll, pitch = math.atan2(ay, az), math.atan2(-ax, math.hypot(ay, az))
            cr, sr, cp, sp = math.cos(roll / 2), math.sin(roll / 2), math.cos(pitch / 2), math.sin(pitch / 2)
            self.q = (cr * cp, sr * cp, cr * sp, -sr * sp)
            return
        w, x, y, z = self.q
        gx, gy, gz = gyro
        if norm > 0.1 * 9.80665:
            ux, uy, uz = 2 * (x * z - w * y), 2 * (w * x + y * z), w * w - x * x - y * y + z * z
            ax, ay, az, gain = ax / norm, ay / norm, az / norm, 1.0 / max(self.time_constant, dt)
            gx += (ay * uz - az * uy) * gain
            gy += (az * ux - ax * uz) * gain
            gz += (ax * uy - ay * ux) * gain
        h = 0.5 * dt
        q = (
            w + (-x * gx - y * gy - z * gz) * h,
            x + (w * gx + y * gz - z * gy) * h,
            y + (w * gy - x * gz + z * gx) * h,
            z + (w * gz + x * gy - y * gx) * h,
        )
        size = math.sqrt(sum(v * v for v in q))
        self.q = tuple(v / size for v in q)

    def rotation(self) -> np.ndarray:
        w, x, y, z = self.q
        return np.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ]
        )


def neck_rotation(yaw: float, pitch: float) -> np.ndarray:
    """首の関節角から、砲塔の軸 → 胴体の軸の回転を求める。"""
    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    return np.array([[cy * cp, -sy, cy * sp], [sy * cp, cy, sy * sp], [-sp, 0.0, cp]])


def body_from_turret(turret, gyro, yaw, pitch, yaw_rate, pitch_rate):
    """砲塔の姿勢と角速度を、胴体のものに直す。返すのは、胴体の姿勢と、胴体の軸での角速度。"""
    neck = neck_rotation(yaw, pitch)
    rate = neck @ gyro - np.array([-math.sin(yaw) * pitch_rate, math.cos(yaw) * pitch_rate, yaw_rate])
    return turret @ neck.T, rate


def lean(rotation: np.ndarray) -> float:
    """前への傾き [rad]。"""
    return math.atan2(-rotation[2, 0], math.hypot(rotation[0, 0], rotation[1, 0]))


def lean_rate(rotation: np.ndarray, rate: np.ndarray) -> float:
    """前へ傾く速さ [rad/s]。rate は胴体の軸での角速度。"""
    world = rotation @ rate
    size = math.hypot(rotation[0, 0], rotation[1, 0])
    return (world[1] * rotation[0, 0] - world[0] * rotation[1, 0]) / size


def camera_pitch(body: np.ndarray, yaw: float, elevation: float) -> float:
    """カメラの上下の向きを、地面から見て elevation（下が正）にする、首 Pitch の関節角を求める。"""
    forward = math.cos(yaw) * body[2, 0] + math.sin(yaw) * body[2, 1]
    up = body[2, 2]
    return math.atan2(forward, up) + math.asin(np.clip(math.sin(elevation) / math.hypot(forward, up), -1.0, 1.0))


def shank_angle(leg: fivebar_leg.FivebarLegParams, front: float, rear: float) -> float:
    """股の角度から、車輪のモータが付く後ろの下リンクの、胴体に対する角度を求める（前へ傾く向きが正）。"""
    half = leg.hip_spacing / 2.0
    x, z = fivebar_leg.knee_offset(leg, leg.ref_length)
    base = math.atan2(x, -z)
    front_knee = (half + leg.upper * math.sin(base + front), -leg.upper * math.cos(base + front))
    rear_knee = (-half - leg.upper * math.sin(base - rear), -leg.upper * math.cos(base - rear))
    dx, dz = front_knee[0] - rear_knee[0], front_knee[1] - rear_knee[1]
    gap = math.hypot(dx, dz)
    drop = math.sqrt(max(leg.lower**2 - gap**2 / 4.0, 0.0))
    foot = dx / 2.0 + dz / gap * drop, dz / 2.0 - dx / gap * drop  # 後ろの膝から見た、車輪の軸
    return math.atan2(-foot[0], -foot[1])


def axle_speed(leg, hips, hip_rates, wheel_rate: float, body_rate: float) -> float:
    """車輪が滑らないとして、軸の進む速さ [m/s] を求める。車輪の角度は、下リンクから測った値なので、その回転も足す。"""
    step = 1e-4
    now = shank_angle(leg, *hips)
    shank = (shank_angle(leg, hips[0] + step, hips[1]) - now) * hip_rates[0]
    shank += (shank_angle(leg, hips[0], hips[1] + step) - now) * hip_rates[1]
    return leg.wheel_radius * (wheel_rate + shank / step + body_rate)


def quantize(value: float, step: float) -> float:
    """モータのフィードバックの刻みに丸める。"""
    return round(value / step) * step
