"""キャスターが、倒れる機体をどの傾きで止めるかと、そのときの機体の大きさを確かめる。CPU の MuJoCo で動かす。

少し前に傾いた所から、「車輪の力が抜ける」場合と「走っているときに車輪が固まる」場合の 2 通りで倒す。
股は、どちらも脚の長さを保つ。ヒットパネルの前が、機体のほかの部分で遮られていないかも調べる。
"""

import math
import pathlib
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from models import fivebar_leg, wheeled_biped

DURATION = 3.0  # [s]
START_PITCH = math.radians(2.0)
DRIVE_SPEED = 0.8  # [m/s]
CORNER_RADIUS = 0.010  # パネルの外形の、四隅の丸み [m]
SOLID_GEOMS = (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_SPHERE)


def pitch(data):
    """前への傾き [度]。真横が 90、逆さまが 180。"""
    up = data.body("base").xmat.reshape(3, 3)[:, 2]
    return math.degrees(math.atan2(up[0], up[2]))


def extent(model, data):
    """機体が収まる箱の大きさ（前後、左右、上下）[m]。上下は床から測る。リンクの棒は数えない。"""
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for i in range(model.ngeom):
        kind, size = model.geom_type[i], model.geom_size[i]
        wheel = "wheel_tire" in model.geom(i).name  # 車輪は、接触用の楕円体ではなく、実際の形（カプセルの輪）で測る
        if not wheel and (model.geom_contype[i] == 0 or kind not in SOLID_GEOMS):
            continue
        rotation = data.geom_xmat[i].reshape(3, 3)
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            half = np.abs(rotation) @ size
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            half = np.full(3, size[0])
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            half = size[0] + size[1] * np.abs(rotation[:, 2])
        else:
            axis = rotation[:, 2]
            half = size[0] * np.sqrt(np.maximum(0.0, 1.0 - axis**2)) + size[1] * np.abs(axis)
        low, high = np.minimum(low, data.geom_xpos[i] - half), np.maximum(high, data.geom_xpos[i] + half)
    return high[0] - low[0], high[1] - low[1], high[2]


def blocked_panels(model, data):
    """前を空けておく範囲（面から勾配 45 度で広がる）に、機体のほかの部分が入っているパネルの名前を返す。"""
    points = []
    for i in range(1, model.ngeom):  # 0 は床
        if model.body(model.geom_bodyid[i]).name.endswith("_panel"):
            continue
        kind, size = model.geom_type[i], model.geom_size[i]
        if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID:  # 車輪の接触用の形。実際の形は、カプセルの輪で調べる
            continue
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            axes = [np.linspace(-value, value, 9) for value in size]
            local = np.stack(np.meshgrid(*axes), -1).reshape(-1, 3)
        else:  # 球、円柱、カプセルは、軸に沿って並べた円で表す
            turn = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False)
            half = 0.0 if kind == mujoco.mjtGeom.mjGEOM_SPHERE else size[1]
            local = np.array([(size[0] * math.cos(t), size[0] * math.sin(t), z) for z in np.linspace(-half, half, 15) for t in turn])
        points.append(local @ data.geom_xmat[i].reshape(3, 3).T + data.geom_xpos[i])
    points = np.concatenate(points)
    blocked = []
    for name in wheeled_biped.PANELS:
        panel = data.body(f"{name}_panel")
        local = (points - panel.xpos) @ panel.xmat.reshape(3, 3)
        half = model.geom(f"{name}_panel").size[1]
        corner = np.maximum(np.abs(local[:, 1:]) - (half - CORNER_RADIUS), 0.0)
        if np.any((local[:, 0] > 1e-6) & (np.hypot(*corner.T) < CORNER_RADIUS + local[:, 0])):
            blocked.append(name)
    return blocked


def panel_gap(model, data):
    """ヒットパネルと、脚、車輪のいちばん近い隙間 [m]。重なっていれば負。"""
    panels = [model.geom(f"{name}_panel").id for name in wheeled_biped.PANELS]
    moving = [
        i
        for i in range(model.ngeom)
        if model.geom_type[i] != mujoco.mjtGeom.mjGEOM_ELLIPSOID
        and model.body(model.geom_bodyid[i]).name.startswith(tuple(wheeled_biped.SIDES))
        and not model.body(model.geom_bodyid[i]).name.endswith("_panel")
    ]
    return min(mujoco.mj_geomDistance(model, data, i, panel, 1.0, None) for i in moving for panel in panels)


def fall(params, length, speed):
    """倒して、直立での大きさ、傾きの最大、止まった傾き、倒れる間の大きさの最大、遮られたパネル、パネルと脚の隙間を返す。

    speed が 0 なら、車輪の力を抜いて止まった所から倒す。0 以外なら、その速さで進んでいるときに車輪を固める。
    """
    model = mujoco.MjModel.from_xml_string(wheeled_biped.build_mjcf(params))
    data = mujoco.MjData(model)
    angle = fivebar_leg.hip_angle(params.leg, length)
    for side in wheeled_biped.SIDES:
        data.actuator(f"{side}_front_hip").ctrl = angle
        data.actuator(f"{side}_rear_hip").ctrl = -angle

    def hold(tilt):
        """胴体を車輪の軸のまわりに傾けて、車輪が床に触れる高さに置く。"""
        data.qpos[:3] = (length * math.sin(tilt), 0.0, params.leg.wheel_radius + length * math.cos(tilt))
        data.qpos[3:7] = (math.cos(tilt / 2.0), 0.0, math.sin(tilt / 2.0), 0.0)
        data.qvel[:6] = 0.0

    for tilt in (0.0, START_PITCH):  # 脚が目標の長さになるまで、胴体を固定して待つ
        for _ in range(500):
            hold(tilt)
            mujoco.mj_step(model, data)
        hold(tilt)
        mujoco.mj_forward(model, data)
        if tilt == 0.0:
            upright, blocked, gap = extent(model, data), blocked_panels(model, data), panel_gap(model, data)
    data.qvel[:] = 0.0
    if speed:
        data.qvel[0] = speed
        for side in wheeled_biped.SIDES:
            model.dof_damping[model.joint(f"{side}_wheel").dofadr] = 100.0

    worst, largest = 0.0, np.zeros(3)
    for _ in range(round(DURATION / model.opt.timestep)):
        mujoco.mj_step(model, data)
        worst = max(worst, abs(pitch(data)))
        largest = np.maximum(largest, extent(model, data))
    return upright, worst, pitch(data), largest, blocked, gap


def main():
    params = wheeled_biped.load_params()

    def text(size):
        return " x ".join(f"{value * 1000:.0f}" for value in size)

    print("脚の長さ [mm] | 倒し方 | 直立の大きさ [mm] | 傾きの最大 [度] | 止まった傾き [度] | 倒れる間の大きさの最大 [mm] | 遮られたパネル | パネルと脚の隙間 [mm]")
    # 最後は、跳ぶときに勢いで伸びる長さ
    for length in (params.leg.length_min, params.leg.ref_length, params.leg.length_max, params.leg.length_jump + 0.007):
        for speed in (0.0, DRIVE_SPEED):
            upright, worst, final, largest, blocked, gap = fall(params, length, speed)
            how = f"{speed} m/s で車輪が固まる" if speed else "車輪の力が抜ける"
            print(f"{length * 1000:.0f} | {how} | {text(upright)} | {worst:.1f} | {final:.1f} | {text(largest)} | {', '.join(blocked) or 'なし'} | {gap * 1000:.0f}")


if __name__ == "__main__":
    main()
