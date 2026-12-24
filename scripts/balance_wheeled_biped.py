"""倒立二輪の機体を、学習なしのバランス制御（LQR）で立たせて走らせる。CPU の MuJoCo で動かす。

モデルがおかしくないかを確かめ、あとで学習した結果と比べる基準にする。
"""

import argparse
import math
import pathlib
import sys
import time

import mujoco
import numpy as np
import scipy.linalg

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from models import fivebar_leg, wheeled_biped

GRAVITY = 9.81
CONTROL_DT = 0.005  # 制御の周期 [s]
STATE_COST = (10.0, 5.0, 50.0, 1.0)  # 位置、速さ、傾き、傾く速さのずれの重み
TORQUE_COST = 5.0  # 車輪のトルクの重み。大きいほど、力を使わない
YAW_KP, YAW_KD = 1.0, 0.3  # 向き [Nm/rad]、回る速さ [Nm s/rad]


class Robot:
    """MuJoCo の機体から状態を読み、目標に合わせてモータへ指令を出す。"""

    def __init__(self, params):
        self.params = params
        self.model = mujoco.MjModel.from_xml_string(wheeled_biped.build_mjcf(params))
        self.data = mujoco.MjData(self.model)
        self.wheels = [self.data.body(f"{side}_wheel") for side in wheeled_biped.SIDES]
        self.position_error = self.yaw_error = 0.0
        self.gains = {}

    def lqr_gain(self, length):
        """脚の長さに合わせて、[位置、速さ、傾き、傾く速さ] から車輪のトルクの合計を出すゲインを求める。

        機体を「車輪の上に載った 1 本の棒」とみなし、まっすぐ立った所のまわりで計算する。
        """
        key = round(length, 3)
        if key in self.gains:
            return self.gains[key]
        data = mujoco.MjData(self.model)
        self.set_legs(data, key)
        for _ in range(500):  # 脚を目標の長さにする。胴体は宙に固定しておく
            data.qpos[:7], data.qvel[:6] = (0, 0, 1, 1, 0, 0, 0), 0.0
            mujoco.mj_step(self.model, data)
        mujoco.mj_forward(self.model, data)

        wheel_ids = [self.model.body(f"{side}_wheel").id for side in wheeled_biped.SIDES]
        axle = data.xpos[wheel_ids].mean(axis=0)
        masses = self.model.body_mass
        rest = [i for i in range(1, self.model.nbody) if i not in wheel_ids]
        mass = masses[rest].sum()
        com = (masses[rest, None] * data.xipos[rest]).sum(axis=0) / mass
        inertia = 0.0  # 車輪以外の、重心まわりの慣性（左右の軸）
        for i in rest:
            rotation, offset = data.ximat[i].reshape(3, 3), data.xipos[i] - com
            inertia += (rotation @ np.diag(self.model.body_inertia[i]) @ rotation.T)[1, 1]
            inertia += masses[i] * (offset[0] ** 2 + offset[2] ** 2)
        height = com[2] - axle[2]
        leg = self.params.leg
        # 車輪が転がるときの、見かけの重さ（回転の分を足す）
        rolling = 2.0 * (1.5 * leg.wheel_mass + leg.wheel_armature / leg.wheel_radius**2)

        m = np.array([[mass + rolling, mass * height], [mass * height, inertia + mass * height**2]])
        accel_pitch = np.linalg.solve(m, [0.0, mass * GRAVITY * height])
        accel_torque = np.linalg.solve(m, [1.0 / leg.wheel_radius, -1.0])
        a = np.array([[0, 1, 0, 0], [0, 0, accel_pitch[0], 0], [0, 0, 0, 1], [0, 0, accel_pitch[1], 0]], float)
        b = np.array([[0.0], [accel_torque[0]], [0.0], [accel_torque[1]]])
        discrete = scipy.linalg.expm(np.block([[a, b], [np.zeros((1, 5))]]) * CONTROL_DT)
        a_d, b_d = discrete[:4, :4], discrete[:4, 4:]
        cost, effort = np.diag(STATE_COST), np.array([[TORQUE_COST]])
        p = scipy.linalg.solve_discrete_are(a_d, b_d, cost, effort)
        gain = np.linalg.solve(effort + b_d.T @ p @ b_d, b_d.T @ p @ a_d)[0]
        self.gains[key] = gain
        return gain

    def set_legs(self, data, length):
        angle = fivebar_leg.hip_angle(self.params.leg, length)
        for side in wheeled_biped.SIDES:
            data.actuator(f"{side}_front_hip").ctrl = angle
            data.actuator(f"{side}_rear_hip").ctrl = -angle

    def pitch(self):
        """前への傾き [rad]。"""
        forward = self.data.body("base").xmat.reshape(3, 3)[:, 0]
        return math.atan2(-forward[2], math.hypot(forward[0], forward[1]))

    def control(self, speed, yaw_rate, length):
        """進む速さ [m/s]、回る速さ [rad/s]、脚の長さ [m] の目標に向けて指令を出す。"""
        rotation = self.data.body("base").xmat.reshape(3, 3)
        heading = np.array([rotation[0, 0], rotation[1, 0]])
        heading /= np.linalg.norm(heading)
        velocity = np.zeros(6)
        forward_speed = 0.0
        for side in wheeled_biped.SIDES:
            body = self.model.body(f"{side}_wheel").id
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
            forward_speed += 0.5 * velocity[3:5] @ heading
        angular = rotation @ self.data.qvel[3:6]  # freejoint の角速度は胴体の座標
        pitch_rate = angular[1] * heading[0] - angular[0] * heading[1]

        self.position_error += (forward_speed - speed) * CONTROL_DT
        self.yaw_error += (angular[2] - yaw_rate) * CONTROL_DT
        state = np.array([self.position_error, forward_speed - speed, self.pitch(), pitch_rate])
        total = -self.lqr_gain(length) @ state
        turn = -YAW_KP * self.yaw_error - YAW_KD * (angular[2] - yaw_rate)
        limit = self.params.wheel_torque_max
        self.data.actuator("left_wheel").ctrl = np.clip(total / 2.0 - turn, -limit, limit)
        self.data.actuator("right_wheel").ctrl = np.clip(total / 2.0 + turn, -limit, limit)
        self.set_legs(self.data, length)
        return forward_speed, angular[2]


# 名前、長さ [s]、進む速さ、回る速さ、脚の長さ、始めの 0.1 秒間に胴体を押す力 [N]（前向きが正）
SCENES = (
    ("傾いた所から立て直す", 3.0, 0.0, 0.0, 0.13, 0.0),
    ("前から後ろへ押される", 3.0, 0.0, 0.0, 0.13, -20.0),
    ("0.8 m/s で進む", 3.0, 0.8, 0.0, 0.13, 0.0),
    ("止まる", 3.0, 0.0, 0.0, 0.13, 0.0),
    ("その場で 4 rad/s で回る", 3.0, 0.0, 4.0, 0.13, 0.0),
    ("回るのをやめる", 2.0, 0.0, 0.0, 0.13, 0.0),
    ("脚を縮める", 2.0, 0.0, 0.0, 0.09, 0.0),
    ("脚を伸ばす", 2.0, 0.0, 0.0, 0.16, 0.0),
)
START_PITCH = 0.15  # 始めの傾き [rad]
LEG_SPEED = 0.10  # 脚の長さを変える速さ [m/s]


def run(robot, on_step=None):
    """場面を順に動かして、場面ごとの結果を返す。倒れたら、そこでやめる。"""
    model, data = robot.model, robot.data
    mujoco.mj_resetData(model, data)
    robot.position_error = robot.yaw_error = 0.0
    axle_height = robot.params.leg.wheel_radius
    data.qpos[2] = axle_height + robot.params.leg.ref_length * math.cos(START_PITCH)
    data.qpos[3:7] = (math.cos(START_PITCH / 2.0), 0.0, math.sin(START_PITCH / 2.0), 0.0)
    mujoco.mj_forward(model, data)
    base = model.body("base").id
    length = robot.params.leg.ref_length
    substeps = round(CONTROL_DT / model.opt.timestep)
    results = []
    for name, duration, speed, yaw_rate, target_length, push in SCENES:
        log = []
        for i in range(round(duration / CONTROL_DT)):
            step = LEG_SPEED * CONTROL_DT
            length += np.clip(target_length - length, -step, step)
            if push and i * CONTROL_DT < 0.1:
                data.xfrc_applied[base, :3] = push * data.body("base").xmat.reshape(3, 3)[:, 0]
            else:
                data.xfrc_applied[base] = 0.0
            now_speed, now_yaw = robot.control(speed, yaw_rate, length)
            for _ in range(substeps):
                mujoco.mj_step(model, data)
            log.append((robot.pitch(), now_speed, now_yaw, *np.abs(data.actuator_force)))
            if on_step:
                on_step()
            if abs(robot.pitch()) > 1.0:
                return results + [(name, np.array(log), True)]
        results.append((name, np.array(log), False))
    return results


def view(robot):
    """計算は MuJoCo のまま、結果だけを Newton の画面に映す。場面を繰り返す。"""
    import newton
    import warp as wp

    builder = newton.ModelBuilder()
    builder.add_mjcf(wheeled_biped.build_mjcf(robot.params, ground=False), enable_self_collisions=False)
    builder.add_ground_plane()
    model = builder.finalize()
    state = model.state()
    viewer = newton.viewer.ViewerGL()
    viewer.set_model(model)
    steps = 0
    begin = time.perf_counter()

    def show():
        nonlocal steps
        steps += 1
        if steps % 4:  # 制御 4 回（20 ms）ごとに 1 回描く
            return
        if not viewer.is_running():
            viewer.close()
            raise SystemExit
        q = robot.data.qpos.copy()
        q[3:7] = q[[4, 5, 6, 3]]  # 姿勢の並びは、MuJoCo が wxyz、Newton が xyzw
        state.joint_q.assign(q.astype(np.float32))
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        viewer.set_camera(pos=wp.vec3(q[0] + 0.33, q[1] - 0.75, 0.38), pitch=-14.0, yaw=114.0)
        viewer.begin_frame(steps * CONTROL_DT)
        viewer.log_state(state)
        viewer.end_frame()
        time.sleep(max(0.0, steps * CONTROL_DT - (time.perf_counter() - begin)))

    while True:
        run(robot, show)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", action="store_true", help="画面で見る。終わるときはウィンドウを閉じる")
    args = parser.parse_args()
    robot = Robot(wheeled_biped.load_params())

    if args.view:
        view(robot)
        return

    print("場面 | 傾きの最大 [度] | 終わりの傾き | 終わりの速さ [m/s] | 終わりの回転 [rad/s] | 股の最大 [Nm] | 車輪の最大 [Nm]")
    for name, log, fell in run(robot):
        hips = np.abs(log[:, [3, 4, 5, 6]]).max()
        wheels = np.abs(log[:, [7, 8]]).max()
        print(
            f"{name} | {math.degrees(np.abs(log[:, 0]).max()):.1f} | {math.degrees(log[-1, 0]):.2f} | "
            f"{log[-1, 1]:.3f} | {log[-1, 2]:.3f} | {hips:.2f} | {wheels:.2f}{' | 倒れた' if fell else ''}"
        )


if __name__ == "__main__":
    main()
