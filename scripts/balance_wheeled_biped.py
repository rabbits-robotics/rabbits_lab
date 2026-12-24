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
from models import fivebar_leg, power, wheeled_biped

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
        self.meter = power.PowerMeter(self.model)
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
        self.set_legs(data, (key, key))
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

    def set_legs(self, data, lengths):
        """脚の長さの目標を、(左, 右) で指令する。"""
        for side, length in zip(wheeled_biped.SIDES, lengths):
            angle = fivebar_leg.hip_angle(self.params.leg, length)
            data.actuator(f"{side}_front_hip").ctrl = angle
            data.actuator(f"{side}_rear_hip").ctrl = -angle

    def move_neck(self, t):
        """首を、Yaw は 2 秒で左右に 90 度ずつ、Pitch は 1 秒で可動範囲いっぱいに振る。t が 0 なら正面を向く。"""
        low, high = np.radians(self.params.neck_pitch_range)
        self.data.actuator("neck_yaw").ctrl = math.pi / 2.0 * math.sin(math.pi * t)
        self.data.actuator("neck_pitch").ctrl = high * max(0.0, math.sin(2.0 * math.pi * t)) + low * max(
            0.0, -math.sin(2.0 * math.pi * t)
        )

    def push_legs(self, torque):
        """脚を伸ばす向きに、股へ一定のトルクを出す。位置制御のモータなので、その力になる目標の角度を逆算する。"""
        leg = self.params.leg
        for side in wheeled_biped.SIDES:
            for name, sign in (("front", -1.0), ("rear", 1.0)):
                joint = self.data.joint(f"{side}_{name}_hip")
                target = joint.qpos[0] + (sign * torque + leg.hip_kd * joint.qvel[0]) / leg.hip_kp
                self.data.actuator(f"{side}_{name}_hip").ctrl = target

    def limit_leg_drive(self, torque):
        """脚を動かしている向きの、股のトルクの上限を決める。動いている脚を止める向きは、下げない。"""
        full = self.params.leg.hip_torque_max
        for side in wheeled_biped.SIDES:
            for name in ("front", "rear"):
                joint = f"{side}_{name}_hip"
                speed = self.data.joint(joint).qvel[0]
                self.model.actuator(joint).forcerange = (-full, torque) if speed > 0.0 else (-torque, full)

    def roll(self):
        """横への傾き [rad]。右が下がる向きが正。"""
        return math.asin(np.clip(self.data.body("base").xmat.reshape(3, 3)[2, 1], -1.0, 1.0))

    def pitch(self):
        """前への傾き [rad]。"""
        forward = self.data.body("base").xmat.reshape(3, 3)[:, 0]
        return math.atan2(-forward[2], math.hypot(forward[0], forward[1]))

    def leg_length(self):
        """今の脚の長さ [m]。左右の平均。"""
        axle = sum(wheel.xpos for wheel in self.wheels) / 2.0
        return float(np.linalg.norm(axle - self.data.body("base").xpos))

    def wheel_clearance(self):
        """低いほうの車輪が、床から離れている高さ [m]。"""
        return min(wheel.xpos[2] for wheel in self.wheels) - self.params.leg.wheel_radius

    def control(self, speed, yaw_rate, lengths, use_wheels=True):
        """進む速さ [m/s]、回る速さ [rad/s]、脚の長さ (左, 右) [m] の目標に向けて指令を出す。"""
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
        total = -self.lqr_gain(sum(lengths) / 2.0) @ state
        turn = -YAW_KP * self.yaw_error - YAW_KD * (angular[2] - yaw_rate)
        limit = self.params.wheel_torque_max
        self.data.actuator("left_wheel").ctrl = np.clip(total / 2.0 - turn, -limit, limit)
        self.data.actuator("right_wheel").ctrl = np.clip(total / 2.0 + turn, -limit, limit)
        if not use_wheels:
            self.data.actuator("left_wheel").ctrl = self.data.actuator("right_wheel").ctrl = 0.0
        self.set_legs(self.data, lengths)
        return forward_speed, angular[2]


# 名前、長さ [s]、進む速さ、回る速さ、脚の長さ（YAML の名前。左、右）、始めの 0.1 秒間に胴体を押す力 [N]（前向きが正）
SCENES = (
    ("傾いた所から立て直す", 3.0, 0.0, 0.0, ("ref_length", "ref_length"), 0.0),
    ("前から後ろへ押される", 3.0, 0.0, 0.0, ("ref_length", "ref_length"), -20.0),
    ("0.8 m/s で進む", 3.0, 0.8, 0.0, ("ref_length", "ref_length"), 0.0),
    ("止まる", 3.0, 0.0, 0.0, ("ref_length", "ref_length"), 0.0),
    ("その場で 4 rad/s で回る", 3.0, 0.0, 4.0, ("ref_length", "ref_length"), 0.0),
    ("回るのをやめる", 2.0, 0.0, 0.0, ("ref_length", "ref_length"), 0.0),
    ("右脚だけ縮めて進む", 3.0, 0.8, 0.0, ("length_max", "length_min"), 0.0),
    ("右脚だけ縮めて回る", 3.0, 0.0, 4.0, ("length_max", "length_min"), 0.0),
    ("両脚を戻して止まる", 2.0, 0.0, 0.0, ("ref_length", "ref_length"), 0.0),
    ("首を振る", 4.0, 0.0, 0.0, ("ref_length", "ref_length"), 0.0),
    ("脚を伸ばす", 2.0, 0.0, 0.0, ("length_max", "length_max"), 0.0),
    ("脚を縮める", 2.0, 0.0, 0.0, ("length_min", "length_min"), 0.0),
    ("跳ぶ", 3.0, 0.0, 0.0, ("length_jump", "length_jump"), 0.0),
)
START_PITCH = 0.15  # 始めの傾き [rad]
LEG_SPEED = 0.10  # 脚の長さを変える速さ [m/s]
JUMP_TORQUE = 5.5  # 踏み切るときの、股のモータ 1 つのトルク [Nm]
LANDING_LENGTH = 0.115  # 着地の前に伸ばしておく長さ [m]。長すぎると、床に着くまでに伸ばしきれず、電力の山が出る
AIR_TORQUE = 4.0  # 空中で脚を縮める、伸ばすときの、股のモータ 1 つのトルクの上限 [Nm]。電力の山を抑える
JUMP_MARGIN = 0.004  # length_jump のこれだけ手前で押すのをやめる [m]。脚は、勢いでそこからさらに伸びる


class Jump:
    """縮めた所から一気に伸ばして跳び、空中で縮め、下り始めたら伸ばして着地に備える。"""

    def __init__(self, robot):
        self.robot, self.phase = robot, "push"

    def step(self):
        """この周期の脚の長さの目標と、車輪を使うかを返す。空中では、車輪を回しても進めないので使わない。"""
        leg, robot = self.robot.params.leg, self.robot
        if self.phase == "push" and robot.leg_length() > leg.length_jump - JUMP_MARGIN:
            self.phase = "rise"
        elif self.phase == "rise" and robot.data.qvel[2] < 0.0:
            self.phase = "fall"
        elif self.phase == "fall" and robot.wheel_clearance() < 0.001:
            self.phase = "land"
        length = {"push": leg.length_jump, "rise": leg.length_min, "fall": LANDING_LENGTH, "land": leg.ref_length}
        return length[self.phase], self.phase in ("push", "land")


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
    lengths = np.full(2, robot.params.leg.ref_length)
    substeps = round(CONTROL_DT / model.opt.timestep)
    results = []
    for name, duration, speed, yaw_rate, length_names, push in SCENES:
        log = []
        targets = np.array([getattr(robot.params.leg, key) for key in length_names])
        jump = Jump(robot) if "length_jump" in length_names else None
        for i in range(round(duration / CONTROL_DT)):
            step = LEG_SPEED * CONTROL_DT
            use_wheels = True
            if jump:
                length, use_wheels = jump.step()
                lengths = np.full(2, length)
            else:
                lengths = lengths + np.clip(targets - lengths, -step, step)
            if push and i * CONTROL_DT < 0.1:
                data.xfrc_applied[base, :3] = push * data.body("base").xmat.reshape(3, 3)[:, 0]
            else:
                data.xfrc_applied[base] = 0.0
            robot.move_neck(i * CONTROL_DT if name == "首を振る" else 0.0)
            now_speed, now_yaw = robot.control(speed, yaw_rate, lengths, use_wheels)
            pushing = jump is not None and jump.phase == "push"
            for _ in range(substeps):
                if pushing:
                    robot.push_legs(JUMP_TORQUE)
                    if robot.leg_length() > robot.params.leg.length_jump - JUMP_MARGIN:  # 伸ばしきったら、すぐ縮め始める
                        pushing = False
                        robot.set_legs(data, np.full(2, robot.params.leg.length_min))
                if jump is not None:
                    in_air = not pushing and robot.wheel_clearance() > 0.001
                    robot.limit_leg_drive(AIR_TORQUE if in_air else robot.params.leg.hip_torque_max)
                mujoco.mj_step(model, data)
                robot.meter.record(data)
            log.append((robot.pitch(), now_speed, now_yaw, *np.abs(data.actuator_force[:6]), robot.wheel_clearance(), robot.leg_length(), robot.roll()))
            if on_step:
                on_step()
            if abs(robot.pitch()) > 1.0:
                return results + [(name, np.array(log), robot.meter.take(), True)]
        results.append((name, np.array(log), robot.meter.take(), False))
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

    print("場面 | 傾きの最大 [度] | 終わりの傾き | 終わりの速さ [m/s] | 終わりの回転 [rad/s] | 股の最大 [Nm] | 車輪の最大 [Nm] | 車輪の浮き [mm] | 脚の長さの範囲 [mm] | 終わりの横の傾き [度]")
    results = run(robot)
    for name, log, _, fell in results:
        hips = np.abs(log[:, [3, 4, 5, 6]]).max()
        wheels = np.abs(log[:, [7, 8]]).max()
        print(
            f"{name} | {math.degrees(np.abs(log[:, 0]).max()):.1f} | {math.degrees(log[-1, 0]):.2f} | "
            f"{log[-1, 1]:.3f} | {log[-1, 2]:.3f} | {hips:.2f} | {wheels:.2f} | "
            f"{log[:, 9].max() * 1000:.0f} | {log[:, 10].min() * 1000:.0f}〜{log[:, 10].max() * 1000:.0f} | {math.degrees(log[-1, 11]):.1f}{' | 倒れた' if fell else ''}"
        )

    limits = power.load_limits()
    print(f"\n電力 [W]。上限は、山 {limits.peak:.0f}、定常 {limits.average:.0f}")
    print("場面 | 平均 | 1 秒間の平均の最大 | 山 | 山の内訳（出力 + 発熱。股、車輪、首 Yaw、首 Pitch の順）")
    for name, _, samples, _ in results:
        use = robot.meter.summarize(samples)
        parts = "、".join(f"{output:.0f} + {heat:.0f}" for output, heat in use["parts"].values())
        over = " | 上限を超えた" if use["peak"] > limits.peak or use["average"] > limits.average else ""
        print(f"{name} | {use['mean']:.1f} | {use['average']:.1f} | {use['peak']:.0f} | {parts}{over}")


if __name__ == "__main__":
    main()
