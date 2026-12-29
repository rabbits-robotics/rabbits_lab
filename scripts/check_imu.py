"""IMU の場所、ノイズ、遅れを入れて、倒立の制御が持つかを確かめる。CPU の MuJoCo で動かす。

実機のファームウェアと同じ順番で計算する:
  IMU を 1 kHz で読む → 相補フィルタで姿勢を推定 → 首の角度で胴体の姿勢に直す → 車輪のトルクを決める → CAN で送る
"""

import argparse
import collections
import concurrent.futures
import dataclasses
import math
import pathlib
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import balance_wheeled_biped as balance
from models import sensing, wheeled_biped

STEP = 0.001  # シミュレーションと、IMU の読み出しの刻み [s]
IMU_POSITION = {"turret": (0.0, 0.0, 0.087), "body": (0.0, 0.0, 0.0)}  # Pitch 軸から、股の軸から [m]。仮の位置
# モータのフィードバックの刻み（位置 [rad]、速さ [rad/s]）。CAN の 16 bit と 12 bit の値から
DM3507 = (25.132 / 65535, 100.0 / 4095)
DM4310 = (25.0 / 65535, 60.0 / 4095)
MHF5005 = (2.0 * math.pi / 65535, math.radians(1.0))
# 首の制御。ファームウェアの値を、トルク定数 0.08 Nm/A と、指令の 1 目盛り 0.01 A で Nm に直した
YAW_KP, YAW_KD, YAW_KI, YAW_I_MAX, YAW_RAMP = 2.4, 0.48, 8.0, 0.12, 10.0
YAW_I_ZONE, YAW_I_DEADBAND, YAW_I_RATE_MAX = 0.2, 0.003, 0.05
PITCH_KP, PITCH_KD = 8.0, 0.4
TARGET_SPEED = 0.6  # まっすぐ走る速さの目標 [m/s]


@dataclasses.dataclass(frozen=True)
class Setup:
    source: str = "turret"  # truth（正しい値）、body（胴体の IMU）、turret（砲塔の IMU）、subtract（砲塔。角度の引き算で直す）
    can_ms: int = 4  # 股と車輪の CAN が 1 周する時間。0.5 ms ずつの 8 枠に 6 個を入れ、2 枠は空ける
    tick_ms: int = 1  # 胴体の姿勢を計算し直す間隔
    delay_ms: int = 0  # 車輪の指令に、さらに足す遅れ
    bias: float = 0.1  # ジャイロのずれの倍率。0.1 は、測って引いたあとに 1 割残っている、という意味
    time_constant: float = 2.0  # 相補フィルタの時定数 [s]
    seed: int = 0


@dataclasses.dataclass(frozen=True)
class Scene:
    name: str
    duration: float
    speed: float = 0.0
    yaw_rate: float = 0.0
    lengths: tuple[str, str] = ("ref_length", "ref_length")
    push: float = 0.0
    neck: str = "front"  # front（胴体の正面）、side（真横）、sweep（左右と上下に振る）、view（地面に対して向きを保つ）
    travel: float = 0.0  # 回りながら、地面の x の向きへ進む速さ


def base_scenes():
    for name, duration, speed, yaw_rate, lengths, push in balance.SCENES:
        speed, name = min(speed, TARGET_SPEED), name.replace("0.8 m/s", f"{TARGET_SPEED} m/s")
        neck = "sweep" if name == "首を振る" else "view" if yaw_rate else "front"
        yield Scene(name, duration, speed, yaw_rate, lengths, push, neck)


GROUPS = {
    "base": tuple(base_scenes()),
    "neck": (
        Scene("首を真横に向ける", 2.0, neck="side"),
        Scene("首を真横に向けて 0.6 m/s で進む", 3.0, 0.6, neck="side"),
        Scene("首を真横に向けて止まる", 3.0, neck="side"),
        Scene("首を振りながら 0.6 m/s で進む", 4.0, 0.6, neck="sweep"),
        Scene("首を振りながら止まる", 3.0, neck="sweep"),
    ),
    "fast": (Scene("立つ", 1.0), Scene("0.8 m/s で進む", 3.0, 0.8), Scene("0.8 m/s から止まる", 3.0)),
    "spin": (Scene("4 rad/s で回りながら 0.2 m/s で進む", 12.0, yaw_rate=4.0, neck="view", travel=0.2),),
    # 脚を伸ばすと、キャスターが床に着くまでに、大きく傾ける
    "spin_long": (
        Scene("脚を 130 mm に伸ばす", 1.0, lengths=("length_max", "length_max")),
        Scene("脚 130 mm、4 rad/s で回りながら 0.3 m/s で進む", 12.0, 0.0, 4.0, ("length_max", "length_max"), 0.0, "view", 0.3),
    ),
}


def build_model(params):
    """機体のモデルに、IMU を 2 つ足す。"""
    spec = mujoco.MjSpec.from_string(wheeled_biped.build_mjcf(params, STEP))
    for name, body in (("turret", "neck_pitch"), ("body", "base")):
        spec.body(body).add_site(name=f"{name}_imu", pos=IMU_POSITION[name])
        for kind in ("GYRO", "ACCELEROMETER"):
            spec.add_sensor(
                name=f"{name}_{kind.lower()}",
                type=getattr(mujoco.mjtSensor, f"mjSENS_{kind}"),
                objtype=mujoco.mjtObj.mjOBJ_SITE,
                objname=f"{name}_imu",
            )
    model = spec.compile()
    yaw, pitch = model.actuator("neck_yaw").id, model.actuator("neck_pitch").id
    model.actuator_gainprm[yaw, 0], model.actuator_biasprm[yaw, :3] = 1.0, 0.0  # トルクの指令にする
    model.actuator_gainprm[pitch, 0], model.actuator_biasprm[pitch, :3] = PITCH_KP, (0.0, -PITCH_KP, -PITCH_KD)
    return model


class Controller:
    """マイコンの中の計算。機体の状態は、IMU とモータのフィードバックからだけ知る。"""

    def __init__(self, robot, setup):
        self.robot, self.setup = robot, setup
        self.rng = np.random.default_rng(setup.seed)
        self.noise = sensing.ImuNoise()
        self.filter = sensing.AttitudeFilter(setup.time_constant)
        data = robot.data
        # 電源を入れて静止したあとから始める。姿勢は合っていて、ジャイロのずれの分は、動かし始めてから出る
        self.filter.q = tuple(data.body("base").xquat)
        self.place = "body" if setup.source == "body" else "turret"
        self.joints = {name: data.joint(name) for name in self.joint_steps()}
        self.feedback = {}
        self.rotation, self.rate = np.eye(3), np.zeros(3)
        self.position_error = self.yaw_error = self.yaw_integral = 0.0
        self.yaw_target = None
        self.heading = self.last_heading = 0.0
        self.queue = {side: collections.deque([0.0] * setup.delay_ms) for side in wheeled_biped.SIDES}
        self.wheel = dict.fromkeys(wheeled_biped.SIDES, 0.0)

    @staticmethod
    def joint_steps():
        steps = {"neck_yaw": MHF5005, "neck_pitch": DM3507}
        for side in wheeled_biped.SIDES:
            steps.update({f"{side}_wheel": DM3507, f"{side}_front_hip": DM4310, f"{side}_rear_hip": DM4310})
        return steps

    def receive(self, name):
        """モータの応答を受け取る。"""
        joint, steps = self.joints[name], self.joint_steps()[name]
        self.feedback[name] = (sensing.quantize(joint.qpos[0], steps[0]), sensing.quantize(joint.qvel[0], steps[1]))

    def read_imu(self, tick):
        data, source = self.robot.data, self.setup.source
        if source == "truth":
            if tick:
                self.rotation = data.body("base").xmat.reshape(3, 3).copy()
                self.rate = data.qvel[3:6].copy()
            return
        gyro = data.sensor(f"{self.place}_gyro").data + self.setup.bias * np.array(self.noise.gyro_bias)
        gyro += self.rng.normal(0.0, self.noise.gyro_std, 3)
        accel = data.sensor(f"{self.place}_accelerometer").data + self.rng.normal(0.0, self.noise.accel_std, 3)
        self.filter.update(gyro.tolist(), accel.tolist(), STEP)
        if not tick:
            return
        measured = self.filter.rotation()
        if source == "body":
            self.rotation, self.rate = measured, gyro
            return
        (yaw, yaw_rate), (pitch, pitch_rate) = self.feedback["neck_yaw"], self.feedback["neck_pitch"]
        if source == "turret":
            self.rotation, self.rate = sensing.body_from_turret(measured, gyro, yaw, pitch, yaw_rate, pitch_rate)
            return
        # 今のファームウェアの BodyAttitude: 砲塔の yaw、pitch、roll の角度から、首の角度を引くだけ
        heading = math.atan2(measured[1, 0], measured[0, 0]) - yaw
        tilt = sensing.lean(measured) - pitch
        roll = math.atan2(measured[2, 1], measured[2, 2])
        cr, sr = math.cos(roll), math.sin(roll)
        self.rotation = sensing.neck_rotation(heading, tilt) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
        self.rate = gyro - np.array([0.0, pitch_rate, yaw_rate])

    def forward_speed(self, lean_rate):
        if self.setup.source == "truth":
            data, velocity, total = self.robot.data, np.zeros(6), 0.0
            heading = self.rotation[:2, 0] / np.linalg.norm(self.rotation[:2, 0])
            for side in wheeled_biped.SIDES:
                body = self.robot.model.body(f"{side}_wheel").id
                mujoco.mj_objectVelocity(self.robot.model, data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
                total += 0.5 * velocity[3:5] @ heading
            return total
        total = 0.0
        for side in wheeled_biped.SIDES:
            hips = [self.feedback[f"{side}_{name}_hip"] for name in ("front", "rear")]
            total += 0.5 * sensing.axle_speed(
                self.robot.params.leg, [h[0] for h in hips], [h[1] for h in hips],
                self.feedback[f"{side}_wheel"][1], lean_rate,
            )
        return total

    def balance(self, speed, yaw_rate, length, use_wheels, lean_goal=0.0, lean_rate_goal=0.0):
        """車輪のトルクを決める。CAN が 1 周するごとに呼ぶ。"""
        dt = self.setup.can_ms * STEP
        lean_rate = sensing.lean_rate(self.rotation, self.rate)
        turning = float((self.rotation @ self.rate)[2])
        now = self.forward_speed(lean_rate)
        self.position_error += (now - speed) * dt
        self.yaw_error += (turning - yaw_rate) * dt
        state = np.array(
            [self.position_error, now - speed, sensing.lean(self.rotation) - lean_goal, lean_rate - lean_rate_goal]
        )
        total = -self.robot.lqr_gain(length) @ state
        turn = -balance.YAW_KP * self.yaw_error - balance.YAW_KD * (turning - yaw_rate)
        for side, sign in wheeled_biped.SIDES.items():
            limit = self.robot.params.wheel_torque_max
            self.wheel[side] = float(np.clip(total / 2.0 - sign * turn, -limit, limit)) if use_wheels else 0.0

    def body_heading(self):
        """回った分を足し続けた、胴体の向き [rad]。"""
        now = math.atan2(self.rotation[1, 0], self.rotation[0, 0])
        self.heading += (now - self.last_heading + math.pi) % (2.0 * math.pi) - math.pi
        self.last_heading = now
        return self.heading

    def move_neck(self, scene, t, heading):
        """首の Yaw と Pitch の指令を 1 kHz で出す。"""
        data = self.robot.data
        yaw, yaw_rate = self.feedback["neck_yaw"]
        goal, goal_rate, elevation = 0.0, 0.0, 0.0
        if scene.neck == "side":
            goal = math.pi / 2.0
        elif scene.neck == "sweep":
            goal, elevation = math.pi / 2.0 * math.sin(math.pi * t), sweep_elevation(t)
            goal_rate = math.pi**2 / 2.0 * math.cos(math.pi * t)
        elif scene.neck == "view":
            goal, goal_rate = -heading, -scene.yaw_rate * min(1.0, t / 2.0 if scene.travel else 1.0)
        # 目標は、今の角度から近いほうへ回る
        goal = yaw + (goal - yaw + math.pi) % (2.0 * math.pi) - math.pi if scene.neck == "view" else goal
        if self.yaw_target is None:
            self.yaw_target = yaw
        self.yaw_target += float(np.clip(goal - self.yaw_target, -YAW_RAMP * STEP, YAW_RAMP * STEP))
        error, rate_error = self.yaw_target - yaw, goal_rate - yaw_rate
        if YAW_I_DEADBAND < abs(error) < YAW_I_ZONE and abs(rate_error) < YAW_I_RATE_MAX:
            self.yaw_integral = float(np.clip(self.yaw_integral + YAW_KI * error * STEP, -YAW_I_MAX, YAW_I_MAX))
        data.actuator("neck_yaw").ctrl = YAW_KP * error + YAW_KD * rate_error + self.yaw_integral
        if self.setup.source == "subtract":
            pitch = elevation - sensing.lean(self.rotation)
        else:
            pitch = sensing.camera_pitch(self.rotation, yaw, elevation)
        low, high = np.radians(self.robot.params.neck_pitch_range)
        data.actuator("neck_pitch").ctrl = np.clip(pitch, low, high)


def sweep_elevation(t):
    """首を振る場面の、カメラの上下の目標 [rad]。下が正。"""
    return math.radians(10.0) * math.sin(2.0 * math.pi * t)


# CAN の 1 周の中で、モータを送る順番。0.5 ms に 1 つなので、1 ms に 2 つ。車輪 2 つは半周ずらす
SLOTS = (
    ("left_wheel", "left_front_hip"),
    ("left_rear_hip", "right_wheel"),
    ("right_front_hip", "right_rear_hip"),
)


def run(setup, group, on_step=None, robot=None):
    """場面を順に動かして、場面ごとの結果を返す。キャスターに寄りかかったら、そこでやめる。

    on_step は、画面に映すときに、balance.CONTROL_DT ごとに呼ばれる。
    """
    params = wheeled_biped.load_params()
    robot = robot or balance.Robot(params, build_model(params))
    model, data, leg = robot.model, robot.data, params.leg
    robot.lqr_gain(leg.ref_length)
    mujoco.mj_resetData(model, data)
    start = balance.START_PITCH if group == "base" else 0.0
    data.qpos[2] = leg.wheel_radius + leg.ref_length * math.cos(start)
    data.qpos[3:7] = (math.cos(start / 2.0), 0.0, math.sin(start / 2.0), 0.0)
    mujoco.mj_forward(model, data)
    controller = Controller(robot, setup)
    for name in controller.joints:
        controller.receive(name)
    base, floor = model.body("base").id, model.geom("ground").id
    casters = {model.geom(f"{name}_caster").id for name in ("front", "rear")}
    lengths, speed_now, results = np.full(2, leg.ref_length), 0.0, []
    for scene in GROUPS[group]:
        targets = np.array([getattr(leg, key) for key in scene.lengths])
        jump = balance.Jump(robot) if "length_jump" in scene.lengths else None
        log, touched, pushing, use_wheels = [], 0, False, True
        origin = data.qpos[:2].copy()
        controller.yaw_error = 0.0 if scene.travel else controller.yaw_error
        heading_start = controller.heading
        for i in range(round(scene.duration / STEP)):
            t, slot = i * STEP, i % setup.can_ms
            controller.read_imu(i % setup.tick_ms == 0)
            heading = controller.body_heading()
            if i == 0 and scene.neck == "view":
                view = heading + controller.feedback["neck_yaw"][0]
            if slot == 0:
                change = balance.LEG_SPEED * setup.can_ms * STEP
                if jump:
                    length, use_wheels = jump.step()
                    lengths = np.full(2, length)
                    pushing = jump.phase == "push"
                else:
                    lengths = lengths + np.clip(targets - lengths, -change, change)
                change = balance.SPEED_RATE * setup.can_ms * STEP
                speed_now += float(np.clip(scene.speed - speed_now, -change, change))
                speed, yaw_rate, lean_goal, lean_rate_goal = speed_now, scene.yaw_rate, 0.0, 0.0
                if scene.travel:  # 進みたい向きを向いたら前へ、逆を向いたら後ろへ。その加減速に要る分だけ、体を傾ける
                    yaw_rate *= min(1.0, t / 2.0)
                    travel = scene.travel * min(1.0, max(0.0, (t - 3.0) / 3.0))
                    angle, gravity = heading - heading_start, balance.GRAVITY + 0.22 * yaw_rate**2
                    speed = 2.0 * travel * math.cos(angle)
                    lean_goal = -2.0 * travel * yaw_rate * math.sin(angle) / gravity
                    lean_rate_goal = -2.0 * travel * yaw_rate**2 * math.cos(angle) / gravity
                controller.balance(speed, yaw_rate, lengths.mean(), use_wheels, lean_goal, lean_rate_goal)
                robot.set_legs(data, lengths)
            for name in SLOTS[slot] if slot < len(SLOTS) else ():
                if name.endswith("wheel"):
                    data.actuator(name).ctrl = controller.queue[name[:-6]][0] if setup.delay_ms else controller.wheel[name[:-6]]
                controller.receive(name)
            for side, queue in controller.queue.items():
                if setup.delay_ms:
                    queue.append(controller.wheel[side])
                    queue.popleft()
            for name in ("neck_yaw", "neck_pitch"):
                controller.receive(name)
            controller.move_neck(scene, t, heading - (view if scene.neck == "view" else 0.0))
            pushed = scene.push * data.body("base").xmat.reshape(3, 3)[:, 0] if t < 0.1 else np.zeros(3)
            data.xfrc_applied[base, :3] = pushed
            if pushing:
                robot.push_legs(balance.JUMP_TORQUE)
                if robot.leg_length() > leg.length_jump - balance.JUMP_MARGIN:
                    pushing = False
                    robot.set_legs(data, np.full(2, leg.length_min))
            in_air = jump is not None and not pushing and robot.wheel_clearance() > 0.001
            robot.limits.apply(data, balance.AIR_TORQUE if in_air else math.inf)
            mujoco.mj_step(model, data)
            if on_step and i % round(balance.CONTROL_DT / STEP) == 0:
                on_step()
            hit = any(c.geom1 == floor and c.geom2 in casters for c in data.contact[: data.ncon])
            touched += hit
            camera = math.asin(np.clip(-data.body("neck_pitch").xmat.reshape(3, 3)[2, 0], -1.0, 1.0))
            camera -= sweep_elevation(t) if scene.neck == "sweep" else 0.0
            log.append(
                (robot.pitch(), sensing.lean(controller.rotation) - robot.pitch(), camera, robot.wheel_clearance(),
                 *data.actuator_force[4:6], in_air)
            )
            if touched * STEP > 0.5 or abs(robot.pitch()) > 1.0:
                break
        log = np.array(log)
        fell = touched * STEP > 0.5 or abs(robot.pitch()) > 1.0
        settled = log[len(log) // 3 :]
        results.append(
            dict(
                name=scene.name, fell=fell, touched=touched > 0,
                lean=np.degrees(np.abs(log[:, 0]).max()), error=np.degrees(np.abs(log[:, 1]).max()),
                camera=np.degrees(np.abs(settled[:, 2]).max()), lift=log[:, 3].max() * 1000.0,
                wheel=np.abs(log[:, 4:6]).max(),
                speed=float((data.qpos[0] - origin[0]) / scene.duration),
            )
        )
        if fell:
            break
    return results


def job(arguments):
    return run(*arguments)


def run_all(setups, groups=tuple(GROUPS)):
    """組み合わせを、別々のプロセスで同時に動かす。"""
    jobs = [(setup, group) for setup in setups for group in groups]
    with concurrent.futures.ProcessPoolExecutor(max_workers=12) as pool:
        return dict(zip(jobs, pool.map(job, jobs)))


SETUPS = {
    "正しい値": Setup("truth"),
    "胴体の IMU": Setup("body"),
    "砲塔の IMU": Setup("turret"),
    "砲塔、ずれと時定数が今のまま": Setup("turret", bias=1.0, time_constant=0.5),
    "砲塔、変換が今のまま（引き算）": Setup("subtract"),
}


def verdict(results, group):
    """全部の場面を通ったか。通らなければ、止まった場面の名前。"""
    last = results[-1]
    if last["fell"]:
        return f"× {last['name']}"
    touched = [r["name"] for r in results if r["touched"] and r["name"] != "跳ぶ"]
    return f"△ {touched[0]}" if touched else "○"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delay", action="store_true", help="遅れを増やして、何 ms で倒れるかを調べる")
    parser.add_argument("--view", action="store_true", help="砲塔の IMU で立つ様子を、画面で見る。終わるときはウィンドウを閉じる")
    args = parser.parse_args()
    if args.view:
        params = wheeled_biped.load_params()
        setup = SETUPS["砲塔の IMU"]

        def show_all(robot, show):
            for group in GROUPS:
                run(setup, group, show, robot)

        balance.run = show_all
        balance.view(balance.Robot(params, build_model(params)))
        return
    if args.delay:
        delays = (0, 4, 8, 12, 16, 20)
        setups = [
            (name, dataclasses.replace(SETUPS[name], delay_ms=delay))
            for name in ("正しい値", "胴体の IMU", "砲塔の IMU")
            for delay in delays
        ]
        results = run_all([setup for _, setup in setups])
        print("足した遅れ [ms] | IMU | " + " | ".join(("普段の動き", "首を動かしながら 0.6 m/s", "0.8 m/s", "回りながら 0.2 m/s", "脚を伸ばして、回りながら 0.3 m/s")))
        for name, setup in setups:
            print(f"{setup.delay_ms} | {name} | " + " | ".join(verdict(results[setup, g], g) for g in GROUPS))
        return
    results = run_all(list(SETUPS.values()))
    print("場面 | IMU | 傾きの最大 [度] | 推定のずれの最大 [度] | カメラの上下のずれ [度] | 車輪の最大 [Nm] | 車輪の浮き [mm] | 進んだ速さ [m/s]")
    for group, scenes in GROUPS.items():
        for i, scene in enumerate(scenes):
            for name, setup in SETUPS.items():
                if i < len(results[setup, group]):
                    r = results[setup, group][i]
                    note = " | 倒れた" if r["fell"] else " | キャスターが着いた" if r["touched"] else ""
                    print(
                        f"{r['name']} | {name} | {r['lean']:.1f} | {r['error']:.1f} | {r['camera']:.1f} | "
                        f"{r['wheel']:.2f} | {r['lift']:.0f} | {r['speed']:.2f}{note}"
                    )


if __name__ == "__main__":
    main()
