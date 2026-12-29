"""キャスターに寄りかかって止まった所から、起き上がれるかを確かめる。CPU の MuJoCo で動かす。

脚を縮めて傾きを減らし、車輪のバランス制御を入れてから、立つ長さに戻す。
"""
import math, pathlib, sys
import mujoco
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import balance_wheeled_biped as b
from models import wheeled_biped

# 名前、倒れるときの脚の長さ [m]（None は、モータの電源が切れて脚の力が抜けた場合）、倒れる向き（前が 1）、縮めずに直接立て直すか
CASES = (
    ("前へ倒れる、脚 110 mm", 0.110, 1, False),
    ("後ろへ倒れる、脚 110 mm", 0.110, -1, False),
    ("前へ倒れる、脚 130 mm", 0.130, 1, False),
    ("後ろへ倒れる、脚 130 mm", 0.130, -1, False),
    ("前へ倒れる、脚 140 mm", 0.140, 1, False),
    ("前へ倒れる、電源が切れて脚の力も抜ける", None, 1, False),
    ("後ろへ倒れる、電源が切れて脚の力も抜ける", None, -1, False),
    ("前へ倒れる、脚 110 mm、縮めずに立て直す", 0.110, 1, True),
    ("前へ倒れる、脚 130 mm、縮めずに立て直す", 0.130, 1, True),
)
FALL_TIME, HOLD_TIME, STAND_TIME = 2.0, 0.2, 3.0  # 倒れて待つ、縮めてから待つ、立ってから見る [s]


def run_case(robot, case, on_step=None):
    name, start, sign, direct = case
    model, data, leg = robot.model, robot.data, robot.params.leg
    mujoco.mj_resetData(model, data)
    robot.position_error = robot.yaw_error = 0.0
    robot.limits.reset()
    hip_ids = [model.actuator(f"{s}_{n}_hip").id for s in wheeled_biped.SIDES for n in ("front", "rear")]
    saved = model.actuator_gainprm[hip_ids].copy(), model.actuator_biasprm[hip_ids].copy()
    substeps = round(b.CONTROL_DT / model.opt.timestep)
    length = start or leg.ref_length
    robot.lqr_gain(leg.ref_length)
    tilt = sign * 0.05
    for _ in range(500):  # 脚が目標の長さになるまで、胴体を固定して待つ
        robot.set_legs(data, (length, length))
        data.qpos[:3] = (length * math.sin(tilt), 0.0, leg.wheel_radius + length * math.cos(tilt))
        data.qpos[3:7] = (math.cos(tilt / 2), 0.0, math.sin(tilt / 2), 0.0)
        data.qvel[:6] = 0.0
        mujoco.mj_step(model, data)
    data.qvel[:] = 0.0
    robot.meter.take()
    out = dict(fall=0.0, stand=0.0, hip=0.0, wheel=0.0, move=0.0)

    def advance(seconds, action):
        for i in range(round(seconds / b.CONTROL_DT)):
            action(i * b.CONTROL_DT)
            for _ in range(substeps):
                robot.limits.apply(data, math.inf)
                mujoco.mj_step(model, data)
                robot.meter.record(data)
            out["last"] = math.degrees(robot.pitch())
            out["hip"] = max(out["hip"], np.abs(data.actuator_force[hip_ids]).max())
            out["wheel"] = max(out["wheel"], np.abs(data.actuator_force[4:6]).max())
            if on_step:
                on_step()

    def relax(_):
        robot.move_neck(0.0)
        data.ctrl[4:6] = 0.0
        out["fall"] = max(out["fall"], abs(math.degrees(robot.pitch())))
        if start:
            robot.set_legs(data, (length, length))

    if not start:  # 股の力を抜く
        model.actuator_gainprm[hip_ids] = 0.0
        model.actuator_biasprm[hip_ids] = 0.0
    advance(FALL_TIME, relax)
    model.actuator_gainprm[hip_ids], model.actuator_biasprm[hip_ids] = saved
    out["rest"], out["rest_leg"] = out["last"], robot.leg_length() * 1000
    robot.meter.take()
    out["hip"] = out["wheel"] = 0.0

    if not direct:
        begin = robot.leg_length()
        target = lambda t: begin + float(np.clip(leg.length_min - begin, -b.LEG_SPEED * t, b.LEG_SPEED * t))

        def fold(t):
            data.ctrl[4:6] = 0.0
            robot.set_legs(data, (target(t),) * 2)

        advance(abs(begin - leg.length_min) / b.LEG_SPEED + HOLD_TIME, fold)
        length = leg.length_min
    out["ready"] = out["last"]
    position = data.qpos[0]
    robot.position_error = robot.yaw_error = 0.0
    standing = [length]

    def stand(t):
        if t > 0.8 or direct:  # 立ってから、脚を伸ばす
            step = b.LEG_SPEED * b.CONTROL_DT
            standing[0] += float(np.clip(leg.ref_length - standing[0], -step, step))
        robot.control(0.0, 0.0, (standing[0],) * 2)
        out["stand"] = max(out["stand"], abs(math.degrees(robot.pitch())))
        out["move"] = max(out["move"], abs(data.qpos[0] - position))

    advance(STAND_TIME, stand)
    out["peak"] = robot.meter.summarize(robot.meter.take())["peak"]
    out["ok"] = abs(out["last"]) < 2.0 and np.abs(data.qvel[:2]).max() < 0.05 and abs(robot.leg_length() - leg.ref_length) < 0.006
    return out


def main():
    robot = b.Robot(wheeled_biped.load_params())
    if "--view" in sys.argv:
        b.run = lambda robot, show: [run_case(robot, case, show) for case in CASES if not case[3]]
        b.view(robot)
        return
    print("倒れ方 | 倒れたときの傾きの最大 [度] | 止まった傾き [度] | 止まったときの脚 [mm] | 立て直し始めの傾き [度] | 立て直し中の傾きの最大 [度] | 動いた距離 [mm] | 股の最大 [Nm] | 車輪の最大 [Nm] | 電力の山 [W] | 結果")
    for case in CASES:
        o = run_case(robot, case)
        print(f"{case[0]} | {o['fall']:.1f} | {o['rest']:.1f} | {o['rest_leg']:.0f} | {o['ready']:.1f} | {o['stand']:.1f} | {o['move']*1000:.0f} | {o['hip']:.2f} | {o['wheel']:.2f} | {o['peak']:.0f} | {'立てた' if o['ok'] else '立てない（終わり ' + format(o['last'], '.1f') + ' 度）'}", flush=True)


if __name__ == "__main__":
    main()
