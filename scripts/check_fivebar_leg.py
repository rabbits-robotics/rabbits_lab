"""5 節リンクの脚 1 本を Newton（MuJoCo Warp）で動かし、ループのずれと計算の速さを測る。

基準として、同じモデルを CPU の MuJoCo でも動かして比べる。
"""

import argparse
import math
import pathlib
import sys
import time

import mujoco
import newton
import numpy as np
import warp as wp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from models import fivebar_leg

CONTROL_DT = 0.01


def leg_length(params: fivebar_leg.FivebarLegParams, t: float) -> float:
    """1 秒静止 → 2 秒間 1 Hz → 1 秒間 2 Hz で伸び縮み → 縮んで 0.5 秒待つ → 一気に伸ばして跳ぶ → 着地して待つ。"""
    mid, amp = (params.length_min + params.length_max) / 2.0, (params.length_max - params.length_min) / 2.0
    if t < 1.0:
        return mid
    if t < 3.0:
        return mid + amp * math.sin(2.0 * math.pi * (t - 1.0))
    if t < 4.0:
        return mid + amp * math.sin(4.0 * math.pi * (t - 3.0))
    if t < 4.5:
        return params.length_min
    if t < 4.6:
        return params.length_jump
    return mid


def gap(front_q, rear_q, anchors, rotate):
    points = [q[..., :3] + rotate(q[..., 3:], np.array(a)) for q, a in zip((front_q, rear_q), anchors)]
    return np.linalg.norm(points[0] - points[1], axis=-1)


def rotate_xyzw(q, v):
    u, w = q[..., :3], q[..., 3:4]
    t = 2.0 * np.cross(u, np.broadcast_to(v, u.shape))
    return v + w * t + np.cross(u, t)


def run_mujoco(xml, params, targets, substeps):
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    ids = [model.body(name).id for name in ("front_lower", "rear_lower")]
    anchors = fivebar_leg.loop_anchors(params)
    gaps, heights, torques = [], [], []
    for target in targets:
        data.ctrl[:] = (target, -target)
        for _ in range(substeps):
            mujoco.mj_step(model, data)
        mujoco.mj_kinematics(model, data)
        points = [data.xpos[i] + data.xmat[i].reshape(3, 3) @ np.array(a) for i, a in zip(ids, anchors)]
        gaps.append(np.linalg.norm(points[0] - points[1]))
        heights.append(data.body("wheel").xpos[2] - params.wheel_radius)
        torques.append(np.abs(data.actuator_force).max())
    return np.array(gaps), np.array(heights), np.array(torques)


def run_newton(params, targets, substeps, timestep, worlds, record):
    leg = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(leg)
    leg.add_mjcf(fivebar_leg.build_mjcf(params, timestep, ground=False), enable_self_collisions=False)
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    builder.replicate(leg, worlds)
    model = builder.finalize()
    solver = newton.solvers.SolverMuJoCo(model, njmax=40, nconmax=8)
    state_0, state_1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

    def find(labels, name):
        return [i for i, label in enumerate(labels) if label.split("/")[-1] == name]

    front, rear, wheel = (find(model.body_label, n) for n in ("front_lower", "rear_lower", "wheel"))
    starts = model.joint_q_start.numpy()
    hips = [starts[find(model.joint_label, n)] for n in ("front_hip", "rear_hip")]
    if min(map(len, (front, rear, wheel, *hips))) != worlds:
        raise RuntimeError(f"名前が見つからない: {model.body_label[:8]} {model.joint_label[:8]}")

    def simulate():
        a, b = state_0, state_1
        for _ in range(substeps):
            a.clear_forces()
            solver.step(a, b, control, None, timestep)
            a, b = b, a

    target_q = control.joint_target_q.numpy()
    simulate()  # カーネルのコンパイルを、測る時間に入れない
    with wp.ScopedCapture() as capture:
        simulate()
    state_0.joint_q.assign(model.joint_q)
    state_0.joint_qd.zero_()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)

    anchors = fivebar_leg.loop_anchors(params)
    gaps, heights = [], []
    wp.synchronize()
    begin = time.perf_counter()
    for target in targets:
        target_q[hips[0]], target_q[hips[1]] = target, -target
        control.joint_target_q.assign(target_q)
        wp.capture_launch(capture.graph)
        if record:
            q = state_0.body_q.numpy()
            gaps.append(gap(q[front], q[rear], anchors, rotate_xyzw))
            heights.append(q[wheel][:, 2] - params.wheel_radius)
    wp.synchronize()
    elapsed = time.perf_counter() - begin
    finite = bool(np.isfinite(state_0.joint_q.numpy()).all())
    return np.array(gaps), np.array(heights), elapsed, finite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timestep", type=float, default=0.001)
    parser.add_argument("--worlds", type=int, nargs="+", default=[1, 1024, 4096])
    args = parser.parse_args()

    params = fivebar_leg.load_params()
    substeps = round(CONTROL_DT / args.timestep)
    substeps += substeps % 2  # 状態の入れ替えを 1 周期で元に戻すため、偶数にする
    timestep = CONTROL_DT / substeps
    xml = fivebar_leg.build_mjcf(params, timestep)
    times = np.arange(0.0, 6.0, CONTROL_DT)
    targets = [fivebar_leg.hip_angle(params, leg_length(params, t)) for t in times]
    print(f"刻み {timestep * 1e3:.2f} ms、制御 {CONTROL_DT * 1e3:.0f} ms、{times[-1] + CONTROL_DT:.1f} 秒間")
    print(f"股の角度の範囲 {min(targets):.2f}〜{max(targets):.2f} rad")

    ref_gap, ref_height, ref_torque = run_mujoco(xml, params, targets, substeps)
    print(
        f"MuJoCo（CPU）: ずれ 最大 {ref_gap.max() * 1e3:.4f} mm、車輪の浮き 最大 {ref_height.max() * 1e3:.1f} mm、"
        f"股のトルク 最大 {ref_torque.max():.2f} Nm"
    )
    gaps, heights, _, finite = run_newton(params, targets, substeps, timestep, 16, True)
    print(
        f"Newton（16 台）: ずれ 最大 {gaps.max() * 1e3:.4f} mm、車輪の浮き 最大 {heights.max() * 1e3:.1f} mm、"
        f"CPU との車輪の高さの差 最大 {np.abs(heights - ref_height[:, None]).max() * 1e3:.2f} mm、"
        f"台ごとの差 最大 {np.ptp(heights, axis=1).max() * 1e3:.4f} mm、有限 {finite}"
    )
    for worlds in args.worlds:
        _, _, elapsed, finite = run_newton(params, targets, substeps, timestep, worlds, False)
        steps = worlds * len(targets)
        print(
            f"Newton {worlds:5d} 台: {elapsed:.2f} s、制御 {steps / elapsed:,.0f} 回/s、"
            f"物理 {steps * substeps / elapsed:,.0f} 回/s、有限 {finite}"
        )


if __name__ == "__main__":
    main()
