"""5 節リンクの脚を画面で見る。伸び縮み → 縮んで跳ぶ → 着地、を実時間で繰り返す。

終わるときはウィンドウを閉じる。
"""

import argparse
import pathlib
import sys
import time

import newton
import warp as wp

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from models import fivebar_leg
from scripts import check_fivebar_leg

FRAME_DT = 0.02
TIMESTEP = 0.001
CYCLE = 6.0  # check_fivebar_leg.leg_length の 1 回分の長さ [s]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=4, help="並べる台数")
    parser.add_argument("--speed", type=float, default=1.0, help="再生の速さ。0.2 で 5 分の 1 のスロー")
    args = parser.parse_args()

    params = fivebar_leg.load_params()
    leg = newton.ModelBuilder()
    newton.solvers.SolverMuJoCo.register_custom_attributes(leg)
    leg.add_mjcf(fivebar_leg.build_mjcf(params, TIMESTEP, ground=False), enable_self_collisions=False)
    builder = newton.ModelBuilder()
    builder.add_ground_plane()
    builder.replicate(leg, args.worlds)
    model = builder.finalize()
    solver = newton.solvers.SolverMuJoCo(model, njmax=40, nconmax=8)
    state_0, state_1, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, model.joint_q, model.joint_qd, state_0)

    starts = model.joint_q_start.numpy()
    names = [label.split("/")[-1] for label in model.joint_label]
    hips = {side: [starts[i] for i, n in enumerate(names) if n == f"{side}_hip"] for side in ("front", "rear")}
    target_q = control.joint_target_q.numpy()

    def simulate():
        a, b = state_0, state_1
        for _ in range(round(FRAME_DT / TIMESTEP)):  # 偶数回なので、結果は state_0 に入る
            a.clear_forces()
            solver.step(a, b, control, None, TIMESTEP)
            a, b = b, a

    with wp.ScopedCapture() as capture:
        simulate()

    viewer = newton.viewer.ViewerGL()
    viewer.set_model(model)
    viewer.set_world_offsets((0.0, 0.25, 0.0))
    viewer.set_camera(pos=wp.vec3(0.35, -1.15, 0.35), pitch=-10.0, yaw=106.0)

    t = 0.0
    while viewer.is_running():
        begin = time.perf_counter()
        if not viewer.is_paused():
            angle = fivebar_leg.hip_angle(params, check_fivebar_leg.leg_length(params, t % CYCLE))
            target_q[hips["front"]], target_q[hips["rear"]] = angle, -angle
            control.joint_target_q.assign(target_q)
            wp.capture_launch(capture.graph)
            t += FRAME_DT
        viewer.begin_frame(t)
        viewer.log_state(state_0)
        viewer.end_frame()
        time.sleep(max(0.0, FRAME_DT / args.speed - (time.perf_counter() - begin)))
    viewer.close()


if __name__ == "__main__":
    main()
