"""Task 1 小实验：用行走策略控制 MicroDuck（CPU + MuJoCo）。

A. 教程流程：站稳 1 s -> 前进 0.30 m/s 4 s -> 左转 0.50 rad/s 3 s -> 停止 3 s
B. 速度对比：从相同初始状态出发，只改前进速度（0.30 / 0.15 m/s），各 4 s

控制代码来自 Datawhale every-embodied 的 hello-world/walking_sim.py，本脚本只负责编排和记录。
"""
from pathlib import Path
import json
import sys

import imageio.v2 as imageio
import numpy as np

HERE = Path(__file__).resolve().parent
TOPIC = HERE / "every-embodied/16-专题组队学习/05-MicroDuck运动策略与任务开发专题/02-可运行代码"
sys.path.insert(0, str(TOPIC / "hello-world"))
from walking_sim import WalkingSimulation, prepare_policy, save_report  # noqa: E402

OUT = HERE / "outputs/task1"
FPS = 25  # 控制频率 50 Hz，每 2 步取一帧


def run(sim, phases, name, policy):
    sim.reset()
    trace = []
    with imageio.get_writer(OUT / f"{name}.mp4", fps=FPS, macro_block_size=8) as video:
        for phase, seconds, command in phases:
            sim.set_command(**command)
            for _ in range(round(seconds / sim.control_dt)):
                obs = sim.observation()
                action = sim.session.run([sim.output_name], {sim.input_name: obs})[0]
                sim.apply_action(action)
                sim.physics_step()
                trace.append({"phase": phase, "command": sim.command[:3].tolist(), **sim.state()})
                if len(trace) % 2 == 0:
                    video.append_data(sim.render())
    return save_report(OUT / f"{name}.json", trace, policy)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    policy = prepare_policy()
    sim = WalkingSimulation(TOPIC / "microduck-playground-stilts", policy)
    reports = {"tutorial": run(sim, [
        ("stand", 1, {}),
        ("forward", 4, {"vx": 0.30}),
        ("turn_left", 3, {"yaw_rate": 0.50}),
        ("stop", 3, {}),
    ], "tutorial", policy)}
    for speed in (0.30, 0.15):
        name = f"forward_{speed:.2f}"
        reports[name] = run(sim, [("stand", 1, {}), ("forward", 4, {"vx": speed})], name, policy)
    sim.close()

    for name, report in reports.items():
        print(f"== {name}: steps={report['steps']} min_height={report['min_height_m']:.3f} "
              f"min_upright={report['min_upright_cos']:.3f}")
        for phase, p in report["phases"].items():
            vx = [r["vx_m_s"] for r in report["trace"] if r["phase"] == phase]
            print(f"   {phase:10s} dx={p['dx_m']:+.3f} dy={p['dy_m']:+.3f} "
                  f"yaw={np.degrees(p['yaw_change_rad']):+.1f}deg mean_vx={np.mean(vx):+.3f} "
                  f"mean_vx_last2s={np.mean(vx[-100:]):+.3f} last1s|vx|={p['last_second_mean_abs_vx_m_s']:.5f}")


if __name__ == "__main__":
    main()
