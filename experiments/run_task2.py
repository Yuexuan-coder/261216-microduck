"""Task 2 小实验：给 MicroDuck 施加外力（写入 MuJoCo 的 xfrc_applied），观察能否站稳。

固定策略、初始状态和推力时长（0.2 s），只改变推力的方向和大小。
推力作用在躯干质心，方向按世界坐标系；机器人初始面向 +x。
"""
import csv

import imageio.v2 as imageio
import numpy as np

from run_task1 import HERE, TOPIC, WalkingSimulation, prepare_policy

OUT = HERE / "outputs/task2"
PUSH_SECONDS = 0.2
DIRECTIONS = {"front": (1, 0), "back": (-1, 0), "left": (0, 1), "right": (0, -1)}
FORCES = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)  # 以机器人体重为单位


def control_step(sim):
    action = sim.session.run([sim.output_name], {sim.input_name: sim.observation()})[0]
    sim.apply_action(action)
    sim.physics_step()


def trial(sim, vx, direction, force_n, video=None):
    """站立 1 s ->（可选）行走 3 s -> 推 0.2 s -> 观察 4 s。"""
    sim.reset()
    frames = []

    def run(seconds, force=(0.0, 0.0)):
        sim.data.xfrc_applied[sim.trunk, :2] = force
        log = []
        for i in range(round(seconds / sim.control_dt)):
            control_step(sim)
            log.append(sim.state())
            if video and i % 2 == 0:
                frames.append(sim.render())
        return log

    run(1)
    sim.set_command(vx=vx)
    if vx:
        run(3)
    start = sim.state()
    unit = np.asarray(DIRECTIONS[direction], dtype=float)
    after = run(PUSH_SECONDS, unit * force_n) + run(4)
    sim.data.xfrc_applied[:] = 0
    if video:
        imageio.mimsave(video, frames, fps=25, macro_block_size=8)
    upright = [s["upright_cos"] for s in after]
    height = [s["height_m"] for s in after]
    fallen = min(upright) < 0.5 or min(height) < 0.07
    drift = np.hypot(after[-1]["x_m"] - start["x_m"], after[-1]["y_m"] - start["y_m"])
    return {"fallen": fallen, "min_upright_cos": round(min(upright), 3),
            "max_tilt_deg": round(float(np.degrees(np.arccos(np.clip(min(upright), -1, 1)))), 1),
            "end_upright_cos": round(upright[-1], 3), "displacement_m": round(float(drift), 3)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sim = WalkingSimulation(TOPIC / "microduck-playground-stilts", prepare_policy())
    weight = float(sim.model.body_subtreemass[sim.trunk] * 9.81)
    print(f"mass={sim.model.body_subtreemass[sim.trunk]:.3f} kg weight={weight:.2f} N")
    rows = []
    for state, vx in (("standing", 0.0), ("walking", 0.30)):
        for direction in DIRECTIONS:
            for k in FORCES:
                r = trial(sim, vx, direction, k * weight)
                rows.append({"state": state, "direction": direction, "force_bw": k,
                             "force_n": round(k * weight, 2), **r})
                print(rows[-1])
    with open(OUT / "push_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
    return sim, weight


if __name__ == "__main__":
    main()
