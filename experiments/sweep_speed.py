"""速度指令扫描：静止起步，以及先以 0.30 m/s 走起来再降速。不录视频，只记录数据。"""
import csv

import numpy as np

from run_task1 import OUT, TOPIC, WalkingSimulation, prepare_policy


def steps(sim, seconds, vx):
    sim.set_command(vx=vx)
    log = []
    for _ in range(round(seconds / sim.control_dt)):
        action = sim.session.run([sim.output_name], {sim.input_name: sim.observation()})[0]
        sim.apply_action(action)
        sim.physics_step()
        log.append((sim.state()["vx_m_s"], sim.state()["upright_cos"], *sim.last_action))
    return np.array(log)


OUT.mkdir(parents=True, exist_ok=True)
sim = WalkingSimulation(TOPIC / "microduck-playground-stilts", prepare_policy())
rows = []
for start in ("standing", "walking"):
    for vx in (0.05, 0.10, 0.15, 0.175, 0.20, 0.225, 0.25, 0.275, 0.30):
        sim.reset()
        steps(sim, 1, 0)
        if start == "walking":
            steps(sim, 4, 0.30)
        log = steps(sim, 6, vx)[-200:]  # 只统计最后 4 秒
        rows.append({"start": start, "command_vx": vx, "mean_vx": round(log[:, 0].mean(), 4),
                     "action_std": round(log[:, 2:].std(axis=0).mean(), 4),
                     "min_upright": round(log[:, 1].min(), 3)})
        print(rows[-1])
with open(OUT / "speed_sweep.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
