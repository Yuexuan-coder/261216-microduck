"""Task 2 补充：对照组、更小的侧向推力、不同推力时刻，并录两段对比视频。"""
import csv

import numpy as np

import run_task2 as t
from run_task1 import TOPIC, WalkingSimulation, prepare_policy

sim = WalkingSimulation(TOPIC / "microduck-playground-stilts", prepare_policy())
W = float(sim.model.body_subtreemass[sim.trunk] * 9.81)
rows = []


def walking_trial(direction, k, delay):
    """与 run_task2.trial 相同，但行走时间为 3 s + delay，用来改变推力落在步态中的时刻。"""
    sim.reset()
    def run(seconds, force=(0.0, 0.0)):
        sim.data.xfrc_applied[sim.trunk, :2] = force
        log = []
        for _ in range(round(seconds / sim.control_dt)):
            t.control_step(sim); log.append(sim.state())
        return log
    run(1); sim.set_command(vx=0.30); run(3 + delay)
    after = run(t.PUSH_SECONDS, np.asarray(t.DIRECTIONS[direction], float) * k * W) + run(4)
    sim.data.xfrc_applied[:] = 0
    up = [s["upright_cos"] for s in after]
    return min(up) < 0.5 or min(s["height_m"] for s in after) < 0.07, float(np.degrees(np.arccos(np.clip(min(up), -1, 1))))


for direction in ("left", "right", "front", "back"):
    for k in (0.0, 0.05, 0.1, 0.15, 0.25, 0.5):
        falls, tilts = zip(*(walking_trial(direction, k, d) for d in np.arange(0, 0.4, 0.04)))
        rows.append({"direction": direction, "force_bw": k, "falls_of_10": sum(falls), "max_tilt_deg": round(max(tilts), 1)})
        print(rows[-1])
with open(t.OUT / "walking_push_timing.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys()); w.writeheader(); w.writerows(rows)
for name, k in (("standing_left_1.0bw_recover", 1.0), ("standing_left_1.5bw_fall", 1.5)):
    print(name, t.trial(sim, 0.0, "left", k * W, video=t.OUT / f"{name}.mp4"))
sim.close()
