"""进阶实验：让传染机制真正生效需要什么参数。

扫描触发阈值 c1 与选择概率 c2，记录：
  - 传染激活的 tick 比例（多少步里满足触发条件）
  - 全局变异率的最终值，以及它是否仍单调
  - 首次失能步与失能概率
目的是找出"所有机制都能触发"的参数区域，并看清代价。
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from dataclasses import replace
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from simulation.config import (  # noqa: E402
    AgentConfig,
    CouplingConfig,
    EnvironmentConfig,
    SimulationConfig,
)
from simulation.engine import run_simulation  # noqa: E402


def run_one(task):
    c1, c2, seed, steps = task
    env = replace(EnvironmentConfig(), initial_state_rate_b1=0.03, infection_step_h1=0.015,
                  infection_trigger_c1=c1, infection_center_c2=c2)
    sim = SimulationConfig(seed=seed, max_action_steps=steps, snapshot_interval=0, record_history=False)
    r = run_simulation(environment_config=env, agent_config=AgentConfig(),
                       coupling_config=CouplingConfig(), simulation_config=sim,
                       capture_snapshots=False)
    s = r["summary"]
    first = s.get("first_disable_step")
    ticks = s.get("executed_steps", steps) or 1
    return (c1, c2, seed, ticks, s.get("conduction_active_ticks", 0),
            s["final_actual_mutation"], -1 if first is None else int(first))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c1", default="0.15,0.2,0.3,0.4,0.6,1.0")
    ap.add_argument("--c2", default="0.05,0.1,0.2,0.4")
    ap.add_argument("--seeds", type=int, default=25)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="conduction.csv")
    args = ap.parse_args()

    c1s = [float(x) for x in args.c1.split(",")]
    c2s = [float(x) for x in args.c2.split(",")]
    tasks = [(a, b, s, args.steps) for a in c1s for b in c2s for s in range(7, 7 + args.seeds)]
    print(f"total runs {len(tasks)}", flush=True)

    rows = []
    with Pool(processes=args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(run_one, tasks), 1):
            rows.append(row)
            if i % 100 == 0:
                print(f"  {i}/{len(tasks)}", flush=True)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["c1", "c2", "seed", "ticks", "conduction_ticks", "final_b3", "first_disable"])
        for r in sorted(rows):
            w.writerow(r)

    print(f"{'c1':>5} {'c2':>5} {'fire_frac':>9} {'mean_b3':>8} {'fail_frac':>9} {'mean_ttf':>8}")
    for a in c1s:
        for b in c2s:
            g = [r for r in rows if r[0] == a and r[1] == b]
            frac = sum(r[4] for r in g) / max(1, sum(r[3] for r in g))
            b3 = sum(r[5] for r in g) / len(g)
            fails = [r[6] for r in g if r[6] >= 0]
            print(f"{a:>5} {b:>5} {frac:>9.3f} {b3:>8.3f} {len(fails)/len(g):>9.2f} {sum(fails)/max(1,len(fails)):>8.0f}")
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
