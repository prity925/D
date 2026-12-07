"""双机制下的两项检验：变异率是否仍单调、估计偏差比是否改变。

针对 c1 降低后传染生效的情形，逐次运行记录：
  - 变异率出现回落的次数与最大回落幅度（单调性的直接证据）
  - 最终变异率与最终估计值的比值（偏差结构）
  - 首次失能步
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
    h1, seed, steps, c1, c2 = task
    env = replace(EnvironmentConfig(), initial_state_rate_b1=0.03, infection_step_h1=h1,
                  infection_trigger_c1=c1, infection_center_c2=c2)
    sim = SimulationConfig(seed=seed, max_action_steps=steps, snapshot_interval=0, record_history=False)
    r = run_simulation(environment_config=env, agent_config=AgentConfig(),
                       coupling_config=CouplingConfig(), simulation_config=sim,
                       capture_snapshots=False)
    s = r["summary"]
    b3 = float(s["final_actual_mutation"])
    b4 = float(s["final_estimated_mutation"])
    first = s.get("first_disable_step")
    return (h1, seed, s.get("executed_steps", steps), b3, b4, b4 / b3 if b3 > 0 else float("nan"),
            s.get("monotone_violations", 0), s.get("max_drop_b3", 0.0),
            s.get("conduction_active_ticks", 0), -1 if first is None else int(first))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h1", default="0.010,0.015,0.022,0.032,0.040")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--c1", type=float, default=0.3)
    ap.add_argument("--c2", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="dual_checks.csv")
    args = ap.parse_args()

    hs = [float(x) for x in args.h1.split(",")]
    tasks = [(h, s, args.steps, args.c1, args.c2) for h in hs for s in range(7, 7 + args.seeds)]
    print(f"total runs {len(tasks)} (c1={args.c1}, c2={args.c2})", flush=True)

    rows = []
    with Pool(processes=args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            rows.append(r)
            if i % 30 == 0:
                print(f"  {i}/{len(tasks)}", flush=True)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["h1", "seed", "steps", "b3", "b4", "ratio", "violations", "max_drop", "conduction_ticks", "first_disable"])
        for r in sorted(rows):
            w.writerow([r[0], r[1], r[2], f"{r[3]:.4f}", f"{r[4]:.4f}", f"{r[5]:.3f}", r[6], f"{r[7]:.5f}", r[8], r[9]])

    print(f"{'h1':>7} {'runs':>5} {'with_drop':>10} {'mean_viol':>10} {'max_drop':>9} {'ratio':>7}")
    for h in hs:
        g = [r for r in rows if r[0] == h]
        with_drop = sum(1 for r in g if r[6] > 0)
        mv = sum(r[6] for r in g) / len(g)
        md = max(r[7] for r in g)
        ratio = sum(r[5] for r in g) / len(g)
        print(f"{h:>7} {len(g):>5} {with_drop:>10} {mv:>10.2f} {md:>9.5f} {ratio:>7.2f}")
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
