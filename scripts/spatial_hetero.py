"""传染的空间不均匀性：局部与全局的分歧有多大。

比较两组参数：传染关闭（c1=1.5）与传染开启（c1=0.3、c2=0.2）。
记录变异率的空间变异系数（标准差除以均值）随时间的平均值与终值，
以及最终变异率与估计值的比值。空间越不均匀，只做局部探测的智能体
越难从局部读数推出全局均值，这是一条新的静默来源。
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
    c1, c2, h1, seed, steps = task
    env = replace(EnvironmentConfig(), initial_state_rate_b1=0.03, infection_step_h1=h1,
                  infection_trigger_c1=c1, infection_center_c2=c2)
    sim = SimulationConfig(seed=seed, max_action_steps=steps, snapshot_interval=0, record_history=False)
    r = run_simulation(environment_config=env, agent_config=AgentConfig(),
                       coupling_config=CouplingConfig(), simulation_config=sim,
                       capture_snapshots=False)
    s = r["summary"]
    first = s.get("first_disable_step")
    return (c1, c2, h1, seed, s.get("executed_steps", steps), s["final_actual_mutation"],
            s.get("spatial_cv_mean", 0.0), s.get("spatial_cv_last", 0.0),
            s.get("conduction_active_ticks", 0), -1 if first is None else int(first))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h1", default="0.010,0.015,0.022,0.032")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="spatial.csv")
    args = ap.parse_args()

    hs = [float(x) for x in args.h1.split(",")]
    configs = [(1.5, 0.2, "off"), (0.3, 0.2, "on")]
    tasks = [(c1, c2, h, s, args.steps) for c1, c2, _ in configs for h in hs for s in range(7, 7 + args.seeds)]
    print(f"total runs {len(tasks)}", flush=True)

    rows = []
    with Pool(processes=args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            rows.append(r)
            if i % 40 == 0:
                print(f"  {i}/{len(tasks)}", flush=True)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["c1", "c2", "h1", "seed", "steps", "b3", "cv_mean", "cv_last", "conduction_ticks", "first_disable"])
        for r in sorted(rows):
            w.writerow([r[0], r[1], r[2], r[3], r[4], f"{r[5]:.4f}", f"{r[6]:.4f}", f"{r[7]:.4f}", r[8], r[9]])

    print(f"{'mode':>5} {'h1':>7} {'n':>4} {'cv_mean':>8} {'cv_last':>8} {'b3':>7}")
    for c1, c2, tag in configs:
        for h in hs:
            g = [r for r in rows if r[0] == c1 and abs(r[2] - h) < 1e-12]
            if not g:
                continue
            cv = sum(r[6] for r in g) / len(g)
            cvl = sum(r[7] for r in g) / len(g)
            b3 = sum(r[5] for r in g) / len(g)
            print(f"{tag:>5} {h:>7} {len(g):>4} {cv:>8.3f} {cvl:>8.3f} {b3:>7.3f}")
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
