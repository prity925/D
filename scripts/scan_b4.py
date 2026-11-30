"""探测精度扫描：不同的探测器间隔 d2 下，B 的变异率估计 b4 有多准。

用法：
    python scripts/scan_b4.py --d2 3,5,10,20 --seeds 30 --steps 2000 --workers 4 --out b4.csv

输出每行的 b3 与 b4 是运行结束时的全局真值与估计值；跨种子统计 b4 的离散度即估计方差。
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


def run_one(task: tuple[int, int, int]) -> tuple[int, int, float, float, float]:
    d2, seed, steps = task
    env = replace(EnvironmentConfig(), initial_state_rate_b1=0.03, infection_step_h1=0.015)
    agent = replace(AgentConfig(), probe_interval_d2=d2)
    sim = SimulationConfig(seed=seed, max_action_steps=steps, snapshot_interval=0, record_history=False)
    result = run_simulation(
        environment_config=env,
        agent_config=agent,
        coupling_config=CouplingConfig(),
        simulation_config=sim,
        capture_snapshots=False,
    )
    summary = result["summary"]
    return d2, seed, float(summary["final_actual_mutation"]), float(summary["final_estimated_mutation"]), float(summary["executed_steps"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--d2", default="3,5,10,20")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--start-seed", type=int, default=7)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="b4.csv")
    args = ap.parse_args()

    d2_values = [int(x) for x in args.d2.split(",") if x.strip()]
    tasks = [(d2, seed, args.steps) for d2 in d2_values for seed in range(args.start_seed, args.start_seed + args.seeds)]
    print(f"total runs: {len(tasks)}  workers: {args.workers}", flush=True)

    rows = []
    with Pool(processes=args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(run_one, tasks), 1):
            rows.append(row)
            if i % 20 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}", flush=True)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["d2", "seed", "b3", "b4", "steps"])
        for row in sorted(rows):
            w.writerow(row)
    print(f"written {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
