"""失效时间扫描：给定若干 h1，每个跑若干种子，输出首次失能步数。

用法：
    python scripts/scan_ttf.py --h1 0.015,0.018,0.022 --seeds 200 --steps 3500 --workers 4 --out ttf.csv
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
    h1, seed, steps, b1, c1, c2, thr = task
    env = replace(EnvironmentConfig(), initial_state_rate_b1=b1, infection_step_h1=h1,
                  infection_trigger_c1=c1, infection_center_c2=c2)
    sim = SimulationConfig(seed=seed, max_action_steps=steps, snapshot_interval=0, record_history=False)
    result = run_simulation(
        environment_config=env,
        agent_config=replace(AgentConfig(), ability_threshold_ratio=thr),
        coupling_config=CouplingConfig(),
        simulation_config=sim,
        capture_snapshots=False,
    )
    first = result["summary"].get("first_disable_step")
    if first is None:
        return h1, seed, steps, 1
    return h1, seed, int(first), 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h1", default="0.015,0.018,0.022")
    ap.add_argument("--b1", type=float, default=0.03)
    ap.add_argument("--c1", type=float, default=2.0)
    ap.add_argument("--c2", type=float, default=0.1)
    ap.add_argument("--threshold", type=float, default=0.025)
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--start-seed", type=int, default=7)
    ap.add_argument("--steps", type=int, default=3500)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", default="ttf.csv")
    args = ap.parse_args()

    h1_values = [float(x) for x in args.h1.split(",") if x.strip()]
    tasks = [(h1, seed, args.steps, args.b1, args.c1, args.c2, args.threshold) for h1 in h1_values for seed in range(args.start_seed, args.start_seed + args.seeds)]
    print(f"total runs: {len(tasks)}  workers: {args.workers}", flush=True)

    rows = []
    with Pool(processes=args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(run_one, tasks), 1):
            rows.append(row)
            if i % 20 == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)}", flush=True)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["h1", "seed", "ttf_or_budget", "censored"])
        for row in sorted(rows):
            w.writerow(row)
    print(f"written {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
