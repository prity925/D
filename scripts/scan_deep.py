"""进阶实验：让传染机制全程参与的配置下的失效统计。

配置取 b1 = 0.10、h1 = 0.004、c1 = 0.10、c2 = 0.3，失能阈值扫若干档。
只在阈值足够高时系统才能活过千步，传染也才能全程参与。
输出每个阈值下的失效时间分布、形状参数与传染激活比例。
"""
from __future__ import annotations

import argparse
import csv
import math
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
    thr, seed, b1, h1, c1, c2, steps = task
    env = replace(EnvironmentConfig(), initial_state_rate_b1=b1, infection_step_h1=h1,
                  infection_trigger_c1=c1, infection_center_c2=c2)
    agent = replace(AgentConfig(), ability_threshold_ratio=thr)
    sim = SimulationConfig(seed=seed, max_action_steps=steps, snapshot_interval=0, record_history=False)
    r = run_simulation(environment_config=env, agent_config=agent,
                       coupling_config=CouplingConfig(), simulation_config=sim,
                       capture_snapshots=False)
    s = r["summary"]
    first = s.get("first_disable_step")
    ticks = s.get("executed_steps", steps) or 1
    fire = s.get("conduction_active_ticks", 0) / ticks
    return (thr, seed, steps if first is None else int(first), 0 if first is not None else 1, fire, s["final_actual_mutation"])


def weibull_k(t, c):
    nu = sum(1 for x in c if not x)
    if nu < 5:
        return float("nan")

    def L(k):
        s = sum(x ** k for x in t)
        l = (s / nu) ** (1 / k)
        v = 0.0
        for x, cc in zip(t, c):
            if not cc:
                v += math.log(k) - k * math.log(l) + (k - 1) * math.log(x)
            v -= (x / l) ** k
        return v

    best = None
    k = 0.3
    while k <= 4.0:
        v = L(k)
        if best is None or v > best[0]:
            best = (v, k)
        k += 0.01
    return best[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--thresholds", default="0.08,0.12,0.20")
    ap.add_argument("--b1", type=float, default=0.10)
    ap.add_argument("--h1", type=float, default=0.004)
    ap.add_argument("--c1", type=float, default=0.10)
    ap.add_argument("--c2", type=float, default=0.3)
    ap.add_argument("--seeds", type=int, default=80)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="deep.csv")
    args = ap.parse_args()

    thrs = [float(x) for x in args.thresholds.split(",")]
    tasks = [(t, s, args.b1, args.h1, args.c1, args.c2, args.steps) for t in thrs for s in range(7, 7 + args.seeds)]
    print(f"total runs {len(tasks)}", flush=True)

    rows = []
    with Pool(processes=args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            rows.append(r)
            if i % 40 == 0:
                print(f"  {i}/{len(tasks)}", flush=True)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["threshold", "seed", "ttf_or_budget", "censored", "conduction_frac", "final_b3"])
        for r in sorted(rows):
            w.writerow([r[0], r[1], r[2], r[3], f"{r[4]:.3f}", f"{r[5]:.4f}"])

    print(f"{'thr':>5} {'n':>4} {'cens':>5} {'fire%':>6} {'mean_ttf':>9} {'k':>6} {'b3':>7}")
    for t in thrs:
        g = [r for r in rows if abs(r[0] - t) < 1e-12]
        tt = [r[2] for r in g]
        cc = [r[3] for r in g]
        done = [x for x, c in zip(tt, cc) if not c]
        fire = sum(r[4] for r in g) / len(g)
        b3 = sum(r[5] for r in g) / len(g)
        print(f"{t:>5} {len(g):>4} {sum(cc):>5} {100*fire:>5.1f}% {sum(done)/max(1,len(done)):>9.0f} {weibull_k(tt,cc):>6.3f} {b3:>7.3f}")
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
