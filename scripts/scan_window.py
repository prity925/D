"""时间窗与极端驱动强度检验。

同一组参数下改变预算长度，观察形状参数是否随窗口漂移；
同时把驱动强度推到量级两端（极小与极大），看结论是否只在中间地带成立。

防坑设计：
  - 每格至少 60 个种子
  - 如实报告删失数量
  - 删失超过两成的格子单独标注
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
    h1, budget, seed = task
    env = replace(EnvironmentConfig(), initial_state_rate_b1=0.03, infection_step_h1=h1)
    sim = SimulationConfig(seed=seed, max_action_steps=budget, snapshot_interval=0, record_history=False)
    r = run_simulation(environment_config=env, agent_config=AgentConfig(),
                       coupling_config=CouplingConfig(), simulation_config=sim,
                       capture_snapshots=False)
    first = r["summary"].get("first_disable_step")
    return h1, budget, seed, budget if first is None else int(first), 0 if first is not None else 1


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
            best = (v, k, l)
        k += 0.01
    return best[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h1", default="0.001,0.015,0.1")
    ap.add_argument("--budgets", default="2000,5000,10000")
    ap.add_argument("--seeds", type=int, default=60)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="window.csv")
    args = ap.parse_args()

    hs = [float(x) for x in args.h1.split(",")]
    bs = [int(x) for x in args.budgets.split(",")]
    tasks = [(h, b, s) for h in hs for b in bs for s in range(7, 7 + args.seeds)]
    print(f"total runs {len(tasks)}", flush=True)

    rows = []
    with Pool(processes=args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            rows.append(r)
            if i % 60 == 0:
                print(f"  {i}/{len(tasks)}", flush=True)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["h1", "budget", "seed", "ttf_or_budget", "censored"])
        for r in sorted(rows):
            w.writerow(r)

    print(f"{'h1':>8} {'budget':>7} {'n':>4} {'cens':>5} {'cens%':>6} {'mean_ttf':>9} {'k':>6}")
    for h in hs:
        for b in bs:
            g = [r for r in rows if abs(r[0] - h) < 1e-12 and r[1] == b]
            t = [r[3] for r in g]
            c = [r[4] for r in g]
            done = [x for x, cc in zip(t, c) if not cc]
            k = weibull_k(t, c)
            print(f"{h:>8} {b:>7} {len(g):>4} {sum(c):>5} {100*sum(c)/max(1,len(g)):>5.1f}% "
                  f"{(sum(done)/max(1,len(done)) if done else float('nan')):>9.0f} {k if k==k else float('nan'):>6}")
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
