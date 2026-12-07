"""正反馈强度对失效时间形状参数的影响。

给传染概率加上一个随雷比例相对阈值的幂次加速项：
    p = a2*c2 * (b3 / (a2*c1))**beta
beta=0 时与原始规则完全一致。扫描 beta，观察 Weibull 形状参数与平均失效时间如何变化。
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
    beta, seed, steps, h1 = task
    env = replace(EnvironmentConfig(), initial_state_rate_b1=0.03, infection_step_h1=h1,
                  conduction_acceleration_beta=beta)
    sim = SimulationConfig(seed=seed, max_action_steps=steps, snapshot_interval=0, record_history=False)
    result = run_simulation(environment_config=env, agent_config=AgentConfig(),
                            coupling_config=CouplingConfig(), simulation_config=sim,
                            capture_snapshots=False)
    first = result["summary"].get("first_disable_step")
    return beta, seed, steps if first is None else int(first), 0 if first is not None else 1


def weibull_k(t, c):
    def lam(k):
        s = sum(x ** k for x in t)
        nu = sum(1 for x in c if not x)
        return (s / nu) ** (1 / k)

    def L(k):
        l = lam(k)
        v = 0.0
        for x, cc in zip(t, c):
            if not cc:
                v += math.log(k) - k * math.log(l) + (k - 1) * math.log(x)
            v -= (x / l) ** k
        return v

    best = None
    k = 0.4
    while k <= 3.0:
        v = L(k)
        if best is None or v > best[0]:
            best = (v, k)
        k += 0.005
    return best[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--betas", default="0,1,2,3")
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--h1", type=float, default=0.015)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="accel.csv")
    args = ap.parse_args()

    betas = [float(x) for x in args.betas.split(",") if x.strip()]
    tasks = [(b, s, args.steps, args.h1) for b in betas for s in range(7, 7 + args.seeds)]
    print(f"total runs {len(tasks)}", flush=True)

    rows = []
    with Pool(processes=args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            rows.append(r)
            if i % 50 == 0:
                print(f"  {i}/{len(tasks)}", flush=True)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["beta", "seed", "ttf_or_budget", "censored"])
        for r in sorted(rows):
            w.writerow(r)

    print(f"{'beta':>5} {'n':>4} {'cens':>5} {'mean_ttf':>9} {'k':>6}")
    for b in betas:
        g = [r for r in rows if r[0] == b]
        t = [r[2] for r in g]
        c = [r[3] for r in g]
        done = [r[2] for r in g if r[3] == 0]
        print(f"{b:>5} {len(g):>4} {sum(c):>5} {sum(done)/max(1,len(done)):>9.0f} {weibull_k(t,c):>6.3f}")
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
