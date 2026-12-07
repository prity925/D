"""成本幂次检验：形状参数是否由成本对变异率的二次依赖产生。

把拔雷成本中的指数从 1 扫到 3，固定其余参数，比较 Weibull 形状参数与平均失效时间。
若 k 随指数单调上升，"二次依赖产生老化"这一解释得到支持。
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
    exponent, seed, steps, h1 = task
    env = replace(EnvironmentConfig(), initial_state_rate_b1=0.03, infection_step_h1=h1)
    agent = replace(AgentConfig(), cost_exponent=exponent)
    sim = SimulationConfig(seed=seed, max_action_steps=steps, snapshot_interval=0, record_history=False)
    r = run_simulation(environment_config=env, agent_config=agent,
                       coupling_config=CouplingConfig(), simulation_config=sim,
                       capture_snapshots=False)
    first = r["summary"].get("first_disable_step")
    return exponent, seed, steps if first is None else int(first), 0 if first is not None else 1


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
    while k <= 3.5:
        v = L(k)
        if best is None or v > best[0]:
            best = (v, k)
        k += 0.005
    return best[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exponents", default="1,1.5,2,2.5,3")
    ap.add_argument("--seeds", type=int, default=80)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--h1", type=float, default=0.015)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="exponent.csv")
    args = ap.parse_args()

    exps = [float(x) for x in args.exponents.split(",")]
    tasks = [(e, s, args.steps, args.h1) for e in exps for s in range(7, 7 + args.seeds)]
    print(f"total runs {len(tasks)}", flush=True)

    rows = []
    with Pool(processes=args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            rows.append(r)
            if i % 50 == 0:
                print(f"  {i}/{len(tasks)}", flush=True)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cost_exponent", "seed", "ttf_or_budget", "censored"])
        for r in sorted(rows):
            w.writerow(r)

    print(f"{'exp':>5} {'n':>4} {'cens':>5} {'mean_ttf':>9} {'k':>6}")
    for e in exps:
        g = [r for r in rows if r[0] == e]
        t = [r[2] for r in g]
        c = [r[3] for r in g]
        done = [r[2] for r in g if r[3] == 0]
        print(f"{e:>5} {len(g):>4} {sum(c):>5} {sum(done)/max(1,len(done)):>9.0f} {weibull_k(t,c):>6.3f}")
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
