"""探测偏好 i 的扫描：i 控制探测器是聚焦已标记的危险区，还是向外探索。

观察三件事：最终估计与真值的比值（b4/b3）、首次失能步、以及失效时间的形状参数。
默认配置下其余参数不动。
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
    i_val, seed, steps, h1 = task
    env = replace(EnvironmentConfig(), initial_state_rate_b1=0.03, infection_step_h1=h1)
    agent = replace(AgentConfig(), flag_probe_probability_i=i_val)
    sim = SimulationConfig(seed=seed, max_action_steps=steps, snapshot_interval=0, record_history=False)
    r = run_simulation(environment_config=env, agent_config=agent,
                       coupling_config=CouplingConfig(), simulation_config=sim,
                       capture_snapshots=False)
    s = r["summary"]
    first = s.get("first_disable_step")
    b3 = float(s["final_actual_mutation"])
    b4 = float(s["final_estimated_mutation"])
    return (i_val, seed, steps if first is None else int(first), 0 if first is not None else 1,
            b3, b4, b4 / b3 if b3 > 0 else float("nan"))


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
    ap.add_argument("--i", default="0,0.1,0.3,0.5,0.7,0.9,1.0")
    ap.add_argument("--seeds", type=int, default=60)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--h1", type=float, default=0.015)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="i_scan.csv")
    args = ap.parse_args()

    ivs = [float(x) for x in args.i.split(",")]
    tasks = [(iv, s, args.steps, args.h1) for iv in ivs for s in range(7, 7 + args.seeds)]
    print(f"total runs {len(tasks)}", flush=True)

    rows = []
    with Pool(processes=args.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            rows.append(r)
            if i % 40 == 0:
                print(f"  {i}/{len(tasks)}", flush=True)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["i", "seed", "ttf_or_budget", "censored", "final_b3", "final_b4", "b4_over_b3"])
        for r in sorted(rows):
            w.writerow([r[0], r[1], r[2], r[3], f"{r[4]:.4f}", f"{r[5]:.4f}", f"{r[6]:.3f}"])

    print(f"{'i':>5} {'n':>4} {'cens':>5} {'mean_ttf':>9} {'b4/b3':>7} {'k':>6}")
    for iv in ivs:
        g = [r for r in rows if abs(r[0] - iv) < 1e-12]
        t = [r[2] for r in g]
        c = [r[3] for r in g]
        done = [x for x, cc in zip(t, c) if not cc]
        ratio = sum(r[6] for r in g) / len(g)
        print(f"{iv:>5} {len(g):>4} {sum(c):>5} {sum(done)/max(1,len(done)):>9.0f} {ratio:>7.2f} {weibull_k(t,c):>6.3f}")
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
