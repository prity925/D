"""空间事件记录：雷的分布是否受智能体路径影响。

记录每个格子的加温次数（分误拔与传染两个来源）、被翻开次数、以及拔中雷的事件时刻。
输出：
  - 误拔加温与传染加温的总量
  - 加温空间分布与翻开空间分布的相关系数（正相关意味着"玩家去过的地方更热"）
  - 加温的空间变异系数
  - 雷事件的数量与时间分布
对比传染关闭（c1=1.5）与开启（c1=0.3）两组。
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
    return (c1, h1, seed, s.get("executed_steps", steps),
            s.get("heat_defuse_total", 0), s.get("heat_conduction_total", 0),
            s.get("reveal_total", 0), s.get("mine_events", 0),
            s.get("corr_heat_reveal", 0.0), s.get("heat_spatial_cv", 0.0),
            s.get("conduction_active_ticks", 0), s["final_actual_mutation"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h1", default="0.010,0.015,0.022,0.032")
    ap.add_argument("--seeds", type=int, default=25)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="space_events.csv")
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
        w.writerow(["c1", "h1", "seed", "steps", "heat_defuse", "heat_conduction",
                    "reveal_total", "mine_events", "corr_heat_reveal", "heat_cv",
                    "conduction_ticks", "final_b3"])
        for r in sorted(rows):
            w.writerow(list(r[:4]) + list(r[4:8]) + [f"{r[8]:.3f}", f"{r[9]:.3f}", r[10], f"{r[11]:.4f}"])

    print(f"{'mode':>4} {'h1':>7} {'defuse_heat':>11} {'cond_heat':>10} {'corr':>7} {'heat_cv':>8} {'mines':>6}")
    for c1, _, tag in configs:
        for h in hs:
            g = [r for r in rows if r[0] == c1 and abs(r[1] - h) < 1e-12]
            if not g:
                continue
            n = len(g)
            print(f"{tag:>4} {h:>7} {sum(r[4] for r in g)/n:>11.0f} {sum(r[5] for r in g)/n:>10.0f} "
                  f"{sum(r[8] for r in g)/n:>7.3f} {sum(r[9] for r in g)/n:>8.3f} {sum(r[7] for r in g)/n:>6.0f}")
    print(f"written {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
