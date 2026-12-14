"""扫描传染参数 c1、c2，找出传染参与度合适、失效时间合理的组合。

评价维度：失效比例、首次失能步的中位数、传染加热占比、活跃步占比、开局死样本数。
"""
from __future__ import annotations
import argparse, os, sys
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simulation.config import AgentConfig, CouplingConfig, EnvironmentConfig, SimulationConfig
from simulation.engine import run_simulation

def run_one(task):
    c1, c2, seed, steps = task
    env = replace(EnvironmentConfig(), initial_state_rate_b1=0.03,
                  infection_trigger_c1=c1, infection_center_c2=c2)
    sim = SimulationConfig(seed=seed, max_action_steps=steps, snapshot_interval=0, record_history=False)
    r = run_simulation(environment_config=env, agent_config=AgentConfig(), coupling_config=CouplingConfig(),
                       simulation_config=sim, capture_snapshots=False)
    s = r["summary"]
    dis = s.get("first_disable_step")
    return (c1, c2, seed, steps if dis is None else int(dis), 0 if dis is not None else 1,
            int(s.get("heat_conduction_total", 0)), int(s.get("heat_defuse_total", 0)),
            int(s.get("conduction_active_ticks", 0)), int(s["executed_steps"]))

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c1", default="0.5,1.0,1.5,2.0,3.0")
    ap.add_argument("--c2", default="0.1,0.2,0.3")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="c_scan.csv")
    a = ap.parse_args()
    c1s = [float(x) for x in a.c1.split(",")]
    c2s = [float(x) for x in a.c2.split(",")]
    tasks = [(c1, c2, s, a.steps) for c1 in c1s for c2 in c2s for s in range(7, 7 + a.seeds)]
    print(f"total {len(tasks)}", flush=True)
    rows = []
    with Pool(processes=a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            rows.append(r)
            if i % 50 == 0: print(f"  {i}/{len(tasks)}", flush=True)
    import csv
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["c1","c2","seed","ttf","censored","heat_cond","heat_defuse","active_ticks","steps"])
        for r in sorted(rows): w.writerow(r)
    print(f"{'c1':>5} {'c2':>4} {'失效%':>6} {'中位步':>7} {'传染%':>6} {'活跃%':>6} {'死样本':>5}")
    for c1 in c1s:
        for c2 in c2s:
            g = [r for r in rows if abs(r[0]-c1)<1e-9 and abs(r[1]-c2)<1e-9]
            t = [r[3] for r in g if r[4]==0]
            fail = 100*len(t)/len(g)
            med = float(np.median(t)) if t else float("nan")
            hc = sum(r[5] for r in g); hd = sum(r[6] for r in g)
            ratio = 100*hc/(hc+hd) if hc+hd>0 else 0
            act = 100*sum(r[7] for r in g)/sum(r[8] for r in g)
            dead = sum(1 for r in g if r[3] <= 30)
            print(f"{c1:>5} {c2:>4} {fail:>6.0f} {med:>7.0f} {ratio:>6.1f} {act:>6.1f} {dead:>5}")
    print(f"written {a.out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
