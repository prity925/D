"""隔离实验：分离传染的「净增温」与「随机波动」两个效应。

三组：original（0.7 增 / 0.3 减，期望 +0.4h1）、deterministic_up（每次 +0.4h1，无随机）、
zero_mean（0.5 / 0.5，期望 0）。触发频率与作用范围完全一致。
"""
from __future__ import annotations
import argparse, csv, os, sys
from dataclasses import replace
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simulation.config import AgentConfig, CouplingConfig, EnvironmentConfig, SimulationConfig
from simulation.engine import run_simulation

def run_one(task):
    mode, seed, steps, h1 = task
    env = replace(EnvironmentConfig(), initial_state_rate_b1=0.03,
                  infection_step_h1=h1, infection_trigger_c1=2.0, infection_center_c2=0.1,
                  conduction_mode=mode)
    sim = SimulationConfig(seed=seed, max_action_steps=steps, snapshot_interval=0, record_history=False)
    r = run_simulation(environment_config=env, agent_config=AgentConfig(), coupling_config=CouplingConfig(),
                       simulation_config=sim, capture_snapshots=False)
    s = r["summary"]
    dis = s.get("first_disable_step")
    return (mode, seed, steps if dis is None else int(dis), 0 if dis is not None else 1,
            s["final_actual_mutation"], s.get("conduction_active_ticks", 0))

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="original,deterministic_up,zero_mean")
    ap.add_argument("--seeds", type=int, default=130)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--h1", type=float, default=0.015)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="iso.csv")
    a = ap.parse_args()
    modes = [x for x in a.modes.split(",") if x]
    tasks = [(m, s, a.steps, a.h1) for m in modes for s in range(7, 7 + a.seeds)]
    print(f"total {len(tasks)}", flush=True)
    rows = []
    with Pool(processes=a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            rows.append(r)
            if i % 50 == 0: print(f"  {i}/{len(tasks)}", flush=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["mode","seed","ttf","censored","final_b3","active_ticks"])
        for r in sorted(rows): w.writerow(r)
    import numpy as np
    def kfit(t):
        nu=len(t); best=None
        for k in np.arange(0.3, 12.0, 0.01):
            s=sum(x**k for x in t); l=(s/nu)**(1.0/k)
            v=sum(np.log(k)-k*np.log(l)+(k-1)*np.log(x)-(x/l)**k for x in t)
            if best is None or v>best[0]: best=(v,k)
        return best[1]
    print(f"{'mode':>18} {'n':>4} {'删失':>5} {'均值':>7} {'中位':>7} {'k':>6}")
    for m in modes:
        g=[r for r in rows if r[0]==m]
        t=[r[2] for r in g if r[3]==0]
        if not t: continue
        print(f"{m:>18} {len(g):>4} {sum(r[3] for r in g):>5} {np.mean(t):>7.0f} {np.median(t):>7.0f} {kfit(t):>6.2f}")
    print(f"written {a.out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
