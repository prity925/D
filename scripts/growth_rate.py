"""测量双机制下 b3 的增长率对 h1 的响应：r(h1) ~ h1^eta。"""
from __future__ import annotations
import argparse, csv, os, sys
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simulation.config import AgentConfig, CouplingConfig, EnvironmentConfig, SimulationConfig
from simulation.engine import run_simulation

def run_one(task):
    h1, seed, steps = task
    env = replace(EnvironmentConfig(), initial_state_rate_b1=0.03,
                  infection_step_h1=h1, infection_trigger_c1=2.0, infection_center_c2=0.1)
    sim = SimulationConfig(seed=seed, max_action_steps=steps, snapshot_interval=0, record_history=False)
    r = run_simulation(environment_config=env, agent_config=AgentConfig(), coupling_config=CouplingConfig(),
                       simulation_config=sim, capture_snapshots=False)
    s = r["summary"]
    b3 = float(s["final_actual_mutation"])
    a1 = float(s["a1"])
    return (h1, seed, b3, a1, s["executed_steps"])

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h1", default="0.008,0.010,0.012,0.015,0.018,0.022,0.026,0.032,0.040")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="growth.csv")
    a = ap.parse_args()
    hs = [float(x) for x in a.h1.split(",")]
    tasks = [(h, s, a.steps) for h in hs for s in range(7, 7 + a.seeds)]
    rows = []
    with Pool(processes=a.workers) as pool:
        rows = list(pool.imap_unordered(run_one, tasks))
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["h1","seed","final_b3","a1","steps"])
        for r in sorted(rows): w.writerow(r)
    pts = []
    for h in hs:
        g = [r for r in rows if r[0] == h]
        rate = np.mean([(r[2]-r[3])/max(1,r[4]) for r in g])
        pts.append((np.log(h), np.log(max(rate,1e-9)), rate))
        print(f"h1={h:.3f}  mean_rate={rate:.4e}")
    x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts])
    eta = np.polyfit(x, y, 1)[0]
    print(f"增长率指数 eta = {eta:.3f}")
    print(f"written {a.out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
