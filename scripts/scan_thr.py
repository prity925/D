"""阈值系数扫描：比较 ability_threshold_ratio 取 0.02/0.025/0.03 时的死样本与形状参数。"""
from __future__ import annotations
import argparse, csv, os, sys
from dataclasses import replace
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from simulation.config import AgentConfig, CouplingConfig, EnvironmentConfig, SimulationConfig
from simulation.engine import run_simulation

def run_one(task):
    ratio, seed, steps = task
    env = replace(EnvironmentConfig(), initial_state_rate_b1=0.03,
                  infection_trigger_c1=2.0, infection_center_c2=0.1)
    agent = replace(AgentConfig(), ability_threshold_ratio=ratio)
    sim = SimulationConfig(seed=seed, max_action_steps=steps, snapshot_interval=0, record_history=False)
    r = run_simulation(environment_config=env, agent_config=agent, coupling_config=CouplingConfig(),
                       simulation_config=sim, capture_snapshots=False)
    s = r["summary"]
    dis = s.get("first_disable_step")
    return (ratio, seed, steps if dis is None else int(dis), 0 if dis is not None else 1,
            s["final_actual_mutation"], s.get("conduction_active_ticks", 0),
            s.get("heat_conduction_total", 0), s.get("heat_defuse_total", 0))

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratios", default="0.02,0.025,0.03")
    ap.add_argument("--seeds", type=int, default=25)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="thr_scan.csv")
    a = ap.parse_args()
    ratios = [float(x) for x in a.ratios.split(",")]
    tasks = [(r, s, a.steps) for r in ratios for s in range(7, 7 + a.seeds)]
    print(f"total {len(tasks)}", flush=True)
    rows = []
    with Pool(processes=a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            rows.append(r)
            if i % 25 == 0: print(f"  {i}/{len(tasks)}", flush=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["ratio","seed","ttf","censored","final_b3","active_ticks","heat_cond","heat_defuse"])
        for r in sorted(rows): w.writerow(r)
    import numpy as np
    def kfit(t):
        nu = len(t); best = None
        for k in np.arange(0.3, 10.0, 0.01):
            s = sum(x ** k for x in t); l = (s / nu) ** (1.0 / k)
            v = sum(np.log(k) - k * np.log(l) + (k - 1) * np.log(x) - (x / l) ** k for x in t)
            if best is None or v > best[0]: best = (v, k)
        return best[1]
    print(f"{'ratio':>7} {'失效%':>6} {'死样本':>5} {'中位步':>7} {'k(全部)':>8} {'k(剔死)':>8}")
    for ratio in ratios:
        g = [r for r in rows if abs(r[0]-ratio) < 1e-9]
        t = [r[2] for r in g if r[3] == 0]
        dead = [x for x in t if x <= 100]
        clean = [x for x in t if x > 100]
        med = float(np.median(t)) if t else float("nan")
        print(f"{ratio:>7} {100*len(t)/len(g):>6.0f} {len(dead):>5} {med:>7.0f} {kfit(t) if t else 0:>8.2f} {kfit(clean) if len(clean)>5 else 0:>8.2f}")
    print(f"written {a.out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
