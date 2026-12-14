"""改完传染机制后的小规模体检：传染触发情况、b3 轨迹、首次失能步。"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataclasses import replace
import numpy as np
from simulation.config import AgentConfig, CouplingConfig, EnvironmentConfig, SimulationConfig
from simulation.engine import run_simulation

def run(seed, c1):
    env = replace(EnvironmentConfig(), initial_state_rate_b1=0.03, infection_trigger_c1=c1)
    sim = SimulationConfig(seed=seed, max_action_steps=8000, snapshot_interval=0, record_history=False)
    r = run_simulation(environment_config=env, agent_config=AgentConfig(), coupling_config=CouplingConfig(),
                       simulation_config=sim, capture_snapshots=False)
    s = r["summary"]
    b3=float(s["final_actual_mutation"]); b4=float(s["final_estimated_mutation"])
    return (seed, s.get("first_disable_step"), b3, s.get("heat_conduction_total", 0),
            s.get("heat_defuse_total", 0), s.get("conduction_active_ticks", 0), s["executed_steps"],
            round(s.get("corr_heat_reveal", 0.0),3), round(s.get("spatial_cv_mean", 0.0),3), round(b4/b3 if b3 else 0,2))

for c1 in (2.0, 10.0):
    print(f"=== c1 = {c1} ===")
    print(f"{'seed':>4} {'首失能':>7} {'末b3':>7} {'传染加热':>9} {'误拔加热':>9} {'传染活跃步':>10} {'热-翻相关':>9} {'空间CV':>7} {'b4/b3':>7}")
    for seed in range(7, 13):
        seed_, dis, b3, hc, hd, act, steps, corr, cv, ratio = run(seed, c1)
        print(f"{seed_:>4} {str(dis):>7} {b3:>7.3f} {hc:>9} {hd:>9} {act:>10} {corr:>9} {cv:>7.3f} {ratio:>7.2f}")
