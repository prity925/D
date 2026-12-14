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
    sim = SimulationConfig(seed=seed, max_action_steps=4000, snapshot_interval=0, record_history=False)
    r = run_simulation(environment_config=env, agent_config=AgentConfig(), coupling_config=CouplingConfig(),
                       simulation_config=sim, capture_snapshots=False)
    s = r["summary"]
    return (seed, s.get("first_disable_step"), s["final_actual_mutation"],
            s.get("heat_conduction_total", 0), s.get("heat_defuse_total", 0),
            s.get("conduction_active_ticks", 0), s["executed_steps"])

for c1 in (1.5, 0.3):
    print(f"=== c1 = {c1} ===")
    print(f"{'seed':>4} {'首失能':>7} {'末b3':>7} {'传染加热':>9} {'误拔加热':>9} {'传染活跃步':>10}")
    for seed in range(7, 13):
        seed_, dis, b3, hc, hd, act, steps = run(seed, c1)
        print(f"{seed_:>4} {str(dis):>7} {b3:>7.3f} {hc:>9} {hd:>9} {act:>10}")
