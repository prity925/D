"""诊断开局即失能的种子：看初始 b3/b4/d1 以及第一笔探测估计。"""
from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dataclasses import replace
import numpy as np
from simulation.config import AgentConfig, CouplingConfig, EnvironmentConfig, SimulationConfig
from simulation.engine import run_simulation

for seed in (10, 12, 20, 7, 8):
    env_cfg = replace(EnvironmentConfig(), initial_state_rate_b1=0.03, infection_trigger_c1=2.0)
    sim = SimulationConfig(seed=seed, max_action_steps=60, snapshot_interval=0, record_history=False)
    env_holder = {}
    r = run_simulation(environment_config=env_cfg, agent_config=AgentConfig(), coupling_config=CouplingConfig(),
                       simulation_config=sim, capture_snapshots=False)
    s = r["summary"]
    print(f"seed {seed}: 首失能={s.get('first_disable_step')} 末b3={s['final_actual_mutation']:.4f} "
          f"末b4={s['final_estimated_mutation']:.4f} a1={s['a1']:.4f} a2={s['a2']:.4f} 执行步={s['executed_steps']}")
