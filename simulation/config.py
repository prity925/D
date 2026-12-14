"""仿真配置数据类"""
from __future__ import annotations
import math
from dataclasses import dataclass

@dataclass(slots=True)
class EnvironmentConfig:
    rows: int = 20
    cols: int = 20
    initial_state_rate_b1: float = 0.03
    infection_trigger_c1: float = 2.0
    infection_center_c2: float = 0.1
    infection_step_h1: float = 0.015
    conduction_acceleration_beta: float = 0.0  # 传染概率随雷比例的幂次加速；0 表示关闭
    conduction_mode: str = "original"  # original: 0.7增0.3减 | deterministic_up: 每次 +0.4h1 | zero_mean: 0.5增0.5减
    empty_reveal_min_h2: int = 4
    empty_reveal_max_h2: int = 12
    mutation_feedback_rate: float = 0.2
    def __post_init__(self) -> None: pass

@dataclass(slots=True)
class CouplingConfig:
    expected_alpha: float = 0.6
    expected_beta: float = 0.4
    actual_gamma: float = 0.5
    actual_delta: float = 0.5
    theta: float = 0.02
    theta_spread: float = 0.05
    def __post_init__(self) -> None: pass

@dataclass(slots=True)
class AgentConfig:
    cost_exponent: float = 2.0  # 拔雷成本对变异率的幂次（默认二次）
    ability_threshold_ratio: float = 0.03  # 失能阈值占格子总数的比例（0.03 时初始二项波动不再触发假失能）
    probe_interval_d2: int = 10
    probe_duration_d6: int = 15
    flag_probe_probability_i: float = 0.3
    probe_flag_cost_d4: int = 6
    probe_placement_cost_d5: int = 2
    adjudicate_cost_d7: int = 6
    ability_recheck: bool = True
    recovery_delay_d8: int = 50
    terminate_on_success: bool = True
    probe_while_disabled: bool = False
    memory_record_limit: int = 1000
    memory_decay_ratio_c3: float = 0.22
    mine_reveal_cost_d3: int = 5
    compare_radius: int = 2
    layer_penalty_e: float = 0.08
    number_followup_threshold: float = 0.22
    number_followup_probability: float = 0.60
    probe_estimate_window: int = 32
    @property
    def N(self) -> int: return 400
    @property
    def disable_threshold(self) -> float: return self.N * 0.02
    def __post_init__(self) -> None: pass

@dataclass(slots=True)
class SimulationConfig:
    seed: int = 7
    max_action_steps: int = 10000
    record_history: bool = True
    snapshot_interval: int = 100

@dataclass(slots=True)
class ScanConfig:
    b1_start: float = 0.02
    b1_end: float = 0.30
    b1_points: int = 5
    theta_start: float = -0.10
    theta_end: float = 0.10
    theta_points: int = 5
    seed_start: int = 7
    seed_count: int = 3
    max_runs: int = 500
