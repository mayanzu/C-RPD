"""Configuration dataclasses calibrated for WPT-MEC, 3GPP InF, and ACI."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PhysicalConfig:
    """Physical and hardware-calibrated parameters for multi-cell WPT-MEC.

    Baseline radio/compute parameters match the WCL study, extended with static
    MCU power, discrete DVFS levels, P2110B sensitivity threshold, and dynamic
    pre-charge limits.
    """

    max_bits: float = 6000.0
    min_task_fraction: float = 0.25
    device_hz: float = 1.5e9
    server_hz: float = 8.0e9
    server_cores: int = 4
    deadline_s: float = 0.002
    frame_s: float = 0.010
    cycles_per_bit: float = 737.5
    bandwidth_hz: float = 1.0e6
    capacitance: float = 1e-28
    harvest_efficiency: float = 1.0
    channel_gain: float = 1.698e-5
    ul_path_loss_exponent: float = 3.0
    noise_dbm: float = -107.0

    # Downlink WPT (915 MHz, Powercast P2110B + Boshkovska nonlinear rectifier)
    bs_power_w: float = 2.0
    tx_power_min_w: float = 0.01
    tx_power_max_w: float = 0.04
    path_loss_exponent: float = 2.0
    antenna_gain: float = 2.692e-3
    eh_max_w: float = 0.0024
    eh_a: float = 750.0
    eh_b_w: float = 0.0015
    p2110b_sensitivity_dbm: float = -12.0
    enforce_rx_sensitivity: bool = True
    charge_window_s: float = 0.0005
    precharge_max_s: float = 0.02

    # Battery and uncertainty
    battery_max_j: float = 0.003
    battery_initial_min_j: float = 10e-6
    battery_initial_max_j: float = 150e-6
    battery_estimation_error_j: float = 5e-6

    # Extended hardware & multi-user realism
    static_power_w: float = 0.0
    discrete_dvfs_hz: tuple[float, ...] | None = None
    max_concurrent_users: int = 4
    cell_spacing_m: float = 12.0
    coverage_radius_m: float = 9.0

    @property
    def noise_w(self) -> float:
        return 10.0 ** ((self.noise_dbm - 30.0) / 10.0)

    @property
    def edge_j_per_bit(self) -> float:
        core_hz = self.server_hz / self.server_cores
        return self.capacitance * self.cycles_per_bit * core_hz**2

    @property
    def p2110b_sensitivity_w(self) -> float:
        return 10.0 ** ((self.p2110b_sensitivity_dbm - 30.0) / 10.0)


@dataclass(frozen=True)
class ChannelConfig:
    """3GPP TR 38.901 Indoor Factory (InF) and temporal correlation configuration."""

    model: str = "3gpp_inf_sl"  # power_law | 3gpp_inf_sl | 3gpp_inf_dl | 3gpp_inf_sh | 3gpp_inf_dh
    carrier_ul_ghz: float = 5.8
    carrier_dl_ghz: float = 0.915
    bs_height_m: float = 3.0
    ue_height_m: float = 1.5
    clutter_density: float = 0.4
    clutter_size_m: float = 2.0
    ar1_rho: float = 0.85
    rayleigh_fading: bool = True
    shadow_fading: bool = True


@dataclass(frozen=True)
class ACIConfig:
    """Dual-Channel Adaptive Conformal Inference (ACI) hyperparameters."""

    alpha_battery: float = 0.01
    alpha_rate: float = 0.01
    gamma_battery: float = 0.05
    gamma_rate: float = 0.05
    window: int = 200
    init_battery_margin_j: float = 5e-6
    init_rate_margin_frac: float = 0.10
    min_history: int = 5
    safety_inflation: float = 1.0
    decay: float = 0.96
    expert_gammas: tuple[float, ...] = (0.002, 0.005, 0.01, 0.02, 0.05)
    eta_mix: float = 4.0
    sigma_share: float = 0.05
    single_gamma: bool = False
    use_rate_channel: bool = True
    battery_domain_cap_j: float = 35e-6
    rate_domain_cap: float = 0.60
    ocv_noise_buffer_j: float = 0.0
    randomized_selection: bool = False
    lag_adaptive_ocv: bool = False
    lag_burst_coeff: float = 1.2
    lag_noise_coeff: float = 1.5


@dataclass(frozen=True)
class SimConfig:
    """Episode simulation configuration."""

    cells: int = 9
    users: int = 90
    slots: int = 200
    arrival_rate: float = 0.08
    arrival_source: str = "poisson"  # poisson | bursty_synthetic | alibaba_csv
    topology_source: str = "grid"  # grid | eua_csv | shanghai_csv
    workload_mode: str = "bit_divisible"  # bit_divisible | split_inference
    split_model: str = "mobilenetv3_small"  # mobilenetv3_small | mobilenetv3_large
    drift_mode: str = "stationary"  # stationary | step | sinusoidal
    battery_error_model: str = "uniform"  # uniform | truncated_normal
    rate_error_bound: float = 0.05
    cochannel_interference: bool = True
    reuse_overlap: float = 0.2
    feedback_delay_slots: int = 0
    rate_feedback_delay_slots: int = 0
    feedback_noise_std_j: float = 0.0
    trace_split: str = "all"  # all | train | val | test
    seed: int = 42
