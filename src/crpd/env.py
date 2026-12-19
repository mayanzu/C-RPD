"""Multi-cell, multi-user concurrent WPT-MEC environment with queueing, AoI, and drift."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np

from crpd.channel_3gpp_inf import CorrelatedChannelModel
from crpd.config import ChannelConfig, PhysicalConfig, SimConfig
from crpd.solver import EPS, harvested_energy, uplink_rate
from crpd.traces import get_split_profile, load_arrival_trace, load_topology


@dataclass
class CellDecision:
    """Per-cell dispatch decision returned by any controller."""

    user_ids: np.ndarray
    local_bits: np.ndarray
    remote_bits: np.ndarray
    frequency_hz: np.ndarray
    bandwidth_hz: np.ndarray
    server_hz: np.ndarray
    tx_power_w: np.ndarray
    precharge_s: float = 0.0
    alpha: float = 0.5
    used_battery_margins_j: np.ndarray | None = None
    used_rate_eps: np.ndarray | None = None
    used_bat_expert_margins: np.ndarray | None = None
    used_rate_expert_margins: np.ndarray | None = None
    tx_remote_bits: np.ndarray | None = None
    early_exit_mask: np.ndarray | None = None


@dataclass
class CellObservation:
    """Observable per-cell state exposed to controllers (never leaks true battery/channel)."""

    cell_id: int
    queued_user_ids: np.ndarray
    head_task_bits: np.ndarray
    observed_battery_j: np.ndarray
    observed_channel: np.ndarray
    observed_rate_mbps: np.ndarray
    queue_lengths: np.ndarray
    aoi_slots: np.ndarray
    distances_m: np.ndarray
    interference_est_w: np.ndarray
    dl_channel_est: np.ndarray | None = None
    cross_cell_ul_gains: np.ndarray | None = None
    head_task_utility: np.ndarray | None = None
    queued_bits_sum: np.ndarray | None = None


class MultiCellWPTMECEnv:
    """Pure-simulation multi-cell WPT-MEC testbed with 3GPP InF, traces, and drift."""

    def __init__(
        self,
        phys_cfg: PhysicalConfig,
        chan_cfg: ChannelConfig,
        sim_cfg: SimConfig,
        *,
        arrival_path: str | None = None,
        topology_path: str | None = None,
        drop_unadmitted: bool = True,
    ) -> None:
        self.phys_cfg = phys_cfg
        self.chan_cfg = chan_cfg
        self.sim_cfg = sim_cfg
        self.arrival_path = arrival_path
        self.topology_path = topology_path
        self.drop_unadmitted = bool(drop_unadmitted)
        self.rng = np.random.default_rng(sim_cfg.seed)
        self.rate_rng = np.random.default_rng(sim_cfg.seed + 900_000)
        self.ocv_noise_rng = np.random.default_rng(sim_cfg.seed + 300_003)
        self.split_profile = get_split_profile(sim_cfg.split_model)

    def current_battery_error_bound(self) -> float:
        """Time-varying true battery estimation error bound delta_true(t)."""
        base = self.phys_cfg.battery_estimation_error_j
        if self.sim_cfg.drift_mode == "stationary":
            return base
        if self.sim_cfg.drift_mode == "step":
            return base if self.tick < (self.sim_cfg.slots // 3) else 4.0 * base
        if self.sim_cfg.drift_mode == "sinusoidal":
            phase = 2.0 * np.pi * self.tick / max(self.sim_cfg.slots, 1)
            return base * (1.0 + 2.5 * max(0.0, np.sin(phase)))
        raise ValueError(f"Unknown drift_mode: {self.sim_cfg.drift_mode}")

    def current_rate_error_bound(self):
        scfg = self.sim_cfg
        if scfg.drift_mode == "step" and self.tick >= scfg.slots // 3:
            return min(0.45, 2.0 * scfg.rate_error_bound)
        if scfg.drift_mode == "sinusoidal":
            phase = 2.0 * np.pi * self.tick / max(scfg.slots, 1)
            return min(0.45, scfg.rate_error_bound * (1.0 + max(0.0, np.sin(phase))))
        return scfg.rate_error_bound

    topology_loader = staticmethod(load_topology)
    arrivals_loader = staticmethod(load_arrival_trace)

    def reset(self) -> list[CellObservation]:
        cfg = self.phys_cfg
        scfg = self.sim_cfg
        self.tick = 0
        self.rng = np.random.default_rng(scfg.seed)
        self.rate_rng = np.random.default_rng(scfg.seed + 900_000)
        self.ocv_noise_rng = np.random.default_rng(scfg.seed + 300_003)

        self.bs_pos, self.ue_pos, self.distances = self.topology_loader(
            scfg.topology_source,
            scfg.cells,
            scfg.users,
            cfg.cell_spacing_m,
            3.5,
            self.rng,
            path=self.topology_path,
            trace_split=scfg.trace_split,
        )
        self.association = np.argmin(self.distances, axis=1)
        self.cell_users = [np.flatnonzero(self.association == c) for c in range(scfg.cells)]

        self.channel_model = CorrelatedChannelModel(
            cfg, self.chan_cfg, self.distances, rng=scfg.seed + 700_000
        )
        self.arrivals = self.arrivals_loader(
            scfg.arrival_source,
            scfg.users,
            scfg.slots,
            self.rng,
            arrival_rate=scfg.arrival_rate,
            path=self.arrival_path,
            trace_split=scfg.trace_split,
        )

        self.battery = self.rng.uniform(cfg.battery_initial_min_j, cfg.battery_initial_max_j, scfg.users)
        self.battery = np.minimum(self.battery, cfg.battery_max_j)
        self.tx_power = self.rng.uniform(cfg.tx_power_min_w, cfg.tx_power_max_w, scfg.users)
        self.user_queues: list[deque[tuple[int, float, float]]] = [deque() for _ in range(scfg.users)]
        self.aoi = np.zeros(scfg.users, dtype=np.int32)

        # Cumulative metrics
        self.total_arrived_requests = 0
        self.total_completed_requests = 0
        self.total_ontime_requests = 0
        self.total_full_tasks = 0
        self.total_arrived_bits = 0.0
        self.total_completed_bits = 0.0
        self.total_ontime_bits = 0.0
        self.early_exit_saved_bits = 0.0
        self.early_exit_count = 0
        self.total_utility_acc = 0.0
        self.total_bs_active_j = 0.0
        self.total_bs_precharge_j = 0.0
        self.total_device_j = 0.0
        self.total_harvest_j = 0.0
        self.battery_violations = 0
        self.deadline_violations = 0
        self.bat_above_cap = 0
        self.rate_above_cap = 0
        self.user_battery_violations = np.zeros(scfg.users, dtype=np.int32)
        self.user_scheduled_steps = np.zeros(scfg.users, dtype=np.int32)
        self.scheduled_user_steps = 0
        self.offload_user_steps = 0  # attempted offloads
        self.actual_tx_steps = self.rate_labels = self.offload_late = 0
        self.frame_clamps = self.mixed_steps = self.native_short_completed = 0
        self.max_rf_active_s = self.max_rf_total_s = 0.0
        self.wpt_targets = np.full(scfg.cells, -1, dtype=int)
        self.last_rf_active_s = np.zeros(scfg.cells)
        self.last_rf_total_s = np.zeros(scfg.cells)
        self.e2e_delays_slots: list[float] = []
        self.aoi_history: list[float] = []
        self.mean_queue_history: list[float] = []
        self.partial_dropped_bits = 0.0
        self._bat_fb_queue: deque[tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]] = deque()
        self._rate_fb_queue: deque[tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]] = deque()

        self._admit_arrivals()
        return self._build_observations()

    def _admit_arrivals(self) -> None:
        if self.tick >= self.sim_cfg.slots:
            return
        cfg = self.phys_cfg
        counts = self.arrivals[self.tick]
        for u in range(self.sim_cfg.users):
            n_arr = int(counts[u])
            for _ in range(n_arr):
                if self.sim_cfg.workload_mode == "split_inference":
                    # Physically consistent INT8 micro-NPU compute scaling (14 MAdds/cycle):
                    # early_exit_bneck2 (10.5M MAdds) -> 0.75M cyc (1,017 eq. bits, fits locally);
                    # full-accuracy splits (56.0M MAdds) -> 4.00M cyc (5,424 eq. bits > 3.0M local cap).
                    sp = self.split_profile[int(self.rng.integers(0, len(self.split_profile)))]
                    total_cycles = (sp.local_madds + sp.edge_madds) / 14.0
                    bits = float(np.clip(total_cycles / max(cfg.cycles_per_bit, 1.0), 500.0, cfg.max_bits))
                    acc = sp.utility_acc
                else:
                    bits = float(self.rng.uniform(cfg.min_task_fraction, 1.0) * cfg.max_bits)
                    acc = 1.0
                self.user_queues[u].append((self.tick, bits, acc))
                self.total_arrived_requests += 1
                self.total_arrived_bits += bits

    def _build_observations(self) -> list[CellObservation]:
        cfg = self.phys_cfg
        scfg = self.sim_cfg
        self.h_ul_true, self.h_dl_true = self.channel_model.step_fading()

        # Synthesize noisy CSI estimates observable to controllers (never expose true h_ul_true / h_dl_true)
        csi_err_bound = 0.05
        self.observed_h_ul = np.maximum(
            self.h_ul_true * (1.0 + self.rate_rng.uniform(-csi_err_bound, csi_err_bound, self.h_ul_true.shape)),
            1e-18,
        )
        self.observed_h_dl = np.maximum(
            self.h_dl_true * (1.0 + self.rate_rng.uniform(-csi_err_bound, csi_err_bound, self.h_dl_true.shape)),
            1e-18,
        )

        # Synthesize noisy SoC observation FIRST so interference screening uses strictly observable reports (no hidden battery leakage)
        delta_true = self.current_battery_error_bound()
        if scfg.battery_error_model == "truncated_normal":
            std_norm = NormalDist()
            qs = self.rng.uniform(std_norm.cdf(-3.0), std_norm.cdf(3.0), scfg.users)
            bat_err = np.array([std_norm.inv_cdf(q) for q in qs]) * (delta_true / 3.0)
        else:
            bat_err = self.rng.uniform(-delta_true, delta_true, scfg.users)
        self.observed_battery = np.clip(self.battery + bat_err, 0.0, cfg.battery_max_j)

        # Unbiased neighbor-load interference estimate observable to each BS using noisy CSI & observed battery reports
        reuse_overlap = float(scfg.reuse_overlap)
        e_stat = cfg.startup_energy_j
        approx_interference = np.zeros(scfg.users, dtype=np.float64)
        if scfg.cochannel_interference and scfg.cells > 1:
            # The same viable set and mean power apply at every receiving BS.
            # Preserve summation order, including NumPy's per-column mean.
            est = np.zeros(scfg.cells)
            for other_c, ou in enumerate(self.cell_users):
                queued = ou[[len(self.user_queues[int(u)]) > 0 for u in ou]]
                viable = queued[self.observed_battery[queued] > e_stat]
                if not viable.size:
                    continue
                duty = min(1.0, float(viable.size) / max(float(cfg.max_concurrent_users), 1.0)) * 0.65
                factor = reuse_overlap * duty * float(np.mean(self.tx_power[viable]))
                gains = self.observed_h_ul[viable].T.copy().mean(axis=1)
                gains[other_c] = 0.
                est += factor * gains
            for c in range(scfg.cells):
                approx_interference[self.cell_users[c]] = est[c]

        eff_ch_est = np.zeros(scfg.users, dtype=np.float64)
        for c in range(scfg.cells):
            uids = self.cell_users[c]
            eff_ch_est[uids] = self.observed_h_ul[uids, c] / (1.0 + approx_interference[uids] / cfg.noise_w)

        if scfg.rate_error_bound > 0.0:
            r_nom = uplink_rate(cfg.bandwidth_hz, self.tx_power, eff_ch_est, cfg.noise_w)
            r_err_bound = self.current_rate_error_bound()
            r_err = self.rate_rng.uniform(-r_err_bound, r_err_bound, scfg.users)
            r_obs = np.maximum(r_nom * (1.0 + r_err), 1.0)
            self.observed_channel = (2.0 ** (r_obs / cfg.bandwidth_hz) - 1.0) * cfg.noise_w / np.maximum(self.tx_power, EPS)
        else:
            self.observed_channel = eff_ch_est.copy()
        self._last_eff_ch_est = eff_ch_est

        observations = []
        for c in range(scfg.cells):
            uids = np.array([u for u in self.cell_users[c] if len(self.user_queues[u]) > 0], dtype=int)
            head_bits = np.array([self.user_queues[u][0][1] for u in uids], dtype=np.float64) if uids.size else np.zeros(0)
            head_util = np.array([self.user_queues[u][0][2] for u in uids], dtype=np.float64) if uids.size else np.zeros(0)
            q_lens = np.array([len(self.user_queues[u]) for u in uids], dtype=np.int32) if uids.size else np.zeros(0, dtype=np.int32)
            q_bits = np.array([sum(it[1] for it in self.user_queues[u]) for u in uids], dtype=np.float64) if uids.size else np.zeros(0)
            obs_r = (
                uplink_rate(cfg.bandwidth_hz, self.tx_power[uids], self.observed_channel[uids], cfg.noise_w) / 1e6
                if uids.size
                else np.zeros(0)
            )
            observations.append(
                CellObservation(
                    cell_id=c,
                    queued_user_ids=uids,
                    head_task_bits=head_bits,
                    observed_battery_j=self.observed_battery[uids],
                    observed_channel=self.observed_channel[uids],
                    observed_rate_mbps=obs_r,
                    queue_lengths=q_lens,
                    aoi_slots=self.aoi[uids],
                    distances_m=self.distances[uids, c],
                    interference_est_w=approx_interference[uids],
                    dl_channel_est=self.observed_h_dl[uids, c] if uids.size else np.zeros(0),
                    cross_cell_ul_gains=self.observed_h_ul[uids, :] if uids.size else np.zeros((0, scfg.cells)),
                    head_task_utility=head_util,
                    queued_bits_sum=q_bits,
                )
            )
        return observations

    def step(self, decisions: list[CellDecision]) -> tuple[list[CellObservation], dict[str, np.ndarray], bool]:
        """Execute one concurrent multi-cell slot and return (next_obs, residuals_feedback, done)."""
        cfg = self.phys_cfg
        scfg = self.sim_cfg

        # Collect all active transmitting users across cells to evaluate exact sub-band-weighted co-channel interference
        active_pairs: list[tuple[int, int, float]] = []
        # Freeze WPT targets before any queue departure. A static-energy failure
        # counts as an attempt, but cannot energize the radio or reveal its rate.
        static_j = cfg.startup_energy_j
        self.wpt_targets.fill(-1)
        for c, dec in enumerate(decisions):
            selected = set(dec.user_ids)
            waiting = [u for u in self.cell_users[c] if self.user_queues[u] and u not in selected]
            if waiting:
                self.wpt_targets[c] = waiting[int(np.argmin(self.observed_battery[waiting]))]
            payload = dec.remote_bits if dec.tx_remote_bits is None else dec.tx_remote_bits
            for u, tx, power, bw in zip(dec.user_ids, payload, dec.tx_power_w, dec.bandwidth_hz):
                if tx > 1e-9 and bw > 0.0 and self.battery[u] > static_j:
                    p = min(max(float(power), cfg.tx_power_min_w), cfg.tx_power_max_w)
                    active_pairs.append((int(u), c, p * (float(bw) / cfg.bandwidth_hz)))

        # Optional sensitivity model evaluated only after all WPT targets are fixed.
        time_resolved = self._upload_rates(decisions) if hasattr(self, "_upload_rates") else {}
        all_tx_users = np.array([x[0] for x in active_pairs], dtype=int)
        all_tx_psd_powers = np.array([x[2] for x in active_pairs], dtype=np.float64)

        fb_users: list[int] = []
        fb_bat_res: list[float] = []
        fb_rate_overest: list[float] = []
        fb_used_bm: list[float] = []
        fb_used_re: list[float] = []
        fb_used_bq: list[np.ndarray] = []
        fb_used_rq: list[np.ndarray] = []
        fb_done_bits: list[float] = []
        fb_user_viols: list[float] = []

        step_completed_bits = 0.0
        step_bat_viols = 0
        step_dl_viols = 0
        step_scheduled = 0
        step_device_j = 0.0

        self.aoi += 1

        for c, dec in enumerate(decisions):
            uids = np.asarray(dec.user_ids, dtype=int)
            j_star = self.wpt_targets[c]
            tau_chg = min(max(float(dec.precharge_s), 0.0), cfg.precharge_max_s) if j_star >= 0 else 0.0
            service_window = cfg.frame_s - tau_chg
            if service_window <= 0:
                raise ValueError("Precharge leaves no service window")
            alpha = float(np.clip(dec.alpha, 0.5, 0.999))
            self.total_bs_precharge_j += cfg.bs_power_w * tau_chg

            max_upload_s = 0.0
            bs_compute_j = 0.0


            if uids.size > 0:
                for idx in range(uids.size):
                    u = int(uids[idx])
                    x_plan = float(dec.local_bits[idx])
                    y_plan = float(dec.remote_bits[idx])
                    if x_plan + y_plan <= 1e-9:
                        continue
                    self.scheduled_user_steps += 1
                    if y_plan > 1e-9:
                        self.offload_user_steps += 1
                        if x_plan > 1e-9:
                            self.mixed_steps += 1
                    f_plan = float(dec.frequency_hz[idx])
                    bw_u = float(dec.bandwidth_hz[idx])
                    srv_u = float(dec.server_hz[idx])
                    p_u = float(np.clip(dec.tx_power_w[idx], cfg.tx_power_min_w, cfg.tx_power_max_w))
                    tx_u = float(dec.tx_remote_bits[idx]) if dec.tx_remote_bits is not None else y_plan
                    self.tx_power[u] = p_u
                    if tx_u > 1e-9 and bw_u <= 0:
                        raise ValueError("Positive upload requires positive bandwidth")

                    # Compute realized sub-band-weighted co-channel interference at cell c from other cells' transmitters
                    interf_w = 0.0
                    if scfg.cochannel_interference and scfg.cells > 1 and all_tx_users.size > 0:
                        other_mask = np.array([self.association[tu] != c for tu in all_tx_users], dtype=bool)
                        if np.any(other_mask):
                            interf_w = float(scfg.reuse_overlap) * float(
                                np.sum(all_tx_psd_powers[other_mask] * self.h_ul_true[all_tx_users[other_mask], c])
                            )

                    eff_ch_true = self.h_ul_true[u, c] / (1.0 + interf_w / cfg.noise_w)
                    r_true = float(uplink_rate(bw_u, p_u, eff_ch_true, cfg.noise_w, bandwidth_total_hz=cfg.bandwidth_hz))
                    r_true = time_resolved.get(u, r_true)
                    r_obs = float(uplink_rate(bw_u, p_u, self.observed_channel[u], cfg.noise_w, bandwidth_total_hz=cfg.bandwidth_hz))

                    # Pre-clamping planned resource checks (serial 3-stage sum for single-request split DNN, parallel max for divisible bits)
                    loc_delay = (cfg.cycles_per_bit * x_plan / max(f_plan, 1.0)) if x_plan > 1e-9 else 0.0
                    rem_delay = (tx_u / max(r_true, 1.0) + cfg.cycles_per_bit * y_plan / max(srv_u, 1.0)) if (y_plan > 1e-9 or tx_u > 1e-9) else 0.0
                    if scfg.workload_mode == "split_inference" and x_plan > 1e-9 and (y_plan > 1e-9 or tx_u > 1e-9):
                        planned_delay = loc_delay + rem_delay
                    else:
                        planned_delay = max(loc_delay, rem_delay)

                    e_loc = cfg.capacitance * cfg.cycles_per_bit * x_plan * (f_plan**2)
                    e_rem = (p_u / max(r_true, 1.0)) * tx_u
                    e_stat = cfg.startup_energy_j
                    planned_energy = e_loc + e_rem + e_stat

                    b_before = self.battery[u]
                    bat_viol = planned_energy > b_before + 1e-12
                    dl_viol = planned_delay > cfg.deadline_s + 1e-9
                    if bat_viol:
                        self.battery_violations += 1
                        self.user_battery_violations[u] += 1
                        step_bat_viols += 1
                    self.user_scheduled_steps[u] += 1
                    if dl_viol:
                        self.deadline_violations += 1
                        self.offload_late += int(y_plan > 1e-9)
                        step_dl_viols += 1
                    step_scheduled += 1

                    # Physical clamping if battery budget was exceeded
                    avail_dyn = max(b_before - e_stat, 0.0)
                    dyn_req = e_loc + e_rem
                    scale_e = min(1.0, avail_dyn / max(dyn_req, EPS)) if dyn_req > 0.0 else 1.0
                    # The SLA deadline is soft for work credit. Stop at the MAC
                    # frame boundary even when energy permits a later completion.
                    scale_t = min(1.0, service_window / max(planned_delay, EPS))
                    self.frame_clamps += int(scale_t < scale_e)
                    scale_e = min(scale_e, scale_t) if b_before > e_stat else 0.0
                    x_real = x_plan * scale_e
                    y_real = y_plan * scale_e
                    tx_real = tx_u * scale_e
                    if tx_real > 0.0:
                        self.actual_tx_steps += 1
                        max_upload_s = max(max_upload_s, tx_real / max(r_true, 1.0))
                        bs_compute_j += cfg.edge_j_per_bit * y_real

                    e_real = min(b_before, (e_loc + e_rem) * scale_e + (e_stat if b_before >= e_stat else 0.0))
                    self.battery[u] = max(b_before - e_real, 0.0)
                    self.total_device_j += e_real
                    step_device_j += e_real

                    # Update user queue & delay/AoI accounting
                    arr_tick, head_bits, task_acc = self.user_queues[u][0]
                    done_bits = x_real + y_real
                    is_early_exit = (
                        dec.early_exit_mask is not None
                        and bool(dec.early_exit_mask[idx])
                        and done_bits >= 1016.0
                        and scale_e >= 1.0 - 1e-9
                    )
                    self.total_completed_bits += done_bits
                    if not dl_viol:
                        self.total_ontime_bits += done_bits
                    step_completed_bits += done_bits
                    if done_bits >= head_bits - 1e-6:
                        self.user_queues[u].popleft()
                        self.total_completed_requests += 1
                        if not dl_viol:
                            self.total_ontime_requests += 1
                        self.total_full_tasks += 1
                        if scfg.workload_mode == "split_inference" and task_acc == 0.562:
                            self.native_short_completed += 1
                        self.total_utility_acc += task_acc
                        self.e2e_delays_slots.append(float(self.tick + 1 - arr_tick))
                        self.aoi[u] = 0
                    elif is_early_exit:
                        self.user_queues[u].popleft()
                        self.early_exit_saved_bits += max(head_bits - done_bits, 0.0)
                        self.early_exit_count += 1
                        self.total_completed_requests += 1
                        if not dl_viol:
                            self.total_ontime_requests += 1
                        self.total_utility_acc += 0.562
                        self.e2e_delays_slots.append(float(self.tick + 1 - arr_tick))
                        self.aoi[u] = 0
                    elif self.drop_unadmitted:
                        self.user_queues[u].popleft()
                        self.partial_dropped_bits += max(head_bits - done_bits, 0.0)
                        self.total_completed_requests += 1
                        if (not dl_viol) and done_bits > 1e-9:
                            self.total_ontime_requests += 1
                        self.total_utility_acc += task_acc * (done_bits / max(head_bits, 1.0))
                        self.e2e_delays_slots.append(float(self.tick + 1 - arr_tick))
                        self.aoi[u] = 0
                    else:
                        self.user_queues[u][0] = (arr_tick, max(head_bits - done_bits, 0.0), task_acc)

                    # Record ACI and RL step feedback residuals (rate observed only on positive actual payload)
                    fb_users.append(u)
                    b_res_val = abs(self.observed_battery[u] - b_before)
                    r_over_val = max(0.0, (r_obs - r_true) / max(r_obs, 1.0)) if tx_real > 0.0 else float("nan")
                    self.rate_labels += int(np.isfinite(r_over_val))
                    if b_res_val > 35e-6 + 1e-12:
                        self.bat_above_cap += 1
                    if np.isfinite(r_over_val) and r_over_val > 0.60 + 1e-12:
                        self.rate_above_cap += 1
                    fb_bat_res.append(b_res_val)
                    fb_rate_overest.append(r_over_val)
                    fb_done_bits.append(float(done_bits))
                    fb_user_viols.append(1.0 if (bat_viol or dl_viol) else 0.0)
                    if dec.used_battery_margins_j is not None:
                        fb_used_bm.append(float(dec.used_battery_margins_j[idx]))
                    if dec.used_rate_eps is not None:
                        fb_used_re.append(float(dec.used_rate_eps[idx]))
                    if dec.used_bat_expert_margins is not None:
                        bq_row = dec.used_bat_expert_margins[idx] if dec.used_bat_expert_margins.ndim == 2 else dec.used_bat_expert_margins
                        fb_used_bq.append(np.asarray(bq_row, dtype=np.float64))
                    if dec.used_rate_expert_margins is not None:
                        rq_row = dec.used_rate_expert_margins[idx] if dec.used_rate_expert_margins.ndim == 2 else dec.used_rate_expert_margins
                        fb_used_rq.append(np.asarray(rq_row, dtype=np.float64))

            active_rf_s = min(cfg.active_wpt_max_s, max(cfg.charge_window_s, max_upload_s))
            self.last_rf_active_s[c] = active_rf_s
            self.last_rf_total_s[c] = tau_chg + active_rf_s
            self.max_rf_active_s = max(self.max_rf_active_s, active_rf_s)
            self.max_rf_total_s = max(self.max_rf_total_s, tau_chg + active_rf_s)
            self.total_bs_active_j += cfg.bs_power_w * active_rf_s + bs_compute_j

            # Both intervals illuminate the same waiting UE. Credit at frame end.
            if j_star >= 0:
                pulse_total = tau_chg + active_rf_s
                rx_dl_w = (1.0 - alpha) * cfg.bs_power_w * self.h_dl_true[j_star, c]
                harv = float(harvested_energy(cfg, pulse_total, rx_dl_w))
                self.battery[j_star] = min(cfg.battery_max_j, self.battery[j_star] + harv)
                self.total_harvest_j += harv

        if len(active_pairs) != sum(np.isfinite(fb_rate_overest)):
            raise AssertionError("Radiating users and generated rate labels disagree")
        fb_users_arr = np.asarray(fb_users, dtype=int)
        fb_bat_arr = np.asarray(fb_bat_res, dtype=np.float64)
        if scfg.feedback_noise_std_j > 0.0 and fb_bat_arr.size > 0:
            # Independent OCV readout noise stream so toggling noise never perturbs exogenous arrivals/SoC errors
            fb_bat_arr = np.maximum(
                fb_bat_arr + self.ocv_noise_rng.normal(0.0, scfg.feedback_noise_std_j, size=fb_bat_arr.size),
                0.0,
            )
        fb_rate_arr = np.asarray(fb_rate_overest, dtype=np.float64)
        fb_bm_arr = np.asarray(fb_used_bm, dtype=np.float64) if fb_used_bm else None
        fb_re_arr = np.asarray(fb_used_re, dtype=np.float64) if fb_used_re else None
        fb_bq_arr = np.asarray(fb_used_bq, dtype=np.float64) if fb_used_bq else None
        fb_rq_arr = np.asarray(fb_used_rq, dtype=np.float64) if fb_used_rq else None

        # Separate battery OCV and uplink rate feedback FIFO queues (eliminates delay confounding)
        self._bat_fb_queue.append((fb_users_arr, fb_bat_arr, fb_bm_arr, fb_bq_arr))
        if len(self._bat_fb_queue) > max(int(scfg.feedback_delay_slots), 0):
            del_b_users, del_bat, del_bm, del_bq = self._bat_fb_queue.popleft()
        else:
            del_b_users = np.zeros(0, dtype=int)
            del_bat = np.zeros(0, dtype=np.float64)
            del_bm = None
            del_bq = None

        self._rate_fb_queue.append((fb_users_arr, fb_rate_arr, fb_re_arr, fb_rq_arr))
        if len(self._rate_fb_queue) > max(int(scfg.rate_feedback_delay_slots), 0):
            del_r_users, del_rate, del_re, del_rq = self._rate_fb_queue.popleft()
        else:
            del_r_users = np.zeros(0, dtype=int)
            del_rate = np.zeros(0, dtype=np.float64)
            del_re = None
            del_rq = None

        self.aoi_history.append(float(np.mean(self.aoi)))
        self.mean_queue_history.append(float(np.mean([len(q) for q in self.user_queues])))
        self.tick += 1
        done = self.tick >= scfg.slots
        feedback = {
            "user_ids": del_b_users,
            "bat_user_ids": del_b_users,
            "rate_user_ids": del_r_users,
            "battery_residuals_j": del_bat,
            "rate_overestimates": del_rate,
            "used_battery_margins_j": del_bm,
            "used_rate_eps": del_re,
            "used_bat_expert_margins": del_bq,
            "used_rate_expert_margins": del_rq,
            "step_completed_bits": float(step_completed_bits),
            "step_battery_violations": int(step_bat_viols),
            "step_deadline_violations": int(step_dl_viols),
            "step_scheduled_users": int(step_scheduled),
            "step_device_energy_j": float(step_device_j),
            "step_user_completed_bits": np.asarray(fb_done_bits, dtype=np.float64),
            "step_user_violations": np.asarray(fb_user_viols, dtype=np.float64),
        }
        if done:
            return [], feedback, True
        self._admit_arrivals()
        return self._build_observations(), feedback, False

    def metrics(self) -> dict[str, float]:
        """Return comprehensive paper-ready summary metrics."""
        bs_tot_j = self.total_bs_active_j + self.total_bs_precharge_j
        delays = np.asarray(self.e2e_delays_slots, dtype=np.float64)
        denom_steps = max(self.scheduled_user_steps, 1)
        active_u = self.user_scheduled_steps >= 5
        active_u_cnt = int(np.sum(active_u))
        if active_u_cnt > 0:
            u_bv_rates = 100.0 * self.user_battery_violations[active_u] / self.user_scheduled_steps[active_u]
            u_bv_med = float(np.median(u_bv_rates))
            u_bv_p90 = float(np.percentile(u_bv_rates, 90))
            u_bv_p95 = float(np.percentile(u_bv_rates, 95))
        else:
            u_bv_med = u_bv_p90 = u_bv_p95 = float("nan")
        end_queued_bits = float(sum(item[1] for q in self.user_queues for item in q))
        arr_denom = max(self.total_arrived_bits, EPS)
        cons_err_bits = abs(
            self.total_arrived_bits
            - (self.total_completed_bits + self.partial_dropped_bits + self.early_exit_saved_bits + end_queued_bits)
        )
        return {
            "work_pct": 100.0 * self.total_completed_bits / arr_denom,
            "ontime_work_pct": 100.0 * self.total_ontime_bits / arr_denom,
            "early_exit_saved_pct": 100.0 * self.early_exit_saved_bits / arr_denom,
            "end_queued_pct": 100.0 * end_queued_bits / arr_denom,
            "conservation_err_pct": 100.0 * cons_err_bits / arr_denom,
            "early_exit_count": float(self.early_exit_count),
            "completed_requests": float(self.total_completed_requests),
            "ontime_requests": float(self.total_ontime_requests),
            "total_utility_acc": float(self.total_utility_acc),
            "full_pct": 100.0 * self.total_full_tasks / max(self.total_arrived_requests, 1),
            "mean_utility_acc": self.total_utility_acc / max(self.total_completed_requests, 1),
            "battery_viol_pct": 100.0 * self.battery_violations / denom_steps,
            "deadline_viol_pct": 100.0 * self.deadline_violations / denom_steps,
            "offload_deadline_viol_pct": 100.0 * self.offload_late / max(self.offload_user_steps, 1),
            "eta_act_kbit_per_j": (self.total_completed_bits / 1000.0) / max(self.total_bs_active_j, EPS),
            "eta_tot_kbit_per_j": (self.total_completed_bits / 1000.0) / max(bs_tot_j + self.total_device_j, EPS),
            "bs_active_j": float(self.total_bs_active_j),
            "bs_precharge_j": float(self.total_bs_precharge_j),
            "device_energy_mj": float(self.total_device_j * 1e3),
            "harvest_energy_mj": float(self.total_harvest_j * 1e3),
            "mean_delay_slots": float(delays.mean()) if delays.size else 0.0,
            "p95_delay_slots": float(np.percentile(delays, 95)) if delays.size else 0.0,
            "p99_delay_slots": float(np.percentile(delays, 99)) if delays.size else 0.0,
            "mean_aoi_slots": float(np.mean(self.aoi_history)) if self.aoi_history else 0.0,
            "mean_queue_len": float(np.mean(self.mean_queue_history)) if self.mean_queue_history else 0.0,
            "partial_drop_pct": 100.0 * self.partial_dropped_bits / max(self.total_arrived_bits, EPS),
            "unserved_end_tasks": float(sum(len(q) for q in self.user_queues)),
            "scheduled_steps": float(self.scheduled_user_steps),
            "offload_steps": float(self.offload_user_steps),
            "actual_tx_steps": float(self.actual_tx_steps),
            "rate_labels": float(self.rate_labels),
            "censored_offload_steps": float(self.offload_user_steps - self.actual_tx_steps),
            "max_rf_active_ms": self.max_rf_active_s * 1e3,
            "max_rf_total_ms": self.max_rf_total_s * 1e3,
            "frame_clamps": float(self.frame_clamps),
            "mixed_steps": float(self.mixed_steps),
            "native_short_completed": float(self.native_short_completed),
            "bat_above_cap": float(self.bat_above_cap),
            "rate_above_cap": float(self.rate_above_cap),
            "active_users_ge5": float(active_u_cnt),
            "user_bv_median_pct": u_bv_med,
            "user_bv_p90_pct": u_bv_p90,
            "user_bv_p95_pct": u_bv_p95,
        }
