"""C-RPD-Opt controller and optimization/heuristic baselines."""

from __future__ import annotations

from collections import deque
import time

import numpy as np

from crpd.config import ACIConfig, PhysicalConfig
from crpd.conformal import DualChannelACI, EKFSoCBaseline, _weighted_quantile
from crpd.env import CellDecision, CellObservation
from crpd.solver import EPS, rectifier_dc_power, solve_cell_coupled, solve_single_user, uplink_rate
from crpd.traces import SplitPoint, get_split_profile


def _compute_thru_weights(
    obs: CellObservation,
    sel: np.ndarray,
    cfg: PhysicalConfig,
    *,
    v_q: float = 10.0,
    q_weight: float = 1.0,
) -> np.ndarray:
    """Unified normalized-bit-backlog throughput weights shared by all fair-chassis controllers."""
    u_k = (
        obs.head_task_utility[sel]
        if (obs.head_task_utility is not None and obs.head_task_utility.size == obs.queued_user_ids.size)
        else np.ones(sel.size, dtype=np.float64)
    )
    q_norm = (
        obs.queued_bits_sum[sel] / max(cfg.max_bits, 1.0)
        if (obs.queued_bits_sum is not None and obs.queued_bits_sum.size == obs.queued_user_ids.size)
        else obs.queue_lengths[sel]
    )
    return u_k + q_weight * (q_norm / max(v_q, 1e-6))


def solve_discrete_split_cell(
    cfg: PhysicalConfig,
    split_profile: tuple[SplitPoint, ...],
    bits: np.ndarray,
    est_j: np.ndarray,
    ch: np.ndarray,
    b_margins: np.ndarray,
    r_scales: np.ndarray,
    thru_weights: np.ndarray,
    energy_weights: np.ndarray,
    *,
    bw_shares: np.ndarray | None = None,
    cpu_shares: np.ndarray | None = None,
    tx_power_w: np.ndarray | None = None,
    optimize_tx_power: bool = True,
    dual_iters: int = 4,
    binary_only: bool = False,
    input_payload_bits: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select optimal discrete MobileNetV3 split point per active UE under exact b_feat & discrete DVFS."""
    n = bits.size
    if bw_shares is None or cpu_shares is None:
        p_init = np.full(n, cfg.tx_power_min_w if optimize_tx_power else 0.5 * (cfg.tx_power_min_w + cfg.tx_power_max_w))
        alloc0 = solve_cell_coupled(
            cfg, bits, est_j, p_init, ch,
            margin_j=b_margins, weights=energy_weights, throughput_weights=thru_weights,
            rate_scale=r_scales, optimize_tx_power=optimize_tx_power, dual_iters=dual_iters,
        )
        bw = alloc0.bandwidth_hz
        srv = alloc0.server_hz
    else:
        bw = np.asarray(bw_shares, dtype=np.float64)
        bw = bw / max(float(np.sum(bw)), EPS) * cfg.bandwidth_hz
        srv = np.asarray(cpu_shares, dtype=np.float64)
        srv = srv / max(float(np.sum(srv)), EPS) * cfg.server_hz

    p_base = (
        np.asarray(tx_power_w, dtype=np.float64)
        if tx_power_w is not None
        else np.full(n, cfg.tx_power_min_w if optimize_tx_power else 0.5 * (cfg.tx_power_min_w + cfg.tx_power_max_w))
    )
    e_stat = cfg.startup_energy_j
    c_bit = max(cfg.cycles_per_bit, 1.0)
    t_dl = cfg.deadline_s
    dvfs_levels = np.sort(np.asarray(cfg.discrete_dvfs_hz, dtype=np.float64)) if cfg.discrete_dvfs_hz else None

    x_out = np.zeros(n, dtype=np.float64)
    y_out = np.zeros(n, dtype=np.float64)
    f_out = np.zeros(n, dtype=np.float64)
    p_out = p_base.copy()
    tx_out = np.zeros(n, dtype=np.float64)
    ee_mask = np.zeros(n, dtype=bool)

    for i in range(n):
        b_avail = max(float(est_j[i]) - float(b_margins[i]) - e_stat, 0.0)
        if b_avail <= 0.0:
            continue
        bits_i = float(bits[i])
        is_small_task = bits_i <= 1020.0
        # Preserve the old bit-equivalent proxy only when no input size is supplied.
        raw_bits = bits_i if input_payload_bits is None else float(input_payload_bits)
        sub_noise = max(cfg.noise_w * (bw[i] / max(cfg.bandwidth_hz, EPS)), 1e-24)
        h_gain = max(float(ch[i]) / sub_noise, 1e-18)
        rs_i = float(r_scales[i])

        if binary_only:
            cands = [
                sp for sp in split_profile if (sp.edge_madds <= 1e-6 or sp.local_madds <= 1e-6)
            ]
            if not is_small_task:
                cands.append(SplitPoint(99, "full_remote", 0.0, bits_i * c_bit * 14.0, raw_bits, 0.674))
        else:
            cands = (
                [split_profile[0]]
                if is_small_task
                else list(split_profile) + [SplitPoint(99, "full_remote", 0.0, bits_i * c_bit * 14.0, raw_bits, 0.674)]
            )

        best_score = -np.inf
        best_tuple = None
        for sp in cands:
            tot_madds = max(sp.local_madds + sp.edge_madds, 1.0)
            loc_cyc = sp.local_madds / 14.0
            edge_cyc = sp.edge_madds / 14.0
            tx_bits = float(sp.feature_bits)
            has_loc = loc_cyc > 1e-9
            has_rem = (tx_bits > 1e-9) or (edge_cyc > 1e-9)

            t_edge = (edge_cyc / max(srv[i], 1.0)) if edge_cyc > 1e-9 else 0.0
            if t_edge >= t_dl - (1e-9 if (has_loc or tx_bits > 1e-9) else -1e-9):
                continue

            if not has_loc:
                f_cands = [0.0]
            elif not has_rem:
                f_req = loc_cyc / t_dl
                if dvfs_levels is not None:
                    feas_f = dvfs_levels[dvfs_levels >= f_req - 1e-6]
                    if feas_f.size == 0:
                        continue
                    f_cands = [float(feas_f[0])]
                else:
                    if f_req > cfg.device_hz + 1e-6:
                        continue
                    f_cands = [f_req]
            else:
                # Serial 3-stage DNN latency: t_loc(f_c) + t_ul(p) + t_edge <= T
                t_rem_budget = t_dl - t_edge
                if t_rem_budget <= 1e-9:
                    continue
                if dvfs_levels is not None:
                    f_cands = [float(lvl) for lvl in dvfs_levels if (loc_cyc / float(lvl)) < t_rem_budget - 1e-9]
                else:
                    f_min = loc_cyc / max(t_rem_budget - 1e-6, 1e-9)
                    f_cands = (
                        np.linspace(f_min, cfg.device_hz, 5).tolist()
                        if f_min <= cfg.device_hz + 1e-6
                        else []
                    )
                if not f_cands:
                    continue

            admit_eq = min(bits_i, (tot_madds / 14.0) / c_bit)
            loc_frac = float(sp.local_madds / tot_madds)
            edge_eq = admit_eq * (1.0 - loc_frac)
            for f_c in f_cands:
                t_loc = (loc_cyc / f_c) if (has_loc and f_c > 0.0) else 0.0
                if has_rem:
                    t_avail_ul = t_dl - t_loc - t_edge
                    if tx_bits > 1e-9 and t_avail_ul <= 1e-9:
                        continue
                    if optimize_tx_power and tx_power_w is None and tx_bits > 1e-9:
                        r_req = tx_bits / t_avail_ul
                        exp_arg = min(r_req / max(rs_i * bw[i], 1.0), 60.0)
                        p_req = (2.0**exp_arg - 1.0) / h_gain
                        p_cand = float(np.clip(p_req, cfg.tx_power_min_w, cfg.tx_power_max_w))
                    else:
                        p_cand = float(np.clip(p_base[i], cfg.tx_power_min_w, cfg.tx_power_max_w))
                    r_wc = max(rs_i * bw[i] * np.log2(1.0 + p_cand * h_gain), 1.0)
                    t_total = t_loc + (tx_bits / r_wc if tx_bits > 1e-9 else 0.0) + t_edge
                    if t_total > t_dl + 1e-9:
                        continue
                else:
                    p_cand = float(p_base[i])
                    r_wc = 1.0

                e_c = cfg.capacitance * loc_cyc * (f_c**2) + ((p_cand / r_wc) * tx_bits if tx_bits > 1e-9 else 0.0)
                if e_c > b_avail + 1e-12:
                    continue

                bs_pen = cfg.edge_j_per_bit * edge_eq + (
                    cfg.bs_power_w * max(min(tx_bits / r_wc, cfg.active_wpt_max_s) - cfg.charge_window_s, 0.0) if tx_bits > 1e-9 else 0.0
                )
                score = (
                    float(thru_weights[i]) * (sp.utility_acc * admit_eq / max(cfg.max_bits, 1.0))
                    - float(energy_weights[i]) * e_c
                    - bs_pen
                )
                if score > best_score:
                    best_score = score
                    best_tuple = (
                        admit_eq * loc_frac,
                        edge_eq,
                        f_c,
                        p_cand,
                        tx_bits,
                        bool((not is_small_task) and admit_eq < bits_i - 1e-6),
                    )

        if best_tuple is not None:
            x_out[i], y_out[i], f_out[i], p_out[i], tx_out[i], ee_mask[i] = best_tuple

    return x_out, y_out, f_out, bw, srv, p_out, tx_out, ee_mask


def compute_gated_precharge(
    cfg: PhysicalConfig,
    obs: CellObservation,
    b_usable: np.ndarray,
    b_margins: np.ndarray,
    active_sel: np.ndarray,
    *,
    min_eh_power_w: float = 20e-6,
) -> float:
    """EH-efficiency-gated WPT pre-charge waking the lowest-battery starved device."""
    n_q = obs.queued_user_ids.size
    if n_q <= active_sel.size:
        return 0.0
    wait_mask = np.ones(n_q, dtype=bool)
    if active_sel.size > 0:
        wait_mask[active_sel] = False
    wait_idx = np.flatnonzero(wait_mask)
    if wait_idx.size == 0:
        return 0.0

    # Target the exact waiting user chosen by causal WPT (argmin observed_battery)
    j_star = int(wait_idx[np.argmin(obs.observed_battery_j[wait_idx])])
    e_stat = cfg.startup_energy_j
    if b_usable[j_star] > e_stat + 6e-6:
        return 0.0

    if obs.dl_channel_est is not None and obs.dl_channel_est.size == n_q:
        h_dl = float(obs.dl_channel_est[j_star])
    else:
        d_j = max(float(obs.distances_m[j_star]), 0.5)
        h_dl = cfg.antenna_gain * (d_j ** (-cfg.path_loss_exponent))
    rx_dl_w = 0.5 * cfg.bs_power_w * h_dl
    p_dc = float(rectifier_dc_power(cfg, rx_dl_w))
    if p_dc < min_eh_power_w:
        return 0.0

    wake_need_j = max((e_stat + float(b_margins[j_star]) + 4e-6) - float(obs.observed_battery_j[j_star]), 0.0)
    if wake_need_j <= 0.0:
        return 0.0
    return float(np.clip(wake_need_j / p_dc, 0.0, cfg.precharge_max_s))


class CRPDOptController:
    """C-RPD-Opt: Dual-Channel ACI + Dual-Queue Lyapunov + Multi-User Coupled RF-Breakpoint Solver."""

    def __init__(
        self,
        phys_cfg: PhysicalConfig,
        aci_cfg: ACIConfig,
        num_users: int,
        *,
        theta_j: float = 150e-6,
        v_j: float = 0.3e-6,
        v_q: float = 10.0,
        q_weight: float = 1.0,
        per_user_aci: bool = False,
        adaptive_precharge: bool = True,
        optimize_tx_power: bool = True,
        delay_slots: int = 0,
        noise_std_j: float = 0.0,
        discrete_split_model: str | None = None,
        binary_only: bool = False,
        admission_guard_j: float = 0.0,
        input_payload_bits: float | None = None,
    ) -> None:
        self.cfg = phys_cfg
        self.aci = DualChannelACI(num_users, aci_cfg, per_user=per_user_aci)
        self.theta_j = float(theta_j)
        self.v_j = float(v_j)
        self.v_q = float(max(v_q, 1e-6))
        self.q_weight = float(q_weight)
        self.adaptive_precharge = bool(adaptive_precharge)
        self.optimize_tx_power = bool(optimize_tx_power)
        self.delay_slots = int(delay_slots)
        self.noise_std_j = float(noise_std_j)
        self.split_profile = get_split_profile(discrete_split_model) if discrete_split_model else None
        self.binary_only = bool(binary_only)
        self.admission_guard_j = float(admission_guard_j)
        self.input_payload_bits = input_payload_bits
        self.last_per_bs_times_ms: list[float] = []
        self.last_central_ms: float = 0.0

    def act(self, observations: list[CellObservation]) -> list[CellDecision]:
        decisions: list[CellDecision] = []
        per_bs_ms: list[float] = []
        t_start = time.perf_counter()
        b_q_exp, r_q_exp = self.aci.get_expert_margins()
        self.last_central_ms = (time.perf_counter() - t_start) * 1000.0
        for obs in observations:
            t_bs0 = time.perf_counter()
            if obs.queued_user_ids.size == 0:
                empty = np.zeros(0, dtype=np.float64)
                decisions.append(
                    CellDecision(np.zeros(0, dtype=int), empty, empty, empty, empty, empty, empty)
                )
                per_bs_ms.append((time.perf_counter() - t_bs0) * 1000.0)
                continue

            # Tier 1 scheduling: filter usable-battery-eligible users, then select up to K_max by queue/AoI urgency
            b_margins, r_scales = self.aci.get_margins(obs.queued_user_ids)
            b_usable = np.maximum(obs.observed_battery_j - b_margins, 0.0)
            e_stat = self.cfg.startup_energy_j
            eligible_idx = np.flatnonzero(b_usable > e_stat + self.admission_guard_j + 1e-9)
            if eligible_idx.size == 0:
                empty = np.zeros(0, dtype=np.float64)
                tau_chg = (
                    compute_gated_precharge(self.cfg, obs, b_usable, b_margins, np.zeros(0, dtype=int))
                    if self.adaptive_precharge
                    else 0.0
                )
                decisions.append(
                    CellDecision(np.zeros(0, dtype=int), empty, empty, empty, empty, empty, empty, precharge_s=tau_chg)
                )
                per_bs_ms.append((time.perf_counter() - t_bs0) * 1000.0)
                continue
            urgency = obs.queue_lengths[eligible_idx] + 0.2 * obs.aoi_slots[eligible_idx]
            order = eligible_idx[np.argsort(-urgency - 1e-6 * obs.distances_m[eligible_idx])]
            sel = order[: self.cfg.max_concurrent_users]

            uids = obs.queued_user_ids[sel]
            bits = obs.head_task_bits[sel]
            est_j = obs.observed_battery_j[sel]
            ch = obs.observed_channel[sel]
            bm = b_margins[sel]
            rs = r_scales[sel]

            # Dual-queue conservative Lyapunov weights matching Theorem 3 normalized units:
            # - energy_weights lambda_k = Z_hat_k / V penalizes device energy in 1D RF-breakpoint split
            # - throughput_weights w_k = u_k + Q_k / V_Q with normalized bit backlog Q_k = Q_bits / G_max
            z_hat = np.maximum(0.0, self.theta_j - np.maximum(est_j - bm, 0.0))
            energy_weights = z_hat / self.v_j
            thru_weights = _compute_thru_weights(obs, sel, self.cfg, v_q=self.v_q, q_weight=self.q_weight)

            tx_w = np.full(
                uids.size,
                self.cfg.tx_power_min_w if self.optimize_tx_power else self.cfg.tx_power_max_w,
                dtype=np.float64,
            )
            if self.split_profile is not None:
                x_out, y_out, f_out, bw_out, srv_out, p_out, tx_out, ee_mask = solve_discrete_split_cell(
                    self.cfg, self.split_profile, bits, est_j, ch, bm, rs, thru_weights, energy_weights,
                    optimize_tx_power=self.optimize_tx_power, dual_iters=4, binary_only=self.binary_only,
                    input_payload_bits=self.input_payload_bits,
                )
            else:
                alloc = solve_cell_coupled(
                    self.cfg,
                    bits,
                    est_j,
                    tx_w,
                    ch,
                    margin_j=bm,
                    weights=energy_weights,
                    throughput_weights=thru_weights,
                    rate_scale=rs,
                    optimize_tx_power=self.optimize_tx_power, binary_only=self.binary_only,
                )
                x_out, y_out, f_out = alloc.local_bits, alloc.remote_bits, alloc.frequency_hz
                bw_out, srv_out, p_out = alloc.bandwidth_hz, alloc.server_hz, alloc.tx_power_w
                tx_out, ee_mask = None, None

            tau_chg = (
                compute_gated_precharge(self.cfg, obs, b_usable, b_margins, sel)
                if self.adaptive_precharge
                else 0.0
            )

            decisions.append(
                CellDecision(
                    user_ids=uids,
                    local_bits=x_out,
                    remote_bits=y_out,
                    frequency_hz=f_out,
                    bandwidth_hz=bw_out,
                    server_hz=srv_out,
                    tx_power_w=p_out,
                    precharge_s=tau_chg,
                    alpha=0.5,
                    used_battery_margins_j=bm,
                    used_rate_eps=1.0 - rs,
                    used_bat_expert_margins=b_q_exp,
                    used_rate_expert_margins=r_q_exp,
                    tx_remote_bits=tx_out,
                    early_exit_mask=ee_mask,
                )
            )
            per_bs_ms.append((time.perf_counter() - t_bs0) * 1000.0)
        self.last_per_bs_times_ms = self.last_phase_a_ms = per_bs_ms
        self.last_phase_b_ms = [0.0] * len(per_bs_ms)
        return decisions

    def observe_feedback(self, feedback: dict[str, np.ndarray]) -> None:
        t_c0 = time.perf_counter()
        b_uids = feedback.get("bat_user_ids", feedback["user_ids"])
        r_uids = feedback.get("rate_user_ids", feedback["user_ids"])
        if b_uids.size > 0 or r_uids.size > 0:
            self.aci.update(
                b_uids,
                feedback["battery_residuals_j"],
                feedback["rate_overestimates"],
                used_battery_margins_j=feedback["used_battery_margins_j"],
                used_rate_eps=feedback["used_rate_eps"],
                used_bat_expert_margins=feedback.get("used_bat_expert_margins"),
                used_rate_expert_margins=feedback.get("used_rate_expert_margins"),
                rate_user_ids=r_uids,
            )
        self.aci.adapt_lag_buffer(self.delay_slots, self.noise_std_j)
        self.last_central_ms += (time.perf_counter() - t_c0) * 1000.0


class StaticRPDController:
    """Static WCL-style DPP baseline (fixed margin_j & rate_scale, optional FIFO=1 or fair chassis)."""

    def __init__(
        self,
        phys_cfg: PhysicalConfig,
        *,
        margin_j: float | None = None,
        rate_scale: float = 1.0,
        theta_j: float = 150e-6,
        v_j: float = 0.3e-6,
        fifo_single_user: bool = False,
        precharge_s: float = 0.0,
        adaptive_precharge: bool = False,
        optimize_tx_power: bool = False,
        discrete_split_model: str | None = None,
    ) -> None:
        self.cfg = phys_cfg
        self.margin_j = phys_cfg.battery_estimation_error_j if margin_j is None else float(margin_j)
        self.rate_scale = float(rate_scale)
        self.theta_j = float(theta_j)
        self.v_j = float(v_j)
        self.fifo_single_user = bool(fifo_single_user)
        self.precharge_s = float(precharge_s)
        self.adaptive_precharge = bool(adaptive_precharge)
        self.optimize_tx_power = bool(optimize_tx_power)
        self.split_profile = get_split_profile(discrete_split_model) if discrete_split_model else None

    def act(self, observations: list[CellObservation]) -> list[CellDecision]:
        decisions: list[CellDecision] = []
        k_max = 1 if self.fifo_single_user else self.cfg.max_concurrent_users
        e_stat = self.cfg.startup_energy_j
        use_fair = self.adaptive_precharge or self.optimize_tx_power
        for obs in observations:
            if obs.queued_user_ids.size == 0:
                empty = np.zeros(0, dtype=np.float64)
                decisions.append(CellDecision(np.zeros(0, dtype=int), empty, empty, empty, empty, empty, empty))
                continue

            b_margins = np.full(obs.queued_user_ids.size, self.margin_j, dtype=np.float64)
            usable_all = np.maximum(obs.observed_battery_j - b_margins, 0.0)
            if use_fair:
                eligible_idx = np.flatnonzero(usable_all > e_stat + 1e-9)
                if eligible_idx.size == 0:
                    empty = np.zeros(0, dtype=np.float64)
                    tau_chg = (
                        compute_gated_precharge(self.cfg, obs, usable_all, b_margins, np.zeros(0, dtype=int))
                        if self.adaptive_precharge
                        else self.precharge_s
                    )
                    decisions.append(
                        CellDecision(np.zeros(0, dtype=int), empty, empty, empty, empty, empty, empty, precharge_s=tau_chg)
                    )
                    continue
                urgency = obs.queue_lengths[eligible_idx] + 0.2 * obs.aoi_slots[eligible_idx]
                sel = eligible_idx[np.argsort(-urgency - 1e-6 * obs.distances_m[eligible_idx])][:k_max]
                bm = b_margins[sel]
                est_j = obs.observed_battery_j[sel]
                usable = np.maximum(est_j - bm, 0.0)
                z_hat = np.maximum(0.0, self.theta_j - usable)
                energy_weights = z_hat / self.v_j
                thru_weights = _compute_thru_weights(obs, sel, self.cfg)
                tx_w = np.full(
                    sel.size,
                    self.cfg.tx_power_min_w if self.optimize_tx_power else 0.5 * (self.cfg.tx_power_min_w + self.cfg.tx_power_max_w),
                )
            else:
                sel = np.arange(min(k_max, obs.queued_user_ids.size))
                bm = b_margins[sel]
                est_j = obs.observed_battery_j[sel]
                usable = np.maximum(est_j - bm, 0.0)
                energy_weights = np.maximum(0.0, self.theta_j - usable) / self.v_j
                thru_weights = np.ones(sel.size, dtype=np.float64)
                tx_w = np.full(sel.size, 0.5 * (self.cfg.tx_power_min_w + self.cfg.tx_power_max_w))

            uids = obs.queued_user_ids[sel]
            if self.split_profile is not None:
                rs_arr = np.full(sel.size, self.rate_scale, dtype=np.float64)
                x_out, y_out, f_out, bw_out, srv_out, p_out, tx_out, ee_mask = solve_discrete_split_cell(
                    self.cfg, self.split_profile, obs.head_task_bits[sel], est_j, obs.observed_channel[sel],
                    bm, rs_arr, thru_weights, energy_weights,
                    optimize_tx_power=self.optimize_tx_power, dual_iters=4,
                )
            else:
                alloc = solve_cell_coupled(
                    self.cfg, obs.head_task_bits[sel], est_j, tx_w, obs.observed_channel[sel],
                    margin_j=bm, weights=energy_weights, throughput_weights=thru_weights, rate_scale=self.rate_scale,
                    optimize_tx_power=self.optimize_tx_power,
                )
                x_out, y_out, f_out = alloc.local_bits, alloc.remote_bits, alloc.frequency_hz
                bw_out, srv_out, p_out = alloc.bandwidth_hz, alloc.server_hz, alloc.tx_power_w
                tx_out, ee_mask = None, None
            tau_chg = (
                compute_gated_precharge(self.cfg, obs, usable_all, b_margins, sel)
                if self.adaptive_precharge
                else self.precharge_s
            )
            decisions.append(
                CellDecision(
                    user_ids=uids,
                    local_bits=x_out,
                    remote_bits=y_out,
                    frequency_hz=f_out,
                    bandwidth_hz=bw_out,
                    server_hz=srv_out,
                    tx_power_w=p_out,
                    precharge_s=tau_chg,
                    alpha=0.5,
                    tx_remote_bits=tx_out,
                    early_exit_mask=ee_mask,
                )
            )
        return decisions

    def observe_feedback(self, feedback: dict[str, np.ndarray]) -> None:
        return None


class NonRobustDPPController(StaticRPDController):
    """Non-robust DPP baseline (margin_j = 0, rate_scale = 1.0)."""

    def __init__(self, phys_cfg: PhysicalConfig, **kwargs) -> None:
        super().__init__(phys_cfg, margin_j=0.0, rate_scale=1.0, **kwargs)


class BinaryOFDMAController:
    """Robust binary offloading baseline over equal sub-band/CPU shares."""

    def __init__(
        self,
        phys_cfg: PhysicalConfig,
        *,
        margin_j: float | None = None,
        rate_scale: float = 0.90,
        theta_j: float = 150e-6,
        v_j: float = 0.3e-6,
        adaptive_precharge: bool = False,
        discrete_split_model: str | None = None,
    ) -> None:
        self.cfg = phys_cfg
        self.margin_j = phys_cfg.battery_estimation_error_j if margin_j is None else float(margin_j)
        self.rate_scale = float(rate_scale)
        self.theta_j = float(theta_j)
        self.v_j = float(v_j)
        self.adaptive_precharge = bool(adaptive_precharge)
        self.split_profile = get_split_profile(discrete_split_model) if discrete_split_model else None

    def act(self, observations: list[CellObservation]) -> list[CellDecision]:
        decisions: list[CellDecision] = []
        for obs in observations:
            if obs.queued_user_ids.size == 0:
                empty = np.zeros(0, dtype=np.float64)
                decisions.append(CellDecision(np.zeros(0, dtype=int), empty, empty, empty, empty, empty, empty))
                continue
            sel = np.arange(min(self.cfg.max_concurrent_users, obs.queued_user_ids.size))
            uids = obs.queued_user_ids[sel]
            n = uids.size
            bw = np.full(n, self.cfg.bandwidth_hz / n)
            srv = np.full(n, self.cfg.server_hz / n)
            tx_w = np.full(n, 0.5 * (self.cfg.tx_power_min_w + self.cfg.tx_power_max_w))
            bm = np.full(n, self.margin_j)
            weights = np.maximum(0.0, self.theta_j - np.maximum(obs.observed_battery_j[sel] - bm, 0.0)) / self.v_j
            if self.split_profile is not None:
                thru_w = np.ones(n, dtype=np.float64) + obs.queue_lengths[sel] / 10.0
                rs_arr = np.full(n, self.rate_scale, dtype=np.float64)
                x_out, y_out, f_out, bw, srv, p_out, tx_out, ee_mask = solve_discrete_split_cell(
                    self.cfg, self.split_profile, obs.head_task_bits[sel], obs.observed_battery_j[sel],
                    obs.observed_channel[sel], bm, rs_arr, thru_w, weights,
                    bw_shares=bw, cpu_shares=srv, tx_power_w=tx_w, optimize_tx_power=False, dual_iters=0, binary_only=True,
                )
            else:
                alloc = solve_single_user(
                    self.cfg, obs.head_task_bits[sel], obs.observed_battery_j[sel], tx_w, obs.observed_channel[sel],
                    margin_j=bm, objective="binary", weight=weights, bandwidth_hz=bw, server_hz=srv, rate_scale=self.rate_scale,
                )
                x_out, y_out, f_out, p_out = alloc.local_bits, alloc.remote_bits, alloc.frequency_hz, tx_w
                tx_out, ee_mask = None, None
            b_margins_all = np.full(obs.queued_user_ids.size, self.margin_j, dtype=np.float64)
            usable_all = np.maximum(obs.observed_battery_j - b_margins_all, 0.0)
            tau_chg = (
                compute_gated_precharge(self.cfg, obs, usable_all, b_margins_all, sel)
                if self.adaptive_precharge
                else 0.0
            )
            decisions.append(
                CellDecision(
                    uids, x_out, y_out, f_out, bw, srv, p_out, precharge_s=tau_chg,
                    tx_remote_bits=tx_out, early_exit_mask=ee_mask,
                )
            )
        return decisions

    def observe_feedback(self, feedback: dict[str, np.ndarray]) -> None:
        return None


class LocalDVFSController:
    """Local-only DVFS baseline (y = 0)."""

    def __init__(self, phys_cfg: PhysicalConfig, *, margin_j: float | None = None) -> None:
        self.cfg = phys_cfg
        self.margin_j = phys_cfg.battery_estimation_error_j if margin_j is None else float(margin_j)

    def act(self, observations: list[CellObservation]) -> list[CellDecision]:
        decisions: list[CellDecision] = []
        for obs in observations:
            if obs.queued_user_ids.size == 0:
                empty = np.zeros(0, dtype=np.float64)
                decisions.append(CellDecision(np.zeros(0, dtype=int), empty, empty, empty, empty, empty, empty))
                continue
            sel = np.arange(min(self.cfg.max_concurrent_users, obs.queued_user_ids.size))
            uids = obs.queued_user_ids[sel]
            n = uids.size
            bw = np.full(n, self.cfg.bandwidth_hz / n)
            srv = np.full(n, self.cfg.server_hz / n)
            tx_w = np.full(n, self.cfg.tx_power_min_w)
            alloc = solve_single_user(
                self.cfg, obs.head_task_bits[sel], obs.observed_battery_j[sel], tx_w, obs.observed_channel[sel],
                margin_j=self.margin_j, objective="local_only", bandwidth_hz=bw, server_hz=srv,
            )
            decisions.append(
                CellDecision(uids, alloc.local_bits, alloc.remote_bits, alloc.frequency_hz, bw, srv, tx_w)
            )
        return decisions

    def observe_feedback(self, feedback: dict[str, np.ndarray]) -> None:
        return None


class WDROCantelliController:
    """Moment/Wasserstein Distributionally Robust chance-constrained RPD baseline.

    Refs (CCF-B):
    - Fan et al., IEEE Trans. Commun. (2023), doi:10.1109/TCOMM.2023.3269839
    - Ji et al., IEEE Trans. Wireless Commun. (2022), doi:10.1109/TWC.2022.3142685
    - Qian et al., Computer Networks (2025), doi:10.1016/j.comnet.2025.111597
    """

    def __init__(
        self,
        phys_cfg: PhysicalConfig,
        *,
        alpha: float = 0.01,
        window: int = 200,
        min_history: int = 10,
        init_battery_margin_j: float = 5e-6,
        init_rate_margin_frac: float = 0.10,
        wass_radius_bat_j: float = 0.5e-6,
        wass_radius_rate: float = 0.01,
        theta_j: float = 150e-6,
        v_j: float = 0.3e-6,
        adaptive_precharge: bool = True,
        optimize_tx_power: bool = True,
    ) -> None:
        self.cfg = phys_cfg
        self.alpha = float(alpha)
        self.kappa = float(np.sqrt((1.0 - self.alpha) / max(self.alpha, 1e-4)))
        self.min_history = int(min_history)
        self.init_bat_margin_j = float(init_battery_margin_j)
        self.init_rate_margin = float(init_rate_margin_frac)
        self.wass_radius_bat_j = float(wass_radius_bat_j)
        self.wass_radius_rate = float(wass_radius_rate)
        self.theta_j = float(theta_j)
        self.v_j = float(v_j)
        self.adaptive_precharge = bool(adaptive_precharge)
        self.optimize_tx_power = bool(optimize_tx_power)
        self.bat_cap_j = 35e-6
        self.rate_cap = 0.60
        self.bat_hist: deque[float] = deque(maxlen=int(window))
        self.rate_hist: deque[float] = deque(maxlen=int(window))

    def _current_margins(self) -> tuple[float, float]:
        if len(self.bat_hist) < self.min_history:
            b_m = self.init_bat_margin_j
        else:
            arr_b = np.asarray(self.bat_hist, dtype=np.float64)
            b_m = float(arr_b.mean() + self.kappa * arr_b.std(ddof=0) + self.wass_radius_bat_j)
        b_m = float(np.clip(b_m, 0.0, self.bat_cap_j))

        if len(self.rate_hist) < self.min_history:
            r_eps = self.init_rate_margin
        else:
            arr_r = np.asarray(self.rate_hist, dtype=np.float64)
            r_eps = float(arr_r.mean() + self.kappa * arr_r.std(ddof=0) + self.wass_radius_rate)
        r_eps = float(np.clip(r_eps, 0.0, self.rate_cap))
        return b_m, max(1.0 - r_eps, 0.05)

    def act(self, observations: list[CellObservation]) -> list[CellDecision]:
        b_m, r_scale = self._current_margins()
        e_stat = self.cfg.startup_energy_j
        decisions: list[CellDecision] = []
        for obs in observations:
            if obs.queued_user_ids.size == 0:
                empty = np.zeros(0, dtype=np.float64)
                decisions.append(CellDecision(np.zeros(0, dtype=int), empty, empty, empty, empty, empty, empty))
                continue
            b_margins_all = np.full(obs.queued_user_ids.size, b_m, dtype=np.float64)
            b_usable = np.maximum(obs.observed_battery_j - b_margins_all, 0.0)
            eligible_idx = np.flatnonzero(b_usable > e_stat + 1e-9)
            if eligible_idx.size == 0:
                empty = np.zeros(0, dtype=np.float64)
                tau_chg = (
                    compute_gated_precharge(self.cfg, obs, b_usable, b_margins_all, np.zeros(0, dtype=int))
                    if self.adaptive_precharge
                    else 0.0
                )
                decisions.append(CellDecision(np.zeros(0, dtype=int), empty, empty, empty, empty, empty, empty, precharge_s=tau_chg))
                continue
            urgency = obs.queue_lengths[eligible_idx] + 0.2 * obs.aoi_slots[eligible_idx]
            order = eligible_idx[np.argsort(-urgency - 1e-6 * obs.distances_m[eligible_idx])]
            sel = order[: self.cfg.max_concurrent_users]
            uids = obs.queued_user_ids[sel]
            n = uids.size
            bm = np.full(n, b_m, dtype=np.float64)
            est_j = obs.observed_battery_j[sel]
            z_hat = np.maximum(0.0, self.theta_j - np.maximum(est_j - bm, 0.0))
            energy_weights = z_hat / self.v_j
            thru_weights = _compute_thru_weights(obs, sel, self.cfg)
            tx_w = np.full(n, self.cfg.tx_power_min_w if self.optimize_tx_power else 0.5 * (self.cfg.tx_power_min_w + self.cfg.tx_power_max_w))
            alloc = solve_cell_coupled(
                self.cfg, obs.head_task_bits[sel], est_j, tx_w, obs.observed_channel[sel],
                margin_j=bm, weights=energy_weights, throughput_weights=thru_weights, rate_scale=r_scale,
                optimize_tx_power=self.optimize_tx_power,
            )
            tau_chg = (
                compute_gated_precharge(self.cfg, obs, b_usable, b_margins_all, sel)
                if self.adaptive_precharge
                else 0.0
            )
            decisions.append(
                CellDecision(
                    uids, alloc.local_bits, alloc.remote_bits, alloc.frequency_hz,
                    alloc.bandwidth_hz, alloc.server_hz, alloc.tx_power_w,
                    precharge_s=tau_chg,
                    used_battery_margins_j=bm, used_rate_eps=np.full(n, 1.0 - r_scale),
                )
            )
        return decisions

    def observe_feedback(self, feedback: dict[str, np.ndarray]) -> None:
        b_res = feedback["battery_residuals_j"]
        if b_res.size > 0:
            for br in b_res:
                self.bat_hist.append(abs(float(br)))
        r_res = feedback["rate_overestimates"]
        if r_res.size > 0:
            for rr in r_res:
                if np.isfinite(rr):
                    self.rate_hist.append(max(0.0, float(rr)))


class EmpBernsteinDROController(WDROCantelliController):
    """Bounded-support Empirical-Bernstein / quantile DRO comparator (supports unweighted or exp decay)."""

    def __init__(self, phys_cfg: PhysicalConfig, *, decay: float = 1.0, **kwargs) -> None:
        super().__init__(phys_cfg, **kwargs)
        self.decay = float(np.clip(decay, 0.5, 1.0))

    def _eb_bound(self, hist: deque[float], cap: float, init_m: float) -> float:
        if len(hist) < self.min_history:
            return init_m
        arr = np.asarray(hist, dtype=np.float64)
        log_term = float(np.log(2.0 / max(self.alpha, 1e-4)))
        if self.decay >= 0.9999:
            n = max(arr.size, 2)
            eb = float(
                arr.mean()
                + arr.std(ddof=1) * np.sqrt(2.0 * log_term / n)
                + (7.0 * cap * log_term) / (3.0 * (n - 1))
            )
            q_hi = float(np.quantile(arr, min(1.0, 1.0 - self.alpha), method="higher"))
        else:
            n = arr.size
            w = self.decay ** np.arange(n - 1, -1, -1, dtype=np.float64)
            w_sum = float(w.sum())
            w_norm = w / max(w_sum, 1e-12)
            n_eff = max(float((w_sum ** 2) / max(float(np.sum(w ** 2)), 1e-12)), 2.0)
            mean_w = float(np.sum(w_norm * arr))
            var_w = float(np.sum(w_norm * (arr - mean_w) ** 2) * (n_eff / max(n_eff - 1.0, 1.0)))
            eb = float(
                mean_w
                + float(np.sqrt(max(var_w, 0.0))) * np.sqrt(2.0 * log_term / n_eff)
                + (7.0 * cap * log_term) / (3.0 * (n_eff - 1.0))
            )
            q_hi = _weighted_quantile(arr, w, min(1.0, ((n_eff + 1.0) / n_eff) * (1.0 - self.alpha)))
        return float(np.clip(max(q_hi, eb), 0.0, cap))

    def _current_margins(self) -> tuple[float, float]:
        b_m = self._eb_bound(self.bat_hist, self.bat_cap_j, self.init_bat_margin_j)
        r_eps = self._eb_bound(self.rate_hist, self.rate_cap, self.init_rate_margin)
        return b_m, max(1.0 - r_eps, 0.05)


class EKFRPDController:
    """Parametric Gaussian EKF SoC & Gaussian rate-margin baseline wrapping EKFSoCBaseline."""

    def __init__(
        self,
        phys_cfg: PhysicalConfig,
        num_users: int,
        *,
        window: int = 100,
        theta_j: float = 150e-6,
        v_j: float = 0.3e-6,
        adaptive_precharge: bool = True,
        optimize_tx_power: bool = True,
    ) -> None:
        self.cfg = phys_cfg
        self.ekf = EKFSoCBaseline(num_users)
        self.rate_hist: deque[float] = deque(maxlen=int(window))
        self.theta_j = float(theta_j)
        self.v_j = float(v_j)
        self.adaptive_precharge = bool(adaptive_precharge)
        self.optimize_tx_power = bool(optimize_tx_power)

    def _rate_scale(self) -> float:
        if len(self.rate_hist) < 10:
            return 0.90
        arr = np.asarray(self.rate_hist, dtype=np.float64)
        r_eps = float(np.clip(arr.mean() + 2.576 * arr.std(ddof=0), 0.0, 0.60))
        return max(1.0 - r_eps, 0.05)

    def act(self, observations: list[CellObservation]) -> list[CellDecision]:
        r_scale = self._rate_scale()
        e_stat = self.cfg.startup_energy_j
        decisions: list[CellDecision] = []
        for obs in observations:
            if obs.queued_user_ids.size == 0:
                empty = np.zeros(0, dtype=np.float64)
                decisions.append(CellDecision(np.zeros(0, dtype=int), empty, empty, empty, empty, empty, empty))
                continue
            post_mean, sig3 = self.ekf.step(obs.queued_user_ids, obs.observed_battery_j)
            bm_all = np.maximum(sig3, 1e-6)
            usable = np.maximum(post_mean - bm_all, 0.0)
            eligible_idx = np.flatnonzero(usable > e_stat + 1e-9)
            if eligible_idx.size == 0:
                empty = np.zeros(0, dtype=np.float64)
                tau_chg = (
                    compute_gated_precharge(self.cfg, obs, usable, bm_all, np.zeros(0, dtype=int))
                    if self.adaptive_precharge
                    else 0.0
                )
                decisions.append(CellDecision(np.zeros(0, dtype=int), empty, empty, empty, empty, empty, empty, precharge_s=tau_chg))
                continue
            urgency = obs.queue_lengths[eligible_idx] + 0.2 * obs.aoi_slots[eligible_idx]
            order = eligible_idx[np.argsort(-urgency - 1e-6 * obs.distances_m[eligible_idx])]
            sel = order[: self.cfg.max_concurrent_users]
            uids = obs.queued_user_ids[sel]
            n = uids.size
            est_j = post_mean[sel]
            bm = bm_all[sel]
            z_hat = np.maximum(0.0, self.theta_j - np.maximum(est_j - bm, 0.0))
            energy_weights = z_hat / self.v_j
            thru_weights = _compute_thru_weights(obs, sel, self.cfg)
            tx_w = np.full(n, self.cfg.tx_power_min_w if self.optimize_tx_power else 0.5 * (self.cfg.tx_power_min_w + self.cfg.tx_power_max_w))
            alloc = solve_cell_coupled(
                self.cfg, obs.head_task_bits[sel], est_j, tx_w, obs.observed_channel[sel],
                margin_j=bm, weights=energy_weights, throughput_weights=thru_weights, rate_scale=r_scale,
                optimize_tx_power=self.optimize_tx_power,
            )
            tau_chg = (
                compute_gated_precharge(self.cfg, obs, usable, bm_all, sel)
                if self.adaptive_precharge
                else 0.0
            )
            decisions.append(
                CellDecision(
                    uids, alloc.local_bits, alloc.remote_bits, alloc.frequency_hz,
                    alloc.bandwidth_hz, alloc.server_hz, alloc.tx_power_w,
                    precharge_s=tau_chg,
                    used_battery_margins_j=bm, used_rate_eps=np.full(n, 1.0 - r_scale),
                )
            )
        return decisions

    def observe_feedback(self, feedback: dict[str, np.ndarray]) -> None:
        b_res = feedback["battery_residuals_j"]
        if b_res.size > 0:
            self.ekf.update_innovation(b_res)
        r_res = feedback["rate_overestimates"]
        if r_res.size > 0:
            for rr in r_res:
                if np.isfinite(rr):
                    self.rate_hist.append(max(0.0, float(rr)))


class ChannelAwareSplitController:
    """Channel-aware greedy DNN split-point baseline over MobileNetV3 layer profiles.

    Refs (CCF-B):
    - Jung & Lee, Computer Networks (2023), doi:10.1016/j.comnet.2023.109814
    - Said & Landsiedel, Computer Networks (2025), doi:10.1016/j.comnet.2025.111437
    - Li et al., IEEE Trans. Wireless Commun. (2025), doi:10.1109/TWC.2024.3518399
    """

    def __init__(
        self,
        phys_cfg: PhysicalConfig,
        *,
        split_model: str = "mobilenetv3_small",
        margin_j: float | None = None,
        rate_scale: float = 0.90,
        adaptive_precharge: bool = False,
        discrete_split: bool = False,
    ) -> None:
        self.cfg = phys_cfg
        self.split_profile = get_split_profile(split_model)
        self.margin_j = phys_cfg.battery_estimation_error_j if margin_j is None else float(margin_j)
        self.rate_scale = float(rate_scale)
        self.adaptive_precharge = bool(adaptive_precharge)
        self.discrete_split = bool(discrete_split)

    def act(self, observations: list[CellObservation]) -> list[CellDecision]:
        decisions: list[CellDecision] = []
        e_stat = self.cfg.startup_energy_j
        for obs in observations:
            if obs.queued_user_ids.size == 0:
                empty = np.zeros(0, dtype=np.float64)
                decisions.append(CellDecision(np.zeros(0, dtype=int), empty, empty, empty, empty, empty, empty))
                continue
            sel = np.arange(min(self.cfg.max_concurrent_users, obs.queued_user_ids.size))
            uids = obs.queued_user_ids[sel]
            n = uids.size
            bw = np.full(n, self.cfg.bandwidth_hz / n)
            srv = np.full(n, self.cfg.server_hz / n)
            tx_w = np.full(n, 0.5 * (self.cfg.tx_power_min_w + self.cfg.tx_power_max_w))
            rates = uplink_rate(bw, tx_w, obs.observed_channel[sel], self.cfg.noise_w, bandwidth_total_hz=self.cfg.bandwidth_hz) * self.rate_scale

            x_out = np.zeros(n, dtype=np.float64)
            y_out = np.zeros(n, dtype=np.float64)
            f_out = np.zeros(n, dtype=np.float64)
            tx_out = np.zeros(n, dtype=np.float64)
            ee_mask = np.zeros(n, dtype=bool)

            for i in range(n):
                bits_i = float(obs.head_task_bits[sel[i]])
                b_avail = max(float(obs.observed_battery_j[sel[i]]) - self.margin_j - e_stat, 0.0)
                if b_avail <= 0.0:
                    continue
                r_i = max(float(rates[i]), 1.0)
                best_e = np.inf
                best_choice = None

                if self.discrete_split:
                    if bits_i <= 1020.0:
                        cands = [self.split_profile[0]]
                    else:
                        cands = list(self.split_profile) + [
                            SplitPoint(99, "full_remote", 0.0, bits_i * max(self.cfg.cycles_per_bit, 1.0) * 14.0, bits_i, 0.674)
                        ]
                else:
                    cands = list(self.split_profile)
                for sp in cands:
                    # Physically consistent NPU-scaled local/edge cycles (14 MAdds/cycle)
                    # with serial 3-stage latency t_loc + t_ul + t_edge <= T for single-request split DNN.
                    tot_madds = max(sp.local_madds + sp.edge_madds, 1.0)
                    loc_cyc = sp.local_madds / 14.0
                    edge_cyc = sp.edge_madds / 14.0
                    tx_bits = float(sp.feature_bits)
                    has_loc = loc_cyc > 1e-9
                    has_rem = (tx_bits > 1e-9) or (edge_cyc > 1e-9)
                    t_rem = (tx_bits / r_i + edge_cyc / srv[i]) if has_rem else 0.0
                    t_avail_loc = self.cfg.deadline_s - t_rem if (has_loc and has_rem) else self.cfg.deadline_s
                    if t_rem > self.cfg.deadline_s + 1e-9 or (has_loc and t_avail_loc <= 1e-9):
                        continue
                    f_req = (loc_cyc / t_avail_loc) if has_loc else 0.0
                    if self.cfg.discrete_dvfs_hz and f_req > 0.0:
                        feas_f = [lvl for lvl in self.cfg.discrete_dvfs_hz if lvl >= f_req - 1e-6]
                        f_c = min(feas_f) if feas_f else np.inf
                    else:
                        f_c = f_req if f_req <= self.cfg.device_hz + 1e-6 else np.inf
                    if not np.isfinite(f_c):
                        continue
                    t_loc = (loc_cyc / f_c) if (has_loc and f_c > 0.0) else 0.0
                    t_tot = (t_loc + t_rem) if (has_loc and has_rem) else max(t_loc, t_rem)
                    if t_tot > self.cfg.deadline_s + 1e-9:
                        continue
                    e_c = self.cfg.capacitance * loc_cyc * (f_c**2) + (tx_w[i] / r_i) * tx_bits
                    if e_c <= b_avail + 1e-12 and e_c < best_e:
                        best_e = e_c
                        admit_eq = min(bits_i, (tot_madds / 14.0) / max(self.cfg.cycles_per_bit, 1.0))
                        loc_frac = float(sp.local_madds / tot_madds)
                        best_choice = (
                            admit_eq * loc_frac,
                            admit_eq * (1.0 - loc_frac),
                            f_c,
                            tx_bits,
                            bool(self.discrete_split and bits_i > 1020.0 and admit_eq < bits_i - 1e-6),
                        )

                if best_choice is not None:
                    x_out[i], y_out[i], f_out[i], tx_out[i], ee_mask[i] = best_choice
                elif not self.discrete_split:
                    alloc_fb = solve_single_user(
                        self.cfg, np.array([bits_i]), np.array([obs.observed_battery_j[sel[i]]]),
                        np.array([tx_w[i]]), np.array([obs.observed_channel[sel[i]]]),
                        margin_j=self.margin_j, objective="local_only",
                        bandwidth_hz=np.array([bw[i]]), server_hz=np.array([srv[i]]),
                    )
                    x_out[i] = float(alloc_fb.local_bits[0])
                    y_out[i] = float(alloc_fb.remote_bits[0])
                    f_out[i] = float(alloc_fb.frequency_hz[0])

            b_margins_all = np.full(obs.queued_user_ids.size, self.margin_j, dtype=np.float64)
            usable_all = np.maximum(obs.observed_battery_j - b_margins_all, 0.0)
            tau_chg = (
                compute_gated_precharge(self.cfg, obs, usable_all, b_margins_all, sel)
                if self.adaptive_precharge
                else 0.0
            )
            decisions.append(
                CellDecision(
                    uids, x_out, y_out, f_out, bw, srv, tx_w, precharge_s=tau_chg,
                    tx_remote_bits=tx_out if self.discrete_split else None,
                    early_exit_mask=ee_mask if self.discrete_split else None,
                )
            )
        return decisions

    def observe_feedback(self, feedback: dict[str, np.ndarray]) -> None:
        return None
