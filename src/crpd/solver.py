"""Exact single-user RF-breakpoint solver, Theorem 1 multi-user solver, and PyTorch SafeProjectionLayer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from crpd.config import PhysicalConfig

EPS = 1e-12


@dataclass(frozen=True)
class Allocation:
    """Feasible dispatch output for one or more users."""

    local_bits: np.ndarray
    remote_bits: np.ndarray
    frequency_hz: np.ndarray
    bandwidth_hz: np.ndarray
    server_hz: np.ndarray
    tx_power_w: np.ndarray

    @property
    def admitted_bits(self) -> np.ndarray:
        return self.local_bits + self.remote_bits


def uplink_rate(
    bandwidth_hz: np.ndarray | float,
    tx_power_w: np.ndarray | float,
    effective_channel: np.ndarray | float,
    noise_w: float,
    *,
    bandwidth_total_hz: float | None = None,
) -> np.ndarray:
    """Shannon uplink rate (bit/s) accounting for per-user bandwidth scaling."""
    bw = np.asarray(bandwidth_hz, dtype=np.float64)
    p = np.asarray(tx_power_w, dtype=np.float64)
    ch = np.asarray(effective_channel, dtype=np.float64)
    bw_ref = bw if bandwidth_total_hz is None else float(bandwidth_total_hz)
    # Noise power in sub-band scales linearly with bandwidth fraction bw / bw_ref.
    sub_noise = np.maximum(noise_w * (bw / np.maximum(bw_ref, EPS)), 1e-24)
    return bw * np.log2(1.0 + np.maximum(p * ch, 0.0) / sub_noise)


def rectifier_dc_power(cfg: PhysicalConfig, rx_power_w: np.ndarray | float) -> np.ndarray:
    """Boshkovska (2015) nonlinear rectifier curve with optional P2110B sensitivity threshold."""
    rx = np.asarray(rx_power_w, dtype=np.float64)
    omega = 1.0 / (1.0 + np.exp(cfg.eh_a * cfg.eh_b_w))
    psi = cfg.eh_max_w / (1.0 + np.exp(-cfg.eh_a * (rx - cfg.eh_b_w)))
    dc = np.maximum((psi - cfg.eh_max_w * omega) / (1.0 - omega), 0.0)
    if cfg.enforce_rx_sensitivity:
        dc = np.where(rx >= cfg.p2110b_sensitivity_w, dc, 0.0)
    return dc


def harvested_energy(cfg: PhysicalConfig, pulse_time_s: np.ndarray | float, rx_power_w: np.ndarray | float) -> np.ndarray:
    """Harvested DC energy (J) over WPT pulse duration."""
    return rectifier_dc_power(cfg, rx_power_w) * np.asarray(pulse_time_s, dtype=np.float64)


def service_limits(
    cfg: PhysicalConfig,
    tx_w: np.ndarray | float,
    eff_channel: np.ndarray | float,
    *,
    bandwidth_hz: np.ndarray | float | None = None,
    server_hz: np.ndarray | float | None = None,
    rate_scale: np.ndarray | float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (a, b, L, U, worst_case_rate) for given per-user (W_k, F_k, p_k)."""
    bw = np.full_like(np.asarray(tx_w, dtype=np.float64), cfg.bandwidth_hz) if bandwidth_hz is None else np.asarray(bandwidth_hz, dtype=np.float64)
    srv = np.full_like(np.asarray(tx_w, dtype=np.float64), cfg.server_hz) if server_hz is None else np.asarray(server_hz, dtype=np.float64)
    c = cfg.cycles_per_bit
    t_dl = cfg.deadline_s

    rate_nom = uplink_rate(bw, tx_w, eff_channel, cfg.noise_w, bandwidth_total_hz=cfg.bandwidth_hz)
    # A safe divisor must never create fictitious upload capacity.
    calibrated = rate_nom * np.asarray(rate_scale, dtype=np.float64)
    rate_worst = np.maximum(calibrated, 1.0)
    a = np.full_like(rate_worst, cfg.capacitance * c**3 / (t_dl**2), dtype=np.float64)
    b = np.asarray(tx_w, dtype=np.float64) / rate_worst
    l_cap = np.full_like(rate_worst, t_dl * cfg.device_hz / c, dtype=np.float64)
    u_cap = t_dl / (1.0 / rate_worst + c / np.maximum(srv, 1.0))
    u_cap = np.where(calibrated >= 1.0, u_cap, 0.0)
    return a, b, l_cap, u_cap, rate_worst


def _snap_discrete_dvfs(
    cfg: PhysicalConfig,
    x_cont: np.ndarray,
    y_cont: np.ndarray,
    b_cost: np.ndarray,
    dyn_budget: np.ndarray,
    u_cap: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Snap continuous frequency f=cx/T onto discrete DVFS grid preserving 0% energy/deadline violation."""
    levels = np.sort(np.asarray(cfg.discrete_dvfs_hz, dtype=np.float64))
    c = cfg.cycles_per_bit
    t_dl = cfg.deadline_s
    x_out = np.zeros_like(x_cont, dtype=np.float64)
    y_out = np.minimum(y_cont, u_cap).copy()
    f_out = np.zeros_like(x_cont, dtype=np.float64)

    for idx in range(x_cont.size):
        xi = float(x_cont.flat[idx])
        yi = float(y_out.flat[idx])
        bud = float(dyn_budget.flat[idx])
        bc = float(b_cost.flat[idx])
        if xi <= 1e-9:
            x_out.flat[idx] = 0.0
            f_out.flat[idx] = 0.0
            continue
        rem_bud = max(bud - bc * yi, 0.0)
        f_req = c * xi / t_dl
        # Pick smallest discrete frequency >= f_req if affordable; otherwise largest affordable level.
        higher = levels[levels >= f_req - 1e-6]
        chosen_f = 0.0
        chosen_x = 0.0
        if higher.size > 0:
            cand_f = float(higher[0])
            e_req = cfg.capacitance * c * xi * (cand_f**2)
            if e_req <= rem_bud + 1e-15:
                chosen_f = cand_f
                chosen_x = xi
        if chosen_f == 0.0:
            # Find discrete level maximizing feasible local bits within rem_bud and t_dl.
            for lvl in levels:
                max_x_time = t_dl * float(lvl) / c
                max_x_eng = rem_bud / max(cfg.capacitance * c * (float(lvl) ** 2), EPS)
                feas_x = min(xi, max_x_time, max_x_eng)
                if feas_x >= chosen_x:
                    chosen_x = feas_x
                    chosen_f = float(lvl)
        x_out.flat[idx] = chosen_x
        f_out.flat[idx] = chosen_f if chosen_x > 1e-9 else 0.0
    return x_out, y_out, f_out


def solve_single_user(
    cfg: PhysicalConfig,
    task_bits: np.ndarray | float,
    observed_battery_j: np.ndarray | float,
    tx_w: np.ndarray | float,
    eff_channel: np.ndarray | float,
    *,
    margin_j: np.ndarray | float = 0.0,
    objective: str = "weighted",
    weight: np.ndarray | float = 0.0,
    bandwidth_hz: np.ndarray | float | None = None,
    server_hz: np.ndarray | float | None = None,
    rate_scale: np.ndarray | float = 1.0,
) -> Allocation:
    """Exact Proposition 1-2 per-user robust split with static power & optional discrete DVFS."""
    bits = np.atleast_1d(np.asarray(task_bits, dtype=np.float64))
    est_j = np.broadcast_to(np.asarray(observed_battery_j, dtype=np.float64), bits.shape)
    m_j = np.broadcast_to(np.asarray(margin_j, dtype=np.float64), bits.shape)
    p_tx = np.broadcast_to(np.asarray(tx_w, dtype=np.float64), bits.shape)
    ch = np.broadcast_to(np.asarray(eff_channel, dtype=np.float64), bits.shape)
    bw = np.full(bits.shape, cfg.bandwidth_hz) if bandwidth_hz is None else np.broadcast_to(np.asarray(bandwidth_hz, dtype=np.float64), bits.shape)
    srv = np.full(bits.shape, cfg.server_hz) if server_hz is None else np.broadcast_to(np.asarray(server_hz, dtype=np.float64), bits.shape)
    r_scale = np.broadcast_to(np.asarray(rate_scale, dtype=np.float64), bits.shape)

    b_minus = np.maximum(est_j - m_j, 0.0)
    static_j = cfg.startup_energy_j
    dyn_budget = np.where(b_minus >= static_j, b_minus - static_j, 0.0)

    a, b, l_cap, u_cap, rate_w = service_limits(
        cfg, p_tx, ch, bandwidth_hz=bw, server_hz=srv, rate_scale=r_scale
    )

    if objective == "local_only":
        local = np.minimum(np.minimum(bits, l_cap), np.cbrt(dyn_budget / a))
        remote = np.zeros_like(local)
    elif objective == "binary":
        local_cand = np.minimum(bits, np.minimum(l_cap, np.cbrt(dyn_budget / a)))
        remote_cand = np.minimum(bits, np.minimum(u_cap, dyn_budget / b))
        w = np.broadcast_to(np.asarray(weight, dtype=np.float64), bits.shape)
        upload = remote_cand / rate_w
        bs_extra = cfg.bs_power_w * np.maximum(np.minimum(upload, cfg.active_wpt_max_s) - cfg.charge_window_s, 0.0) + cfg.edge_j_per_bit * remote_cand
        dev_diff = b * remote_cand - a * (local_cand**3)
        scale = np.maximum(1.0, w)
        dw = np.divide(w, scale, out=np.ones_like(w), where=np.isfinite(w))
        remote_cheaper = bs_extra / scale + dw * dev_diff < 0.0
        use_remote = (remote_cand > local_cand) | ((remote_cand == local_cand) & remote_cheaper)
        local = np.where(use_remote, 0.0, local_cand)
        remote = np.where(use_remote, remote_cand, 0.0)
    else:
        # Proposition 1: closed-form maximum admitted workload q*.
        x0 = np.sqrt(b / (3.0 * a))
        xb = np.cbrt(np.maximum(dyn_budget - b * u_cap, 0.0) / a)
        x_cap = np.minimum(l_cap, np.cbrt(dyn_budget / a))
        xp = np.minimum(np.maximum(x0, xb), x_cap)
        q_max_y = np.minimum(u_cap, np.maximum(dyn_budget - a * (xp**3), 0.0) / b)
        target = np.minimum(bits, xp + q_max_y)
        target = np.where(dyn_budget > 0.0, target, 0.0)

        upper = np.minimum(target, l_cap)
        lower = np.minimum(np.maximum(0.0, target - u_cap), upper)
        xm = np.clip(x0, lower, upper)

        if objective == "device":
            local = xm
        elif objective in ("base_station", "weighted"):
            if objective == "base_station":
                local = upper.copy()
            else:
                w = np.broadcast_to(np.asarray(weight, dtype=np.float64), bits.shape)
                d1 = cfg.edge_j_per_bit
                d2 = d1 + cfg.bs_power_w / rate_w
                inv_w = np.divide(1.0, w, out=np.zeros_like(w), where=w > 0.0)
                x1 = np.sqrt((b + d1 * inv_w) / (3.0 * a))
                x2 = np.sqrt((b + d2 * inv_w) / (3.0 * a))
                x_bp = target - rate_w * cfg.charge_window_s
                x_stat = np.minimum(x2, np.maximum(x1, x_bp))
                local = np.where(w == 0.0, upper, np.clip(x_stat, lower, upper))

            need_search = (a * (local**3) + b * (target - local)) > dyn_budget
            if np.any(need_search):
                lo = xm[need_search]
                hi = local[need_search]
                t_s = target[need_search]
                b_s = b[need_search]
                a_s = a[need_search]
                bud_s = dyn_budget[need_search]
                for _ in range(36):
                    mid = 0.5 * (lo + hi)
                    feas = a_s * (mid**3) + b_s * (t_s - mid) <= bud_s
                    lo = np.where(feas, mid, lo)
                    hi = np.where(feas, hi, mid)
                local[need_search] = lo

            if objective == "weighted" and cfg.active_wpt_max_s < cfg.deadline_s:
                # With a shorter illumination cap the RF objective is the lower
                # envelope of the original cost and a constant RF plateau.
                # The plateau minimizer x1 is between xm and the old optimum.
                plateau = np.minimum(local, np.maximum(xm, x1))
                def cost(x):
                    y = target - x
                    active = np.minimum(cfg.active_wpt_max_s, np.maximum(cfg.charge_window_s, y / rate_w))
                    return (cfg.edge_j_per_bit * y + cfg.bs_power_w * active
                            + w * (a * x**3 + b * y))
                local = np.where((w > 0) & (cost(plateau) < cost(local)), plateau, local)
        else:
            raise ValueError(f"Unknown objective: {objective}")
        remote = np.maximum(target - local, 0.0)

    if cfg.discrete_dvfs_hz is not None:
        local, remote, freq = _snap_discrete_dvfs(cfg, local, remote, b, dyn_budget, u_cap)
    else:
        freq = local * cfg.cycles_per_bit / cfg.deadline_s

    return Allocation(local, remote, freq, bw, srv, p_tx)


def closed_form_optimal_tx_power(
    cfg: PhysicalConfig,
    remote_bits: np.ndarray,
    eff_channel: np.ndarray,
    bandwidth_hz: np.ndarray,
    server_hz: np.ndarray,
    rate_scale: np.ndarray,
    local_bits: np.ndarray,
    task_bits: np.ndarray,
    dyn_budget: np.ndarray,
) -> np.ndarray:
    """Closed-form minimum-energy transmit power matching exact offloading deadline slack."""
    n = remote_bits.size
    p_opt = np.full(n, cfg.tx_power_min_w, dtype=np.float64)
    c = cfg.cycles_per_bit
    for i in range(n):
        y_i = float(remote_bits[i])
        if y_i <= 1e-9:
            p_opt[i] = cfg.tx_power_min_w
            continue
        bw_i = max(float(bandwidth_hz[i]), 1.0)
        srv_i = max(float(server_hz[i]), 1.0)
        rs_i = max(float(rate_scale[i]), 1e-6)
        ch_i = max(float(eff_channel[i]), 1e-24)
        sub_noise = max(cfg.noise_w * (bw_i / max(cfg.bandwidth_hz, 1.0)), 1e-24)
        admitted_i = float(local_bits[i]) + y_i

        # Rate needed to finish exactly within deadline_s under worst-case rate_scale
        if admitted_i >= float(task_bits[i]) - 1e-6:
            t_rem_avail = max(cfg.deadline_s - c * y_i / srv_i, 1e-9)
            r_req = y_i / (rs_i * t_rem_avail)
            snr_req = (2.0 ** min(r_req / bw_i, 40.0)) - 1.0
            p_opt[i] = float(np.clip(snr_req * sub_noise / ch_i, cfg.tx_power_min_w, cfg.tx_power_max_w))
        else:
            # Partial task admission: boost above tx_power_min only if delay-bound (spare energy left)
            r_at_min = float(uplink_rate(bw_i, cfg.tx_power_min_w, ch_i, cfg.noise_w, bandwidth_total_hz=cfg.bandwidth_hz)) * rs_i
            u_cap_min = cfg.deadline_s / (1.0 / max(r_at_min, 1.0) + c / srv_i)
            if y_i >= 0.99 * u_cap_min:
                r_at_max = float(uplink_rate(bw_i, cfg.tx_power_max_w, ch_i, cfg.noise_w, bandwidth_total_hz=cfg.bandwidth_hz)) * rs_i
                u_cap_max = cfg.deadline_s / (1.0 / max(r_at_max, 1.0) + c / srv_i)
                y_target = min(max(float(task_bits[i]) - float(local_bits[i]), y_i), u_cap_max)
                t_rem_avail = max(cfg.deadline_s - c * y_target / srv_i, 1e-9)
                r_req = y_target / (rs_i * t_rem_avail)
                snr_req = (2.0 ** min(r_req / bw_i, 40.0)) - 1.0
                p_opt[i] = float(np.clip(snr_req * sub_noise / ch_i, cfg.tx_power_min_w, cfg.tx_power_max_w))
            else:
                p_opt[i] = cfg.tx_power_min_w
    return p_opt


def solve_cell_coupled(
    cfg: PhysicalConfig,
    task_bits: np.ndarray,
    observed_battery_j: np.ndarray,
    tx_w: np.ndarray,
    eff_channel: np.ndarray,
    *,
    margin_j: np.ndarray,
    weights: np.ndarray,
    throughput_weights: np.ndarray | None = None,
    rate_scale: np.ndarray | float = 1.0,
    bw_shares: np.ndarray | None = None,
    cpu_shares: np.ndarray | None = None,
    total_bandwidth_hz: float | None = None,
    total_server_hz: float | None = None,
    dual_iters: int = 4,
    optimize_tx_power: bool = False,
    binary_only: bool = False,
) -> Allocation:
    """Theorem 1 multi-user coupled solver within one cell sharing (W_tot, F_tot).

    ``weights`` is the per-user device-vs-BS energy penalty multiplier lambda_k = Z_hat_k / V
    used inside the 1D RF-breakpoint solver; ``throughput_weights`` (defaulting to ``weights``
    for backward compatibility) is the utility+backlog weight w_k = u_k + Q_k / V_Q used in
    the outer (W_k, F_k) primal-dual allocation loop.
    """
    bits = np.asarray(task_bits, dtype=np.float64)
    n = bits.size
    w_tot = cfg.bandwidth_hz if total_bandwidth_hz is None else float(total_bandwidth_hz)
    f_tot = cfg.server_hz if total_server_hz is None else float(total_server_hz)

    if n == 0:
        empty = np.zeros(0, dtype=np.float64)
        return Allocation(empty, empty, empty, empty, empty, empty)

    energy_w = np.asarray(weights, dtype=np.float64)
    thru_w = energy_w if throughput_weights is None else np.asarray(throughput_weights, dtype=np.float64)

    p_cur = np.full(n, cfg.tx_power_min_w, dtype=np.float64) if optimize_tx_power else np.asarray(tx_w, dtype=np.float64)
    ch_arr = np.asarray(eff_channel, dtype=np.float64)
    est_arr = np.asarray(observed_battery_j, dtype=np.float64)
    m_arr = np.broadcast_to(np.asarray(margin_j, dtype=np.float64), bits.shape)
    r_arr = np.broadcast_to(np.asarray(rate_scale, dtype=np.float64), bits.shape)
    static_j = cfg.startup_energy_j
    dyn_budget = np.maximum(np.maximum(est_arr - m_arr, 0.0) - static_j, 0.0)

    def _run_coupled(p_vec: np.ndarray) -> Allocation:
        if n == 1:
            bw = np.array([w_tot], dtype=np.float64)
            srv = np.array([f_tot], dtype=np.float64)
            return solve_single_user(
                cfg, bits, est_arr, p_vec, ch_arr,
                margin_j=m_arr, objective="binary" if binary_only else "weighted", weight=energy_w,
                bandwidth_hz=bw, server_hz=srv, rate_scale=r_arr,
            )

        if bw_shares is None:
            raw_bw = np.maximum(bits, 1.0)
            bw_frac = raw_bw / raw_bw.sum()
        else:
            raw_bw = np.maximum(np.asarray(bw_shares, dtype=np.float64), 1e-4)
            bw_frac = raw_bw / raw_bw.sum()

        if cpu_shares is None:
            raw_cpu = np.maximum(bits, 1.0)
            cpu_frac = raw_cpu / raw_cpu.sum()
        else:
            raw_cpu = np.maximum(np.asarray(cpu_shares, dtype=np.float64), 1e-4)
            cpu_frac = raw_cpu / raw_cpu.sum()

        bw = np.maximum(bw_frac * w_tot, 1e3)
        bw *= w_tot / bw.sum()
        srv = np.maximum(cpu_frac * f_tot, 1e6)
        srv *= f_tot / srv.sum()

        alloc = solve_single_user(
            cfg, bits, est_arr, p_vec, ch_arr,
            margin_j=m_arr, objective="binary" if binary_only else "weighted", weight=energy_w,
            bandwidth_hz=bw, server_hz=srv, rate_scale=r_arr,
        )
        if bw_shares is None and cpu_shares is None and dual_iters > 0:
            # Monotonically improving primal-dual allocation over coupled (W_k, F_k) simplices
            best_inner_alloc = alloc
            best_inner_obj = float(np.sum(thru_w * alloc.admitted_bits))
            demand_prior = np.maximum(bits, 1.0) / max(float(bits.sum()), 1.0)
            for it in range(dual_iters):
                rem = alloc.remote_bits
                if rem.sum() <= 1e-6:
                    break
                r_eff = np.maximum(
                    uplink_rate(bw, p_vec, ch_arr, cfg.noise_w, bandwidth_total_hz=w_tot) * r_arr,
                    1.0,
                )
                off_delay = np.where(
                    rem > 1e-6,
                    rem / r_eff + cfg.cycles_per_bit * rem / np.maximum(srv, 1.0),
                    0.0,
                )
                # Sensitivity wrt bandwidth and server CPU shares driven by throughput_weights w_k
                bw_sens = np.where(
                    rem > 1e-6,
                    thru_w * (rem / np.maximum(bw / w_tot, 1e-3)) * (1.0 + 2.0 * off_delay / max(cfg.deadline_s, 1e-6)),
                    0.0,
                ) + 0.15 * demand_prior * float(np.mean(thru_w))
                s_w = np.maximum(bw_sens, 1e-6)
                s_w /= s_w.sum()

                cpu_sens = np.where(
                    rem > 1e-6,
                    thru_w * (cfg.cycles_per_bit * rem / np.maximum(srv / f_tot, 1e-3)),
                    0.0,
                ) + 0.15 * demand_prior * float(np.mean(thru_w))
                s_f = np.maximum(cpu_sens, 1e-6)
                s_f /= s_f.sum()

                step_sz = 0.55 / np.sqrt(it + 1.0)
                cur_bw_f = np.maximum(bw / w_tot, 1e-4)
                bw_log_step = np.clip(step_sz * (s_w / cur_bw_f - 1.0), -1.2, 1.2)
                bw = np.maximum(bw * np.exp(bw_log_step), 1e3)
                bw *= w_tot / bw.sum()

                cur_cpu_f = np.maximum(srv / f_tot, 1e-4)
                cpu_log_step = np.clip(step_sz * (s_f / cur_cpu_f - 1.0), -1.2, 1.2)
                srv = np.maximum(srv * np.exp(cpu_log_step), 1e6)
                srv *= f_tot / srv.sum()

                alloc = solve_single_user(
                    cfg, bits, est_arr, p_vec, ch_arr,
                    margin_j=m_arr, objective="binary" if binary_only else "weighted", weight=energy_w,
                    bandwidth_hz=bw, server_hz=srv, rate_scale=r_arr,
                )
                obj_val = float(np.sum(thru_w * alloc.admitted_bits))
                if obj_val >= best_inner_obj - 1e-9:
                    best_inner_obj = obj_val
                    best_inner_alloc = alloc
            alloc = best_inner_alloc
        return alloc

    best_alloc = _run_coupled(p_cur)
    if optimize_tx_power:
        def _eval_obj(al: Allocation) -> tuple[float, float]:
            r_w = np.maximum(
                uplink_rate(al.bandwidth_hz, al.tx_power_w, ch_arr, cfg.noise_w, bandwidth_total_hz=cfg.bandwidth_hz) * r_arr,
                1.0,
            )
            e_dev = float(
                np.sum(cfg.capacitance * cfg.cycles_per_bit * al.local_bits * (al.frequency_hz**2) + (al.tx_power_w / r_w) * al.remote_bits)
            )
            return float(np.sum(al.admitted_bits)), -e_dev

        best_score = _eval_obj(best_alloc)
        for _ in range(1):
            p_cand = closed_form_optimal_tx_power(
                cfg,
                best_alloc.remote_bits,
                ch_arr,
                best_alloc.bandwidth_hz,
                best_alloc.server_hz,
                r_arr,
                best_alloc.local_bits,
                bits,
                dyn_budget,
            )
            cand_alloc = _run_coupled(p_cand)
            cand_score = _eval_obj(cand_alloc)
            if cand_score[0] > best_score[0] + 1e-6 or (abs(cand_score[0] - best_score[0]) <= 1e-6 and cand_score[1] > best_score[1]):
                best_alloc = cand_alloc
                best_score = cand_score
    return best_alloc


class _SafeProjectionFn(torch.autograd.Function):
    """Differentiable analytical projection wrapper via bounded central differences."""

    @staticmethod
    def forward(
        ctx,
        raw_weights: torch.Tensor,
        bw_logits: torch.Tensor,
        cpu_logits: torch.Tensor,
        tx_power_w: torch.Tensor,
        cfg: PhysicalConfig,
        task_bits: np.ndarray,
        observed_battery_j: np.ndarray,
        eff_channel: np.ndarray,
        margin_j: np.ndarray,
        rate_scale: np.ndarray,
    ) -> tuple[torch.Tensor, ...]:
        bw_shares = torch.softmax(bw_logits, dim=0).detach().cpu().numpy()
        cpu_shares = torch.softmax(cpu_logits, dim=0).detach().cpu().numpy()
        w_np = raw_weights.detach().cpu().numpy()
        p_np = np.clip(tx_power_w.detach().cpu().numpy().astype(np.float64),
                       cfg.tx_power_min_w, cfg.tx_power_max_w)

        alloc = solve_cell_coupled(
            cfg, task_bits, observed_battery_j, p_np, eff_channel,
            margin_j=margin_j, weights=w_np, rate_scale=rate_scale,
            bw_shares=bw_shares, cpu_shares=cpu_shares, dual_iters=0,
        )
        ctx.save_for_backward(raw_weights, bw_logits, cpu_logits, tx_power_w)
        ctx.meta = (cfg, task_bits, observed_battery_j, eff_channel, margin_j, rate_scale)
        device = raw_weights.device
        # Dispatch the solver's tuple in double precision, including its final
        # normalized shares. Only the surrogate loss uses the input dtype.
        tensors = tuple(torch.tensor(v, device=device, dtype=torch.float64) for v in (
            alloc.local_bits, alloc.remote_bits, alloc.frequency_hz,
            alloc.bandwidth_hz, alloc.server_hz, alloc.tx_power_w))
        ctx.mark_non_differentiable(*tensors[3:])
        return tensors

    @staticmethod
    def backward(ctx, grad_x: torch.Tensor, grad_y: torch.Tensor, grad_f: torch.Tensor, *_):
        raw_weights, bw_logits, cpu_logits, tx_power_w = ctx.saved_tensors
        cfg, bits, est_j, ch, m_j, r_scale = ctx.meta
        eps = 1e-2

        w_np = raw_weights.detach().cpu().numpy().astype(np.float64)
        bw_frac = torch.softmax(bw_logits, dim=0).detach().cpu().numpy().astype(np.float64)
        cpu_frac = torch.softmax(cpu_logits, dim=0).detach().cpu().numpy().astype(np.float64)
        p_np = tx_power_w.detach().cpu().numpy().astype(np.float64)

        bw_base = np.maximum(bw_frac * cfg.bandwidth_hz, 1e3)
        bw_base *= cfg.bandwidth_hz / bw_base.sum()
        srv_base = np.maximum(cpu_frac * cfg.server_hz, 1e6)
        srv_base *= cfg.server_hz / srv_base.sum()

        def eval_su(w_v: np.ndarray, bw_v: np.ndarray, srv_v: np.ndarray, p_v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            al = solve_single_user(
                cfg, bits, est_j, p_v, ch,
                margin_j=m_j, objective="weighted", weight=w_v,
                bandwidth_hz=bw_v, server_hz=srv_v, rate_scale=r_scale,
            )
            return al.local_bits, al.remote_bits, al.frequency_hz

        gx = grad_x.detach().cpu().numpy().astype(np.float64)
        gy = grad_y.detach().cpu().numpy().astype(np.float64)
        gf = grad_f.detach().cpu().numpy().astype(np.float64)

        # 1. Exact decoupled gradient wrt raw_weights (2 calls)
        dw = eps * np.maximum(1.0, np.abs(w_np))
        w_p = w_np + dw
        w_m = np.maximum(0.0, w_np - dw)
        xp, yp, fp = eval_su(w_p, bw_base, srv_base, p_np)
        xm, ym, fm = eval_su(w_m, bw_base, srv_base, p_np)
        denom_w = np.maximum(w_p - w_m, 1e-9)
        g_w = (gx * (xp - xm) + gy * (yp - ym) + gf * (fp - fm)) / denom_w

        # 2. Decoupled share gradient wrt bw_shares + analytical softmax VJP (2 calls)
        db = eps * np.maximum(bw_frac, 0.05)
        bw_p = np.maximum((bw_frac + db) * cfg.bandwidth_hz, 1e3)
        bw_m = np.maximum((bw_frac - db) * cfg.bandwidth_hz, 1e3)
        xp, yp, fp = eval_su(w_np, bw_p, srv_base, p_np)
        xm, ym, fm = eval_su(w_np, bw_m, srv_base, p_np)
        denom_b = np.maximum((bw_p - bw_m) / max(cfg.bandwidth_hz, 1.0), 1e-9)
        g_bw_share = (gx * (xp - xm) + gy * (yp - ym) + gf * (fp - fm)) / denom_b
        g_bw_logits = bw_frac * (g_bw_share - float(np.dot(bw_frac, g_bw_share)))

        # 3. Decoupled share gradient wrt cpu_shares + analytical softmax VJP (2 calls)
        dc = eps * np.maximum(cpu_frac, 0.05)
        srv_p = np.maximum((cpu_frac + dc) * cfg.server_hz, 1e6)
        srv_m = np.maximum((cpu_frac - dc) * cfg.server_hz, 1e6)
        xp, yp, fp = eval_su(w_np, bw_base, srv_p, p_np)
        xm, ym, fm = eval_su(w_np, bw_base, srv_m, p_np)
        denom_c = np.maximum((srv_p - srv_m) / max(cfg.server_hz, 1.0), 1e-9)
        g_cpu_share = (gx * (xp - xm) + gy * (yp - ym) + gf * (fp - fm)) / denom_c
        g_cpu_logits = cpu_frac * (g_cpu_share - float(np.dot(cpu_frac, g_cpu_share)))

        # 4. Exact decoupled gradient wrt tx_power_w (2 calls)
        dp = eps * 0.01
        p_p = p_np + dp
        p_m = np.maximum(0.0, p_np - dp)
        xp, yp, fp = eval_su(w_np, bw_base, srv_base, p_p)
        xm, ym, fm = eval_su(w_np, bw_base, srv_base, p_m)
        denom_p = np.maximum(p_p - p_m, 1e-9)
        g_p = (gx * (xp - xm) + gy * (yp - ym) + gf * (fp - fm)) / denom_p

        return (
            torch.tensor(g_w, device=raw_weights.device, dtype=raw_weights.dtype),
            torch.tensor(g_bw_logits, device=bw_logits.device, dtype=bw_logits.dtype),
            torch.tensor(g_cpu_logits, device=cpu_logits.device, dtype=cpu_logits.dtype),
            torch.tensor(g_p, device=tx_power_w.device, dtype=tx_power_w.dtype),
            None, None, None, None, None, None,
        )


class SafeProjectionLayer(nn.Module):
    """Hard-safety projection layer mapping neural outputs onto feasible C-RPD actions."""

    def __init__(self, cfg: PhysicalConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        raw_weights: torch.Tensor,
        bw_logits: torch.Tensor,
        cpu_logits: torch.Tensor,
        tx_power_w: torch.Tensor,
        task_bits: np.ndarray,
        observed_battery_j: np.ndarray,
        eff_channel: np.ndarray,
        margin_j: np.ndarray,
        rate_scale: np.ndarray,
        *,
        return_allocation: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        result = _SafeProjectionFn.apply(
            raw_weights,
            bw_logits,
            cpu_logits,
            tx_power_w,
            self.cfg,
            task_bits,
            observed_battery_j,
            eff_channel,
            margin_j,
            rate_scale,
        )
        if return_allocation:
            return result
        return tuple(t.to(raw_weights.dtype) for t in result[:3])
