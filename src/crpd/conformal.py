"""Dual-Channel Adaptive Conformal Inference (ACI) and EKF SoC baseline."""

from __future__ import annotations

from collections import deque

import numpy as np

from crpd.config import ACIConfig


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Return finite-sample higher weighted quantile at level q in [0, 1]."""
    if values.size == 0:
        return 0.0
    if q <= 0.0:
        return float(np.min(values))
    if q >= 1.0:
        return float(np.max(values))
    order = np.argsort(values, kind="mergesort")
    sorted_vals = values[order]
    sorted_w = weights[order]
    total_w = float(np.sum(sorted_w))
    if total_w <= 0.0:
        return float(np.quantile(values, q, method="higher"))
    cdf = np.cumsum(sorted_w) / total_w
    idx = int(np.searchsorted(cdf, q, side="left"))
    idx = min(idx, sorted_vals.size - 1)
    return float(sorted_vals[idx])


class OnlineConformalCalibrator:
    """Dynamically-Tuned Exponentially-Weighted ACI (DtACI + Barber et al. 2023 weights)."""

    def __init__(
        self,
        alpha_target: float = 0.01,
        gamma: float = 0.05,
        window: int = 200,
        init_margin: float = 0.0,
        min_history: int = 10,
        max_margin: float | None = None,
        safety_inflation: float = 1.0,
        decay: float = 0.96,
        expert_gammas: tuple[float, ...] = (0.002, 0.005, 0.01, 0.02, 0.05),
        eta_mix: float = 4.0,
        sigma_share: float = 0.05,
        single_gamma: bool = False,
        unclipped_alpha: bool = True,
        noise_buffer: float = 0.0,
        randomized: bool = False,
        seed: int = 0,
    ) -> None:
        self.alpha_target = float(alpha_target)
        self.gamma = float(gamma)
        self.window = int(window)
        self.init_margin = float(init_margin)
        self.min_history = int(min_history)
        self.max_margin = max_margin
        self.safety_inflation = float(safety_inflation)
        self.decay = float(np.clip(decay, 0.5, 1.0))
        self.eta_mix = float(max(eta_mix, 0.0))
        self.sigma_share = float(np.clip(sigma_share, 0.0, 1.0))
        self.single_gamma = bool(single_gamma)
        self.unclipped_alpha = bool(unclipped_alpha)
        self.noise_buffer = float(max(noise_buffer, 0.0))
        self.randomized = bool(randomized)
        self.rng = np.random.default_rng(seed)

        if self.single_gamma:
            self.gammas = np.array([self.gamma], dtype=np.float64)
        else:
            gammas_list = list(expert_gammas)
            if not any(abs(g - self.gamma) < 1e-9 for g in gammas_list):
                gammas_list.append(self.gamma)
            self.gammas = np.asarray(sorted(gammas_list), dtype=np.float64)

        n_exp = self.gammas.size
        self.expert_alphas = np.full(n_exp, self.alpha_target, dtype=np.float64)
        self.expert_weights = np.full(n_exp, 1.0 / n_exp, dtype=np.float64)
        self.alpha_t = float(self.alpha_target)
        self.residuals: deque[float] = deque(maxlen=self.window)
        self.total_updates = 0
        self.total_errors = 0
        self.above_cap_count = 0
        self.clip_remainder_sum = np.zeros(n_exp, dtype=np.float64)
        self.pos_clip_remainder_sum = np.zeros(n_exp, dtype=np.float64)

    def _expert_margins(self) -> np.ndarray:
        """Compute per-expert calibrated margins q_{t,k} using weighted conformal quantiles."""
        n_exp = self.gammas.size
        if len(self.residuals) < self.min_history:
            margins = np.full(n_exp, self.init_margin, dtype=np.float64)
        else:
            arr = np.asarray(self.residuals, dtype=np.float64)
            n = arr.size
            w = self.decay ** np.arange(n - 1, -1, -1, dtype=np.float64)
            n_eff = float((w.sum() ** 2) / max(float(np.sum(w**2)), 1e-12))
            margins = np.empty(n_exp, dtype=np.float64)
            arr_max = float(np.max(arr))
            # Sort residuals once per call instead of once per expert
            order = np.argsort(arr, kind="mergesort")
            sorted_vals = arr[order]
            sorted_w = w[order]
            total_w = float(np.sum(sorted_w))
            cdf = (np.cumsum(sorted_w) / total_w) if total_w > 0.0 else None
            arr_min = float(sorted_vals[0])
            for k in range(n_exp):
                ak = float(self.expert_alphas[k])
                if ak <= 0.0:
                    if self.max_margin is not None:
                        qk = float(self.max_margin)
                    else:
                        qk = arr_max * self.safety_inflation
                elif ak >= 1.0:
                    qk = 0.0
                else:
                    q_adj = min(1.0, ((n_eff + 1.0) / max(n_eff, 1.0)) * (1.0 - ak))
                    if q_adj <= 0.0:
                        q_raw = arr_min
                    elif q_adj >= 1.0:
                        q_raw = arr_max
                    elif cdf is None:
                        q_raw = float(np.quantile(arr, q_adj, method="higher"))
                    else:
                        idx = min(int(np.searchsorted(cdf, q_adj, side="left")), sorted_vals.size - 1)
                        q_raw = float(sorted_vals[idx])
                    qk = q_raw * self.safety_inflation
                margins[k] = qk
        if self.max_margin is not None:
            margins = np.minimum(margins, self.max_margin)
        return np.maximum(margins, 0.0)

    def predict_margin(self, q_vec: np.ndarray | None = None) -> float:
        """Return DtACI margin q_t (+ optional OCV buffer) before truth (mixture or Theorem 2 randomized draw)."""
        if q_vec is None:
            q_vec = self._expert_margins()
        if self.randomized and q_vec.size > 1:
            w = self.expert_weights / max(float(np.sum(self.expert_weights)), 1e-12)
            m_idx = int(self.rng.choice(q_vec.size, p=w))
            margin = float(q_vec[m_idx]) + self.noise_buffer
        else:
            margin = float(np.dot(self.expert_weights, q_vec)) + self.noise_buffer
        if self.max_margin is not None:
            margin = min(margin, self.max_margin)
        return max(margin, 0.0)

    def update(
        self,
        residual: float,
        used_margin: float | None = None,
        used_expert_margins: np.ndarray | None = None,
    ) -> float:
        """Observe realized |error|, update Fixed-Share expert weights & per-expert alpha_{t+1}."""
        res = abs(float(residual))
        if self.max_margin is not None and res > self.max_margin + 1e-12:
            self.above_cap_count += 1
        q_vec = (
            self._expert_margins()
            if used_expert_margins is None
            else np.asarray(used_expert_margins, dtype=np.float64).reshape(-1)
        )
        margin = float(np.dot(self.expert_weights, q_vec)) if used_margin is None else float(used_margin)
        err = 1.0 if res > margin + 1e-12 else 0.0

        # Pinball loss at upper quantile tau = 1 - alpha_target + Fixed-Share mixing (Gibbs & Candes, JMLR 2024)
        n_exp = self.gammas.size
        if n_exp > 1 and self.sigma_share != 1.0:
            tau = 1.0 - self.alpha_target
            hist_max = float(max(self.residuals)) if self.residuals else 0.0
            scale = max(hist_max, self.init_margin, res, 1e-12)
            diff = res - q_vec
            pinball = np.where(diff >= 0.0, tau * diff, (1.0 - tau) * (-diff)) / scale
            w_bar = self.expert_weights * np.exp(-self.eta_mix * pinball)
            w_sum = float(np.sum(w_bar))
            if w_sum <= 1e-18 or not np.isfinite(w_sum):
                w_bar = np.full(n_exp, 1.0 / n_exp, dtype=np.float64)
            else:
                w_bar /= w_sum
            self.expert_weights = (1.0 - self.sigma_share) * w_bar + (self.sigma_share / n_exp)

        err_k = (res > q_vec + 1e-12).astype(np.float64)
        next_alphas = self.expert_alphas + self.gammas * (self.alpha_target - err_k)
        if self.unclipped_alpha and self.max_margin is not None:
            clipped = np.clip(next_alphas, -self.gammas, 1.0 + self.gammas)
        else:
            clipped = np.clip(next_alphas, 0.0, 1.0)
        clip_diff = clipped - next_alphas
        self.clip_remainder_sum += clip_diff
        self.pos_clip_remainder_sum += np.maximum(clip_diff, 0.0)
        self.expert_alphas = clipped
        self.alpha_t = float(np.dot(self.expert_weights, self.expert_alphas))

        self.residuals.append(res)
        self.total_updates += 1
        self.total_errors += int(err)
        return err

    def update_batch(
        self,
        residuals: np.ndarray,
        used_margins: np.ndarray | None = None,
        used_expert_margins: np.ndarray | None = None,
    ) -> None:
        """Vectorized per-slot batch update using decision-time per-expert quantiles when supplied."""
        res_arr = np.abs(np.asarray(residuals, dtype=np.float64))
        b_size = int(res_arr.size)
        if b_size == 0:
            return
        if self.max_margin is not None:
            self.above_cap_count += int(np.sum(res_arr > self.max_margin + 1e-12))
        if used_expert_margins is None:
            q_mat = np.broadcast_to(self._expert_margins()[None, :], (b_size, self.gammas.size))
        else:
            q_in = np.asarray(used_expert_margins, dtype=np.float64)
            q_mat = np.broadcast_to(q_in[None, :], (b_size, self.gammas.size)) if q_in.ndim == 1 else q_in
        if used_margins is None:
            margins = q_mat @ self.expert_weights
        else:
            margins = np.asarray(used_margins, dtype=np.float64)
        errs = res_arr > (margins + 1e-12)

        n_exp = self.gammas.size
        if n_exp > 1 and self.sigma_share != 1.0:
            tau = 1.0 - self.alpha_target
            hist_max = float(max(self.residuals)) if self.residuals else 0.0
            scale = max(hist_max, self.init_margin, float(np.max(res_arr)), 1e-12)
            diff = res_arr[:, None] - q_mat
            pinball = np.where(diff >= 0.0, tau * diff, (1.0 - tau) * (-diff)) / scale
            exp_losses = np.exp(-self.eta_mix * pinball)
            w = self.expert_weights.copy()
            sh_floor = self.sigma_share / n_exp
            one_minus_sh = 1.0 - self.sigma_share
            for b in range(b_size):
                w_bar = w * exp_losses[b]
                w_sum = float(np.sum(w_bar))
                if w_sum <= 1e-18 or not np.isfinite(w_sum):
                    w = np.full(n_exp, 1.0 / n_exp, dtype=np.float64)
                else:
                    w = one_minus_sh * (w_bar / w_sum) + sh_floor
            self.expert_weights = w

        err_k = (res_arr[:, None] > (q_mat + 1e-12)).astype(np.float64)
        next_alphas = self.expert_alphas + np.sum(self.alpha_target - err_k, axis=0) * self.gammas
        if self.unclipped_alpha and self.max_margin is not None:
            clipped = np.clip(next_alphas, -self.gammas, 1.0 + self.gammas)
        else:
            clipped = np.clip(next_alphas, 0.0, 1.0)
        clip_diff = clipped - next_alphas
        self.clip_remainder_sum += clip_diff
        self.pos_clip_remainder_sum += np.maximum(clip_diff, 0.0)
        self.expert_alphas = clipped
        self.alpha_t = float(np.dot(self.expert_weights, self.expert_alphas))

        self.residuals.extend(res_arr.tolist())
        self.total_updates += b_size
        self.total_errors += int(np.sum(errs))

    @property
    def empirical_miscoverage(self) -> float:
        if self.total_updates == 0:
            return 0.0
        return self.total_errors / self.total_updates


class DualChannelACI:
    """Coordinates battery-error and uplink-rate-error online conformal calibrators."""

    def __init__(self, num_users: int, cfg: ACIConfig, *, per_user: bool = False) -> None:
        self.num_users = int(num_users)
        self.cfg = cfg
        self.per_user = bool(per_user)
        n_trackers = self.num_users if self.per_user else 1

        self.bat_calibrators = [
            OnlineConformalCalibrator(
                alpha_target=cfg.alpha_battery,
                gamma=cfg.gamma_battery,
                window=cfg.window,
                init_margin=cfg.init_battery_margin_j,
                min_history=cfg.min_history,
                max_margin=cfg.battery_domain_cap_j,
                safety_inflation=cfg.safety_inflation,
                decay=cfg.decay,
                expert_gammas=cfg.expert_gammas,
                eta_mix=cfg.eta_mix,
                sigma_share=cfg.sigma_share,
                single_gamma=cfg.single_gamma,
                unclipped_alpha=True,
                noise_buffer=cfg.ocv_noise_buffer_j,
                randomized=cfg.randomized_selection,
                seed=cfg.selection_seed + idx,
            )
            for idx in range(n_trackers)
        ]
        self.rate_calibrators = [
            OnlineConformalCalibrator(
                alpha_target=cfg.alpha_rate,
                gamma=cfg.gamma_rate,
                window=cfg.window,
                init_margin=cfg.init_rate_margin_frac,
                min_history=cfg.min_history,
                max_margin=cfg.rate_domain_cap,
                safety_inflation=cfg.safety_inflation,
                decay=cfg.decay,
                expert_gammas=cfg.expert_gammas,
                eta_mix=cfg.eta_mix,
                sigma_share=cfg.sigma_share,
                single_gamma=cfg.single_gamma,
                unclipped_alpha=True,
                randomized=cfg.randomized_selection,
                seed=cfg.selection_seed + 1000 + idx,
            )
            for idx in range(n_trackers)
        ]

        self._version = 0
        self._margin_cache = {}
        self._expert_cache = None

    def _invalidate(self):
        self._version += 1
        self._margin_cache.clear()
        self._expert_cache = None

    def _predict_pair(self, idx: int) -> tuple[float, float]:
        key = (self._version, idx)
        randomized = self.cfg.randomized_selection
        if not randomized and key in self._margin_cache:
            return self._margin_cache[key]
        bq, rq = (None, None) if randomized or self.per_user else self._experts()
        b = self.bat_calibrators[idx].predict_margin(bq)
        r = self.rate_calibrators[idx].predict_margin(rq) if self.cfg.use_rate_channel else 0.0
        pair = (b, max(1.0 - r, 0.05))
        if not randomized:
            self._margin_cache[key] = pair
        return pair

    def get_margins(self, user_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (battery_margin_j, rate_scale_factor) arrays aligned with user_ids."""
        uids = np.asarray(user_ids, dtype=int)
        if not self.per_user:
            b, scale = self._predict_pair(0)
            return np.full(uids.shape, b), np.full(uids.shape, scale)
        pairs = np.array([self._predict_pair(int(u)) for u in uids.flat], dtype=float)
        b, scale = pairs.reshape(-1, 2).T
        return b.reshape(uids.shape), scale.reshape(uids.shape)

    def get_expert_margins(self) -> tuple[np.ndarray, np.ndarray]:
        """Copy decision-time thresholds so delayed feedback cannot mutate the cache."""
        b, r = self._experts()
        return b.copy(), r.copy()

    def _experts(self):
        if self._expert_cache is not None:
            return self._expert_cache
        b_q = self.bat_calibrators[0]._expert_margins().copy()
        r_q = (
            self.rate_calibrators[0]._expert_margins().copy()
            if self.cfg.use_rate_channel
            else np.zeros_like(self.rate_calibrators[0].gammas)
        )
        if not self.cfg.randomized_selection:
            self._expert_cache = (b_q, r_q)
        return b_q, r_q

    def update(
        self,
        user_ids: np.ndarray,
        battery_residuals_j: np.ndarray,
        rate_rel_overestimates: np.ndarray,
        used_battery_margins_j: np.ndarray | None = None,
        used_rate_eps: np.ndarray | None = None,
        used_bat_expert_margins: np.ndarray | None = None,
        used_rate_expert_margins: np.ndarray | None = None,
        rate_user_ids: np.ndarray | None = None,
    ) -> None:
        """Update calibrators from realized residuals after service (supporting separate B/R delays)."""
        self._invalidate()
        uids = np.asarray(user_ids, dtype=int)
        r_uids = uids if rate_user_ids is None else np.asarray(rate_user_ids, dtype=int)
        b_res = np.asarray(battery_residuals_j, dtype=np.float64)
        r_res = np.asarray(rate_rel_overestimates, dtype=np.float64)
        if not self.per_user:
            if b_res.size > 0:
                self.bat_calibrators[0].update_batch(
                    b_res,
                    used_margins=used_battery_margins_j,
                    used_expert_margins=used_bat_expert_margins,
                )
            valid_r = np.isfinite(r_res)
            if np.any(valid_r):
                rm_arr = None if used_rate_eps is None else np.asarray(used_rate_eps, dtype=np.float64)[valid_r]
                rq_arr = None
                if used_rate_expert_margins is not None:
                    rq_in = np.asarray(used_rate_expert_margins, dtype=np.float64)
                    rq_arr = rq_in[valid_r] if rq_in.ndim == 2 else rq_in
                self.rate_calibrators[0].update_batch(
                    r_res[valid_r],
                    used_margins=rm_arr,
                    used_expert_margins=rq_arr,
                )
            return
        for idx, u in enumerate(uids):
            tid = u if self.per_user else 0
            bm = None if used_battery_margins_j is None else float(used_battery_margins_j[idx])
            bq = None if used_bat_expert_margins is None else (used_bat_expert_margins[idx] if used_bat_expert_margins.ndim == 2 else used_bat_expert_margins)
            self.bat_calibrators[tid].update(b_res[idx], used_margin=bm, used_expert_margins=bq)
        for idx, u in enumerate(r_uids):
            tid = u if self.per_user else 0
            if np.isfinite(r_res[idx]):
                rm = None if used_rate_eps is None else float(used_rate_eps[idx])
                rq = None if used_rate_expert_margins is None else (used_rate_expert_margins[idx] if used_rate_expert_margins.ndim == 2 else used_rate_expert_margins)
                self.rate_calibrators[tid].update(r_res[idx], used_margin=rm, used_expert_margins=rq)

    def adapt_lag_buffer(self, delay_slots: int, noise_std_j: float) -> None:
        """Causal lag-predictive OCV cushion scaling with delay horizon D and residual dispersion."""
        if not self.cfg.lag_adaptive_ocv or (delay_slots <= 0 and noise_std_j <= 0.0):
            return
        self._invalidate()
        for cal in self.bat_calibrators:
            if cal.residuals:
                arr = np.asarray(cal.residuals, dtype=np.float64)
                iqr_spread = float(np.percentile(arr, 90) - np.percentile(arr, 50))
            else:
                iqr_spread = 0.5e-6
            lag_term = self.cfg.lag_burst_coeff * max(delay_slots, 0) * max(iqr_spread, 0.5e-6)
            noise_term = self.cfg.lag_noise_coeff * max(noise_std_j, 0.0)
            cal.noise_buffer = float(np.clip(noise_term + lag_term, 0.0, 12e-6))

    def summary(self) -> dict[str, float]:
        bat_miscov = np.mean([c.empirical_miscoverage for c in self.bat_calibrators])
        rate_miscov = np.mean([c.empirical_miscoverage for c in self.rate_calibrators])
        bat_margin = np.mean([c.predict_margin() for c in self.bat_calibrators])
        rate_margin = np.mean([c.predict_margin() for c in self.rate_calibrators])
        return {
            "aci_battery_miscoverage": float(bat_miscov),
            "aci_rate_miscoverage": float(rate_miscov),
            "aci_mean_battery_margin_uj": float(bat_margin * 1e6),
            "aci_mean_rate_margin_pct": float(rate_margin * 100.0),
        }


class EKFSoCBaseline:
    """Innovation-adaptive scalar Kalman filter baseline for battery SoC estimation."""

    def __init__(
        self,
        num_users: int,
        init_var: float = 2.5e-11,
        proc_var: float = 1e-12,
        meas_var: float = 1e-11,
        *,
        z_score: float = 2.576,
        max_margin_j: float = 35e-6,
        innov_decay: float = 0.92,
    ) -> None:
        self.mean = np.zeros(num_users, dtype=np.float64)
        self.var = np.full(num_users, init_var, dtype=np.float64)
        self.proc_var = float(proc_var)
        self.meas_var = float(meas_var)
        self.z_score = float(z_score)
        self.max_margin_j = float(max_margin_j)
        self.innov_decay = float(innov_decay)
        self.innov_var = float(meas_var)
        self.initialized = np.zeros(num_users, dtype=bool)

    def update_innovation(self, residuals_j: np.ndarray) -> None:
        """Adapt measurement/innovation variance online from realized OCV battery residuals."""
        res = np.asarray(residuals_j, dtype=np.float64)
        if res.size == 0:
            return
        for r in res:
            r2 = float(r) ** 2
            self.innov_var = self.innov_decay * self.innov_var + (1.0 - self.innov_decay) * r2
        self.meas_var = max(self.innov_var, 1e-12)
        self.proc_var = max(0.25 * self.innov_var, 1e-12)

    def current_margin_j(self) -> float:
        eff_std = float(np.sqrt(max(float(np.mean(self.var)), self.innov_var)))
        return float(np.clip(self.z_score * eff_std, 1e-6, self.max_margin_j))

    def step(self, user_ids: np.ndarray, obs_battery_j: np.ndarray, net_delta_j: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Predict & update SoC estimate; return (posterior_mean, adaptive_gaussian_margin)."""
        uids = np.asarray(user_ids, dtype=int)
        obs = np.asarray(obs_battery_j, dtype=np.float64)
        if net_delta_j is not None:
            self.mean[uids] = np.maximum(self.mean[uids] + net_delta_j, 0.0)
        for idx, u in enumerate(uids):
            if not self.initialized[u]:
                self.mean[u] = obs[idx]
                self.initialized[u] = True
            else:
                p_pred = self.var[u] + self.proc_var
                k_gain = p_pred / (p_pred + self.meas_var)
                self.mean[u] = max(self.mean[u] + k_gain * (obs[idx] - self.mean[u]), 0.0)
                self.var[u] = (1.0 - k_gain) * p_pred
        # Combine filter posterior variance with adaptive innovation variance for Gaussian 1-alpha margin
        eff_std = np.sqrt(np.maximum(self.var[uids], self.innov_var))
        margins = np.clip(self.z_score * eff_std, 1e-6, self.max_margin_j)
        return self.mean[uids], margins
