"""C-RPD-GNN: Pure-PyTorch Graph Attention coordinator + Differentiable SafeProjectionLayer."""

from __future__ import annotations

from collections import deque
import time
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from crpd.config import ACIConfig, PhysicalConfig
from crpd.conformal import DualChannelACI
from crpd.controllers import compute_gated_precharge, solve_discrete_split_cell
from crpd.env import CellDecision, CellObservation
from crpd.solver import SafeProjectionLayer, solve_cell_coupled, uplink_rate
from crpd.traces import get_split_profile

USER_FEAT_DIM = 7
CROSS_CELL_FEAT_DIM = 8


class GraphAttentionLayer(nn.Module):
    """Lightweight permutation-equivariant GAT layer over dynamic cell/user graphs."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.lin = nn.Linear(in_dim, out_dim, bias=False)
        self.att_src = nn.Parameter(torch.empty(out_dim))
        self.att_dst = nn.Parameter(torch.empty(out_dim))
        nn.init.xavier_uniform_(self.lin.weight)
        nn.init.uniform_(self.att_src, -0.05, 0.05)
        nn.init.uniform_(self.att_dst, -0.05, 0.05)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """x: (N, in_dim), adj: (N, N) binary/weighted adjacency with self-loops."""
        h = self.lin(x)
        s = (h * self.att_src).sum(dim=-1, keepdim=True)
        d = (h * self.att_dst).sum(dim=-1, keepdim=True).T
        scores = F.leaky_relu(s + d, negative_slope=0.2)
        mask = adj > 0
        scores = scores.masked_fill(~mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        return F.elu(attn @ h)


class CrossCellGATPolicy(nn.Module):
    """Cross-cell interference-aware residual GAT outputting zero-initialized refinements."""

    def __init__(self, feat_dim: int = CROSS_CELL_FEAT_DIM, hidden_dim: int = 32) -> None:
        super().__init__()
        self.gat1 = GraphAttentionLayer(feat_dim, hidden_dim)
        self.gat2 = GraphAttentionLayer(hidden_dim, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim + feat_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 4),  # [delta_log_w, delta_bw, delta_cpu, delta_log_p]
        )
        # Near-zero init on final linear layer: starts close to prior while keeping GAT backbone gradients live.
        nn.init.uniform_(self.head[-1].weight, -0.02, 0.02)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, node_feats: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = self.gat1(node_feats, adj)
        h = self.gat2(h, adj)
        return self.head(torch.cat([node_feats, h], dim=-1))


class NodePolicy(nn.Module):
    """Same initialized linear maps and output head, without attention."""
    def __init__(self, backbone):
        super().__init__()
        self.lin1, self.lin2 = backbone.gat1.lin, backbone.gat2.lin
        self.head = backbone.head

    def forward(self, x, adj=None):
        h = F.elu(self.lin2(F.elu(self.lin1(x))))
        return self.head(torch.cat([x, h], dim=-1))


def neighbor_summary(x, cells, n_cells):
    """One mean eight-feature vector per active cell to each active grid neighbor."""
    active, idx = np.unique(cells, return_inverse=True)
    if len(active) < 2:
        return x, 0
    width = int(np.ceil(np.sqrt(n_cells)))
    y, z = active // width, active % width
    neighbor = (np.abs(y[:, None]-y)+np.abs(z[:, None]-z)==1).astype(np.float32)
    count = int(neighbor.sum())
    if not count:
        return x, 0
    pool = (active[:, None]==cells).astype(np.float32)
    pool /= pool.sum(axis=1,keepdims=True)
    neighbor /= np.maximum(1.,neighbor.sum(axis=1,keepdims=True))
    return x + .5*(neighbor @ (pool @ x))[idx], count*x.shape[1]*4


class CRPDGNNController:
    """C-RPD-GNN controller with Dual-Channel ACI + Cross-Cell Residual GAT + SafeProjectionLayer."""

    def __init__(
        self,
        phys_cfg: PhysicalConfig,
        aci_cfg: ACIConfig,
        num_users: int,
        *,
        hidden_dim: int = 32,
        lr: float = 2.5e-3,
        theta_j: float = 150e-6,
        v_j: float = 0.3e-6,
        fast_prior: bool = False,
        zero_residual: bool = False,
        reuse_overlap: float = 0.2,
        superframe_interval: int = 1,
        e_pen_w: float = 0.02,
        discrete_split_model: str | None = None,
        seed: int = 42,
        structure: str = "full",
        use_leak: bool = True,
    ) -> None:
        torch.manual_seed(seed)
        self.cfg = phys_cfg
        self.aci = DualChannelACI(num_users, aci_cfg, per_user=False)
        if structure not in ("mlp","self","intra","full","summary"):
            raise ValueError(structure)
        self.structure, self.use_leak = structure, use_leak
        backbone = CrossCellGATPolicy(CROSS_CELL_FEAT_DIM, hidden_dim)
        self.policy = NodePolicy(backbone) if structure in ("mlp","summary") else backbone
        self.safe_layer = SafeProjectionLayer(phys_cfg)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)
        self.theta_j = float(theta_j)
        self.v_j = float(v_j)
        self.fast_prior = bool(fast_prior)
        self.zero_residual = bool(zero_residual)
        self.reuse_overlap = float(reuse_overlap)
        self.superframe_interval = max(int(superframe_interval), 1)
        self.e_pen_w = float(e_pen_w)
        self.split_profile = get_split_profile(discrete_split_model) if discrete_split_model else None
        self._sf_step = 0
        self._cached_deltas: dict[int, np.ndarray] = {}
        self.last_gat_ms = 0.0
        self.last_local_proj_ms = 0.0
        self.last_backhaul_bytes = 0
        self.last_per_bs_times_ms: list[float] = []
        self.last_central_ms: float = 0.0
        self.rollout_buffer: list[dict] = []

    def reset_superframe(self) -> None:
        """Reset superframe counter and cached cross-cell residuals between episodes."""
        self._sf_step = 0
        self._cached_deltas.clear()
        self.last_backhaul_bytes = 0

    def _build_cell_features(
        self, obs: CellObservation, sel: np.ndarray, b_usable: np.ndarray, r_scales: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.use_leak and obs.cross_cell_ul_gains is not None and obs.cross_cell_ul_gains.shape[0] == obs.queued_user_ids.size:
            gains_sel = obs.cross_cell_ul_gains[sel]
            h_self = np.maximum(gains_sel[:, obs.cell_id], 1e-18)
            h_other = np.maximum(np.sum(gains_sel, axis=1) - gains_sel[:, obs.cell_id], 0.0)
            interf_leak = np.log10(1.0 + 100.0 * (h_other / h_self))
        else:
            interf_leak = np.zeros(sel.size, dtype=np.float64)

        feats = np.column_stack([
            b_usable[sel] / max(self.cfg.battery_initial_max_j, 1e-9),
            obs.head_task_bits[sel] / max(self.cfg.max_bits, 1.0),
            np.log10(np.maximum(obs.observed_channel[sel], 1e-15) * 1e6 + 1.0),
            obs.queue_lengths[sel] / 10.0,
            obs.aoi_slots[sel] / 10.0,
            obs.distances_m[sel] / max(self.cfg.coverage_radius_m, 1.0),
            r_scales[sel],
            interf_leak,
        ]).astype(np.float32)
        return feats, interf_leak.astype(np.float32)

    def act(self, observations: list[CellObservation], *, deterministic: bool = True) -> list[CellDecision]:
        e_stat = self.cfg.startup_energy_j
        n_cells = len(observations)
        cell_meta: list[dict | None] = [None] * n_cells
        decisions: list[CellDecision | None] = [None] * n_cells

        joint_feats: list[np.ndarray] = []
        joint_cells: list[int] = []
        joint_h_vec: list[np.ndarray] = []
        self.last_summary_bytes = 0
        self.last_cross_edges = 0
        self.last_phase_a_ms = per_bs_phase_a_ms = [0.0] * n_cells
        self.last_phase_b_ms = [0.0] * n_cells
        self.last_backhaul_bytes = 0

        # Step A: Local ACI admission, gated pre-charge, and prior per cell (parallelizable per BS)
        for c_idx, obs in enumerate(observations):
            t_bs0 = time.perf_counter()
            if obs.queued_user_ids.size == 0:
                empty = np.zeros(0, dtype=np.float64)
                decisions[c_idx] = CellDecision(np.zeros(0, dtype=int), empty, empty, empty, empty, empty, empty)
                per_bs_phase_a_ms[c_idx] = (time.perf_counter() - t_bs0) * 1000.0
                continue

            b_margins, r_scales = self.aci.get_margins(obs.queued_user_ids)
            b_usable = np.maximum(obs.observed_battery_j - b_margins, 0.0)
            eligible_idx = np.flatnonzero(b_usable > e_stat + 1e-9)
            if eligible_idx.size == 0:
                empty = np.zeros(0, dtype=np.float64)
                tau_chg = compute_gated_precharge(self.cfg, obs, b_usable, b_margins, np.zeros(0, dtype=int))
                decisions[c_idx] = CellDecision(
                    np.zeros(0, dtype=int), empty, empty, empty, empty, empty, empty, precharge_s=tau_chg
                )
                per_bs_phase_a_ms[c_idx] = (time.perf_counter() - t_bs0) * 1000.0
                continue

            urgency = obs.queue_lengths[eligible_idx] + 0.2 * obs.aoi_slots[eligible_idx]
            sel = eligible_idx[np.argsort(-urgency - 1e-6 * obs.distances_m[eligible_idx])][: self.cfg.max_concurrent_users]
            uids = obs.queued_user_ids[sel]
            bits = obs.head_task_bits[sel]
            est_j = obs.observed_battery_j[sel]
            ch = obs.observed_channel[sel]
            bm = b_margins[sel]
            rs = r_scales[sel]

            z_hat = np.maximum(0.0, self.theta_j - np.maximum(est_j - bm, 0.0))
            w_prior = z_hat / self.v_j
            u_k = (
                obs.head_task_utility[sel]
                if (obs.head_task_utility is not None and obs.head_task_utility.size == obs.queued_user_ids.size)
                else np.ones(uids.size, dtype=np.float64)
            )
            q_norm = (
                obs.queued_bits_sum[sel] / max(self.cfg.max_bits, 1.0)
                if (obs.queued_bits_sum is not None and obs.queued_bits_sum.size == obs.queued_user_ids.size)
                else obs.queue_lengths[sel]
            )
            thru_prior = u_k + q_norm / 10.0
            if self.fast_prior:
                dem_s = np.maximum(bits * thru_prior, 1.0)
                dem_s /= dem_s.sum()
                bw_prior = np.maximum(dem_s * self.cfg.bandwidth_hz, 1e3)
                bw_prior *= self.cfg.bandwidth_hz / bw_prior.sum()
                cpu_prior = np.maximum(dem_s * self.cfg.server_hz, 1e6)
                cpu_prior *= self.cfg.server_hz / cpu_prior.sum()
                p_prior = np.full(uids.size, self.cfg.tx_power_min_w, dtype=np.float64)
            else:
                p_init = np.full(uids.size, self.cfg.tx_power_min_w, dtype=np.float64)
                prior_alloc = solve_cell_coupled(
                    self.cfg, bits, est_j, p_init, ch,
                    margin_j=bm, weights=w_prior, throughput_weights=thru_prior, rate_scale=rs, optimize_tx_power=True,
                )
                bw_prior = prior_alloc.bandwidth_hz
                cpu_prior = prior_alloc.server_hz
                p_prior = prior_alloc.tx_power_w

            feats_c, leak_c = self._build_cell_features(obs, sel, b_usable, r_scales)
            tau_chg = compute_gated_precharge(self.cfg, obs, b_usable, b_margins, sel)

            start_idx = sum(arr.shape[0] for arr in joint_feats)
            k_c = sel.size
            joint_feats.append(feats_c)
            joint_cells.extend([c_idx] * k_c)
            if obs.cross_cell_ul_gains is not None and obs.cross_cell_ul_gains.shape[0] == obs.queued_user_ids.size:
                h_mat_c = obs.cross_cell_ul_gains[sel]
                raw_self_h = np.maximum(h_mat_c[:, obs.cell_id], 1e-18)
            else:
                h_mat_c = np.zeros((k_c, n_cells), dtype=np.float64)
                h_mat_c[:, obs.cell_id] = np.maximum(ch, 1e-12)
                raw_self_h = np.maximum(ch, 1e-12)
            joint_h_vec.append(h_mat_c)

            cell_meta[c_idx] = {
                "slice": slice(start_idx, start_idx + k_c),
                "uids": uids,
                "bits": bits,
                "est_j": est_j,
                "ch": ch,
                "raw_self_h": raw_self_h,
                "bm": bm,
                "rs": rs,
                "b_usable_sel": b_usable[sel],
                "leak": leak_c,
                "w_prior": w_prior,
                "thru_prior": thru_prior,
                "bw_prior": bw_prior,
                "cpu_prior": cpu_prior,
                "p_prior": p_prior,
                "tau_chg": tau_chg,
            }
            per_bs_phase_a_ms[c_idx] = (time.perf_counter() - t_bs0) * 1000.0

        if not joint_feats:
            self.last_gat_ms = 0.0
            self.last_local_proj_ms = float(sum(per_bs_phase_a_ms))
            self.last_per_bs_times_ms = per_bs_phase_a_ms
            self.last_central_ms = 0.0
            return [d for d in decisions if d is not None]

        # Step B: Build joint multi-cell graph & run GAT (or reuse cached superframe residuals)
        t_gat0 = time.perf_counter()
        use_cached_sf = deterministic and (self.superframe_interval > 1) and ((self._sf_step % self.superframe_interval) != 0)
        if not use_cached_sf:
            features = np.concatenate(joint_feats, axis=0)
            if self.structure == "summary":
                features, self.last_summary_bytes = neighbor_summary(features, np.asarray(joint_cells), n_cells)
            feats_all = torch.from_numpy(features)
            h_mat = np.concatenate(joint_h_vec, axis=0)
            cell_arr = np.asarray(joint_cells, dtype=int)
            m_nodes = cell_arr.size
            adj_all = None
            if self.structure in ("self", "intra", "full"):
                local = cell_arr[:, None] == cell_arr[None, :]
                adj = np.eye(m_nodes,dtype=bool) if self.structure == "self" else local
                if self.structure == "full" and h_mat.shape[1] == n_cells:
                    own = np.maximum(h_mat[np.arange(m_nodes), cell_arr], 1e-18)
                    cross = h_mat[:, cell_arr] >= 0.03 * own[None, :]
                    adj = local | cross | cross.T
                    self.last_cross_edges = int(np.count_nonzero(adj & ~local))
                adj_all = torch.from_numpy(adj.astype(np.float32))
        else:
            cell_arr = np.asarray(joint_cells, dtype=int)
            m_nodes = cell_arr.size
            h_mat = np.zeros((m_nodes, n_cells), dtype=np.float64)

        with torch.set_grad_enabled(not deterministic):
            self.last_gat_ms = 0.0
            if self.zero_residual:
                delta_all = torch.zeros((m_nodes, 4), dtype=torch.float32)
            elif use_cached_sf:
                all_uids = np.concatenate([m["uids"] for m in cell_meta if m is not None])
                cached_arr = np.vstack([self._cached_deltas.get(int(u), np.zeros(4, dtype=np.float32)) for u in all_uids])
                delta_all = torch.tensor(cached_arr, dtype=torch.float32)
            else:
                t_fwd0 = time.perf_counter()
                delta_all = self.policy(feats_all, adj_all)
                self.last_gat_ms = (time.perf_counter() - t_fwd0) * 1000.0
                if deterministic and self.superframe_interval > 1:
                    d_np = delta_all.detach().cpu().numpy()
                    all_uids = np.concatenate([m["uids"] for m in cell_meta if m is not None])
                    for u_id, d_vec in zip(all_uids, d_np):
                        self._cached_deltas[int(u_id)] = d_vec.copy()
            t_gat1 = time.perf_counter()
            central_phase_b_ms = (t_gat1 - t_gat0) * 1000.0
            self.last_central_ms = central_phase_b_ms
            # Centralized Xn/backhaul payload per refresh: 8 float32 features + up to 4 neighbor gains + 4 float32 output deltas per active UE (~64 B/UE)
            self.last_backhaul_bytes = 0 if (self.zero_residual or use_cached_sf) else (
                int(m_nodes * 64) if self.structure == "full" else self.last_summary_bytes)
            self._sf_step += 1
            step_x, step_y, step_f, step_p, step_bw, step_leak, step_ch, step_rs, step_tw, step_lw = [], [], [], [], [], [], [], [], [], []
            t_proj0 = time.perf_counter()

            # Step C: Apply residual refinements + hard safety projection per cell (parallelizable per BS)
            for c_idx, meta in enumerate(cell_meta):
                if meta is None:
                    continue
                t_c_proj0 = time.perf_counter()
                delta_c = delta_all[meta["slice"]]
                w_prior_t = torch.tensor(np.maximum(meta["w_prior"], 1e-3), dtype=torch.float32)
                bw_prior_t = torch.tensor(meta["bw_prior"] / max(self.cfg.bandwidth_hz, 1.0), dtype=torch.float32)
                cpu_prior_t = torch.tensor(meta["cpu_prior"] / max(self.cfg.server_hz, 1.0), dtype=torch.float32)
                p_prior_t = torch.tensor(meta["p_prior"], dtype=torch.float32)

                logit_scale = 1.8 if self.fast_prior else 0.6
                weights_t = w_prior_t * torch.exp(0.8 * torch.tanh(delta_c[:, 0]))
                bw_logits_t = torch.log(bw_prior_t.clamp_min(1e-4)) + logit_scale * torch.tanh(delta_c[:, 1])
                cpu_logits_t = torch.log(cpu_prior_t.clamp_min(1e-4)) + logit_scale * torch.tanh(delta_c[:, 2])
                if self.fast_prior:
                    # Identical power mapping for both C-RPD-GNN-Fast and zero-residual C-RPD-FastPrior
                    # (at delta=0, sigmoid(-3.6) = 0.0266 -> ~10.8 mW) so FastPrior isolates the GAT residual alone.
                    tx_power_t = self.cfg.tx_power_min_w + (
                        self.cfg.tx_power_max_w - self.cfg.tx_power_min_w
                    ) * torch.sigmoid(2.0 * delta_c[:, 3] - 3.6)
                else:
                    tx_power_t = torch.clamp(
                        p_prior_t * torch.exp(0.6 * torch.tanh(delta_c[:, 3])),
                        self.cfg.tx_power_min_w,
                        self.cfg.tx_power_max_w,
                    )

                bits = meta["bits"]
                est_j = meta["est_j"]
                ch = meta["ch"]
                bm = meta["bm"]
                rs = meta["rs"]

                if not deterministic:
                    full = self.safe_layer(
                        weights_t, bw_logits_t, cpu_logits_t, tx_power_t, bits, est_j, ch, bm, rs,
                        return_allocation=True,
                    )
                    x_np, y_np, f_np, bw_np, cpu_np, p_np = (v.detach().cpu().numpy() for v in full)
                    x_t, y_t, f_t = (v.to(weights_t.dtype) for v in full[:3])
                    raw_bw = torch.softmax(bw_logits_t, dim=0)
                    # Use the executed bandwidth in the loss. Straight-through
                    # derivative for the numerical share guard (continuous only).
                    executed_bw = (full[3] / self.cfg.bandwidth_hz).to(raw_bw.dtype)
                    bw_shares_t = (raw_bw if self.split_profile is not None else
                                   executed_bw + (raw_bw - raw_bw.detach()))
                    step_x.append(x_t)
                    step_y.append(y_t)
                    step_f.append(f_t)
                    step_p.append(tx_power_t)
                    step_bw.append(bw_shares_t)
                    step_leak.append(torch.tensor(meta["leak"], dtype=torch.float32))
                    step_ch.append(torch.tensor(meta["raw_self_h"], dtype=torch.float32))
                    step_rs.append(torch.tensor(rs, dtype=torch.float32))
                    step_tw.append(torch.tensor(meta["thru_prior"], dtype=torch.float32))
                    step_lw.append(torch.tensor(meta["w_prior"], dtype=torch.float32))
                    tx_out, ee_mask = None, None
                    if self.split_profile is not None:
                        bw_s = bw_shares_t.detach().cpu().numpy()
                        cpu_s = torch.softmax(cpu_logits_t, dim=0).detach().cpu().numpy()
                        x_np, y_np, f_np, bw_np, cpu_np, p_np, tx_out, ee_mask = solve_discrete_split_cell(
                            self.cfg, self.split_profile, bits, est_j, ch, bm, rs,
                            meta["thru_prior"], weights_t.detach().cpu().numpy(),
                            bw_shares=bw_s, cpu_shares=cpu_s, tx_power_w=p_np,
                            optimize_tx_power=False, dual_iters=0,
                        )
                else:
                    bw_s = torch.softmax(bw_logits_t, dim=0).detach().cpu().numpy()
                    cpu_s = torch.softmax(cpu_logits_t, dim=0).detach().cpu().numpy()
                    p_np = np.clip(tx_power_t.detach().cpu().numpy().astype(np.float64),
                                   self.cfg.tx_power_min_w, self.cfg.tx_power_max_w)
                    if self.split_profile is not None:
                        x_np, y_np, f_np, bw_np, cpu_np, p_np, tx_out, ee_mask = solve_discrete_split_cell(
                            self.cfg, self.split_profile, bits, est_j, ch, bm, rs,
                            meta["thru_prior"], weights_t.detach().cpu().numpy(),
                            bw_shares=bw_s, cpu_shares=cpu_s, tx_power_w=p_np,
                            optimize_tx_power=False, dual_iters=0,
                        )
                    else:
                        alloc = solve_cell_coupled(
                            self.cfg,
                            bits,
                            est_j,
                            p_np,
                            ch,
                            margin_j=bm,
                            weights=weights_t.detach().cpu().numpy(),
                            rate_scale=rs,
                            bw_shares=bw_s,
                            cpu_shares=cpu_s,
                            dual_iters=0,
                        )
                        x_np, y_np, f_np = alloc.local_bits, alloc.remote_bits, alloc.frequency_hz
                        bw_np, cpu_np, p_np = alloc.bandwidth_hz, alloc.server_hz, alloc.tx_power_w
                        tx_out, ee_mask = None, None

                b_q_exp, r_q_exp = self.aci.get_expert_margins()
                decisions[c_idx] = CellDecision(
                    user_ids=meta["uids"],
                    local_bits=x_np,
                    remote_bits=y_np,
                    frequency_hz=f_np,
                    bandwidth_hz=bw_np,
                    server_hz=cpu_np,
                    tx_power_w=p_np,
                    precharge_s=meta["tau_chg"],
                    alpha=0.5,
                    used_battery_margins_j=bm,
                    used_rate_eps=1.0 - rs,
                    used_bat_expert_margins=b_q_exp,
                    used_rate_expert_margins=r_q_exp,
                    tx_remote_bits=tx_out,
                    early_exit_mask=ee_mask,
                )
                self.last_phase_b_ms[c_idx] = (time.perf_counter() - t_c_proj0) * 1000.0
            self.last_local_proj_ms = (time.perf_counter() - t_proj0) * 1000.0
            self.last_per_bs_times_ms = [a + b for a, b in zip(per_bs_phase_a_ms, self.last_phase_b_ms)]

            if (not deterministic) and step_x:
                diff_cells = (cell_arr[:, None] != cell_arr[None, :]).astype(np.float32)
                if m_nodes > 0 and h_mat.shape[1] == n_cells:
                    # cross_h[i, j] = observed UL channel gain from transmitter j to cell(i), 0 within same cell
                    cross_h_np = (h_mat[:, cell_arr].T * diff_cells).astype(np.float32)
                else:
                    cross_h_np = np.zeros((m_nodes, m_nodes), dtype=np.float32)
                self.rollout_buffer.append({
                    "x": torch.cat(step_x, dim=0),
                    "y": torch.cat(step_y, dim=0),
                    "f": torch.cat(step_f, dim=0),
                    "tx_power": torch.cat(step_p, dim=0),
                    "bw_shares": torch.cat(step_bw, dim=0),
                    "leak": torch.cat(step_leak, dim=0),
                    "self_ch": torch.cat(step_ch, dim=0),
                    "rate_scale": torch.cat(step_rs, dim=0),
                    "thru_w": torch.cat(step_tw, dim=0),
                    "energy_w": torch.cat(step_lw, dim=0),
                    "cross_h": torch.tensor(cross_h_np, dtype=torch.float32),
                })
        return [d for d in decisions if d is not None]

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
        self.last_central_ms += (time.perf_counter() - t_c0) * 1000.0

    def train_step_surrogate(self) -> float:
        """Differentiable Safe-Layer + un-double-counted cross-cell SINR + Lyapunov DPP energy update."""
        if not self.rollout_buffer:
            return 0.0
        p_span = max(self.cfg.tx_power_max_w - self.cfg.tx_power_min_w, 1e-6)
        losses = []
        noise_w = float(self.cfg.noise_w)
        w_tot = float(self.cfg.bandwidth_hz)
        c_bit = float(self.cfg.cycles_per_bit)
        kap = float(self.cfg.capacitance)
        t_dl = float(self.cfg.deadline_s)
        g_max = max(float(self.cfg.max_bits), 1.0)
        for item in self.rollout_buffer:
            x_t = item["x"]
            y_t = item["y"]
            f_t = item["f"]
            p_t = item["tx_power"]
            bw_s = item["bw_shares"]
            tw = item["thru_w"]
            lw = item["energy_w"]
            tx_active = (y_t.detach() > 1e-6).float()

            admitted_w = (tw * (x_t + y_t) / g_max).mean()
            # Un-double-counted cross-cell co-channel interference coupled Shannon throughput
            p_psd = p_t * bw_s * tx_active
            i_cross = self.reuse_overlap * torch.matmul(item["cross_h"], p_psd)
            sinr_coupled = (p_t * item["self_ch"]) / ((noise_w + i_cross) * bw_s.clamp_min(1e-4) + 1e-30)
            rate_coupled = bw_s * w_tot * torch.log2(1.0 + sinr_coupled) * item["rate_scale"]
            coupled_bits = torch.minimum(x_t + y_t, x_t + 0.85 * rate_coupled * t_dl)
            coupled_norm = (tw * coupled_bits / g_max).mean()

            # Balanced Lyapunov DPP device-energy penalty (normalized mJ scale)
            e_loc = kap * c_bit * x_t * (f_t**2)
            e_rem = (p_t / rate_coupled.detach().clamp_min(1.0)) * y_t
            e_pen = (lw * (e_loc + e_rem) / 1e-3).mean()

            tx_norm = (p_t - self.cfg.tx_power_min_w) / p_span
            interf_pen = (tx_norm * bw_s * item["leak"] * tx_active).mean()
            losses.append(-admitted_w - 0.25 * coupled_norm + self.e_pen_w * e_pen + 0.015 * interf_pen)
        loss = torch.stack(losses).mean()
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
        self.optimizer.step()
        self.rollout_buffer.clear()
        return float(loss.item())

    def train_episodes(self, env_factory: Callable[[int], object], episodes: int = 8) -> list[float]:
        """Train CRPD-GNN across simulated episodes via differentiable SafeProjectionLayer."""
        losses: list[float] = []
        for ep in range(episodes):
            env = env_factory(ep)
            obs = env.reset()
            done = False
            while not done:
                dec = self.act(obs, deterministic=False)
                obs, fb, done = env.step(dec)
                self.observe_feedback(fb)
            losses.append(self.train_step_surrogate())
        return losses


class PPOLambdaBaseline:
    """Lightweight PPO-lambda wrapper mapping state -> scalar weight lambda into exact solver."""

    def __init__(self, phys_cfg: PhysicalConfig, *, margin_j: float | None = None, fixed_lambda: float = 100.0) -> None:
        self.cfg = phys_cfg
        self.margin_j = phys_cfg.battery_estimation_error_j if margin_j is None else float(margin_j)
        self.net = nn.Sequential(nn.Linear(4, 32), nn.ReLU(), nn.Linear(32, 1), nn.Softplus())
        with torch.no_grad():
            self.net[2].bias.fill_(float(np.log(max(np.exp(fixed_lambda / 50.0) - 1.0, 1e-3))))

    def act(self, observations: list[CellObservation]) -> list[CellDecision]:
        decisions: list[CellDecision] = []
        for obs in observations:
            if obs.queued_user_ids.size == 0:
                empty = np.zeros(0, dtype=np.float64)
                decisions.append(CellDecision(np.zeros(0, dtype=int), empty, empty, empty, empty, empty, empty))
                continue
            sel = np.arange(min(self.cfg.max_concurrent_users, obs.queued_user_ids.size))
            uids = obs.queued_user_ids[sel]
            feat = np.column_stack([
                obs.observed_battery_j[sel] / self.cfg.battery_initial_max_j,
                obs.head_task_bits[sel] / self.cfg.max_bits,
                obs.queue_lengths[sel] / 10.0,
                obs.distances_m[sel] / self.cfg.coverage_radius_m,
            ])
            with torch.no_grad():
                lam = (self.net(torch.tensor(feat, dtype=torch.float32)).squeeze(-1) * 50.0).numpy()
            tx_w = np.full(uids.size, 0.5 * (self.cfg.tx_power_min_w + self.cfg.tx_power_max_w))
            bm = np.full(uids.size, self.margin_j)
            alloc = solve_cell_coupled(
                self.cfg, obs.head_task_bits[sel], obs.observed_battery_j[sel], tx_w, obs.observed_channel[sel],
                margin_j=bm, weights=lam,
            )
            decisions.append(
                CellDecision(uids, alloc.local_bits, alloc.remote_bits, alloc.frequency_hz, alloc.bandwidth_hz, alloc.server_hz, alloc.tx_power_w)
            )
        return decisions

    def observe_feedback(self, feedback: dict[str, np.ndarray]) -> None:
        return None


def _compute_gae(
    rewards: list[float], values: list[float], gamma: float = 0.95, gae_lambda: float = 0.95
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimation (GAE) advantages and returns."""
    t_len = len(rewards)
    adv = np.zeros(t_len, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(t_len)):
        next_val = values[t + 1] if (t + 1) < t_len else 0.0
        delta = rewards[t] + gamma * next_val - values[t]
        last_gae = delta + gamma * gae_lambda * last_gae
        adv[t] = last_gae
    ret = adv + np.asarray(values, dtype=np.float32)
    return adv, ret


class _BasePPOLagrangian:
    """Shared PPO-Lagrangian trajectory buffer, GAE, clipped objective, and dual update."""

    def __init__(
        self,
        phys_cfg: PhysicalConfig,
        *,
        lr: float = 3e-3,
        lr_lam: float = 0.25,
        cost_limit: float = 0.02,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        self.cfg = phys_cfg
        self.rng = np.random.default_rng(seed)
        self.lr = float(lr)
        self.lr_lam = float(lr_lam)
        self.cost_limit = float(cost_limit)
        self.lam = 1.0
        self.trajectory: list[dict] = []
        self._pending_step: list[dict] | None = None
        self.optimizer: torch.optim.Optimizer | None = None

    def _forward_cell(self, item: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raise NotImplementedError

    def observe_feedback(self, feedback: dict[str, np.ndarray]) -> None:
        if self._pending_step is None or not self._pending_step:
            self._pending_step = None
            return
        sched = max(int(feedback.get("step_scheduled_users", 0)), 1)
        u_bits = feedback.get("step_user_completed_bits")
        u_viols = feedback.get("step_user_violations")
        if u_bits is not None and u_viols is not None and u_bits.size > 0:
            # Reward strictly safe completed bits so violating dispatches earn zero throughput reward
            safe_bits = float(np.sum(u_bits * (1.0 - u_viols)))
            reward = 2.0 * safe_bits / (max(self.cfg.max_bits, 1.0) * sched)
        else:
            bits = float(feedback.get("step_completed_bits", 0.0))
            reward = 2.0 * bits / (max(self.cfg.max_bits, 1.0) * sched)
        viols = int(feedback.get("step_battery_violations", 0)) + int(feedback.get("step_deadline_violations", 0))
        cost = viols / float(sched)
        v_r_mean = float(np.mean([c["v_r"] for c in self._pending_step]))
        v_c_mean = float(np.mean([c["v_c"] for c in self._pending_step]))
        self.trajectory.append(
            {"cells": self._pending_step, "reward": reward, "cost": cost, "v_r": v_r_mean, "v_c": v_c_mean}
        )
        self._pending_step = None

    def update_ppo(
        self,
        *,
        epochs: int = 4,
        clip_eps: float = 0.2,
        gamma: float = 0.95,
        gae_lambda: float = 0.95,
    ) -> dict[str, float]:
        if not self.trajectory or self.optimizer is None:
            self.trajectory.clear()
            return {"policy_loss": 0.0, "lam": self.lam, "mean_cost": 0.0}

        rewards = [s["reward"] for s in self.trajectory]
        costs = [s["cost"] for s in self.trajectory]
        v_rs = [s["v_r"] for s in self.trajectory]
        v_cs = [s["v_c"] for s in self.trajectory]

        adv_r, ret_r = _compute_gae(rewards, v_rs, gamma=gamma, gae_lambda=gae_lambda)
        adv_c, ret_c = _compute_gae(costs, v_cs, gamma=gamma, gae_lambda=gae_lambda)
        adv_comb = adv_r - self.lam * adv_c
        if adv_comb.size > 1:
            adv_comb = (adv_comb - adv_comb.mean()) / (adv_comb.std() + 1e-6)

        last_loss = 0.0
        for _ in range(epochs):
            step_losses = []
            for t, step_rec in enumerate(self.trajectory):
                adv_t = float(adv_comb[t])
                ret_rt = torch.tensor(float(ret_r[t]), dtype=torch.float32)
                ret_ct = torch.tensor(float(ret_c[t]), dtype=torch.float32)
                for item in step_rec["cells"]:
                    mean_z, std_z, vr_pred, vc_pred = self._forward_cell(item)
                    dist = Normal(mean_z, std_z)
                    new_lp = dist.log_prob(item["z"]).sum()
                    ratio = torch.exp(torch.clamp(new_lp - item["old_lp"], -5.0, 5.0))
                    surr1 = ratio * adv_t
                    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
                    pi_loss = -torch.min(surr1, surr2)
                    vf_loss = 0.5 * (F.mse_loss(vr_pred, ret_rt) + F.mse_loss(vc_pred, ret_ct))
                    ent = dist.entropy().sum()
                    step_losses.append(pi_loss + 0.5 * vf_loss - 0.01 * ent)
            if not step_losses:
                break
            loss = torch.stack(step_losses).mean()
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self._params(), 1.0)
            self.optimizer.step()
            last_loss = float(loss.item())

        mean_cost = float(np.mean(costs))
        self.lam = float(np.clip(self.lam + self.lr_lam * (mean_cost - self.cost_limit), 0.0, 20.0))
        self.trajectory.clear()
        self._pending_step = None
        return {"policy_loss": last_loss, "lam": self.lam, "mean_cost": mean_cost}

    def _params(self):
        raise NotImplementedError

    def train_episodes(self, env_factory: Callable[[int], object], episodes: int = 10) -> list[dict[str, float]]:
        logs: list[dict[str, float]] = []
        for ep in range(episodes):
            env = env_factory(ep)
            obs = env.reset()
            done = False
            while not done:
                dec = self.act(obs, deterministic=False)
                obs, fb, done = env.step(dec)
                self.observe_feedback(fb)
            logs.append(self.update_ppo())
        return logs


class PPOLagrangianBaseline(_BasePPOLagrangian):
    """Constrained PPO-Lagrangian actor-critic baseline (no safety projection shield).

    Refs (CCF-B):
    - Wang & Liu, IEEE Trans. Wireless Commun. (2025), doi:10.1109/TWC.2025.3597962
    - Reyhan & Coleri, IEEE Trans. Commun. (2025), doi:10.1109/TCOMM.2025.3591167
    """

    def __init__(
        self,
        phys_cfg: PhysicalConfig,
        *,
        hidden_dim: int = 32,
        lr: float = 3e-3,
        lr_lam: float = 0.25,
        cost_limit: float = 0.02,
        adaptive_precharge: bool = False,
        nominal_clip: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__(phys_cfg, lr=lr, lr_lam=lr_lam, cost_limit=cost_limit, seed=seed)
        self.adaptive_precharge = bool(adaptive_precharge)
        self.nominal_clip = bool(nominal_clip)
        self.encoder = nn.Sequential(nn.Linear(5, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, hidden_dim), nn.Tanh())
        self.actor_mean = nn.Linear(hidden_dim, 3)  # [admit_z, offload_z, freq_z]
        with torch.no_grad():
            self.actor_mean.bias.copy_(torch.tensor([-1.5, -0.5, -1.5], dtype=torch.float32))
        self.log_std = nn.Parameter(torch.full((3,), -0.6))
        self.critic_r = nn.Linear(hidden_dim, 1)
        self.critic_c = nn.Linear(hidden_dim, 1)
        self.optimizer = torch.optim.Adam(self._params(), lr=self.lr)

    def _params(self):
        return (
            list(self.encoder.parameters())
            + list(self.actor_mean.parameters())
            + [self.log_std]
            + list(self.critic_r.parameters())
            + list(self.critic_c.parameters())
        )

    def _forward_cell(self, item: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encoder(item["feat"])
        mean_z = self.actor_mean(h)
        std_z = torch.exp(torch.clamp(self.log_std, -2.0, 0.5))
        pooled = h.mean(dim=0)
        vr = self.critic_r(pooled).squeeze(-1)
        vc = self.critic_c(pooled).squeeze(-1)
        return mean_z, std_z, vr, vc

    def act(self, observations: list[CellObservation], *, deterministic: bool = True) -> list[CellDecision]:
        decisions: list[CellDecision] = []
        pending: list[dict] = []
        for obs in observations:
            if obs.queued_user_ids.size == 0:
                empty = np.zeros(0, dtype=np.float64)
                decisions.append(CellDecision(np.zeros(0, dtype=int), empty, empty, empty, empty, empty, empty))
                continue
            sel = np.arange(min(self.cfg.max_concurrent_users, obs.queued_user_ids.size))
            uids = obs.queued_user_ids[sel]
            n = uids.size
            feat_np = np.column_stack([
                obs.observed_battery_j[sel] / max(self.cfg.battery_initial_max_j, 1e-9),
                obs.head_task_bits[sel] / max(self.cfg.max_bits, 1.0),
                np.log10(np.maximum(obs.observed_channel[sel], 1e-15) * 1e6 + 1.0),
                obs.queue_lengths[sel] / 10.0,
                obs.distances_m[sel] / max(self.cfg.coverage_radius_m, 1.0),
            ])
            feat_t = torch.tensor(feat_np, dtype=torch.float32)
            with torch.no_grad():
                h = self.encoder(feat_t)
                mean_z = self.actor_mean(h)
                std_z = torch.exp(torch.clamp(self.log_std, -2.0, 0.5))
                if deterministic:
                    z = mean_z
                else:
                    dist = Normal(mean_z, std_z)
                    z = dist.sample()
                    old_lp = dist.log_prob(z).sum()
                    pooled = h.mean(dim=0)
                    vr = float(self.critic_r(pooled).item())
                    vc = float(self.critic_c(pooled).item())
                    pending.append({"feat": feat_t, "z": z.detach(), "old_lp": old_lp.detach(), "v_r": vr, "v_c": vc})
                out = torch.sigmoid(z).numpy()

            admit_frac, offload_beta, freq_frac = out[:, 0], out[:, 1], np.clip(out[:, 2], 0.1, 1.0)
            q = obs.head_task_bits[sel] * admit_frac
            local = q * (1.0 - offload_beta)
            remote = q * offload_beta
            freq = freq_frac * self.cfg.device_hz
            bw = np.full(n, self.cfg.bandwidth_hz / n)
            srv = np.full(n, self.cfg.server_hz / n)
            tx_w = np.full(n, 0.5 * (self.cfg.tx_power_min_w + self.cfg.tx_power_max_w))
            b_margins_all = np.zeros(obs.queued_user_ids.size, dtype=np.float64)
            tau_chg = (
                compute_gated_precharge(self.cfg, obs, obs.observed_battery_j, b_margins_all, sel)
                if self.adaptive_precharge
                else 0.0
            )
            decisions.append(CellDecision(uids, local, remote, freq, bw, srv, tx_w, precharge_s=tau_chg))
        self._pending_step = None if deterministic else pending
        return decisions


class UnshieldedGATMAPPOController(_BasePPOLagrangian):
    """Cross-cell Graph-Attention MAPPO-Lagrangian baseline (true multi-cell graph, no safety shield).

    Refs:
    - Lin et al., IEEE Trans. Wireless Commun. (2025), doi:10.1109/TWC.2025.3547377
    - Guo et al., Computer Networks (2024), doi:10.1016/j.comnet.2024.110352
    """

    def __init__(
        self,
        phys_cfg: PhysicalConfig,
        *,
        hidden_dim: int = 32,
        lr: float = 3e-3,
        lr_lam: float = 0.25,
        cost_limit: float = 0.02,
        adaptive_precharge: bool = False,
        nominal_clip: bool = False,
        seed: int = 42,
    ) -> None:
        super().__init__(phys_cfg, lr=lr, lr_lam=lr_lam, cost_limit=cost_limit, seed=seed)
        self.adaptive_precharge = bool(adaptive_precharge)
        self.nominal_clip = bool(nominal_clip)
        self.gat1 = GraphAttentionLayer(CROSS_CELL_FEAT_DIM, hidden_dim)
        self.gat2 = GraphAttentionLayer(hidden_dim, hidden_dim)
        self.actor_mean = nn.Sequential(
            nn.Linear(hidden_dim + CROSS_CELL_FEAT_DIM, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 5)
        )
        with torch.no_grad():
            self.actor_mean[-1].bias.copy_(torch.tensor([-1.5, -0.5, -1.5, 0.0, 0.0], dtype=torch.float32))
        self.log_std = nn.Parameter(torch.full((5,), -0.6))
        self.critic_r = nn.Linear(hidden_dim, 1)
        self.critic_c = nn.Linear(hidden_dim, 1)
        self.optimizer = torch.optim.Adam(self._params(), lr=self.lr)

    def _params(self):
        return (
            list(self.gat1.parameters())
            + list(self.gat2.parameters())
            + list(self.actor_mean.parameters())
            + [self.log_std]
            + list(self.critic_r.parameters())
            + list(self.critic_c.parameters())
        )

    def _forward_cell(self, item: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.gat1(item["feat"], item["adj"])
        h = self.gat2(h, item["adj"])
        mean_z = self.actor_mean(torch.cat([item["feat"], h], dim=-1))
        std_z = torch.exp(torch.clamp(self.log_std, -2.0, 0.5))
        pooled = h.mean(dim=0)
        vr = self.critic_r(pooled).squeeze(-1)
        vc = self.critic_c(pooled).squeeze(-1)
        return mean_z, std_z, vr, vc

    def act(self, observations: list[CellObservation], *, deterministic: bool = True) -> list[CellDecision]:
        n_cells = len(observations)
        decisions: list[CellDecision | None] = [None] * n_cells
        cell_meta: list[dict | None] = [None] * n_cells
        joint_feats: list[np.ndarray] = []
        joint_cells: list[int] = []
        joint_h_vec: list[np.ndarray] = []

        for c_idx, obs in enumerate(observations):
            if obs.queued_user_ids.size == 0:
                empty = np.zeros(0, dtype=np.float64)
                decisions[c_idx] = CellDecision(np.zeros(0, dtype=int), empty, empty, empty, empty, empty, empty)
                continue
            urgency = obs.queue_lengths + 0.2 * obs.aoi_slots
            sel = np.argsort(-urgency - 1e-6 * obs.distances_m)[: self.cfg.max_concurrent_users]
            uids = obs.queued_user_ids[sel]
            n = uids.size
            if obs.cross_cell_ul_gains is not None and obs.cross_cell_ul_gains.shape[0] == obs.queued_user_ids.size:
                gains_sel = obs.cross_cell_ul_gains[sel]
                h_self = np.maximum(gains_sel[:, obs.cell_id], 1e-18)
                h_other = np.maximum(np.sum(gains_sel, axis=1) - gains_sel[:, obs.cell_id], 0.0)
                interf_leak = np.log10(1.0 + 100.0 * (h_other / h_self))
                h_mat_c = gains_sel
            else:
                interf_leak = np.zeros(n, dtype=np.float64)
                h_mat_c = np.zeros((n, n_cells), dtype=np.float64)
                h_mat_c[:, obs.cell_id] = np.maximum(obs.observed_channel[sel], 1e-12)

            feat_np = np.column_stack([
                obs.observed_battery_j[sel] / max(self.cfg.battery_initial_max_j, 1e-9),
                obs.head_task_bits[sel] / max(self.cfg.max_bits, 1.0),
                np.log10(np.maximum(obs.observed_channel[sel], 1e-15) * 1e6 + 1.0),
                obs.queue_lengths[sel] / 10.0,
                obs.aoi_slots[sel] / 10.0,
                obs.distances_m[sel] / max(self.cfg.coverage_radius_m, 1.0),
                np.ones(n, dtype=np.float64),
                interf_leak,
            ]).astype(np.float32)

            start_idx = sum(arr.shape[0] for arr in joint_feats)
            joint_feats.append(feat_np)
            joint_cells.extend([c_idx] * n)
            joint_h_vec.append(h_mat_c)
            b_margins_all = np.zeros(obs.queued_user_ids.size, dtype=np.float64)
            tau_chg = (
                compute_gated_precharge(self.cfg, obs, obs.observed_battery_j, b_margins_all, sel)
                if self.adaptive_precharge
                else 0.0
            )
            cell_meta[c_idx] = {
                "slice": slice(start_idx, start_idx + n),
                "uids": uids,
                "bits": obs.head_task_bits[sel],
                "est_j": obs.observed_battery_j[sel],
                "ch": obs.observed_channel[sel],
                "tau_chg": tau_chg,
            }

        if not joint_feats:
            self._pending_step = None
            return [d for d in decisions if d is not None]

        feat_all = torch.tensor(np.concatenate(joint_feats, axis=0), dtype=torch.float32)
        h_mat = np.concatenate(joint_h_vec, axis=0)
        cell_arr = np.asarray(joint_cells, dtype=int)
        m_nodes = cell_arr.size
        adj_np = (cell_arr[:, None] == cell_arr[None, :]).astype(np.float32)
        if m_nodes > 0 and h_mat.shape[1] == n_cells:
            h_self_all = np.maximum(h_mat[np.arange(m_nodes), cell_arr], 1e-18)
            h_cross = h_mat[:, cell_arr]
            strong_cross = (h_cross >= 0.03 * h_self_all[None, :])
            adj_np = np.maximum(adj_np, strong_cross.astype(np.float32))
            adj_np = np.maximum(adj_np, adj_np.T)
        adj_all = torch.tensor(adj_np, dtype=torch.float32)

        pending: list[dict] = []
        with torch.no_grad():
            h = self.gat2(self.gat1(feat_all, adj_all), adj_all)
            mean_z = self.actor_mean(torch.cat([feat_all, h], dim=-1))
            std_z = torch.exp(torch.clamp(self.log_std, -2.0, 0.5))
            if deterministic:
                z_all = mean_z
            else:
                dist = Normal(mean_z, std_z)
                z_all = dist.sample()
                old_lp = dist.log_prob(z_all).sum()
                pooled = h.mean(dim=0)
                vr = float(self.critic_r(pooled).item())
                vc = float(self.critic_c(pooled).item())
                pending.append({"feat": feat_all, "adj": adj_all, "z": z_all.detach(), "old_lp": old_lp.detach(), "v_r": vr, "v_c": vc})
            z_np_all = z_all.numpy()
            sig_all = torch.sigmoid(z_all[:, :3]).numpy()

        for c_idx, meta in enumerate(cell_meta):
            if meta is None:
                continue
            sl = meta["slice"]
            z_np = z_np_all[sl]
            sig = sig_all[sl]
            n = meta["uids"].size
            admit_frac, offload_beta, freq_frac = sig[:, 0], sig[:, 1], np.clip(sig[:, 2], 0.1, 1.0)
            bw_shares = np.exp(z_np[:, 3] - np.max(z_np[:, 3]))
            bw_shares /= np.sum(bw_shares)
            cpu_shares = np.exp(z_np[:, 4] - np.max(z_np[:, 4]))
            cpu_shares /= np.sum(cpu_shares)
            q = meta["bits"] * admit_frac
            local = q * (1.0 - offload_beta)
            remote = q * offload_beta
            freq = freq_frac * self.cfg.device_hz
            bw = bw_shares * self.cfg.bandwidth_hz
            srv = cpu_shares * self.cfg.server_hz
            tx_w = np.full(n, 0.5 * (self.cfg.tx_power_min_w + self.cfg.tx_power_max_w))
            if self.nominal_clip:
                e_stat = self.cfg.startup_energy_j
                c_bit = max(self.cfg.cycles_per_bit, 1.0)
                t_dl = self.cfg.deadline_s
                r_nom = np.maximum(
                    uplink_rate(bw, tx_w, meta["ch"], self.cfg.noise_w, bandwidth_total_hz=self.cfg.bandwidth_hz), 1.0
                )
                l_cap = t_dl * freq / c_bit
                u_cap = t_dl / (1.0 / r_nom + c_bit / np.maximum(srv, 1.0))
                local = np.minimum(local, l_cap)
                remote = np.minimum(remote, u_cap)
                b_dyn = np.maximum(meta["est_j"] - e_stat, 0.0)
                e_nom = self.cfg.capacitance * c_bit * local * (freq**2) + (tx_w / r_nom) * remote
                scale = np.where(b_dyn <= 0.0, 0.0, np.where(e_nom > b_dyn, b_dyn / np.maximum(e_nom, 1e-18), 1.0))
                local = local * scale
                remote = remote * scale
                freq = np.where(local > 1e-9, freq, 0.0)
            decisions[c_idx] = CellDecision(meta["uids"], local, remote, freq, bw, srv, tx_w, precharge_s=meta["tau_chg"])
        self._pending_step = None if deterministic else pending
        return [d for d in decisions if d is not None]


class ShieldedGATMAPPOController(_BasePPOLagrangian):
    """Cross-cell MAPPO-GAT wrapped with Dual-Channel DtACI + SafeProjectionLayer (R2-M2 fair RL control)."""

    def __init__(
        self,
        phys_cfg: PhysicalConfig,
        aci_cfg: ACIConfig,
        num_users: int,
        *,
        hidden_dim: int = 32,
        lr: float = 2.5e-3,
        lr_lam: float = 0.05,
        cost_limit: float = 0.02,
        theta_j: float = 150e-6,
        v_j: float = 0.3e-6,
        adaptive_precharge: bool = True,
        seed: int = 42,
    ) -> None:
        super().__init__(phys_cfg, lr=lr, lr_lam=lr_lam, cost_limit=cost_limit, seed=seed)
        self.aci = DualChannelACI(num_users, aci_cfg, per_user=False)
        self.theta_j = float(theta_j)
        self.v_j = float(v_j)
        self.adaptive_precharge = bool(adaptive_precharge)
        self.gat1 = GraphAttentionLayer(CROSS_CELL_FEAT_DIM, hidden_dim)
        self.gat2 = GraphAttentionLayer(hidden_dim, hidden_dim)
        self.actor_mean = nn.Sequential(
            nn.Linear(hidden_dim + CROSS_CELL_FEAT_DIM, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 4)
        )
        with torch.no_grad():
            nn.init.zeros_(self.actor_mean[-1].weight)
            nn.init.zeros_(self.actor_mean[-1].bias)
        self.log_std = nn.Parameter(torch.full((4,), -0.8))
        self.critic_r = nn.Linear(hidden_dim, 1)
        self.critic_c = nn.Linear(hidden_dim, 1)
        self.optimizer = torch.optim.Adam(self._params(), lr=self.lr)

    def _params(self):
        return (
            list(self.gat1.parameters())
            + list(self.gat2.parameters())
            + list(self.actor_mean.parameters())
            + [self.log_std]
            + list(self.critic_r.parameters())
            + list(self.critic_c.parameters())
        )

    def _forward_cell(self, item: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.gat1(item["feat"], item["adj"])
        h = self.gat2(h, item["adj"])
        mean_z = self.actor_mean(torch.cat([item["feat"], h], dim=-1))
        std_z = torch.exp(torch.clamp(self.log_std, -2.0, 0.5))
        pooled = h.mean(dim=0)
        vr = self.critic_r(pooled).squeeze(-1)
        vc = self.critic_c(pooled).squeeze(-1)
        return mean_z, std_z, vr, vc

    def observe_feedback(self, feedback: dict[str, np.ndarray]) -> None:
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
        super().observe_feedback(feedback)

    def act(self, observations: list[CellObservation], *, deterministic: bool = True) -> list[CellDecision]:
        e_stat = self.cfg.startup_energy_j
        n_cells = len(observations)
        decisions: list[CellDecision | None] = [None] * n_cells
        cell_meta: list[dict | None] = [None] * n_cells
        joint_feats: list[np.ndarray] = []
        joint_cells: list[int] = []
        joint_h_vec: list[np.ndarray] = []

        for c_idx, obs in enumerate(observations):
            if obs.queued_user_ids.size == 0:
                empty = np.zeros(0, dtype=np.float64)
                decisions[c_idx] = CellDecision(np.zeros(0, dtype=int), empty, empty, empty, empty, empty, empty)
                continue
            b_margins, r_scales = self.aci.get_margins(obs.queued_user_ids)
            b_usable = np.maximum(obs.observed_battery_j - b_margins, 0.0)
            eligible_idx = np.flatnonzero(b_usable > e_stat + 1e-9)
            if eligible_idx.size == 0:
                empty = np.zeros(0, dtype=np.float64)
                tau_chg = (
                    compute_gated_precharge(self.cfg, obs, b_usable, b_margins, np.zeros(0, dtype=int))
                    if self.adaptive_precharge
                    else 0.0
                )
                decisions[c_idx] = CellDecision(np.zeros(0, dtype=int), empty, empty, empty, empty, empty, empty, precharge_s=tau_chg)
                continue
            urgency = obs.queue_lengths[eligible_idx] + 0.2 * obs.aoi_slots[eligible_idx]
            sel = eligible_idx[np.argsort(-urgency - 1e-6 * obs.distances_m[eligible_idx])][: self.cfg.max_concurrent_users]
            uids = obs.queued_user_ids[sel]
            n = uids.size
            if obs.cross_cell_ul_gains is not None and obs.cross_cell_ul_gains.shape[0] == obs.queued_user_ids.size:
                gains_sel = obs.cross_cell_ul_gains[sel]
                h_self = np.maximum(gains_sel[:, obs.cell_id], 1e-18)
                h_other = np.maximum(np.sum(gains_sel, axis=1) - gains_sel[:, obs.cell_id], 0.0)
                interf_leak = np.log10(1.0 + 100.0 * (h_other / h_self))
                h_mat_c = gains_sel
            else:
                interf_leak = np.zeros(n, dtype=np.float64)
                h_mat_c = np.zeros((n, n_cells), dtype=np.float64)
                h_mat_c[:, obs.cell_id] = np.maximum(obs.observed_channel[sel], 1e-12)

            feat_np = np.column_stack([
                b_usable[sel] / max(self.cfg.battery_initial_max_j, 1e-9),
                obs.head_task_bits[sel] / max(self.cfg.max_bits, 1.0),
                np.log10(np.maximum(obs.observed_channel[sel], 1e-15) * 1e6 + 1.0),
                obs.queue_lengths[sel] / 10.0,
                obs.aoi_slots[sel] / 10.0,
                obs.distances_m[sel] / max(self.cfg.coverage_radius_m, 1.0),
                r_scales[sel],
                interf_leak,
            ]).astype(np.float32)

            z_hat = np.maximum(0.0, self.theta_j - np.maximum(obs.observed_battery_j[sel] - b_margins[sel], 0.0))
            w_prior = z_hat / self.v_j
            u_k = (
                obs.head_task_utility[sel]
                if (obs.head_task_utility is not None and obs.head_task_utility.size == obs.queued_user_ids.size)
                else np.ones(n, dtype=np.float64)
            )
            q_norm = (
                obs.queued_bits_sum[sel] / max(self.cfg.max_bits, 1.0)
                if (obs.queued_bits_sum is not None and obs.queued_bits_sum.size == obs.queued_user_ids.size)
                else obs.queue_lengths[sel]
            )
            thru_prior = u_k + q_norm / 10.0
            dem_s = np.maximum(obs.head_task_bits[sel] * thru_prior, 1.0)
            dem_s /= dem_s.sum()

            start_idx = sum(arr.shape[0] for arr in joint_feats)
            joint_feats.append(feat_np)
            joint_cells.extend([c_idx] * n)
            joint_h_vec.append(h_mat_c)
            tau_chg = compute_gated_precharge(self.cfg, obs, b_usable, b_margins, sel) if self.adaptive_precharge else 0.0
            cell_meta[c_idx] = {
                "slice": slice(start_idx, start_idx + n),
                "uids": uids,
                "bits": obs.head_task_bits[sel],
                "est_j": obs.observed_battery_j[sel],
                "ch": obs.observed_channel[sel],
                "bm": b_margins[sel],
                "rs": r_scales[sel],
                "w_prior": w_prior,
                "dem_s": dem_s,
                "tau_chg": tau_chg,
            }

        if not joint_feats:
            self._pending_step = None
            return [d for d in decisions if d is not None]

        feat_all = torch.tensor(np.concatenate(joint_feats, axis=0), dtype=torch.float32)
        h_mat = np.concatenate(joint_h_vec, axis=0)
        cell_arr = np.asarray(joint_cells, dtype=int)
        m_nodes = cell_arr.size
        adj_np = (cell_arr[:, None] == cell_arr[None, :]).astype(np.float32)
        if m_nodes > 0 and h_mat.shape[1] == n_cells:
            h_self_all = np.maximum(h_mat[np.arange(m_nodes), cell_arr], 1e-18)
            h_cross = h_mat[:, cell_arr]
            strong_cross = (h_cross >= 0.03 * h_self_all[None, :])
            adj_np = np.maximum(adj_np, strong_cross.astype(np.float32))
            adj_np = np.maximum(adj_np, adj_np.T)
        adj_all = torch.tensor(adj_np, dtype=torch.float32)

        pending: list[dict] = []
        with torch.no_grad():
            h = self.gat2(self.gat1(feat_all, adj_all), adj_all)
            mean_z = self.actor_mean(torch.cat([feat_all, h], dim=-1))
            std_z = torch.exp(torch.clamp(self.log_std, -2.0, 0.5))
            if deterministic:
                z_all = mean_z
            else:
                dist = Normal(mean_z, std_z)
                z_all = dist.sample()
                old_lp = dist.log_prob(z_all).sum()
                pooled = h.mean(dim=0)
                vr = float(self.critic_r(pooled).item())
                vc = float(self.critic_c(pooled).item())
                pending.append({"feat": feat_all, "adj": adj_all, "z": z_all.detach(), "old_lp": old_lp.detach(), "v_r": vr, "v_c": vc})
                if hasattr(self, "critic_d"):
                    pending[-1]["v_d"] = float(self.critic_d(pooled).item())
            z_np_all = z_all.numpy()

        for c_idx, meta in enumerate(cell_meta):
            if meta is None:
                continue
            z_np = z_np_all[meta["slice"]]
            # Symmetric fast_prior residual parameterization identical to C-RPD-GNN-Fast
            w_act = np.maximum(meta["w_prior"], 1e-3) * np.exp(0.8 * np.tanh(z_np[:, 0]))
            bw_log = np.log(np.maximum(meta["dem_s"], 1e-4)) + 1.8 * np.tanh(z_np[:, 1])
            bw_s = np.exp(bw_log - np.max(bw_log))
            bw_s /= np.sum(bw_s)
            cpu_log = np.log(np.maximum(meta["dem_s"], 1e-4)) + 1.8 * np.tanh(z_np[:, 2])
            cpu_s = np.exp(cpu_log - np.max(cpu_log))
            cpu_s /= np.sum(cpu_s)
            p_sig = 1.0 / (1.0 + np.exp(-np.clip(2.0 * z_np[:, 3] - 3.6, -10.0, 10.0)))
            tx_w = self.cfg.tx_power_min_w + (self.cfg.tx_power_max_w - self.cfg.tx_power_min_w) * p_sig
            alloc = solve_cell_coupled(
                self.cfg, meta["bits"], meta["est_j"], tx_w, meta["ch"],
                margin_j=meta["bm"], weights=w_act, rate_scale=meta["rs"],
                bw_shares=bw_s, cpu_shares=cpu_s, dual_iters=0,
            )
            decisions[c_idx] = CellDecision(
                meta["uids"], alloc.local_bits, alloc.remote_bits, alloc.frequency_hz,
                alloc.bandwidth_hz, alloc.server_hz, alloc.tx_power_w,
                precharge_s=meta["tau_chg"],
                used_battery_margins_j=meta["bm"], used_rate_eps=1.0 - meta["rs"],
            )
        self._pending_step = None if deterministic else pending
        return [d for d in decisions if d is not None]


class LyDROOController:
    """Lyapunov-Guided Deep Reinforcement Learning (LyDROO) online offloading baseline.

    Refs (CCF-B):
    - Bi et al., IEEE Trans. Wireless Commun. (2021), doi:10.1109/TWC.2021.3085319
    - Zhu et al., IEEE Trans. Wireless Commun. (2025), doi:10.1109/TWC.2025.3561167
    """

    def __init__(
        self,
        phys_cfg: PhysicalConfig,
        *,
        hidden_dim: int = 32,
        lr: float = 1e-3,
        num_candidates: int = 6,
        margin_j: float | None = None,
        rate_scale: float = 0.95,
        theta_j: float = 150e-6,
        v_j: float = 0.3e-6,
        adaptive_precharge: bool = False,
        seed: int = 42,
    ) -> None:
        torch.manual_seed(seed)
        self.cfg = phys_cfg
        self.rng = np.random.default_rng(seed)
        self.num_candidates = max(int(num_candidates), 1)
        self.margin_j = phys_cfg.battery_estimation_error_j if margin_j is None else float(margin_j)
        self.rate_scale = float(rate_scale)
        self.theta_j = float(theta_j)
        self.v_j = float(v_j)
        self.adaptive_precharge = bool(adaptive_precharge)
        self.net = nn.Sequential(
            nn.Linear(USER_FEAT_DIM, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 4),  # [weight_raw, bw_logit, cpu_logit, tx_logit]
        )
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.replay: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=1500)
        self._step_count = 0

    def _train_step(self, batch_size: int = 24) -> float:
        if len(self.replay) < 16:
            return 0.0
        idx = self.rng.choice(len(self.replay), size=min(batch_size, len(self.replay)), replace=False)
        feats = torch.tensor(np.concatenate([self.replay[i][0] for i in idx], axis=0), dtype=torch.float32)
        targets = torch.tensor(np.concatenate([self.replay[i][1] for i in idx], axis=0), dtype=torch.float32)
        pred = self.net(feats)
        loss = F.mse_loss(pred, targets)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
        self.optimizer.step()
        return float(loss.item())

    def act(self, observations: list[CellObservation], *, deterministic: bool = False) -> list[CellDecision]:
        decisions: list[CellDecision] = []
        e_stat = self.cfg.startup_energy_j
        for obs in observations:
            if obs.queued_user_ids.size == 0:
                empty = np.zeros(0, dtype=np.float64)
                decisions.append(CellDecision(np.zeros(0, dtype=int), empty, empty, empty, empty, empty, empty))
                continue
            b_usable = np.maximum(obs.observed_battery_j - self.margin_j, 0.0)
            eligible_idx = np.flatnonzero(b_usable > e_stat + 1e-9)
            if eligible_idx.size == 0:
                empty = np.zeros(0, dtype=np.float64)
                decisions.append(CellDecision(np.zeros(0, dtype=int), empty, empty, empty, empty, empty, empty))
                continue
            urgency = obs.queue_lengths[eligible_idx] + 0.2 * obs.aoi_slots[eligible_idx]
            sel = eligible_idx[np.argsort(-urgency - 1e-6 * obs.distances_m[eligible_idx])][: self.cfg.max_concurrent_users]
            uids = obs.queued_user_ids[sel]
            n = uids.size
            feat_np = np.column_stack([
                b_usable[sel] / max(self.cfg.battery_initial_max_j, 1e-9),
                obs.head_task_bits[sel] / max(self.cfg.max_bits, 1.0),
                np.log10(np.maximum(obs.observed_channel[sel], 1e-15) * 1e6 + 1.0),
                obs.queue_lengths[sel] / 10.0,
                obs.aoi_slots[sel] / 10.0,
                obs.distances_m[sel] / max(self.cfg.coverage_radius_m, 1.0),
                np.full(n, self.rate_scale, dtype=np.float64),
            ]).astype(np.float32)

            with torch.no_grad():
                base_raw = self.net(torch.tensor(feat_np, dtype=torch.float32)).numpy()

            n_cand = 1 if deterministic else self.num_candidates
            best_score = -np.inf
            best_alloc = None
            best_raw = base_raw
            bm = np.full(n, self.margin_j, dtype=np.float64)
            est_j = obs.observed_battery_j[sel]
            bits = obs.head_task_bits[sel]
            ch = obs.observed_channel[sel]
            q_scale = 1.0 + 0.3 * obs.queue_lengths[sel]
            z_hat = np.maximum(0.0, self.theta_j - b_usable[sel]) / self.v_j

            for m_idx in range(n_cand):
                cand = base_raw if m_idx == 0 else (base_raw + self.rng.normal(0.0, 0.5, size=base_raw.shape).astype(np.float32))
                w_cand = np.log1p(np.exp(np.clip(cand[:, 0], -5.0, 5.0))) * 50.0 + 1e-3
                bw_s = np.exp(cand[:, 1] - np.max(cand[:, 1]))
                bw_s /= np.sum(bw_s)
                cpu_s = np.exp(cand[:, 2] - np.max(cand[:, 2]))
                cpu_s /= np.sum(cpu_s)
                p_sig = 1.0 / (1.0 + np.exp(-np.clip(cand[:, 3], -6.0, 6.0)))
                tx_w = self.cfg.tx_power_min_w + (self.cfg.tx_power_max_w - self.cfg.tx_power_min_w) * p_sig

                alloc = solve_cell_coupled(
                    self.cfg, bits, est_j, tx_w, ch,
                    margin_j=bm, weights=w_cand, rate_scale=self.rate_scale,
                    bw_shares=bw_s, cpu_shares=cpu_s, dual_iters=0,
                )
                r_est = uplink_rate(alloc.bandwidth_hz, alloc.tx_power_w, ch * self.rate_scale, self.cfg.noise_w, bandwidth_total_hz=self.cfg.bandwidth_hz)
                e_est = (
                    self.cfg.capacitance * self.cfg.cycles_per_bit * alloc.local_bits * (alloc.frequency_hz**2)
                    + (alloc.tx_power_w / np.maximum(r_est, 1.0)) * alloc.remote_bits
                )
                score = float(np.sum(q_scale * alloc.admitted_bits) - 0.1 * np.sum(z_hat * e_est))
                if score > best_score:
                    best_score = score
                    best_alloc = alloc
                    best_raw = cand

            if not deterministic:
                self.replay.append((feat_np, best_raw))

            b_margins_all = np.full(obs.queued_user_ids.size, self.margin_j, dtype=np.float64)
            usable_all = np.maximum(obs.observed_battery_j - b_margins_all, 0.0)
            tau_chg = (
                compute_gated_precharge(self.cfg, obs, usable_all, b_margins_all, sel)
                if self.adaptive_precharge
                else 0.0
            )
            decisions.append(
                CellDecision(
                    uids, best_alloc.local_bits, best_alloc.remote_bits, best_alloc.frequency_hz,
                    best_alloc.bandwidth_hz, best_alloc.server_hz, best_alloc.tx_power_w,
                    precharge_s=tau_chg,
                )
            )
        self._step_count += 1
        if not deterministic and (self._step_count % 10 == 0):
            self._train_step()
        return decisions

    def observe_feedback(self, feedback: dict[str, np.ndarray]) -> None:
        return None

    def train_episodes(self, env_factory: Callable[[int], object], episodes: int = 8) -> list[float]:
        losses: list[float] = []
        for ep in range(episodes):
            env = env_factory(ep)
            obs = env.reset()
            done = False
            while not done:
                dec = self.act(obs, deterministic=False)
                obs, fb, done = env.step(dec)
                self.observe_feedback(fb)
            losses.append(self._train_step(batch_size=32))
        return losses
