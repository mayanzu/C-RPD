"""Full parallelized E1-E6 experiment suite runner for C-RPD (pure-CPU simulation)."""

from __future__ import annotations

import argparse
import subprocess
import json
import os
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from crpd.config import ACIConfig, ChannelConfig, PhysicalConfig, SimConfig
from crpd.conformal import DualChannelACI
from crpd.controllers import (
    BinaryOFDMAController,
    CRPDOptController,
    ChannelAwareSplitController,
    EKFRPDController,
    EmpBernsteinDROController,
    LocalDVFSController,
    NonRobustDPPController,
    StaticRPDController,
    WDROCantelliController,
)
from crpd.env import MultiCellWPTMECEnv
from crpd.gnn_marl import (
    CRPDGNNController,
    LyDROOController,
    PPOLagrangianBaseline,
    PPOLambdaBaseline,
    ShieldedGATMAPPOController,
    UnshieldedGATMAPPOController,
)
from crpd.traces import get_trace_provenance
from crpd.provenance import Run, PILOT_INDEX, default_folder
from crpd import timing


def bootstrap_ci(values: np.ndarray, n_boot: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    """Return (mean, lo_95, hi_95) percentile bootstrap CI (asymmetric, preserves non-negativity)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size <= 1:
        val = float(arr[0]) if arr.size == 1 else 0.0
        return val, val, val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return float(arr.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap_ci(
    values: np.ndarray,
    baseline_values: np.ndarray | None = None,
    n_boot: int = 5000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return (mean, lo_95, hi_95) for single-sample CI or true paired difference (values - baseline)."""
    arr = np.asarray(values, dtype=np.float64)
    if baseline_values is not None:
        base = np.asarray(baseline_values, dtype=np.float64)
        arr = arr - base
    return bootstrap_ci(arr, n_boot=n_boot, seed=seed)


def _train_with_viol_stats(
    ctrl: object,
    make_train_env,
    episodes: int,
    curve_out: list[dict] | None = None,
    val_env_fn=None,
    aci_cfg: ACIConfig | None = None,
    val_users: int = 90,
) -> tuple[float, float]:
    """Run training episodes while tracking physical battery/deadline violations & periodic fixed-seed validation."""
    if episodes <= 0:
        return 0.0, 0.0
    total_steps = 0
    bat_viols = 0
    dl_viols = 0
    for ep in range(episodes):
        if aci_cfg is not None and isinstance(ctrl, (CRPDGNNController, ShieldedGATMAPPOController)):
            ctrl.aci = DualChannelACI(val_users, aci_cfg, per_user=False)
        if isinstance(ctrl, CRPDGNNController):
            ctrl.reset_superframe()
        env = make_train_env(ep)
        obs = env.reset()
        done = False
        while not done:
            if isinstance(ctrl, CRPDGNNController):
                dec = ctrl.act(obs, deterministic=False)
                obs, fb, done = env.step(dec)
                ctrl.observe_feedback(fb)
                if len(ctrl.rollout_buffer) >= 30:
                    ctrl.train_step_surrogate()
            elif isinstance(ctrl, (PPOLagrangianBaseline, UnshieldedGATMAPPOController, ShieldedGATMAPPOController)):
                dec = ctrl.act(obs, deterministic=False)
                obs, fb, done = env.step(dec)
                ctrl.observe_feedback(fb)
                if len(ctrl.trajectory) >= 30:
                    ctrl.update_ppo(epochs=6)
            elif isinstance(ctrl, LyDROOController):
                dec = ctrl.act(obs)
                obs, fb, done = env.step(dec)
                ctrl.observe_feedback(fb)
            else:
                dec = ctrl.act(obs)
                obs, fb, done = env.step(dec)
                ctrl.observe_feedback(fb)
            bat_viols += int(fb.get("step_battery_violations", 0))
            dl_viols += int(fb.get("step_deadline_violations", 0))
            total_steps += int(fb.get("step_scheduled_users", 0))
        if isinstance(ctrl, CRPDGNNController) and ctrl.rollout_buffer:
            ctrl.train_step_surrogate()
        elif isinstance(ctrl, (PPOLagrangianBaseline, UnshieldedGATMAPPOController, ShieldedGATMAPPOController)) and ctrl.trajectory:
            ctrl.update_ppo(epochs=6)
        if curve_out is not None:
            m_ep = env.metrics()
            rec = {
                "episode": ep + 1,
                "work_pct": float(m_ep["work_pct"]),
                "battery_viol_pct": float(m_ep["battery_viol_pct"]),
                "deadline_viol_pct": float(m_ep["deadline_viol_pct"]),
                "val_work_pct": float("nan"),
                "val_bat_viol_pct": float("nan"),
            }
            if val_env_fn is not None and (ep == 0 or (ep + 1) % 5 == 0 or ep == episodes - 1):
                saved_aci = getattr(ctrl, "aci", None)
                if saved_aci is not None and aci_cfg is not None:
                    ctrl.aci = DualChannelACI(val_users, aci_cfg, per_user=False)
                if isinstance(ctrl, CRPDGNNController):
                    ctrl.reset_superframe()
                v_env = val_env_fn()
                v_obs = v_env.reset()
                v_done = False
                while not v_done:
                    if isinstance(ctrl, (CRPDGNNController, PPOLagrangianBaseline, UnshieldedGATMAPPOController, ShieldedGATMAPPOController, LyDROOController)):
                        v_dec = ctrl.act(v_obs, deterministic=True)
                    else:
                        v_dec = ctrl.act(v_obs)
                    v_obs, v_fb, v_done = v_env.step(v_dec)
                    if isinstance(ctrl, (CRPDGNNController, ShieldedGATMAPPOController)):
                        b_uids = v_fb.get("bat_user_ids", v_fb["user_ids"])
                        r_uids = v_fb.get("rate_user_ids", v_fb["user_ids"])
                        if b_uids.size > 0 or r_uids.size > 0:
                            ctrl.aci.update(
                                b_uids, v_fb["battery_residuals_j"], v_fb["rate_overestimates"],
                                used_battery_margins_j=v_fb["used_battery_margins_j"],
                                used_rate_eps=v_fb["used_rate_eps"],
                                used_bat_expert_margins=v_fb.get("used_bat_expert_margins"),
                                used_rate_expert_margins=v_fb.get("used_rate_expert_margins"),
                                rate_user_ids=r_uids,
                            )
                v_m = v_env.metrics()
                rec["val_work_pct"] = float(v_m["work_pct"])
                rec["val_bat_viol_pct"] = float(v_m["battery_viol_pct"])
                if saved_aci is not None:
                    ctrl.aci = saved_aci
                if hasattr(ctrl, "_pending_step"):
                    ctrl._pending_step = None
            curve_out.append(rec)
    denom = max(total_steps, 1)
    return 100.0 * bat_viols / denom, 100.0 * dl_viols / denom


def evaluate_policy(
    policy_name: str,
    phys: PhysicalConfig,
    chan: ChannelConfig,
    sim: SimConfig,
    aci: ACIConfig | None = None,
    train_episodes: int = 8,
    train_slots: int | None = None,
    fair_chassis: bool = False,
    fast_gnn_prior: bool = False,
    superframe_interval: int = 1,
    pretrained_ctrl: object | None = None,
    record_curve: bool = False,
    drop_unadmitted: bool = True,
    discrete_split: bool = False,
    frames: list | None = None,
    warmup: int = 0,
) -> dict[str, float]:
    torch.manual_seed(sim.seed)
    aci_cfg = (ACIConfig.original_fixed_share() if chan.legacy_inf_clutter else ACIConfig()) if aci is None else aci
    if policy_name == "C-RPD-Opt-FixedShare":
        aci_cfg = ACIConfig.original_fixed_share()

    ep_slots = sim.slots if train_slots is None else int(train_slots)
    split_mod = sim.split_model if discrete_split else None

    def make_train_env(ep: int) -> MultiCellWPTMECEnv:
        tr_split = "train" if sim.trace_split == "test" else sim.trace_split
        # Non-overlapping training seed streams across replicates while staying paired across policies within each replicate
        train_sim = replace(sim, slots=ep_slots, trace_split=tr_split, seed=10_000 + sim.seed * 100 + ep)
        return MultiCellWPTMECEnv(phys, chan, train_sim, drop_unadmitted=drop_unadmitted)

    def make_val_env() -> MultiCellWPTMECEnv:
        va_split = "val" if sim.trace_split == "test" else sim.trace_split
        va_seed = (5_000 + sim.seed * 100) if sim.trace_split == "test" else sim.seed
        val_sim = replace(sim, trace_split=va_split, seed=va_seed)
        return MultiCellWPTMECEnv(phys, chan, val_sim, drop_unadmitted=drop_unadmitted)

    train_bat_viol = 0.0
    train_dl_viol = 0.0
    curve: list[dict] | None = [] if record_curve else None

    if pretrained_ctrl is not None:
        ctrl = pretrained_ctrl
        if isinstance(ctrl, CRPDGNNController):
            ctrl.aci = DualChannelACI(sim.users, aci_cfg, per_user=False)
            ctrl.superframe_interval = max(int(superframe_interval), 1)
            ctrl.reset_superframe()
        elif isinstance(ctrl, ShieldedGATMAPPOController):
            ctrl.aci = DualChannelACI(sim.users, aci_cfg, per_user=False)
    elif policy_name in ("C-RPD-Opt", "C-RPD-Opt-Binary", "C-RPD-Opt-FixedShare"):
        ctrl = CRPDOptController(
            phys, aci_cfg, sim.users,
            delay_slots=sim.feedback_delay_slots, noise_std_j=sim.feedback_noise_std_j,
            discrete_split_model=split_mod, binary_only=policy_name == "C-RPD-Opt-Binary",
        )
    elif policy_name == "C-RPD-Opt-Rand":
        ctrl = CRPDOptController(
            phys, replace(aci_cfg, randomized_selection=True), sim.users,
            delay_slots=sim.feedback_delay_slots, noise_std_j=sim.feedback_noise_std_j,
        )
    elif policy_name == "C-RPD-SingleACI":
        ctrl = CRPDOptController(phys, replace(aci_cfg, single_gamma=True), sim.users)
    elif policy_name == "C-RPD-BatOnly":
        ctrl = CRPDOptController(phys, replace(aci_cfg, use_rate_channel=False), sim.users)
    elif policy_name == "C-RPD-NoPowerOpt":
        ctrl = CRPDOptController(phys, aci_cfg, sim.users, optimize_tx_power=False)
    elif policy_name == "C-RPD-NoPrecharge":
        ctrl = CRPDOptController(phys, aci_cfg, sim.users, adaptive_precharge=False)
    elif policy_name == "C-RPD-FastPrior":
        ctrl = CRPDGNNController(
            phys, aci_cfg, sim.users,
            fast_prior=True, zero_residual=True, reuse_overlap=sim.reuse_overlap, seed=sim.seed,
        )
    elif policy_name in ("C-RPD-GNN", "C-RPD-GNN-Fast"):
        use_fp = True if policy_name == "C-RPD-GNN-Fast" else fast_gnn_prior
        ctrl = CRPDGNNController(
            phys, aci_cfg, sim.users,
            fast_prior=use_fp, reuse_overlap=sim.reuse_overlap,
            superframe_interval=superframe_interval, discrete_split_model=split_mod, seed=sim.seed,
        )
        if train_episodes > 0:
            val_fn = make_val_env if record_curve else None
            train_bat_viol, train_dl_viol = _train_with_viol_stats(
                ctrl, make_train_env, train_episodes, curve_out=curve,
                val_env_fn=val_fn, aci_cfg=aci_cfg, val_users=sim.users,
            )
            ctrl.aci = DualChannelACI(sim.users, aci_cfg, per_user=False)
            ctrl.reset_superframe()
    elif policy_name == "WDRO-Cantelli":
        ctrl = WDROCantelliController(
            phys, alpha=aci_cfg.alpha_battery, window=aci_cfg.window,
            adaptive_precharge=True, optimize_tx_power=True,
        )
    elif policy_name == "EmpBernstein-DRO":
        ctrl = EmpBernsteinDROController(
            phys, decay=1.0, alpha=aci_cfg.alpha_battery, window=aci_cfg.window,
            adaptive_precharge=True, optimize_tx_power=True,
        )
    elif policy_name == "EmpBernstein-Exp":
        ctrl = EmpBernsteinDROController(
            phys, decay=aci_cfg.decay, alpha=aci_cfg.alpha_battery, window=aci_cfg.window,
            adaptive_precharge=True, optimize_tx_power=True,
        )
    elif policy_name == "EKF-RPD":
        ctrl = EKFRPDController(phys, sim.users, adaptive_precharge=True, optimize_tx_power=True)
    elif policy_name == "SplitGreedy":
        ctrl = ChannelAwareSplitController(
            phys, split_model=sim.split_model,
            margin_j=phys.battery_estimation_error_j if fair_chassis else 0.0,
            adaptive_precharge=fair_chassis,
            discrete_split=discrete_split,
        )
    elif policy_name == "LyDROO":
        ctrl = LyDROOController(phys, adaptive_precharge=fair_chassis, seed=sim.seed)
        if train_episodes > 0:
            val_fn = make_val_env if record_curve else None
            train_bat_viol, train_dl_viol = _train_with_viol_stats(ctrl, make_train_env, train_episodes, curve_out=curve, val_env_fn=val_fn)
    elif policy_name == "StaticRPD":
        ctrl = StaticRPDController(
            phys,
            margin_j=phys.battery_estimation_error_j,
            rate_scale=0.90,
            adaptive_precharge=fair_chassis,
            optimize_tx_power=fair_chassis,
            discrete_split_model=split_mod,
        )
    elif policy_name == "StaticRPD-FIFO":
        ctrl = StaticRPDController(
            phys, margin_j=phys.battery_estimation_error_j, rate_scale=0.90,
            fifo_single_user=True, adaptive_precharge=fair_chassis, optimize_tx_power=fair_chassis,
        )
    elif policy_name == "NonRobustDPP":
        ctrl = NonRobustDPPController(
            phys,
            adaptive_precharge=fair_chassis,
            optimize_tx_power=fair_chassis,
        )
    elif policy_name == "BinaryOFDMA":
        ctrl = BinaryOFDMAController(phys, adaptive_precharge=fair_chassis, discrete_split_model=split_mod)
    elif policy_name == "BinaryOFDMA-Fair":
        ctrl = CRPDOptController(
            phys, aci_cfg, sim.users,
            delay_slots=sim.feedback_delay_slots, noise_std_j=sim.feedback_noise_std_j,
            discrete_split_model=split_mod, binary_only=True,
        )
    elif policy_name == "LocalDVFS":
        ctrl = LocalDVFSController(phys)
    elif policy_name == "PPO-lambda":
        ctrl = PPOLambdaBaseline(phys)
    elif policy_name == "PPO-Lagrangian":
        ctrl = PPOLagrangianBaseline(phys, adaptive_precharge=fair_chassis, seed=sim.seed)
        if train_episodes > 0:
            val_fn = make_val_env if record_curve else None
            train_bat_viol, train_dl_viol = _train_with_viol_stats(ctrl, make_train_env, train_episodes, curve_out=curve, val_env_fn=val_fn)
    elif policy_name == "MAPPO-GAT":
        ctrl = UnshieldedGATMAPPOController(phys, adaptive_precharge=fair_chassis, seed=sim.seed)
        if train_episodes > 0:
            val_fn = make_val_env if record_curve else None
            train_bat_viol, train_dl_viol = _train_with_viol_stats(ctrl, make_train_env, train_episodes, curve_out=curve, val_env_fn=val_fn)
    elif policy_name == "MAPPO-GAT-Clip":
        ctrl = UnshieldedGATMAPPOController(phys, adaptive_precharge=fair_chassis, nominal_clip=True, seed=sim.seed)
        if train_episodes > 0:
            val_fn = make_val_env if record_curve else None
            train_bat_viol, train_dl_viol = _train_with_viol_stats(ctrl, make_train_env, train_episodes, curve_out=curve, val_env_fn=val_fn)
    elif policy_name == "MAPPO-GAT-Safe":
        ctrl = ShieldedGATMAPPOController(phys, aci_cfg, sim.users, adaptive_precharge=True, seed=sim.seed)
        if train_episodes > 0:
            val_fn = make_val_env if record_curve else None
            train_bat_viol, train_dl_viol = _train_with_viol_stats(
                ctrl, make_train_env, train_episodes, curve_out=curve,
                val_env_fn=val_fn, aci_cfg=aci_cfg, val_users=sim.users,
            )
            ctrl.aci = DualChannelACI(sim.users, aci_cfg, per_user=False)
    else:
        raise ValueError(f"Unknown policy: {policy_name}")

    env = MultiCellWPTMECEnv(phys, chan, sim, drop_unadmitted=drop_unadmitted)
    obs = env.reset()
    done = False
    step_times_ms: list[float] = []
    gat_times_ms: list[float] = []
    proj_times_ms: list[float] = []
    per_bs_samples_ms: list[float] = []
    max_per_bs_samples_ms: list[float] = []
    central_times_ms: list[float] = []
    backhaul_bytes: list[int] = []
    while not done:
        t0 = time.perf_counter()
        dec = ctrl.act(obs)
        t1 = time.perf_counter()
        obs, fb, done = env.step(dec)
        t2 = time.perf_counter()
        ctrl.observe_feedback(fb)
        t3 = time.perf_counter()
        step_times_ms.append(((t1 - t0) + (t3 - t2)) * 1000.0)
        if frames is not None and len(step_times_ms) > warmup:
            frames.append(dict(slot=len(step_times_ms) - 1, **timing.frame(ctrl, step_times_ms[-1])))
        if isinstance(ctrl, CRPDGNNController):
            gat_times_ms.append(float(ctrl.last_gat_ms))
            proj_times_ms.append(float(ctrl.last_local_proj_ms))
            backhaul_bytes.append(int(ctrl.last_backhaul_bytes))
        if hasattr(ctrl, "last_per_bs_times_ms") and ctrl.last_per_bs_times_ms:
            per_bs_samples_ms.extend(ctrl.last_per_bs_times_ms)
            max_per_bs_samples_ms.append(float(max(ctrl.last_per_bs_times_ms)))
        if hasattr(ctrl, "last_central_ms"):
            central_times_ms.append(float(ctrl.last_central_ms))

    out = env.metrics()
    if isinstance(ctrl, CRPDOptController) and policy_name == "C-RPD-Opt":
        for tag, cal in (("bat", ctrl.aci.bat_calibrators[0]), ("rate", ctrl.aci.rate_calibrators[0])):
            out[tag + "_nobs"] = cal.total_updates
            out[tag + "_misses"] = cal.total_errors
            for gamma, total in zip(cal.gammas, cal.pos_clip_remainder_sum):
                out[f"{tag}_clip_{gamma}"] = float(total)
    t_arr = np.asarray(step_times_ms, dtype=np.float64)
    pbs_arr = np.asarray(per_bs_samples_ms, dtype=np.float64)
    mpbs_arr = np.asarray(max_per_bs_samples_ms, dtype=np.float64)
    c_arr = np.asarray(central_times_ms, dtype=np.float64)
    out["step_time_mean_ms"] = float(t_arr.mean()) if t_arr.size else 0.0
    out["step_time_p95_ms"] = float(np.percentile(t_arr, 95)) if t_arr.size else 0.0
    out["step_time_p99_ms"] = float(np.percentile(t_arr, 99)) if t_arr.size else 0.0
    out["gat_time_mean_ms"] = float(np.mean(gat_times_ms)) if gat_times_ms else 0.0
    out["central_mean_ms"] = float(c_arr.mean()) if c_arr.size else 0.0
    out["central_p99_ms"] = float(np.percentile(c_arr, 99)) if c_arr.size else 0.0
    out["local_proj_mean_ms"] = float(np.mean(proj_times_ms)) if proj_times_ms else out["step_time_mean_ms"]
    out["local_proj_per_bs_ms"] = float(pbs_arr.mean()) if pbs_arr.size else (out["local_proj_mean_ms"] / max(float(sim.cells), 1.0))
    out["per_bs_mean_ms"] = out["local_proj_per_bs_ms"]
    out["per_bs_p99_ms"] = float(np.percentile(pbs_arr, 99)) if pbs_arr.size else 0.0
    out["max_per_bs_p99_ms"] = float(np.percentile(mpbs_arr, 99)) if mpbs_arr.size else 0.0
    out["unaccounted_time_ms"] = float(out["step_time_mean_ms"] - out["central_mean_ms"] - sim.cells * out["per_bs_mean_ms"])
    out["backhaul_bytes_per_slot"] = float(np.mean(backhaul_bytes)) if backhaul_bytes else 0.0
    out["backhaul_kbps"] = float((out["backhaul_bytes_per_slot"] * 8.0 / 0.010) / 1000.0)
    out["train_bat_viol_pct"] = float(train_bat_viol)
    out["train_dl_viol_pct"] = float(train_dl_viol)
    if curve is not None:
        out["_train_curve"] = curve  # type: ignore[assignment]
    return out


def _eval_job(job: dict) -> dict:
    torch.set_num_threads(1)
    # Optional resumable runs. Cache only completed jobs, keyed by inputs and source digest.
    cache = os.environ.get("CRPD_JOB_CACHE")
    if cache:
        signature = hashlib.sha256((repr(job) + os.environ["CRPD_RUN_ID"]).encode()).hexdigest()
        checkpoint = Path(cache) / (signature + ".json")
        if checkpoint.is_file():
            return json.loads(checkpoint.read_text(encoding="utf-8"))
    res = evaluate_policy(
        job["policy_name"],
        job["phys"],
        job["chan"],
        job["sim"],
        aci=job.get("aci"),
        train_episodes=job.get("train_episodes", 8),
        train_slots=job.get("train_slots", None),
        fair_chassis=job.get("fair_chassis", False),
        fast_gnn_prior=job.get("fast_gnn_prior", False),
        superframe_interval=job.get("superframe_interval", 1),
        record_curve=job.get("record_curve", False),
        drop_unadmitted=job.get("drop_unadmitted", True),
        discrete_split=job.get("discrete_split", False),
    )
    result = {**job["meta"], **res}
    if cache:
        tmp = checkpoint.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(result, default=float), encoding="utf-8")
        tmp.replace(checkpoint)
    return result


E5_SCALES = ((4, 50), (9, 200), (16, 500), (25, 1000))
E5_POLICIES = ("C-RPD-Opt", "C-RPD-GNN", "C-RPD-FastPrior")


def _train_e5(seed_idx: int, phys: PhysicalConfig, chan: ChannelConfig, aci_cfg: ACIConfig, train_ep: int) -> CRPDGNNController:
    """Train one C-RPD-GNN on 9 cells / 90 UEs and test zero-shot scale-up + superframe caching consistently."""
    torch.set_num_threads(1)
    train_sim = SimConfig(cells=9, users=90, slots=50, reuse_overlap=0.2, seed=500 + seed_idx)
    gnn = CRPDGNNController(phys, aci_cfg, train_sim.users, fast_prior=True, reuse_overlap=0.2, seed=500 + seed_idx)

    def make_train_env(ep: int) -> MultiCellWPTMECEnv:
        return MultiCellWPTMECEnv(phys, chan, replace(train_sim, seed=100_000 + 1000 * seed_idx + ep))

    _train_with_viol_stats(gnn, make_train_env, train_ep, aci_cfg=aci_cfg, val_users=train_sim.users)

    return gnn


def _eval_e5_seed(seed_idx, phys, chan, aci_cfg, train_ep):
    gnn = _train_e5(seed_idx, phys, chan, aci_cfg, train_ep)
    seed_rows: list[dict] = []
    sf_rows: list[dict] = []
    for cells, users in E5_SCALES:
        sim_eval = SimConfig(cells=cells, users=users, slots=100, seed=550 + seed_idx)
        m_opt = evaluate_policy("C-RPD-Opt", phys, chan, sim_eval, aci=aci_cfg, train_episodes=0)
        seed_rows.append({"exp": "E5", "cells": cells, "users": users, "seed": seed_idx, "policy": "C-RPD-Opt", **m_opt})
        m_gnn = evaluate_policy("C-RPD-GNN", phys, chan, sim_eval, aci=aci_cfg, superframe_interval=1, pretrained_ctrl=gnn)
        seed_rows.append({"exp": "E5", "cells": cells, "users": users, "seed": seed_idx, "policy": "C-RPD-GNN", **m_gnn})
        m_fp = evaluate_policy("C-RPD-FastPrior", phys, chan, sim_eval, aci=aci_cfg, train_episodes=0)
        seed_rows.append({"exp": "E5", "cells": cells, "users": users, "seed": seed_idx, "policy": "C-RPD-FastPrior", **m_fp})
        if cells == 25 and users == 1000:
            # Share exact N_sf=1 timing & performance from the E5 1000u run for 100% cross-table consistency
            sf_rows.append({"exp": "E5_SF", "cells": 25, "users": 1000, "superframe_interval": 1, "seed": seed_idx, **m_gnn})
            for n_sf in (5, 10):
                m_sf = evaluate_policy("C-RPD-GNN", phys, chan, sim_eval, aci=aci_cfg, superframe_interval=n_sf, pretrained_ctrl=gnn)
                sf_rows.append({"exp": "E5_SF", "cells": 25, "users": 1000, "superframe_interval": n_sf, "seed": seed_idx, **m_sf})
    return seed_rows, sf_rows


def run_timing(run, args, phys, chan):
    scales = [(c, u) for c, u in E5_SCALES if args.timing_users in (None, u)]
    sample_count = args.timing_slots
    cases = [dict(seed=s, cells=c, users=u, policy=p, superframe_interval=sf)
             for s in run.data["seeds"] for c, u in scales for p in E5_POLICIES
             for sf in ((1, 5, 10) if (p == "C-RPD-GNN" and u == 1000) else (1,))]
    run.plan("e5_timing_frames.csv", len(cases) * sample_count, cases=cases,
             warmup=args.warmup_slots, samples=sample_count, budget_ms=phys.frame_s * 1000,
             simulation_seeds=[550 + s for s in run.data["seeds"]])
    run.plan("e5_timing_summary.csv", len(cases))
    rows = []
    aci = ACIConfig()
    for s in run.data["seeds"]:
        gnn = _train_e5(s, phys, chan, aci, max(20, args.train_episodes))
        for case in cases:
            if case["seed"] != s:
                continue
            sim = SimConfig(cells=case["cells"], users=case["users"],
                            slots=args.warmup_slots + sample_count, seed=550 + s)
            samples = []
            evaluate_policy(case["policy"], phys, chan, sim, aci=aci, train_episodes=0,
                            superframe_interval=case["superframe_interval"],
                            pretrained_ctrl=gnn if case["policy"] == "C-RPD-GNN" else None,
                            frames=samples, warmup=args.warmup_slots)
            rows.extend({**case, **row} for row in samples)
    frames = pd.DataFrame(rows)
    frames.to_csv(run.folder / "e5_timing_frames.csv", index=False)
    timing.summarize(frames, phys.frame_s * 1000).to_csv(run.folder / "e5_timing_summary.csv", index=False)


def _log_trace_provenance(exp_id: str) -> None:
    prov = get_trace_provenance()
    print(f"[{exp_id}][TRACE] arrival={prov.get('arrival')} | topology={prov.get('topology')}")


def _run_jobs(jobs: list[dict], workers: int) -> list[dict]:
    if workers <= 1 or len(jobs) <= 1:
        return [_eval_job(j) for j in jobs]
    results: list[dict] = [None] * len(jobs)  # type: ignore[list-item]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        fut_map = {ex.submit(_eval_job, job): i for i, job in enumerate(jobs)}
        for count, fut in enumerate(as_completed(fut_map), 1):
            results[fut_map[fut]] = fut.result()
            if count % 5 == 0 or count == len(jobs):
                print(f"Completed {count}/{len(jobs)} jobs", flush=True)
    return results


def run_experiment_group(exp_id, run, phys_default, train_episodes=20, workers=6):
    seeds = run.data["seeds"]
    out_dir = run.folder

    def channel(model="3gpp_inf_sl"):
        return replace(run.data["config"]["channel"], model=model)

    def dispatch(jobs, filename=None, n_workers=workers):
        for job in jobs:
            if job["policy_name"] == "C-RPD-Opt-FixedShare":
                job["aci"] = ACIConfig.original_fixed_share()
            if job["policy_name"] == "C-RPD-Opt-Rand":
                # Preserve the original expert draws only for archival replays.
                offset = 0 if job["chan"].legacy_inf_clutter else job["sim"].seed
                job["aci"] = ACIConfig(randomized_selection=True, selection_seed=offset)
        run.jobs(filename or f"{exp_id.lower()}_results.csv", jobs)
        return _run_jobs(jobs, n_workers)

    t_start = time.perf_counter()

    if exp_id == "PILOT":
        jobs = [dict(policy_name=pol, phys=phys_default, chan=channel(),
                     sim=SimConfig(slots=50, seed=100 + s), fair_chassis=True, train_episodes=0,
                     meta=dict(exp="PILOT", channel="3gpp_inf_sl", seed=s, policy=pol))
                for s in seeds for pol in ("C-RPD-Opt", "C-RPD-Opt-Binary")]
        rows = dispatch(jobs)
    elif exp_id == "E1":
        jobs = []
        policies = ["C-RPD-Opt", "C-RPD-Opt-Binary", "StaticRPD", "StaticRPD-FIFO", "BinaryOFDMA", "NonRobustDPP"]
        for model in ("3gpp_inf_sl", "3gpp_inf_dl"):
            for s in seeds:
                for pol in policies:
                    jobs.append({
                        "policy_name": pol, "phys": phys_default, "chan": channel(model=model),
                        "sim": SimConfig(slots=400, seed=100 + s),
                        "fair_chassis": True, "train_episodes": 0,
                        "meta": {"exp": "E1", "channel": model, "seed": s, "policy": pol},
                    })
        rows = dispatch(jobs)
    elif exp_id == "E2":
        jobs = []
        policies = ["C-RPD-Opt", "C-RPD-Opt-FixedShare", "C-RPD-Opt-Rand", "WDRO-Cantelli", "EmpBernstein-DRO", "EmpBernstein-Exp", "EKF-RPD", "StaticRPD", "NonRobustDPP"]
        for drift in ("stationary", "step", "sinusoidal"):
            for s in seeds:
                for pol in policies:
                    jobs.append({
                        "policy_name": pol, "phys": phys_default, "chan": channel(model="3gpp_inf_sl"),
                        "sim": SimConfig(slots=1000, arrival_rate=0.025, drift_mode=drift, rate_error_bound=0.15, seed=200 + s),
                        "fair_chassis": True, "train_episodes": 0,
                        "meta": {"exp": "E2", "drift_mode": drift, "seed": s, "policy": pol},
                    })
        rows = dispatch(jobs)
    elif exp_id == "E3":
        phys_dvfs = replace(phys_default, discrete_dvfs_hz=(375e6, 750e6, 1.125e9, 1.5e9))
        jobs = []
        for pol in ("C-RPD-Opt", "C-RPD-GNN", "C-RPD-GNN-Fast", "BinaryOFDMA-Fair", "SplitGreedy", "StaticRPD", "BinaryOFDMA"):
            for s in seeds:
                jobs.append({
                    "policy_name": pol, "phys": phys_dvfs, "chan": channel(model="3gpp_inf_sl"),
                    "sim": SimConfig(
                        slots=300, workload_mode="split_inference",
                        arrival_source="alibaba_csv", topology_source="eua_csv", seed=300 + s,
                    ),
                    "fair_chassis": True, "train_episodes": max(train_episodes, 20), "train_slots": 150,
                    "drop_unadmitted": False, "discrete_split": True,
                    "meta": {"exp": "E3", "seed": s, "policy": pol},
                })
        rows = dispatch(jobs)
        _log_trace_provenance("E3")
    elif exp_id == "E4":
        jobs = []
        rl_ep = max(train_episodes, 60)
        for pol in (
            "C-RPD-Opt", "C-RPD-GNN-Fast", "C-RPD-FastPrior", "WDRO-Cantelli", "EmpBernstein-DRO",
            "EmpBernstein-Exp", "MAPPO-GAT-Safe", "MAPPO-GAT-Clip", "MAPPO-GAT", "LyDROO", "PPO-Lagrangian", "StaticRPD",
        ):
            is_rl = pol in ("C-RPD-GNN-Fast", "MAPPO-GAT-Safe", "MAPPO-GAT-Clip", "MAPPO-GAT", "LyDROO", "PPO-Lagrangian")
            for s in seeds:
                jobs.append({
                    "policy_name": pol, "phys": phys_default, "chan": channel(model="3gpp_inf_dl"),
                    "sim": SimConfig(
                        slots=300, arrival_source="shanghai_csv", topology_source="shanghai_csv",
                        drift_mode="step", rate_error_bound=0.15, reuse_overlap=0.65,
                        trace_split="test", seed=400 + s,
                    ),
                    "fair_chassis": True, "train_episodes": rl_ep if is_rl else 0, "train_slots": 300,
                    "record_curve": is_rl,
                    "meta": {"exp": "E4", "seed": s, "policy": pol},
                })
        run.plan("e4_learning_curves.csv", sum(j["train_episodes"] for j in jobs if j["record_curve"]),
                 episodes=rl_ep)
        rows = dispatch(jobs)
        curve_rows: list[dict] = []
        for r in rows:
            c_list = r.pop("_train_curve", None)
            if c_list:
                for item in c_list:
                    curve_rows.append({"policy": r["policy"], "seed": r["seed"], **item})
        if curve_rows:
            out_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(curve_rows).to_csv(out_dir / "e4_learning_curves.csv", index=False)
            print(f"[E4] wrote {len(curve_rows)} curve rows -> {out_dir / 'e4_learning_curves.csv'}")
        _log_trace_provenance("E4")
    elif exp_id == "E5":
        aci_cfg = ACIConfig()
        chan = channel(model="3gpp_inf_sl")
        # Short performance evaluations only. Use E5_TIMING for latency claims.
        run.plan("e5_results.csv", len(seeds) * len(E5_SCALES) * len(E5_POLICIES),
                 scales=E5_SCALES, policies=E5_POLICIES, slots=100,
                 simulation_seeds=[550 + s for s in seeds])
        run.plan("e5_superframe.csv", len(seeds) * 3, intervals=[1, 5, 10])
        rows = []
        sf_rows_all = []
        for s in seeds:
            sr, sfr = _eval_e5_seed(s, phys_default, chan, aci_cfg, max(train_episodes, 20))
            rows.extend(sr)
            sf_rows_all.extend(sfr)
        rows.sort(key=lambda r: (r["users"], r["policy"], r["seed"]))
        if sf_rows_all:
            out_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(sf_rows_all).to_csv(out_dir / "e5_superframe.csv", index=False)
            print(f"[E5_SF] wrote {len(sf_rows_all)} rows -> {out_dir / 'e5_superframe.csv'}")
    elif exp_id == "E6":
        jobs = []
        base_sim_kw = dict(slots=400, drift_mode="step", rate_error_bound=0.15)
        for pol in ("C-RPD-Opt", "C-RPD-BatOnly", "C-RPD-NoPowerOpt", "C-RPD-NoPrecharge"):
            for s in seeds:
                jobs.append({
                    "policy_name": pol, "phys": phys_default, "chan": channel(model="3gpp_inf_sl"),
                    "sim": SimConfig(**base_sim_kw, seed=600 + s),
                    "train_episodes": 0,
                    "meta": {"exp": "E6", "ablation": pol, "gamma": "dtaci", "seed": s, "policy": pol},
                })
        # Separated battery OCV vs uplink rate delay factorial + noise + causal lag-adaptive OCV compensator
        for abl_name, delay_b, delay_r, noise_s, buf_j, adap_lag in (
            ("C-RPD-DelayOnly", 3, 0, 0.0, 0.0, False),
            ("C-RPD-RateDelayOnly", 0, 3, 0.0, 0.0, False),
            ("C-RPD-NoiseOnly", 0, 0, 1e-6, 0.0, False),
            ("C-RPD-DelayedOCV", 3, 0, 1e-6, 0.0, False),
            ("C-RPD-JointDelay", 3, 3, 1e-6, 0.0, False),
            ("C-RPD-DelayedOCV-Buf", 3, 0, 1e-6, 2.5e-6, False),
            ("C-RPD-DelayedOCV-Adap", 3, 0, 1e-6, 0.0, True),
        ):
            for s in seeds:
                jobs.append({
                    "policy_name": "C-RPD-Opt", "phys": phys_default, "chan": channel(model="3gpp_inf_sl"),
                    "sim": SimConfig(
                        **base_sim_kw,
                        feedback_delay_slots=delay_b,
                        rate_feedback_delay_slots=delay_r,
                        feedback_noise_std_j=noise_s,
                        seed=600 + s,
                    ),
                    "aci": ACIConfig(ocv_noise_buffer_j=buf_j, lag_adaptive_ocv=adap_lag),
                    "train_episodes": 0,
                    "meta": {"exp": "E6", "ablation": abl_name, "gamma": "dtaci", "seed": s, "policy": abl_name},
                })
        # Single-gamma sweep (no duplicate 0.05 row, fixing AUD-08)
        for gamma in (0.01, 0.05, 0.15):
            for s in seeds:
                jobs.append({
                    "policy_name": "C-RPD-Opt", "phys": phys_default, "chan": channel(model="3gpp_inf_sl"),
                    "sim": SimConfig(**base_sim_kw, seed=600 + s),
                    "aci": ACIConfig(gamma_battery=gamma, gamma_rate=gamma, single_gamma=True),
                    "train_episodes": 0,
                    "meta": {"exp": "E6", "ablation": f"single_gamma_{gamma}", "gamma": gamma, "seed": s, "policy": "C-RPD-SingleACI"},
                })
        # Run E6 single-worker to avoid CPU timing contention (AUD-13)
        rows = dispatch(jobs, n_workers=1)
    elif exp_id == "ROBUST":
        out_dir.mkdir(parents=True, exist_ok=True)
        # 1. P2110B -12 dBm hardware cutoff check (10 seeds, InF-SL & InF-DL)
        jobs_p = []
        for ch in ("3gpp_inf_sl", "3gpp_inf_dl"):
            for enf in (False, True):
                phys_c = replace(phys_default, enforce_rx_sensitivity=enf)
                for s in seeds:
                    jobs_p.append({
                        "policy_name": "C-RPD-Opt", "phys": phys_c, "chan": channel(model=ch),
                        "sim": SimConfig(slots=400, seed=100 + s),
                        "fair_chassis": True, "train_episodes": 0,
                        "meta": {"exp": "P2110B", "channel": ch, "enforce_cutoff": enf, "seed": s, "policy": "C-RPD-Opt"},
                    })
        p_rows = dispatch(jobs_p, "p2110b_cutoff_results.csv")
        pd.DataFrame(p_rows).to_csv(out_dir / "p2110b_cutoff_results.csv", index=False)
        print(f"[P2110B] wrote {len(p_rows)} rows -> {out_dir / 'p2110b_cutoff_results.csv'}")

        # 2. delta_max sensitivity (35, 75, 150 uJ) under E2 Step Drift
        jobs_d = []
        for cap in (35e-6, 75e-6, 150e-6):
            for s in seeds:
                jobs_d.append({
                    "policy_name": "C-RPD-Opt", "phys": phys_default, "chan": channel(model="3gpp_inf_sl"),
                    "sim": SimConfig(slots=1000, arrival_rate=0.025, drift_mode="step", rate_error_bound=0.15, seed=200 + s),
                    "aci": ACIConfig(battery_domain_cap_j=cap),
                    "fair_chassis": True, "train_episodes": 0,
                    "meta": {"exp": "DELTA_CAP", "cap_uj": cap * 1e6, "seed": s, "policy": "C-RPD-Opt"},
                })
        d_rows = dispatch(jobs_d, "delta_max_sensitivity.csv")
        pd.DataFrame(d_rows).to_csv(out_dir / "delta_max_sensitivity.csv", index=False)
        print(f"[DELTA_CAP] wrote {len(d_rows)} rows -> {out_dir / 'delta_max_sensitivity.csv'}")

        # 3. Long-horizon 2,500-slot WPT pre-charge sustainability check (arrival=0.08 & 0.025)
        jobs_lh = []
        for arr in (0.08, 0.025):
            for pol in ("C-RPD-Opt", "C-RPD-NoPrecharge"):
                for s in seeds:
                    jobs_lh.append({
                        "policy_name": pol, "phys": phys_default, "chan": channel(model="3gpp_inf_sl"),
                        "sim": SimConfig(slots=2500, arrival_rate=arr, drift_mode="step", rate_error_bound=0.15, seed=600 + s),
                        "fair_chassis": True, "train_episodes": 0,
                        "meta": {"exp": "LONG_HORIZON", "arrival_rate": arr, "seed": s, "policy": pol},
                    })
        lh_rows = dispatch(jobs_lh, "long_horizon_precharge.csv")
        pd.DataFrame(lh_rows).to_csv(out_dir / "long_horizon_precharge.csv", index=False)
        print(f"[LONG_HORIZON] wrote {len(lh_rows)} rows -> {out_dir / 'long_horizon_precharge.csv'}")

        # 4. Low-load Lyapunov stability check (lambda_arr=0.004; both drop_unadmitted=True and False)
        jobs_low = []
        for drop_unad in (True, False):
            for drift in ("stationary", "step"):
                for pol in ("C-RPD-Opt", "WDRO-Cantelli", "EmpBernstein-DRO", "EmpBernstein-Exp", "StaticRPD"):
                    for s in seeds:
                        jobs_low.append({
                            "policy_name": pol, "phys": phys_default, "chan": channel(model="3gpp_inf_sl"),
                            "sim": SimConfig(slots=1000, arrival_rate=0.004, drift_mode=drift, rate_error_bound=0.15, seed=800 + s),
                            "fair_chassis": True, "train_episodes": 0, "drop_unadmitted": drop_unad,
                            "meta": {"exp": "LOW_LOAD", "drop_unadmitted": drop_unad, "drift_mode": drift, "seed": s, "policy": pol},
                        })
        low_rows = dispatch(jobs_low, "low_load_stability.csv")
        pd.DataFrame(low_rows).to_csv(out_dir / "low_load_stability.csv", index=False)
        print(f"[LOW_LOAD] wrote {len(low_rows)} rows -> {out_dir / 'low_load_stability.csv'}")

        # 5. Initial battery sensitivity on E2 Step Drift (10-150 uJ vs 500-1500 uJ)
        jobs_bi = []
        for b_tag, b_lo, b_hi in (("10_150uJ", 10e-6, 150e-6), ("500_1500uJ", 500e-6, 1500e-6)):
            phys_b = replace(phys_default, battery_initial_min_j=b_lo, battery_initial_max_j=b_hi)
            for pol in ("C-RPD-Opt", "WDRO-Cantelli", "EmpBernstein-DRO", "EmpBernstein-Exp"):
                for s in seeds:
                    jobs_bi.append({
                        "policy_name": pol, "phys": phys_b, "chan": channel(model="3gpp_inf_sl"),
                        "sim": SimConfig(slots=1000, arrival_rate=0.025, drift_mode="step", rate_error_bound=0.15, seed=200 + s),
                        "fair_chassis": True, "train_episodes": 0,
                        "meta": {"exp": "B_INIT_SENS", "b_init": b_tag, "seed": s, "policy": pol},
                    })
        bi_rows = dispatch(jobs_bi, "b_init_sensitivity.csv")
        pd.DataFrame(bi_rows).to_csv(out_dir / "b_init_sensitivity.csv", index=False)
        print(f"[B_INIT_SENS] wrote {len(bi_rows)} rows -> {out_dir / 'b_init_sensitivity.csv'}")

        # 6. E2 Step-Drift single-gamma comparison (0.01, 0.05, 0.15 vs DtACI)
        jobs_sg = []
        for gamma in (0.01, 0.05, 0.15):
            for s in seeds:
                jobs_sg.append({
                    "policy_name": "C-RPD-Opt", "phys": phys_default, "chan": channel(model="3gpp_inf_sl"),
                    "sim": SimConfig(slots=1000, arrival_rate=0.025, drift_mode="step", rate_error_bound=0.15, seed=200 + s),
                    "aci": ACIConfig(gamma_battery=gamma, gamma_rate=gamma, single_gamma=True),
                    "fair_chassis": True, "train_episodes": 0,
                    "meta": {"exp": "E2_SINGLE_GAMMA", "gamma": gamma, "seed": s, "policy": f"SingleACI-{gamma}"},
                })
        sg_rows = dispatch(jobs_sg, "e2_single_gamma.csv")
        pd.DataFrame(sg_rows).to_csv(out_dir / "e2_single_gamma.csv", index=False)
        print(f"[E2_SINGLE_GAMMA] wrote {len(sg_rows)} rows -> {out_dir / 'e2_single_gamma.csv'}")
        return pd.DataFrame(low_rows)
    else:
        raise ValueError(f"Unknown experiment id: {exp_id}")

    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"{exp_id.lower()}_results.csv"
    df.to_csv(out_csv, index=False)
    print(f"[{exp_id}] wrote {len(df)} rows -> {out_csv} ({time.perf_counter() - t_start:.1f}s)")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run C-RPD pure-simulation experiment suite.")
    parser.add_argument("--exp", default="E1", choices=["PILOT", "E5_TIMING", "E1", "E2", "E3", "E4", "E5", "E6", "ROBUST", "all"])
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--train-episodes", type=int, default=20)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed-start", type=int, default=PILOT_INDEX)
    parser.add_argument("--legacy-inf-clutter", action="store_true")
    parser.add_argument("--deadline-s", type=float, default=0.002)
    parser.add_argument("--startup-energy-j", type=float, default=4e-6)
    parser.add_argument("--active-wpt-max-s", type=float, default=0.002)
    parser.add_argument("--warmup-slots", type=int, default=100)
    parser.add_argument("--timing-slots", type=int, default=1000)
    parser.add_argument("--timing-users", type=int, choices=[u for _, u in E5_SCALES])
    args = parser.parse_args()
    if args.exp in ("E3", "E4", "all"):
        from crpd.provenance import require_inputs
        require_inputs([3, 4] if args.exp == "all" else [int(args.exp[1])])
    if args.exp in ("E5", "E6"):
        args.workers = 1
    if min(args.seeds, args.workers, args.timing_slots) < 1 or min(args.seed_start, args.warmup_slots) < 0:
        parser.error("Invalid seed, worker or slot count")
    if args.exp == "E5_TIMING":
        if os.environ.get("CRPD_TIMING_PARENT") != str(os.getppid()):
            env = dict(os.environ, CRPD_TIMING_PARENT=str(os.getpid()), OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                       BLIS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
            subprocess.run([sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
                           env=env, check=True)
            return
        args.workers = 1
        torch.set_num_interop_threads(1)
    torch.set_num_threads(1)
    phys = PhysicalConfig(deadline_s=args.deadline_s, startup_energy_j=args.startup_energy_j,
                          active_wpt_max_s=args.active_wpt_max_s)
    chan = ChannelConfig(legacy_inf_clutter=args.legacy_inf_clutter)
    seeds = range(args.seed_start, args.seed_start + args.seeds)
    args.out = args.out or default_folder(args.exp.lower())
    run = Run(args.out, args.exp, seeds, dict(arguments=vars(args)))
    run.data["config"].update(physical=phys, channel=chan)
    if args.exp in ("E5", "E5_TIMING", "all"):
        run.data["config"]["e5_training"] = dict(cells=9, users=90, slots=50, episodes=max(20, args.train_episodes),
            init_seeds=[500+s for s in seeds], episode_seeds=[list(range(100000+1000*s, 100000+1000*s+max(20, args.train_episodes))) for s in seeds])
    if args.exp == "E5_TIMING":
        run.data["runtime"]["parent_pid"] = os.getppid()
        run_timing(run, args, phys, chan)
        run.finish()
        return
    if os.environ.get("CRPD_JOB_CACHE"):
        Path(os.environ["CRPD_JOB_CACHE"]).mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        for f in [Path(__file__), *sorted((ROOT/"src/crpd").glob("*.py")), *sorted((ROOT/"data/raw").glob("*.csv"))]:
            h.update(f.read_bytes())
        h.update(str((torch.__version__, np.__version__, sys.version)).encode())
        os.environ["CRPD_RUN_ID"] = h.hexdigest()

    exps = ["E1", "E2", "E3", "E4", "E5", "E6"] if args.exp == "all" else [args.exp]
    for exp_id in exps:
        run_experiment_group(exp_id, run, phys, train_episodes=args.train_episodes, workers=args.workers)
    run.finish()


if __name__ == "__main__":
    main()
