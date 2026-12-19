"""Unit and integration tests for C-RPD hardening upgrades: Lagrangian dual, delayed OCV, and SINR-coupled GNN."""

import numpy as np

from crpd.config import ACIConfig, ChannelConfig, PhysicalConfig, SimConfig
from crpd.conformal import DualChannelACI, OnlineConformalCalibrator
from crpd.env import MultiCellWPTMECEnv
from crpd.gnn_marl import CRPDGNNController, ShieldedGATMAPPOController
from crpd.solver import solve_cell_coupled


def test_lagrangian_dual_solver_monotonic_and_feasible() -> None:
    cfg = PhysicalConfig(static_power_w=0.002)
    bits = np.array([4500.0, 3200.0, 5800.0, 2100.0])
    est_j = np.array([65e-6, 42e-6, 88e-6, 30e-6])
    ch = np.array([1.8e-9, 9.0e-10, 2.4e-9, 6.0e-10])
    margin = np.full(4, 5e-6)
    weights = np.array([1.2, 0.9, 1.5, 0.7])
    tx_w = np.full(4, cfg.tx_power_min_w)

    alloc_0 = solve_cell_coupled(
        cfg, bits, est_j, tx_w, ch,
        margin_j=margin, weights=weights, rate_scale=0.90, dual_iters=0, optimize_tx_power=False,
    )
    alloc_d = solve_cell_coupled(
        cfg, bits, est_j, tx_w, ch,
        margin_j=margin, weights=weights, rate_scale=0.90, dual_iters=8, optimize_tx_power=True,
    )
    assert np.sum(weights * alloc_d.admitted_bits) >= np.sum(weights * alloc_0.admitted_bits) - 1e-6
    assert alloc_d.bandwidth_hz.sum() <= cfg.bandwidth_hz + 1e-3
    assert alloc_d.server_hz.sum() <= cfg.server_hz + 1e-3
    assert np.all(alloc_d.tx_power_w >= cfg.tx_power_min_w - 1e-9)
    assert np.all(alloc_d.tx_power_w <= cfg.tx_power_max_w + 1e-9)


def test_delayed_noisy_ocv_feedback_queue() -> None:
    phys = PhysicalConfig(static_power_w=0.002)
    chan = ChannelConfig(model="3gpp_inf_sl")
    sim = SimConfig(
        cells=2, users=16, slots=12, arrival_rate=0.4,
        feedback_delay_slots=3, feedback_noise_std_j=1e-6, seed=11,
    )
    env = MultiCellWPTMECEnv(phys, chan, sim)
    obs = env.reset()
    from crpd.controllers import CRPDOptController

    ctrl = CRPDOptController(phys, ACIConfig(), sim.users)
    empty_early = 0
    nonempty_late = 0
    for step_idx in range(sim.slots):
        dec = ctrl.act(obs)
        obs, fb, _ = env.step(dec)
        ctrl.observe_feedback(fb)
        if step_idx < 3:
            assert fb["user_ids"].size == 0
            empty_early += 1
        elif fb["user_ids"].size > 0:
            assert np.all(fb["battery_residuals_j"] >= 0.0)
            nonempty_late += 1
    assert empty_early == 3
    assert nonempty_late > 0


def test_gnn_sinr_training_and_zeroshot_scale_transfer() -> None:
    phys = PhysicalConfig(static_power_w=0.002)
    chan = ChannelConfig(model="3gpp_inf_dl")
    ctrl = CRPDGNNController(phys, ACIConfig(), 24, fast_prior=True, reuse_overlap=0.65, seed=7)

    def make_train(ep: int) -> MultiCellWPTMECEnv:
        return MultiCellWPTMECEnv(
            phys, chan, SimConfig(cells=4, users=24, slots=20, reuse_overlap=0.65, arrival_rate=0.2, seed=500 + ep)
        )

    losses = ctrl.train_episodes(make_train, episodes=3)
    assert len(losses) == 3
    assert all(np.isfinite(val) for val in losses)

    # Zero-shot transfer onto larger 9-cell 90-UE network without reinitializing weights
    big_sim = SimConfig(cells=9, users=90, slots=15, reuse_overlap=0.65, arrival_rate=0.15, seed=99)
    ctrl.aci = DualChannelACI(big_sim.users, ACIConfig(), per_user=False)
    big_env = MultiCellWPTMECEnv(phys, chan, big_sim)
    obs = big_env.reset()
    done = False
    while not done:
        dec = ctrl.act(obs, deterministic=True)
        obs, fb, done = big_env.step(dec)
        ctrl.observe_feedback(fb)
    m = big_env.metrics()
    assert m["work_pct"] > 0.0
    assert m["battery_viol_pct"] < 5.0


def test_unclipped_dtaci_monotone_adversarial_bound() -> None:
    """R1-M1 fix: unclipped ACI with domain cap satisfies telescoping bound on monotone sequence."""
    alpha_t = 0.05
    gamma = 0.05
    T = 400
    cal = OnlineConformalCalibrator(
        alpha_target=alpha_t, gamma=gamma, window=60, init_margin=0.1,
        min_history=5, max_margin=1.0, single_gamma=True, unclipped_alpha=True,
    )
    errs = []
    for t in range(T):
        r_t = float(t) / float(T)
        m = cal.predict_margin()
        errs.append(cal.update(r_t, used_margin=m))
    # Exact unclipped ACI telescoping bound: |mean(err) - alpha| <= (1 + gamma) / (gamma * T)
    bound = (1.0 + gamma) / (gamma * T) + 1e-9
    assert abs(float(np.mean(errs)) - alpha_t) <= bound


def test_separated_energy_and_throughput_weights_and_utility() -> None:
    """AUD-01 fix: energy_weights penalize device energy while throughput_weights reward admitted bits."""
    cfg = PhysicalConfig(static_power_w=0.002)
    # Bandwidth-limited regime so shifting (W_k, F_k) toward high-weight user increases weighted bits
    bits = np.array([6000.0, 6000.0, 6000.0, 6000.0])
    est_j = np.array([140e-6, 140e-6, 140e-6, 140e-6])
    ch = np.array([1.5e-8, 1.5e-8, 1.5e-8, 1.5e-8])
    margin = np.full(4, 5e-6)
    energy_w = np.array([10.0, 10.0, 10.0, 10.0])
    thru_w = np.array([5.0, 1.0, 1.0, 1.0])
    tx_w = np.full(4, 0.025)

    alloc = solve_cell_coupled(
        cfg, bits, est_j, tx_w, ch,
        margin_j=margin, weights=energy_w, throughput_weights=thru_w,
        rate_scale=0.90, dual_iters=6, optimize_tx_power=False,
    )
    # User 0 has 5x higher throughput weight and should receive strictly more bandwidth/CPU
    assert alloc.bandwidth_hz[0] > alloc.bandwidth_hz[1]
    assert alloc.server_hz[0] > alloc.server_hz[1]
    assert alloc.admitted_bits[0] > alloc.admitted_bits[1]

    # Higher energy_weights should NOT increase device energy (penalizes E_dev in 1D RF-breakpoint split)
    from crpd.solver import solve_single_user, uplink_rate
    al_lo = solve_single_user(cfg, bits, est_j, tx_w, ch, margin_j=margin, objective="weighted", weight=1.0)
    al_hi = solve_single_user(cfg, bits, est_j, tx_w, ch, margin_j=margin, objective="weighted", weight=500.0)
    r = uplink_rate(cfg.bandwidth_hz, tx_w, ch, cfg.noise_w)
    e_lo = cfg.capacitance * cfg.cycles_per_bit * al_lo.local_bits * (al_lo.frequency_hz**2) + (tx_w / r) * al_lo.remote_bits
    e_hi = cfg.capacitance * cfg.cycles_per_bit * al_hi.local_bits * (al_hi.frequency_hz**2) + (tx_w / r) * al_hi.remote_bits
    assert np.all(e_hi <= e_lo + 1e-12)


def test_fast_prior_and_shielded_mappo_and_bat_only() -> None:
    """Verify new C-RPD ablations: C-RPD-FastPrior, MAPPO-GAT-Safe, and C-RPD-BatOnly."""
    phys = PhysicalConfig(static_power_w=0.002)
    chan = ChannelConfig(model="3gpp_inf_sl")
    sim = SimConfig(cells=2, users=16, slots=20, arrival_rate=0.15, seed=77)

    # 1. C-RPD-FastPrior (zero_residual=True)
    fp = CRPDGNNController(phys, ACIConfig(), sim.users, fast_prior=True, zero_residual=True, seed=77)
    env = MultiCellWPTMECEnv(phys, chan, sim)
    obs = env.reset()
    done = False
    while not done:
        obs, fb, done = env.step(fp.act(obs, deterministic=True))
        fp.observe_feedback(fb)
    assert env.metrics()["work_pct"] > 0.0
    assert env.metrics()["battery_viol_pct"] < 5.0

    # 2. ShieldedGATMAPPOController (MAPPO-GAT-Safe)
    sm = ShieldedGATMAPPOController(phys, ACIConfig(), sim.users, seed=77)
    logs = sm.train_episodes(lambda ep: MultiCellWPTMECEnv(phys, chan, SimConfig(cells=2, users=16, slots=15, arrival_rate=0.15, seed=700 + ep)), episodes=2)
    assert len(logs) == 2

    # 3. C-RPD-BatOnly (use_rate_channel=False)
    aci_bat = DualChannelACI(sim.users, ACIConfig(use_rate_channel=False))
    _, rs = aci_bat.get_margins(np.array([0, 1]))
    assert np.allclose(rs, 1.0)


def test_aligned_baselines_superframe_and_global_metrics() -> None:
    """Verify P0-P1 fixes: aligned WDRO/EmpBernstein caps, adaptive EKF, superframe caching, and global env metrics."""
    from crpd.controllers import EKFRPDController, EmpBernsteinDROController, WDROCantelliController

    phys = PhysicalConfig(static_power_w=0.002)
    chan = ChannelConfig(model="3gpp_inf_dl")
    sim = SimConfig(cells=2, users=16, slots=40, arrival_rate=0.2, drift_mode="step", seed=21)

    # 1. Aligned caps on WDRO-Cantelli & EmpBernstein-DRO
    wdro = WDROCantelliController(phys, alpha=0.01)
    ebd = EmpBernsteinDROController(phys, alpha=0.01)
    assert abs(wdro.bat_cap_j - 35e-6) < 1e-12
    assert abs(wdro.rate_cap - 0.60) < 1e-12
    assert abs(ebd.bat_cap_j - 35e-6) < 1e-12
    assert abs(ebd.rate_cap - 0.60) < 1e-12

    # 2. Innovation-adaptive EKF actually adapts margin upward after step bias
    ekf_ctrl = EKFRPDController(phys, sim.users)
    init_m = ekf_ctrl.ekf.current_margin_j()
    env = MultiCellWPTMECEnv(phys, chan, sim)
    obs = env.reset()
    done = False
    while not done:
        dec = ekf_ctrl.act(obs)
        obs, fb, done = env.step(dec)
        ekf_ctrl.observe_feedback(fb)
    assert ekf_ctrl.ekf.current_margin_j() > init_m
    m = env.metrics()
    assert "mean_queue_len" in m and "partial_drop_pct" in m and "unserved_end_tasks" in m
    assert m["mean_queue_len"] >= 0.0

    # 3. Superframe interval caching & split timing in CRPDGNNController
    gnn = CRPDGNNController(phys, ACIConfig(), sim.users, fast_prior=True, superframe_interval=5, seed=7)
    env2 = MultiCellWPTMECEnv(phys, chan, sim)
    obs = env2.reset()
    gnn.reset_superframe()
    gat_zero_count = 0
    for _ in range(10):
        dec = gnn.act(obs, deterministic=True)
        if gnn.last_gat_ms == 0.0:
            gat_zero_count += 1
        assert gnn.last_local_proj_ms >= 0.0
        obs, fb, _ = env2.step(dec)
        gnn.observe_feedback(fb)
    # Out of 10 slots with superframe_interval=5, slots 0 and 5 run GAT; 8 slots reuse cached residuals
    assert gat_zero_count == 8
    assert gnn.last_backhaul_bytes == 0  # slot 9 used cached superframe residuals


def test_major_revision_mechanisms_and_spatial_metrics() -> None:
    """Verify randomized DtACI, exp-weighted EmpBernstein, adaptive OCV lag buffer, y>0 rate filter, and spatial stats."""
    from crpd.controllers import CRPDOptController, EmpBernsteinDROController

    phys = PhysicalConfig(static_power_w=0.002)
    assert phys.enforce_rx_sensitivity is True  # No sub-sensitivity ghost energy by default
    chan = ChannelConfig(model="3gpp_inf_sl")
    sim = SimConfig(cells=2, users=16, slots=40, arrival_rate=0.15, feedback_delay_slots=3, feedback_noise_std_j=1e-6, drift_mode="step", seed=44)

    # 1. Adaptive OCV lag compensator + randomized DtACI selection
    ctrl_adap = CRPDOptController(
        phys, ACIConfig(lag_adaptive_ocv=True, randomized_selection=True), sim.users,
        delay_slots=3, noise_std_j=1e-6,
    )
    env = MultiCellWPTMECEnv(phys, chan, sim)
    obs = env.reset()
    done = False
    while not done:
        dec = ctrl_adap.act(obs)
        obs, fb, done = env.step(dec)
        ctrl_adap.observe_feedback(fb)
    m = env.metrics()
    assert ctrl_adap.aci.bat_calibrators[0].noise_buffer > 0.0
    assert "user_bv_p95_pct" in m and m["user_bv_p95_pct"] >= m["user_bv_median_pct"]

    # 2. Exponentially-weighted EmpBernstein-DRO
    ebd_exp = EmpBernsteinDROController(phys, decay=0.96, alpha=0.01)
    env2 = MultiCellWPTMECEnv(phys, chan, SimConfig(cells=2, users=16, slots=30, arrival_rate=0.15, seed=45))
    obs2 = env2.reset()
    done2 = False
    while not done2:
        obs2, fb2, done2 = env2.step(ebd_exp.act(obs2))
        ebd_exp.observe_feedback(fb2)
    assert env2.metrics()["work_pct"] > 0.0

    # 3. Selection-biased rate channel ignores NaN residuals cleanly
    aci = DualChannelACI(4, ACIConfig())
    aci.update(np.array([0, 1]), np.array([3e-6, 4e-6]), np.array([0.05, float("nan")]))
    assert aci.bat_calibrators[0].total_updates == 2
    assert aci.rate_calibrators[0].total_updates == 1
