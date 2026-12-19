"""Verification tests for the 4 core algorithmic optimizations and scientific rigor of C-RPD."""

import numpy as np

from crpd.config import ACIConfig, ChannelConfig, PhysicalConfig, SimConfig
from crpd.conformal import OnlineConformalCalibrator
from crpd.controllers import (
    CRPDOptController,
    EKFRPDController,
    NonRobustDPPController,
    StaticRPDController,
    WDROCantelliController,
)
from crpd.env import MultiCellWPTMECEnv
from crpd.gnn_marl import CRPDGNNController
from crpd.solver import solve_cell_coupled, uplink_rate


def _run(ctrl, phys: PhysicalConfig, chan: ChannelConfig, sim: SimConfig, **act_kw) -> dict[str, float]:
    env = MultiCellWPTMECEnv(phys, chan, sim)
    obs = env.reset()
    done = False
    while not done:
        dec = ctrl.act(obs, **act_kw)
        obs, fb, done = env.step(dec)
        ctrl.observe_feedback(fb)
    return env.metrics()


def test_closed_form_tx_power_reduces_energy_zero_violation():
    cfg = PhysicalConfig(static_power_w=0.002)
    bits = np.array([3200.0, 4000.0, 2800.0, 4800.0])
    true_b = np.array([65e-6, 90e-6, 55e-6, 110e-6])
    est_b = true_b + np.array([3e-6, -2e-6, 4e-6, -1e-6])
    ch = np.array([8e-7, 1.2e-6, 5e-7, 1.5e-6])
    p_mid = np.full(4, 0.5 * (cfg.tx_power_min_w + cfg.tx_power_max_w))
    margin = np.full(4, 5e-6)
    weights = np.array([40.0, 20.0, 80.0, 10.0])

    al_mid = solve_cell_coupled(cfg, bits, est_b, p_mid, ch, margin_j=margin, weights=weights, optimize_tx_power=False)
    al_opt = solve_cell_coupled(cfg, bits, est_b, p_mid, ch, margin_j=margin, weights=weights, optimize_tx_power=True)

    def dev_energy(al):
        r = uplink_rate(al.bandwidth_hz, al.tx_power_w, ch, cfg.noise_w, bandwidth_total_hz=cfg.bandwidth_hz)
        return cfg.capacitance * cfg.cycles_per_bit * al.local_bits * (al.frequency_hz**2) + (al.tx_power_w / r) * al.remote_bits + cfg.startup_energy_j

    e_mid = dev_energy(al_mid)
    e_opt = dev_energy(al_opt)

    assert np.all(e_opt <= true_b + 1e-12)
    assert al_opt.admitted_bits.sum() >= al_mid.admitted_bits.sum() - 1e-6
    assert e_opt.sum() <= e_mid.sum() + 1e-12


def test_ew_aci_fast_step_drift_recovery():
    phys = PhysicalConfig(static_power_w=0.002)
    chan = ChannelConfig(model="3gpp_inf_sl")
    sim = SimConfig(cells=4, users=40, slots=90, arrival_rate=0.08, drift_mode="step", rate_error_bound=0.15, seed=7)

    m_nr = _run(NonRobustDPPController(phys), phys, chan, sim)
    m_st = _run(StaticRPDController(phys, margin_j=phys.battery_estimation_error_j, rate_scale=0.90), phys, chan, sim)
    m_opt = _run(CRPDOptController(phys, ACIConfig(alpha_battery=0.01, alpha_rate=0.01), sim.users), phys, chan, sim)

    assert m_opt["battery_viol_pct"] <= 3.5
    assert m_opt["deadline_viol_pct"] <= 1.0
    assert m_opt["battery_viol_pct"] < 0.2 * m_st["battery_viol_pct"]
    assert m_opt["battery_viol_pct"] < 0.2 * m_nr["battery_viol_pct"]


def test_gated_precharge_high_eta_tot():
    """Historical Fixed-Share performance gate. See also the symmetric snapshot."""
    phys = PhysicalConfig(static_power_w=0.002)
    chan = ChannelConfig(model="3gpp_inf_sl")
    sim = SimConfig(cells=4, users=40, slots=90, arrival_rate=0.08, drift_mode="stationary", rate_error_bound=0.05, seed=7)

    m_opt = _run(CRPDOptController(phys, ACIConfig.original_fixed_share(alpha_battery=0.01, alpha_rate=0.01), sim.users), phys, chan, sim)
    assert m_opt["eta_tot_kbit_per_j"] > 150.0
    assert m_opt["work_pct"] > 35.0


def test_cross_cell_residual_gnn_matches_or_beats_opt():
    phys = PhysicalConfig(static_power_w=0.002)
    chan = ChannelConfig(model="3gpp_inf_sl")
    sim = SimConfig(cells=4, users=40, slots=60, arrival_rate=0.08, drift_mode="stationary", rate_error_bound=0.05, seed=7)

    m_opt = _run(CRPDOptController(phys, ACIConfig(alpha_battery=0.01, alpha_rate=0.01), sim.users), phys, chan, sim)

    def make_train_env(ep: int):
        return MultiCellWPTMECEnv(
            phys, chan, SimConfig(cells=4, users=40, slots=40, arrival_rate=0.08, drift_mode="stationary", rate_error_bound=0.05, seed=10_000 + ep)
        )

    gnn = CRPDGNNController(phys, ACIConfig(alpha_battery=0.01, alpha_rate=0.01), sim.users, seed=7)
    losses = gnn.train_episodes(make_train_env, episodes=3)
    assert all(np.isfinite(x) for x in losses)

    gnn.aci = CRPDOptController(phys, ACIConfig(alpha_battery=0.01, alpha_rate=0.01), sim.users).aci
    m_gnn = _run(gnn, phys, chan, sim, deterministic=True)
    assert m_gnn["work_pct"] >= 0.95 * m_opt["work_pct"]
    assert m_gnn["battery_viol_pct"] <= 3.0
    assert m_gnn["deadline_viol_pct"] <= 1.0


def test_zero_oracle_csi_leakage():
    phys = PhysicalConfig(static_power_w=0.002)
    chan = ChannelConfig(model="3gpp_inf_sl")
    sim = SimConfig(cells=4, users=32, slots=15, arrival_rate=0.25, rate_error_bound=0.10, seed=13)
    env = MultiCellWPTMECEnv(phys, chan, sim)
    ctrl = NonRobustDPPController(phys)
    obs = env.reset()
    checked = 0
    for _ in range(10):
        for c_obs in obs:
            if c_obs.queued_user_ids.size > 0:
                checked += 1
                true_dl = env.h_dl_true[c_obs.queued_user_ids, c_obs.cell_id]
                true_ul_cross = env.h_ul_true[c_obs.queued_user_ids, :]
                assert not np.allclose(c_obs.dl_channel_est, true_dl, rtol=1e-4, atol=0.0)
                assert not np.allclose(c_obs.cross_cell_ul_gains, true_ul_cross, rtol=1e-4, atol=0.0)
        obs, _, done = env.step(ctrl.act(obs))
        if done:
            break
    assert checked > 0


def test_dtaci_expert_weight_shift_under_drift():
    rng = np.random.default_rng(7)
    # Without exponential forgetting (decay=1.0), slow experts lag behind an abrupt shift while fast experts adapt quickly
    cal = OnlineConformalCalibrator(
        alpha_target=0.10,
        window=100,
        init_margin=1.0,
        min_history=5,
        decay=1.0,
        eta_mix=3.0,
        expert_gammas=(0.005, 0.02, 0.05, 0.20, 0.40),
    )
    for _ in range(60):
        cal.update(rng.uniform(0.0, 1.0))
    for _ in range(12):
        cal.update(rng.uniform(0.0, 6.0))
    assert cal.expert_weights[-2:].sum() > cal.expert_weights[:2].sum()
    assert cal.predict_margin() > 3.0


def test_fair_chassis_e2_dtaci_vs_wdro_and_ekf():
    phys = PhysicalConfig(static_power_w=0.002)
    chan = ChannelConfig(model="3gpp_inf_sl")
    sim = SimConfig(cells=4, users=40, slots=90, arrival_rate=0.08, drift_mode="step", rate_error_bound=0.15, seed=7)

    m_opt = _run(CRPDOptController(phys, ACIConfig(alpha_battery=0.01, alpha_rate=0.01), sim.users), phys, chan, sim)
    m_wdro = _run(WDROCantelliController(phys, adaptive_precharge=True, optimize_tx_power=True), phys, chan, sim)
    m_ekf = _run(EKFRPDController(phys, sim.users, adaptive_precharge=True, optimize_tx_power=True), phys, chan, sim)
    m_stat = _run(
        StaticRPDController(
            phys, margin_j=phys.battery_estimation_error_j, rate_scale=0.90, adaptive_precharge=True, optimize_tx_power=True
        ),
        phys, chan, sim,
    )

    assert m_opt["work_pct"] > m_wdro["work_pct"]
    assert m_opt["battery_viol_pct"] <= 3.5
    assert m_opt["battery_viol_pct"] < 0.20 * m_ekf["battery_viol_pct"]
    assert m_opt["battery_viol_pct"] < 0.15 * m_stat["battery_viol_pct"]


def test_symmetric_short_stationary_snapshot():
    """Numerical drift sentinel, not a claim that historical performance gates hold."""
    phys = PhysicalConfig(static_power_w=.002)
    for users, slots, seed, expected in [
        (32, 50, 11, (48.758363609, 173.53269885, 100/90, 200/90)),
        (40, 90, 7, (36.93797542, 133.19062741, 0., 100/94)),
    ]:
        sim = SimConfig(cells=4, users=users, slots=slots, arrival_rate=.08,
                        drift_mode="stationary", rate_error_bound=.05, seed=seed)
        chan = ChannelConfig(model="3gpp_inf_sl", rayleigh_fading=False) if users == 32 else ChannelConfig(model="3gpp_inf_sl")
        aci = ACIConfig(init_rate_margin_frac=.05) if users == 32 else ACIConfig()
        m = _run(CRPDOptController(phys, aci, users), phys, chan, sim)
        keys = ["work_pct", "eta_tot_kbit_per_j", "battery_viol_pct", "deadline_viol_pct"]
        np.testing.assert_allclose([m[k] for k in keys], expected, rtol=1e-7)
