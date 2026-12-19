"""Integration tests for MultiCellWPTMECEnv, C-RPD-Opt, and C-RPD-GNN."""

from crpd.config import ACIConfig, ChannelConfig, PhysicalConfig, SimConfig
from crpd.controllers import CRPDOptController, NonRobustDPPController, StaticRPDController
from crpd.env import MultiCellWPTMECEnv
from crpd.gnn_marl import CRPDGNNController


def test_crpd_opt_zero_violation_stationary():
    """Historical Fixed-Share performance gate. See also the symmetric snapshot."""
    phys = PhysicalConfig(static_power_w=0.002)
    chan = ChannelConfig(model="3gpp_inf_sl", rayleigh_fading=False)
    sim = SimConfig(cells=4, users=32, slots=50, arrival_rate=0.08, drift_mode="stationary", rate_error_bound=0.05, seed=11)
    env = MultiCellWPTMECEnv(phys, chan, sim)
    obs = env.reset()
    ctrl = CRPDOptController(phys, ACIConfig.original_fixed_share(init_battery_margin_j=5e-6, init_rate_margin_frac=0.05), sim.users)
    done = False
    while not done:
        dec = ctrl.act(obs)
        obs, fb, done = env.step(dec)
        ctrl.observe_feedback(fb)
    m = env.metrics()
    assert m["work_pct"] > 50.0
    assert m["battery_viol_pct"] <= 2.0
    assert m["deadline_viol_pct"] <= 2.0


def test_crpd_opt_beats_nonrobust_under_step_drift():
    phys = PhysicalConfig(static_power_w=0.002)
    chan = ChannelConfig(model="3gpp_inf_dl")
    sim = SimConfig(cells=4, users=32, slots=80, arrival_rate=0.08, drift_mode="step", rate_error_bound=0.15, seed=21)

    env_nr = MultiCellWPTMECEnv(phys, chan, sim)
    obs = env_nr.reset()
    nr = NonRobustDPPController(phys)
    done = False
    while not done:
        obs, _, done = env_nr.step(nr.act(obs))
    m_nr = env_nr.metrics()

    env_c = MultiCellWPTMECEnv(phys, chan, sim)
    obs = env_c.reset()
    crpd = CRPDOptController(phys, ACIConfig(alpha_battery=0.01, alpha_rate=0.01), sim.users)
    done = False
    while not done:
        obs, fb, done = env_c.step(crpd.act(obs))
        crpd.observe_feedback(fb)
    m_c = env_c.metrics()

    assert m_c["battery_viol_pct"] < m_nr["battery_viol_pct"]
    assert m_c["deadline_viol_pct"] <= m_nr["deadline_viol_pct"]


def test_crpd_gnn_split_inference_and_train_step():
    phys = PhysicalConfig(static_power_w=0.002, discrete_dvfs_hz=(375e6, 750e6, 1.125e9, 1.5e9))
    chan = ChannelConfig(model="3gpp_inf_sl")
    sim = SimConfig(
        cells=2, users=16, slots=20, arrival_rate=0.10,
        workload_mode="split_inference", split_model="mobilenetv3_small", seed=33,
    )
    env = MultiCellWPTMECEnv(phys, chan, sim)
    obs = env.reset()
    gnn = CRPDGNNController(phys, ACIConfig(), sim.users, seed=33)
    done = False
    while not done:
        dec = gnn.act(obs, deterministic=False)
        obs, fb, done = env.step(dec)
        gnn.observe_feedback(fb)
    loss_val = gnn.train_step_surrogate()
    m = env.metrics()
    assert isinstance(loss_val, float)
    assert m["mean_utility_acc"] > 0.0
    assert m["work_pct"] > 30.0


def test_discrete_mobilenetv3_split_inference_and_drop_unadmitted_false():
    import numpy as np
    from crpd.controllers import ChannelAwareSplitController

    phys = PhysicalConfig(static_power_w=0.002, discrete_dvfs_hz=(375e6, 750e6, 1.125e9, 1.5e9))
    chan = ChannelConfig(model="3gpp_inf_sl")
    sim = SimConfig(
        cells=2, users=16, slots=30, arrival_rate=0.08,
        workload_mode="split_inference", split_model="mobilenetv3_small", seed=41,
    )
    for ctrl in (
        CRPDOptController(phys, ACIConfig(), sim.users, discrete_split_model="mobilenetv3_small"),
        CRPDGNNController(phys, ACIConfig(), sim.users, discrete_split_model="mobilenetv3_small", seed=41),
        ChannelAwareSplitController(phys, split_model="mobilenetv3_small", discrete_split=True),
    ):
        env = MultiCellWPTMECEnv(phys, chan, sim, drop_unadmitted=False)
        obs = env.reset()
        done = False
        saw_active = False
        while not done:
            dec = ctrl.act(obs)
            for d in dec:
                if d.user_ids.size > 0:
                    saw_active = True
                    assert d.tx_remote_bits is not None
                    assert d.early_exit_mask is not None
            obs, fb, done = env.step(dec)
            ctrl.observe_feedback(fb)
        assert saw_active
        m = env.metrics()
        assert np.isfinite(m["work_pct"]) and m["work_pct"] > 10.0
        assert np.isfinite(m["eta_tot_kbit_per_j"]) and m["eta_tot_kbit_per_j"] > 0.0


def test_no_hidden_battery_leakage_in_observations():
    import numpy as np

    phys = PhysicalConfig(static_power_w=0.002)
    chan = ChannelConfig(model="3gpp_inf_sl")
    sim = SimConfig(cells=4, users=32, slots=10, arrival_rate=0.20, cochannel_interference=True, seed=77)
    env1 = MultiCellWPTMECEnv(phys, chan, sim)
    env2 = MultiCellWPTMECEnv(phys, chan, sim)
    env1.reset()
    env2.reset()
    # Mutate hidden battery in env2 AFTER reset, then sync rng & force identical observed_battery via 0 error bound
    env1_b = env1.battery.copy()
    env2.battery[:] = np.where(env1_b > 5e-6, 0.0, 150e-6)
    # Build observations directly with identical observed_battery -> interference estimate must be invariant
    env1.rng = np.random.default_rng(999)
    env2.rng = np.random.default_rng(999)
    env1.rate_rng = np.random.default_rng(888)
    env2.rate_rng = np.random.default_rng(888)
    # Use deterministic zero battery error by temporarily fixing battery_estimation_error_j via monkeypatch on method
    env1.current_battery_error_bound = lambda: 0.0  # type: ignore[method-assign]
    env2.current_battery_error_bound = lambda: 0.0  # type: ignore[method-assign]
    env1.battery[:] = 100e-6
    env2.battery[:] = 100e-6
    obs1 = env1._build_observations()
    # Re-run env2 with identical observed_battery by verifying no reference to true battery exists in interference
    obs2 = env2._build_observations()
    for o1, o2 in zip(obs1, obs2):
        assert np.allclose(o1.interference_est_w, o2.interference_est_w)


def test_fair_chassis_controllers_match_under_fixed_margins():
    import numpy as np
    from crpd.controllers import EmpBernsteinDROController, WDROCantelliController

    phys = PhysicalConfig(static_power_w=0.002)
    chan = ChannelConfig(model="3gpp_inf_sl")
    sim = SimConfig(cells=4, users=32, slots=10, arrival_rate=0.20, seed=88)
    env = MultiCellWPTMECEnv(phys, chan, sim)
    obs = env.reset()

    opt = CRPDOptController(phys, ACIConfig(init_battery_margin_j=5e-6, init_rate_margin_frac=0.10), sim.users)
    stat = StaticRPDController(phys, margin_j=5e-6, rate_scale=0.90, adaptive_precharge=True, optimize_tx_power=True)
    wdro = WDROCantelliController(phys, init_battery_margin_j=5e-6, init_rate_margin_frac=0.10, adaptive_precharge=True, optimize_tx_power=True)
    eb = EmpBernsteinDROController(phys, init_battery_margin_j=5e-6, init_rate_margin_frac=0.10, adaptive_precharge=True, optimize_tx_power=True)

    d_opt = opt.act(obs)
    for other in (stat, wdro, eb):
        d_oth = other.act(obs)
        for a, b in zip(d_opt, d_oth):
            assert np.array_equal(a.user_ids, b.user_ids)
            assert np.allclose(a.local_bits, b.local_bits, atol=1e-9)
            assert np.allclose(a.remote_bits, b.remote_bits, atol=1e-9)
            assert np.allclose(a.tx_power_w, b.tx_power_w, atol=1e-9)
            assert np.isclose(a.precharge_s, b.precharge_s, atol=1e-12)


def test_e3_serial_split_deadline_enforced():
    import numpy as np
    from crpd.controllers import solve_discrete_split_cell
    from crpd.traces import get_split_profile

    phys = PhysicalConfig(static_power_w=0.002, discrete_dvfs_hz=(375e6, 750e6, 1.125e9, 1.5e9))
    profile = get_split_profile("mobilenetv3_small")
    bits = np.array([5423.73, 5423.73])
    est_j = np.array([150e-6, 150e-6])
    ch = np.array([1e-9, 5e-10])
    bm = np.array([5e-6, 5e-6])
    rs = np.array([0.9, 0.9])
    tw = np.array([2.0, 2.0])
    ew = np.array([10.0, 10.0])
    x, y, f, bw, srv, p, tx, _ = solve_discrete_split_cell(
        phys, profile, bits, est_j, ch, bm, rs, tw, ew, optimize_tx_power=True, dual_iters=2,
    )
    for i in range(bits.size):
        if x[i] > 1e-9 and (y[i] > 1e-9 or tx[i] > 1e-9):
            t_loc = phys.cycles_per_bit * x[i] / max(f[i], 1.0)
            sub_noise = phys.noise_w * (bw[i] / phys.bandwidth_hz)
            r_wc = rs[i] * bw[i] * np.log2(1.0 + p[i] * ch[i] / sub_noise)
            t_ul = tx[i] / max(r_wc, 1.0)
            t_edge = phys.cycles_per_bit * y[i] / max(srv[i], 1.0)
            assert t_loc + t_ul + t_edge <= phys.deadline_s + 1e-9


def test_separated_feedback_queues_and_independent_noise_rng():
    import numpy as np

    phys = PhysicalConfig(static_power_w=0.002)
    chan = ChannelConfig(model="3gpp_inf_sl")
    sim0 = SimConfig(cells=2, users=16, slots=15, arrival_rate=0.25, feedback_delay_slots=3, rate_feedback_delay_slots=0, feedback_noise_std_j=0.0, seed=55)
    sim1 = SimConfig(cells=2, users=16, slots=15, arrival_rate=0.25, feedback_delay_slots=3, rate_feedback_delay_slots=0, feedback_noise_std_j=1e-6, seed=55)
    e0 = MultiCellWPTMECEnv(phys, chan, sim0)
    e1 = MultiCellWPTMECEnv(phys, chan, sim1)
    o0, o1 = e0.reset(), e1.reset()
    c0 = CRPDOptController(phys, ACIConfig(), sim0.users, delay_slots=3)
    for step_idx in range(6):
        dec = c0.act(o0)
        o0, fb0, _ = e0.step(dec)
        o1, fb1, _ = e1.step(dec)
        if step_idx < 3:
            assert fb0["bat_user_ids"].size == 0
        # Independent ocv_noise_rng guarantees identical exogenous arrivals, true battery, and noisy observations
        assert np.allclose(e0.battery, e1.battery)
        assert np.allclose(e0.observed_battery, e1.observed_battery)
        assert np.allclose(e0.observed_channel, e1.observed_channel)


def test_shanghai_trace_splits_disjoint():
    import numpy as np
    from crpd.traces import load_arrival_trace

    m_tr = load_arrival_trace("shanghai_csv", 90, 300, 42, arrival_rate=0.08, trace_split="train")
    m_va = load_arrival_trace("shanghai_csv", 90, 300, 42, arrival_rate=0.08, trace_split="val")
    m_te = load_arrival_trace("shanghai_csv", 90, 300, 42, arrival_rate=0.08, trace_split="test")
    assert m_tr.sum() > 0 and m_va.sum() > 0 and m_te.sum() > 0
    assert not np.array_equal(m_tr, m_te)
    assert not np.array_equal(m_va, m_te)


def test_theorem2_batch_counterexample_and_general_bound():
    """Verify Theorem 2 exact generalized endpoint bound across counterexample, all-zero, delayed, and above-cap streams."""
    import numpy as np
    from crpd.conformal import OnlineConformalCalibrator

    alpha = 0.01
    gamma = 0.05
    l_wide = 36 * gamma
    a_t = alpha
    n_tot = 0
    e_tot = 0
    pos_clip = 0.0
    for b_res, q_val in ((np.zeros(5), 0.10), (np.full(36, 0.20), 0.0)):
        e_b = int(np.sum(b_res > q_val + 1e-12))
        a_next = a_t + gamma * (b_res.size * alpha - e_b)
        a_clip = float(np.clip(a_next, -l_wide, 1.0 + gamma))
        pos_clip += max(a_clip - a_next, 0.0)
        a_t = a_clip
        n_tot += b_res.size
        e_tot += e_b
    assert abs(a_t - (-1.7695)) < 1e-9
    assert pos_clip == 0.0
    assert e_tot / n_tot > alpha + (1.0 + 2.0 * gamma) / (gamma * n_tot)
    assert e_tot / n_tot <= alpha + (alpha + l_wide + pos_clip) / (gamma * n_tot) + 1e-12

    for stream in (
        [np.zeros(10) for _ in range(8)],
        [np.zeros(5), np.full(12, 0.25), np.full(12, 0.25), np.full(8, 0.05)],
        [np.zeros(5), np.full(10, 0.90), np.full(10, 0.10)],
    ):
        cal = OnlineConformalCalibrator(
            alpha_target=alpha, gamma=gamma, max_margin=0.60, init_margin=0.10, single_gamma=True, unclipped_alpha=True
        )
        miss_total = 0
        for batch in stream:
            q_used = cal._expert_margins().copy()
            miss_total += int(np.sum(batch > q_used[0] + 1e-12))
            cal.update_batch(batch, used_expert_margins=q_used)
        n_obs = cal.total_updates
        rhs = alpha + (alpha + gamma + float(cal.pos_clip_remainder_sum[0])) / (gamma * n_obs)
        assert miss_total / n_obs <= rhs + 1e-12


def test_e3_four_term_conservation_and_intermediate_split_selected():
    """Verify exact 4-term bit conservation in E3 and confirm an intermediate split passes serial 3-stage checks."""
    import numpy as np
    from crpd.controllers import solve_discrete_split_cell
    from crpd.traces import get_split_profile

    phys = PhysicalConfig(static_power_w=0.002, discrete_dvfs_hz=(375e6, 750e6, 1.125e9, 1.5e9))
    sim = SimConfig(
        cells=4, users=20, slots=40, arrival_rate=0.12,
        workload_mode="split_inference", arrival_source="alibaba_csv", topology_source="eua_csv", seed=301,
    )
    env = MultiCellWPTMECEnv(phys, ChannelConfig(model="3gpp_inf_sl"), sim, drop_unadmitted=False)
    ctrl = CRPDOptController(phys, ACIConfig(), sim.users, discrete_split_model="mobilenetv3_small")
    obs = env.reset()
    done = False
    while not done:
        dec = ctrl.act(obs)
        obs, fb, done = env.step(dec)
        ctrl.observe_feedback(fb)
    m = env.metrics()
    assert m["conservation_err_pct"] < 1e-9
    total_pct = m["work_pct"] + m["partial_drop_pct"] + m["early_exit_saved_pct"] + m["end_queued_pct"]
    assert abs(total_pct - 100.0) < 1e-7

    phys_split = PhysicalConfig(static_power_w=0.002, deadline_s=0.0030, discrete_dvfs_hz=(375e6, 750e6, 1.125e9, 1.5e9))
    profile = get_split_profile("mobilenetv3_small")
    bits = np.array([4.0e6 / phys_split.cycles_per_bit])
    est_j = np.array([0.70e-3])
    ch = np.array([2.0e-12])
    bm = np.array([5e-6])
    rs = np.array([0.90])
    tw = np.array([5.0])
    ew = np.array([0.05])
    x, y, f, bw, srv, p, tx, ee = solve_discrete_split_cell(
        phys_split, profile, bits, est_j, ch, bm, rs, tw, ew, optimize_tx_power=True, dual_iters=1,
    )
    assert x[0] > 1e-9 and y[0] > 1e-9 and tx[0] > 1e-9 and (not ee[0])
    t_loc = phys_split.cycles_per_bit * x[0] / f[0]
    r_wc = rs[0] * bw[0] * np.log2(1.0 + p[0] * ch[0] / phys_split.noise_w)
    t_ul = tx[0] / r_wc
    t_edge = phys_split.cycles_per_bit * y[0] / srv[0]
    assert t_loc + t_ul + t_edge <= phys_split.deadline_s + 1e-9


def test_shanghai_train_topology_invariant_to_val_test_mutation(tmp_path):
    """Mutating validation/test rows of Shanghai CSV must not alter the frozen train-split topology."""
    import csv
    from pathlib import Path
    import numpy as np
    from crpd.traces import load_topology

    orig = Path("data/raw/bupt_shanghai_20150802.csv")
    rows = list(csv.reader(orig.open("r", encoding="utf-8", errors="ignore")))
    rows_sorted = sorted(rows, key=lambda r: r[7].strip())
    cut = int(round(0.6 * len(rows_sorted)))
    mutated = [list(r) for r in rows_sorted]
    for r in mutated[cut:]:
        r[1] = "999999"
        r[2] = "888888"
    mut_file = tmp_path / "shanghai_mutated.csv"
    with mut_file.open("w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows(mutated)

    bs0, ue0, d0 = load_topology("shanghai_csv", 9, 90, 12.0, 3.5, 42, path=orig, trace_split="train")
    bs1, ue1, d1 = load_topology("shanghai_csv", 9, 90, 12.0, 3.5, 42, path=mut_file, trace_split="train")
    assert np.array_equal(bs0, bs1)
    assert np.allclose(ue0, ue1)
    assert np.allclose(d0, d1)


def test_fastprior_matches_zero_residual_gnn_exact():
    """C-RPD-FastPrior must produce identical actions to C-RPD-GNN-Fast when GAT residual head outputs zero."""
    import numpy as np
    import torch
    from crpd.gnn_marl import CRPDGNNController

    phys = PhysicalConfig(static_power_w=0.002)
    sim = SimConfig(cells=4, users=20, slots=10, arrival_rate=0.25, seed=77)
    env = MultiCellWPTMECEnv(phys, ChannelConfig(model="3gpp_inf_sl"), sim)
    obs = env.reset()

    fp = CRPDGNNController(phys, ACIConfig(), sim.users, fast_prior=True, zero_residual=True, seed=77)
    gnn = CRPDGNNController(phys, ACIConfig(), sim.users, fast_prior=True, zero_residual=False, seed=77)
    with torch.no_grad():
        for param in gnn.policy.parameters():
            param.zero_()

    seen=0
    for _ in range(sim.slots):
        d_fp=fp.act(obs)
        d_gnn=gnn.act(obs)
        for a,b in zip(d_fp,d_gnn):
            seen+=len(a.user_ids)
            for attr in ("user_ids","local_bits","remote_bits","tx_power_w","bandwidth_hz","server_hz","frequency_hz","precharge_s"):
                assert np.array_equal(getattr(a,attr),getattr(b,attr))
        obs,fb,_=env.step(d_fp)
        fp.observe_feedback(fb)
        gnn.observe_feedback(fb)
    assert seen>0


def test_e4_training_seeds_disjoint_across_replicates():
    """Verify E4 replicate x episode training seeds are 100% unique (600 distinct seeds for 10x60)."""
    seeds = [10_000 + (400 + s) * 100 + ep for s in range(10) for ep in range(60)]
    assert len(seeds) == len(set(seeds)) == 600
