"""Unit tests for Dual-Channel Adaptive Conformal Inference (ACI) and EKF baseline."""

import numpy as np

from crpd.config import ACIConfig
from crpd.conformal import DualChannelACI, EKFSoCBaseline, OnlineConformalCalibrator


def test_aci_adapts_under_step_drift():
    rng = np.random.default_rng(0)
    cal = OnlineConformalCalibrator(alpha_target=0.05, gamma=0.10, window=60, init_margin=1.0, min_history=5)
    # Phase 1: small noise in [0, 1]
    for _ in range(80):
        m = cal.predict_margin()
        cal.update(rng.uniform(0.0, 1.0), used_margin=m)
    m_phase1 = cal.predict_margin()
    assert 0.7 <= m_phase1 <= 1.2

    # Phase 2: step jump to [0, 5]
    errs_late = []
    for t in range(120):
        m = cal.predict_margin()
        err = cal.update(rng.uniform(0.0, 5.0), used_margin=m)
        if t >= 60:
            errs_late.append(err)
    m_phase2 = cal.predict_margin()
    assert m_phase2 > 3.5
    assert np.mean(errs_late) <= 0.15


def test_dual_channel_aci_and_ekf():
    aci = DualChannelACI(num_users=5, cfg=ACIConfig(min_history=5), per_user=True)
    uids = np.array([0, 1, 2])
    for _ in range(15):
        bm, rs = aci.get_margins(uids)
        assert bm.shape == (3,)
        assert np.all((rs >= 0.05) & (rs <= 1.0))
        aci.update(uids, np.array([4e-6, 4e-6, 4e-6]), np.array([0.05, 0.05, 0.05]))
    summary = aci.summary()
    assert summary["aci_mean_battery_margin_uj"] >= 0.0

    ekf = EKFSoCBaseline(num_users=5)
    mean, margin = ekf.step(uids, np.array([80e-6, 90e-6, 100e-6]))
    assert mean.shape == (3,)
    assert np.all(margin > 0.0)


def test_online_conformal_update_batch_equivalence():
    rng = np.random.default_rng(7)
    for single_gamma in (True, False):
        cal_seq = OnlineConformalCalibrator(
            alpha_target=0.05, gamma=0.05, expert_gammas=(0.01, 0.05, 0.15),
            single_gamma=single_gamma, window=40, init_margin=1e-5, min_history=4,
        )
        cal_bat = OnlineConformalCalibrator(
            alpha_target=0.05, gamma=0.05, expert_gammas=(0.01, 0.05, 0.15),
            single_gamma=single_gamma, window=40, init_margin=1e-5, min_history=4,
        )
        for _ in range(40):
            r = float(rng.uniform(0.0, 2e-5))
            u = float(cal_seq.predict_margin())
            cal_seq.update(r, used_margin=u)
            cal_bat.update_batch(np.array([r]), used_margins=np.array([u]))
            assert np.isclose(cal_bat.predict_margin(), cal_seq.predict_margin(), atol=1e-12)
            assert np.allclose(cal_bat.expert_weights, cal_seq.expert_weights, atol=1e-12)
            assert np.allclose(cal_bat.expert_alphas, cal_seq.expert_alphas, atol=1e-12)

    cal_large = OnlineConformalCalibrator(
        alpha_target=0.05, gamma=0.05, expert_gammas=(0.002, 0.01, 0.05),
        single_gamma=False, window=200, init_margin=5e-6, min_history=10,
    )
    for _ in range(30):
        u = cal_large.predict_margin()
        cal_large.update_batch(rng.uniform(0.0, 2e-5, size=50), used_margins=np.full(50, u))
    assert np.isclose(np.sum(cal_large.expert_weights), 1.0, atol=1e-9)
    assert np.isfinite(cal_large.predict_margin()) and cal_large.predict_margin() > 1e-5
