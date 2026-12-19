"""Unit checks for Wave 2B. Only training-pool observations for policy tests."""
import numpy as np
import torch
import pytest
from types import SimpleNamespace

from experiments.wave_graph import (SEEDS, ACI, ACIConfig, DUAL, Shanghai, AsyncShanghai,
                                    make, pools, val_score, seed_of)
from crpd.gnn_marl import neighbor_summary

S = SEEDS[0]


def test_symmetric_default():
    aci = make(DUAL, S).aci
    for j in range(21):
        aci.update(np.arange(2), np.array([0., 2e-5]), np.array([.03, .4]))
    for calc in (aci.bat_calibrators[0], aci.rate_calibrators[0]):
        np.testing.assert_array_equal(calc.gammas, [.005, .01, .02, .05, .10])
        np.testing.assert_array_equal(calc.expert_weights, np.ones(5) / 5)
    old = ACIConfig.original_fixed_share()
    assert (old.eta_mix, old.sigma_share, old.expert_gammas[0]) == (4., .05, .002)
    assert ACI.eta_mix == 0. and ACI.sigma_share == 1.


def test_frozen_pools_and_hotspot():
    assert [(p["lo"], p["hi"]) for p in pools().values()] == [
        (0, 1036), (1036, 1166), (1166, 1296), (1296, 1426), (1426, 1555)]
    with pytest.raises(AssertionError):
        seed_of(0, "train")
    a, b = [env(S, "train", hot=True) for env in (Shanghai, AsyncShanghai)]
    a.reset()
    b.reset()
    assert a.sim_cfg.reuse_overlap == 1.
    np.testing.assert_equal(a.arrivals, b.arrivals)
    np.testing.assert_equal(a.distances, b.distances)
    assert a.raw_start + 130 == a.raw_stop <= 1036
    assert list(np.bincount(a.distances.argmin(1))) == [0, 9, 0, 0, 54, 27]


def test_self_is_nodewise():
    x = torch.arange(40, dtype=torch.float32).reshape(5, 8) / 10.
    mlp = make("C-RPD-MLP", S).policy
    gat = make("GNN-SelfLoop", S).policy
    torch.testing.assert_close(mlp(x), gat(x, torch.eye(5)), rtol=0, atol=0)
    assert not torch.equal(mlp(x), gat(x, torch.ones(5, 5)))


def test_noleak_suppresses_feature_and_leak_loss():
    v = np.ones(1)
    obs = SimpleNamespace(queued_user_ids=np.array([0]), cell_id=0,
        cross_cell_ul_gains=np.ones((1, 2)), head_task_bits=v, observed_channel=v,
        queue_lengths=v, aoi_slots=v, distances_m=v)
    (x, leak), (y, zero) = [make("GNN-Full" + suffix, S)._build_cell_features(
        obs, np.array([0]), v, v) for suffix in ("", "-NoLeak")]
    assert leak[0] == x[0, 7] > 0
    assert zero[0] == y[0, 7] == 0.
    np.testing.assert_equal(x[:, :7], y[:, :7])


def test_neighbor_mean_per_cell():
    x = np.repeat(np.array([[1], [3], [6], [8]], dtype=np.float32), 8, axis=1)
    y, size = neighbor_summary(x, np.array([0, 0, 1, 8]), 9)
    assert size == 2 * 8 * 4
    np.testing.assert_equal(y[:, 0], [4., 6., 7., 8.])


def test_dual_physical_counts():
    ctrl = make(DUAL, S)
    env = Shanghai(S, "train")
    obs = env.reset()
    for _ in range(100):
        dec = ctrl.act(obs, deterministic=False)
        if ctrl._pending_step:
            break
        obs, fb, _ = env.step(dec)
        ctrl.observe_feedback(fb)
    assert ctrl._pending_step
    for n, b, d in [(1, 1, 0), (9, 0, 2)]:
        ctrl.act(obs, deterministic=False)
        ctrl.observe_feedback(dict(user_ids=np.array([], dtype=int), step_scheduled_users=n,
            step_battery_violations=b, step_deadline_violations=d))
    result = ctrl.update_ppo(epochs=1)
    assert result["bv"] == .1 and result["dv"] == .2
    expected = 1 + .05 * np.array([.08, .19])
    np.testing.assert_allclose(ctrl.multipliers, expected)
    ctrl.trajectory.append({"n": 0})
    ctrl.update_ppo()
    np.testing.assert_allclose(ctrl.multipliers, expected)
    assert not ctrl.trajectory


def test_validation_priority():
    ok = dict(scheduled_steps=100, bv_count=2, dv_count=1, joint21=1, work_pct=20)
    bad = dict(ok, joint21=0, work_pct=100, dv_count=2)
    assert val_score(ok, 10) > val_score(ok, 20) > val_score(bad, 10)
    assert val_score(bad, 10) > val_score(dict(bad, bv_count=3), 10)


def test_holm_and_exact_paired_null():
    from experiments.wave_graph_report import holm, contrasts, MLP, SELF, INTRA, FULL, SAFE, DUAL
    import pandas as pd
    np.testing.assert_allclose(holm([.08,.01,.012,.6]), [.16,.04,.04,.6])
    policies = [MLP, SELF, INTRA, FULL, SAFE, DUAL, "C-RPD-FastPrior", "C-RPD-Opt",
                "NeighborMean"] + [p+"-NoLeak" for p in [MLP, INTRA, FULL]]
    fake = pd.DataFrame([dict(seed=s, policy=p, hot=False, segmented=False,
                          work_pct=float(p == FULL)) for s in SEEDS for p in policies])
    tests, _, deltas = contrasts(fake)
    assert len(tests) == 4 and len(deltas) == 40
    assert list(tests.p_holm) == [1., 8/1024, 1., 1.]
    assert list(tests.low) == list(tests.high) == [0., 1., 0., 0.]


def test_aggregates_are_by_seed_with_pooled_risks():
    from experiments.wave_graph_report import aggregate, METRICS
    import pandas as pd
    df = pd.DataFrame([dict(seed=S,scheduled_steps=n,bv_count=b,dv_count=0,
                       actual_tx_steps=n,**dict.fromkeys(METRICS, v))
                       for n,b,v in [(10, 2, 100.),(90, 0, 20.)]])
    a = aggregate(df,["seed"]).iloc[0]
    assert a.work_pct == 60. and a.bv_pct == 2.
    assert a.joint21_pct == 100. and a.joint11_pct == 0.
