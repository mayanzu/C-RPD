"""Stage 1 gates. No data-dependent tuning or held-out performance tests."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from crpd.config import ACIConfig, ChannelConfig, PhysicalConfig, SimConfig
from crpd.channel_3gpp_inf import inf_los_probability, CorrelatedChannelModel
from crpd.controllers import CRPDOptController, compute_gated_precharge
from crpd.conformal import DualChannelACI
from crpd.provenance import Run
from crpd.solver import rectifier_dc_power
from crpd.timing import frame, summarize
from experiments.run_suite import evaluate_policy
from experiments.verify_results import verify_files


def test_clutter_profile_and_realized_los():
    sl = ChannelConfig()
    dl = replace(sl, model="3gpp_inf_dl")
    old = replace(sl, legacy_inf_clutter=True)
    d = np.array([1., 5., 10., 20., 50.])
    for ch, density, size in [(sl, .2, 10.), (dl, .4, 2.), (old, .4, 2.)]:
        assert (ch.clutter_density, ch.clutter_size_m) == (density, size)
        probability = inf_los_probability(d, ch.clutter_density, ch.clutter_size_m)
        np.testing.assert_allclose(probability, (1-density)**(d/size))
        model = CorrelatedChannelModel(PhysicalConfig(), ch, d, rng=82)
        np.testing.assert_array_equal(model.is_los, np.random.default_rng(82).random(d.shape) < probability)
    assert inf_los_probability(10., .2, 10.) == pytest.approx(.8)
    assert inf_los_probability(10., .4, 2.) == pytest.approx(.07776)


@pytest.mark.parametrize("deadline", [.002, .005])
def test_startup_admission_pulse_and_gate(deadline):
    cfg = PhysicalConfig(deadline_s=deadline)
    assert cfg.startup_energy_j == 4e-6 and cfg.active_wpt_max_s == .002
    assert cfg.total_wpt_max_s == .007
    obs = SimpleNamespace(queued_user_ids=np.array([0]), observed_battery_j=np.array([8e-6]),
                          dl_channel_est=np.array([.004]), queue_lengths=np.ones(1), aoi_slots=np.ones(1),
                          distances_m=np.ones(1), head_task_bits=np.array([1000.]),
                          observed_channel=np.array([1e-7]), queued_bits_sum=None, head_task_utility=None)
    def pulse(p, usable):
        return compute_gated_precharge(p, obs, np.array([usable]), np.array([5e-6]), np.array([], int))
    dc = rectifier_dc_power(cfg, .004)
    assert pulse(cfg, 3e-6) == pytest.approx(5e-6/dc)
    assert pulse(cfg, cfg.startup_energy_j + 6e-6 + 1e-12) == 0
    assert pulse(replace(cfg, startup_energy_j=5e-6), 3e-6) == pytest.approx(6e-6/dc)
    assert pulse(replace(cfg, precharge_max_s=.0001), 3e-6) == pytest.approx(.0001)
    assert not CRPDOptController(cfg, ACIConfig(), 1).act([obs])[0].user_ids.size
    relaxed = replace(cfg, startup_energy_j=2e-6)
    assert CRPDOptController(relaxed, ACIConfig(), 1).act([obs])[0].user_ids.tolist() == [0]


@pytest.mark.parametrize("per_user", [True, False])
def test_deterministic_cache_and_update(per_user):
    aci = DualChannelACI(3, ACIConfig(min_history=1, lag_adaptive_ocv=True), per_user=per_user)
    ids = np.array([0, 1])
    cal = aci.bat_calibrators[0]
    with patch.object(cal, "_expert_margins", wraps=cal._expert_margins) as q:
        first = aci.get_margins(ids)
        expected = first[0].copy()
        first[0][:] = 1
        np.testing.assert_array_equal(aci.get_margins(ids)[0], expected)
        assert q.call_count == 1
        aci.update(np.array([], int), np.array([]), np.array([]))
        aci.get_margins(ids)
        assert q.call_count == 2
        aci.update(ids, np.array([15e-6, 8e-6]), np.array([.15, .12]))
        for i in (0, 1):
            got = aci.get_margins(ids)
            for j in ids:
                k = j if per_user else 0
                assert got[0][j] == aci.bat_calibrators[k].predict_margin()
                assert got[1][j] == max(.05, 1-aci.rate_calibrators[k].predict_margin())
            aci.adapt_lag_buffer(3, 1e-6)
    b, _ = aci.get_expert_margins()
    b[:] = -1
    assert np.all(aci.get_expert_margins()[0] >= 0)


def test_randomized_selection_draws_per_cell():
    aci = DualChannelACI(3, ACIConfig(randomized_selection=True))
    cal = aci.bat_calibrators[0]
    with patch.object(cal, "predict_margin", wraps=cal.predict_margin) as predict:
        for i in range(3):
            aci.get_margins(np.array([i]))
        assert predict.call_count == 3
    assert not aci._margin_cache and aci._expert_cache is None


@pytest.mark.parametrize("model", ["3gpp_inf_sl", "3gpp_inf_dl"])
def test_submission_regression(model):
    # Fixed archival comparison only. Compare all policy metrics except wall times.
    path = Path(__file__).resolve().parents[1] / "results/legacy/e1_results.csv"
    ref = pd.read_csv(path, float_precision="round_trip")
    row = ref[(ref.seed == 0) & (ref.channel == model) & (ref.policy == "C-RPD-Opt")].iloc[0]
    m = evaluate_policy("C-RPD-Opt", PhysicalConfig(), ChannelConfig(model=model, legacy_inf_clutter=True),
                        SimConfig(seed=100, slots=400), fair_chassis=True, train_episodes=0)
    for k, value in m.items():
        if not k.endswith("_ms"):
            assert value == pytest.approx(row[k], rel=1e-12, abs=1e-12), k


def test_binary_switch_uses_one_branch():
    cfg, ch, sim = PhysicalConfig(), ChannelConfig(), SimConfig(seed=200100, slots=8)
    full, binary = [evaluate_policy(p, cfg, ch, sim, train_episodes=0, fair_chassis=True)
                    for p in ["C-RPD-Opt", "C-RPD-Opt-Binary"]]
    assert full["mixed_steps"] > 0
    assert binary["scheduled_steps"] > 0 and binary["mixed_steps"] == 0


def test_two_different_slowest_cells_and_tail():
    ctrl = SimpleNamespace(last_phase_a_ms=[7, 1], last_phase_b_ms=[1, 4], last_central_ms=2, last_gat_ms=1)
    item = frame(ctrl, 16)
    assert item["barrier_ms"] == 13
    assert item["central_ms"] == 2 and item["gat_forward_ms"] == 1
    rows = [dict(seed=2, policy="test", cells=2, users=10, superframe_interval=1, **item)
            for _ in range(2)]
    rows[1]["barrier_ms"] = 7
    out = summarize(pd.DataFrame(rows), 10).iloc[0]
    assert out.barrier_timeout_pct == 50 and out.barrier_mean_ms == 10
    assert out.barrier_p99_ms == pytest.approx(12.94)


def test_manifest_rejects_changes_and_incomplete_runs(tmp_path):
    run = Run(tmp_path, "unit", [42], {})
    run.plan("f.csv", 1)
    path = tmp_path / "f.csv"
    path.write_text("seed,x\n42,1\n")
    with pytest.raises(AssertionError):
        verify_files(tmp_path)
    run.finish()
    verify_files(tmp_path)
    with pytest.raises(FileExistsError):
        Run(tmp_path, "unit", [42], {})
    path.write_text("seed,x\n42,2\n")
    with pytest.raises(AssertionError):
        verify_files(tmp_path)
    path.write_text("seed,x\n42,1\n")
    m = json.loads(run.path.read_text())
    m["plans"]["f.csv"]["expected_rows"] = 2
    run.path.write_text(json.dumps(m))
    with pytest.raises(AssertionError):
        verify_files(tmp_path)


def test_manifest_grid_and_physics_without_running_suites(tmp_path):
    from experiments import run_suite as suite

    def fake(jobs, workers):
        results = []
        for job in jobs:
            row = job["meta"].copy()
            if job.get("record_curve"):
                row["_train_curve"] = [{"episode": k+1} for k in range(job["train_episodes"])]
            results.append(row)
        return results

    run = Run(tmp_path, "grid-test", [200000], {})
    cfg = replace(PhysicalConfig(), deadline_s=.005)
    run.data["config"]["physical"] = cfg
    with patch.object(suite, "_run_jobs", side_effect=fake):
        for tag in ("E1", "E2", "E3", "E4", "E6", "ROBUST"):
            suite.run_experiment_group(tag, run, cfg)
    run.finish()
    plans = verify_files(tmp_path)["plans"]
    assert {j["chan"]["clutter_density"] for j in plans["e1_results.csv"]["jobs"]} == {.2, .4}
    for j in plans["e3_results.csv"]["jobs"]:
        assert j["phys"]["deadline_s"] == .005
        assert j["phys"]["active_wpt_max_s"] == .002
        assert j["phys"]["startup_energy_j"] == 4e-6
        assert j["sim"]["seed"] == 200300
    assert plans["e4_learning_curves.csv"]["episodes"] == 60
