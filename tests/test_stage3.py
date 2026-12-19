"""Stage 3 protocol invariants. No evaluation on final records in these tests."""
from stage3.suite import (SEEDS, OPT, PRIOR, FIX, BINARY, FULL, MLP, INTRA, SELF, SAFE, DUAL,
                          grid, ACI, PHYS, STRUCT, windows, DATES, controller, environment, replace)
from experiments.final_e5 import cases, WARM, SAMPLES
from stage3.tables import interval, SIGNS, IDX
import numpy as np


def test_holdout_plan_and_calibration():
    assert SEEDS == list(range(2100000, 2100010))
    jobs = grid()
    assert len({j["id"] for j in jobs}) == len(jobs)
    assert ACI.expert_gammas == (.005, .01, .02, .05, .10)
    assert ACI.sigma_share == 1. and ACI.eta_mix == 0.
    for s in SEEDS:
        block = [j for j in jobs if j["seed"] == s]
        for j in block:
            assert j["sim"].seed == s + 100 * int(j["exp"][1])
            assert j["phys"].startup_energy_j == 4e-6 and j["phys"].active_wpt_max_s == .002
            if j["policy"] == FIX:
                assert j["aci"].eta_mix == 4 and j["aci"].sigma_share == .05
        main = [j for j in block if j["condition"] == "base"]
        e1 = [j for j in main if j["exp"] == "E1" and j["chan"].model.endswith("sl")]
        assert {OPT, BINARY} <= {j["policy"] for j in e1}
        e2 = [j for j in main if j["exp"] == "E2" and j["sim"].drift_mode == "step"]
        assert {OPT, FIX} <= {j["policy"] for j in e2}
        assert len({j["sim"] for j in e2}) == 1


def test_traces_and_selection_are_separated():
    w = windows()
    assert w[DATES[3]]["pools"]["final"]["lo"] == 5279
    assert w[DATES[4]]["pools"]["final"]["lo"] == 1555
    assert STRUCT[MLP] == "mlp" and STRUCT[FULL] == "full"
    for j in grid():
        if j["exp"] != "E4" or j["seed"] != SEEDS[0]:
            continue
        assert {"sync","segmented"} <= set(j["clocks"])
        if j["policy"] in (MLP, SELF, INTRA, FULL, SAFE, DUAL):
            assert j["train_epochs"] == 60
            assert j["validation_seed"] not in j["train_seeds"]
        # Only exercise the training and validation pools, with a pilot random stream.
        pilot = dict(j, seed=200000, train_seeds=[20050000], validation_seed=20045000)
        train = environment(pilot,"train")
        val = environment(pilot,"val")
        train.reset()
        val.reset()
        assert train.span[1] <= 1036 and train.span[1] - train.span[0] == 130
        assert val.span == (1036,1166)


def test_timing_plan_independent_from_scale_up():
    plan = cases()
    assert WARM == 100 and SAMPLES == 1000
    for s in SEEDS:
        selected = [j for j in plan if j["seed"] == s]
        assert len(selected) == 20
        for users in (50,200,500,1000):
            assert {j["policy"] for j in selected if j["users"] == users} == {MLP,FULL,OPT,PRIOR}
        for p in (MLP,FULL):
            assert {j["superframe_interval"] for j in selected if j["policy"]==p and j["users"]==1000} == {1,5,10}


def test_seed_inference_and_undefined_rates():
    assert IDX.shape==(10000,10) and SIGNS.shape==(1024,10)
    assert interval(np.ones(10))==(1.,1.,1.)
    assert np.isnan(interval([0.]*9+[np.nan])).all()
    assert len(set(map(tuple,SIGNS)))==1024
