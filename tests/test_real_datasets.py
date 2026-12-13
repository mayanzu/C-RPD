"""Integration tests verifying real open-source CSV datasets and end-to-end simulation."""

import numpy as np

from crpd.config import ACIConfig, ChannelConfig, PhysicalConfig, SimConfig
from crpd.controllers import CRPDOptController
from crpd.env import MultiCellWPTMECEnv
from crpd.traces import DEFAULT_DATA_DIR, get_trace_provenance, load_arrival_trace, load_topology


def test_real_dataset_files_present():
    for fname in (
        "eua_sites_melbcbd.csv",
        "eua_users_melbcbd.csv",
        "alibaba_gpu_v2023_pods.csv",
        "bupt_shanghai_20150802.csv",
    ):
        p = DEFAULT_DATA_DIR / fname
        assert p.exists() and p.stat().st_size > 1024, f"Missing dataset: {p}"


def test_real_eua_alibaba_and_shanghai_loaders():
    bs, ue, dists = load_topology("eua_csv", cells=4, users=32, cell_spacing_m=12.0, mean_distance_m=3.5, rng=11)
    prov_eua = get_trace_provenance()["topology"]
    assert prov_eua["real_csv"] is True
    assert bs.shape == (4, 2) and ue.shape == (32, 2) and dists.shape == (32, 4)
    assert np.all(np.isfinite(dists)) and np.all(dists >= 1.0)

    arr_ali_1 = load_arrival_trace("alibaba_csv", num_users=32, slots=50, rng=7, arrival_rate=0.08)
    arr_ali_2 = load_arrival_trace("alibaba_csv", num_users=32, slots=50, rng=7, arrival_rate=0.08)
    prov_ali = get_trace_provenance()["arrival"]
    assert prov_ali["real_csv"] is True
    assert arr_ali_1.shape == (50, 32)
    assert np.array_equal(arr_ali_1, arr_ali_2)
    assert arr_ali_1.sum() > 0

    arr_sh = load_arrival_trace("shanghai_csv", num_users=32, slots=50, rng=9, arrival_rate=0.08)
    prov_sh_arr = get_trace_provenance()["arrival"]
    assert prov_sh_arr["real_csv"] is True
    assert arr_sh.sum() > 0

    _, _, dists_sh = load_topology("shanghai_csv", cells=4, users=32, cell_spacing_m=12.0, mean_distance_m=3.5, rng=9)
    prov_sh_top = get_trace_provenance()["topology"]
    assert prov_sh_top["real_csv"] is True
    assert dists_sh.shape == (32, 4)


def test_end_to_end_crpd_on_real_traces():
    phys = PhysicalConfig(static_power_w=0.002, discrete_dvfs_hz=(375e6, 750e6, 1.125e9, 1.5e9))
    chan = ChannelConfig(model="3gpp_inf_sl")

    for arr_src, top_src, w_mode in (
        ("alibaba_csv", "eua_csv", "split_inference"),
        ("shanghai_csv", "shanghai_csv", "bit_divisible"),
    ):
        sim = SimConfig(
            cells=4,
            users=32,
            slots=60,
            arrival_rate=0.08,
            arrival_source=arr_src,
            topology_source=top_src,
            workload_mode=w_mode,
            drift_mode="step",
            seed=21,
        )
        env = MultiCellWPTMECEnv(phys, chan, sim)
        obs = env.reset()
        prov = get_trace_provenance()
        assert prov["arrival"]["real_csv"] is True
        assert prov["topology"]["real_csv"] is True

        ctrl = CRPDOptController(phys, ACIConfig(alpha_battery=0.01, alpha_rate=0.01), sim.users)
        done = False
        while not done:
            dec = ctrl.act(obs)
            obs, fb, done = env.step(dec)
            ctrl.observe_feedback(fb)
        m = env.metrics()
        assert m["work_pct"] > 0.0
        assert m["battery_viol_pct"] <= 5.0
