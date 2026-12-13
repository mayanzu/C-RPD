"""Unit and integration tests for CCF-B uncertainty, split, and DRL/MARL baselines."""

import numpy as np
import torch

from crpd.config import ChannelConfig, PhysicalConfig, SimConfig
from crpd.controllers import ChannelAwareSplitController, EKFRPDController, WDROCantelliController
from crpd.env import MultiCellWPTMECEnv
from crpd.gnn_marl import LyDROOController, PPOLagrangianBaseline, UnshieldedGATMAPPOController


def _run_episode(ctrl, phys: PhysicalConfig, chan: ChannelConfig, sim: SimConfig, **act_kwargs) -> dict[str, float]:
    env = MultiCellWPTMECEnv(phys, chan, sim)
    obs = env.reset()
    done = False
    while not done:
        dec = ctrl.act(obs, **act_kwargs)
        obs, fb, done = env.step(dec)
        ctrl.observe_feedback(fb)
    return env.metrics()


def test_wdro_and_ekf_controllers_stationary_and_step():
    phys = PhysicalConfig(static_power_w=0.002)
    chan = ChannelConfig(model="3gpp_inf_sl")
    for drift in ("stationary", "step"):
        sim = SimConfig(cells=4, users=24, slots=35, arrival_rate=0.08, drift_mode=drift, rate_error_bound=0.10, seed=5)
        wdro = WDROCantelliController(phys)
        m_w = _run_episode(wdro, phys, chan, sim)
        bm, rs = wdro._current_margins()
        assert 0.0 <= m_w["work_pct"] <= 100.0
        assert np.isfinite(bm) and np.isfinite(rs)

        ekf = EKFRPDController(phys, sim.users)
        m_e = _run_episode(ekf, phys, chan, sim)
        assert 0.0 <= m_e["work_pct"] <= 100.0
        assert np.isfinite(ekf._rate_scale())


def test_channel_aware_split_controller_split_inference():
    phys = PhysicalConfig(static_power_w=0.002, discrete_dvfs_hz=(375e6, 750e6, 1.125e9, 1.5e9))
    chan = ChannelConfig(model="3gpp_inf_sl")
    sim = SimConfig(
        cells=2,
        users=16,
        slots=25,
        arrival_rate=0.10,
        workload_mode="split_inference",
        split_model="mobilenetv3_small",
        seed=9,
    )
    ctrl = ChannelAwareSplitController(phys, split_model="mobilenetv3_small", margin_j=5e-6)
    m = _run_episode(ctrl, phys, chan, sim)
    assert m["mean_utility_acc"] > 0.0
    assert m["work_pct"] > 0.0


def test_lydroo_controller_online_replay_and_eval():
    phys = PhysicalConfig(static_power_w=0.002)
    chan = ChannelConfig(model="3gpp_inf_sl")
    sim = SimConfig(cells=2, users=16, slots=30, arrival_rate=0.08, seed=17)

    def factory(ep: int):
        return MultiCellWPTMECEnv(phys, chan, SimConfig(cells=2, users=16, slots=25, arrival_rate=0.08, seed=100 + ep))

    ctrl = LyDROOController(phys, seed=17)
    losses = ctrl.train_episodes(factory, episodes=2)
    assert len(losses) == 2
    assert len(ctrl.replay) > 0
    assert all(np.isfinite(x) for x in losses)

    m = _run_episode(ctrl, phys, chan, sim, deterministic=True)
    assert m["work_pct"] > 0.0


def test_ppo_lagrangian_and_mappo_gat_train_and_eval():
    phys = PhysicalConfig(static_power_w=0.002)
    chan = ChannelConfig(model="3gpp_inf_sl")
    sim = SimConfig(cells=2, users=16, slots=25, arrival_rate=0.08, seed=29)

    def factory(ep: int):
        return MultiCellWPTMECEnv(phys, chan, SimConfig(cells=2, users=16, slots=25, arrival_rate=0.08, seed=200 + ep))

    for cls in (PPOLagrangianBaseline, UnshieldedGATMAPPOController):
        ctrl = cls(phys, seed=29)
        w0 = torch.nn.utils.parameters_to_vector(ctrl.actor_mean.parameters()).detach().clone()
        logs = ctrl.train_episodes(factory, episodes=3)
        w1 = torch.nn.utils.parameters_to_vector(ctrl.actor_mean.parameters()).detach().clone()

        assert len(logs) == 3
        assert torch.all(torch.isfinite(w1))
        assert not torch.allclose(w0, w1)
        assert 0.0 <= ctrl.lam <= 20.0

        m = _run_episode(ctrl, phys, chan, sim, deterministic=True)
        assert np.isfinite(m["work_pct"])
        assert np.isfinite(m["battery_viol_pct"])


def test_mappo_gat_clip_baseline():
    phys = PhysicalConfig(static_power_w=0.002)
    chan = ChannelConfig(model="3gpp_inf_sl")
    sim = SimConfig(cells=2, users=16, slots=25, arrival_rate=0.08, seed=31)

    def factory(ep: int):
        return MultiCellWPTMECEnv(phys, chan, SimConfig(cells=2, users=16, slots=25, arrival_rate=0.08, seed=300 + ep))

    ctrl = UnshieldedGATMAPPOController(phys, adaptive_precharge=True, nominal_clip=True, seed=31)
    logs = ctrl.train_episodes(factory, episodes=2)
    assert len(logs) == 2
    m = _run_episode(ctrl, phys, chan, sim, deterministic=True)
    assert np.isfinite(m["work_pct"]) and m["work_pct"] > 0.0
    assert np.isfinite(m["battery_viol_pct"])
