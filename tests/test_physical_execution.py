"""Boundary tests for admission, physical transmission, harvest and feedback."""
import numpy as np
import pytest
from crpd.config import PhysicalConfig, ChannelConfig, SimConfig
from crpd.conformal import OnlineConformalCalibrator
from crpd.controllers import CRPDOptController
from crpd.config import ACIConfig
from crpd.env import MultiCellWPTMECEnv, CellDecision
from crpd.solver import harvested_energy

def fixture(cells=1):
    p = PhysicalConfig(static_power_w=.002)
    env = MultiCellWPTMECEnv(p, ChannelConfig(), SimConfig(users=4, cells=cells, slots=1, seed=22))
    env.reset()
    env.association = np.arange(4) % cells
    env.cell_users = [np.flatnonzero(env.association == c) for c in range(cells)]
    env.battery[:] = 200e-6
    env.observed_battery[:] = 100e-6
    env.h_ul_true[:] = p.noise_w/.01  # 1 Mbit/s in the absence of interference
    env.observed_channel[:] = p.noise_w/.01
    env.h_dl_true[:] = .001
    for q in env.user_queues:
        q.clear()
        q.append((0,6000.,1.))
    env.total_arrived_bits = 24000.
    env.total_arrived_requests = 4
    return env

def action(u, x=0., y=0., pulse=0.):
    return CellDecision(*[np.array([v]) for v in [u,x,y,1e9,1e6,8e9,.01]],precharge_s=pulse)

@pytest.mark.parametrize("joules",[0.,3e-6,4e-6])
def test_failed_offload_is_censored_and_creates_no_interference(joules):
    env=fixture(2)
    env.battery[0]=joules
    env.h_ul_true[0,1]=1.
    _,fb,_=env.step([action(0,y=100.),action(1,y=100.)])
    assert np.isnan(fb["rate_overestimates"][0])
    assert fb["rate_overestimates"][1]==pytest.approx(0.,abs=1e-14)
    assert env.offload_user_steps==2 and env.rate_labels==env.actual_tx_steps==1
    # At equality the MCU starts, spends exactly the static cost and cannot transmit.
    static=env.phys_cfg.startup_energy_j
    assert env.battery_violations==1
    assert env.battery[0]==(joules if joules < static else 0.0)
    assert env.metrics()["censored_offload_steps"]==1

def test_partial_uplink_creates_a_label():
    env=fixture()
    env.battery[0]=5e-6
    _,fb,_=env.step([action(0,y=4000.)])
    assert env.total_completed_bits==pytest.approx(100.)
    assert env.actual_tx_steps==1 and np.isfinite(fb["rate_overestimates"][0])

def test_late_upload_does_not_extend_rf_billing_or_harvest():
    env=fixture()
    env.step([action(0,y=4000.,pulse=.008)])
    p=env.phys_cfg
    assert env.deadline_violations==1 and env.total_ontime_bits==0
    assert env.last_rf_total_s[0]==pytest.approx(.007)
    assert env.last_rf_active_s[0]==pytest.approx(.002)
    assert env.total_bs_precharge_j+env.total_bs_active_j==pytest.approx(.007*2+p.edge_j_per_bit*4000.)
    assert env.total_harvest_j==pytest.approx(harvested_energy(p,.007,.001))

def test_no_credit_beyond_frame_end():
    env=fixture()
    env.step([action(0,y=6000.,pulse=.005)])
    assert env.frame_clamps==1
    frac=.005/(.006+737.5*6000/8e9)
    assert env.total_completed_bits==pytest.approx(frac*6000)
    assert env.metrics()["conservation_err_pct"]<1e-9
    assert env.total_ontime_bits==0

def test_local_service_cannot_steal_waiting_nodes_pulse():
    env=fixture()
    env.observed_battery[:]=[5e-6,12e-6,50e-6,40e-6]
    env.user_queues[0].append((0,6000.,1.))
    env.step([action(0,x=50.,pulse=.005)])
    assert env.wpt_targets[0]==1 and env.battery[1]>200e-6
    assert env.battery[0]<200e-6

def test_no_queue_no_precharge():
    env=fixture()
    for q in env.user_queues[1:]:
        q.clear()
    env.step([action(0,x=50.,pulse=.005)])
    assert env.wpt_targets[0]==-1 and env.total_bs_precharge_j==env.total_harvest_j==0

def test_d3_saved_thresholds_require_positive_remainder():
    cal=OnlineConformalCalibrator(alpha_target=.01,gamma=.05,max_margin=.60,init_margin=.10,
                                  single_gamma=True,unclipped_alpha=True,min_history=5)
    queue={}
    for t in range(13):
        if t<5 or t in (8,9):
            queue[t+3]=(0. if t<5 else .2,cal._expert_margins().copy())
        if t in queue:
            r,q=queue.pop(t)
            cal.update_batch(np.array([r]),used_margins=q,used_expert_margins=q)
    assert not queue and cal.total_errors==2 and cal.total_updates==7
    correction=cal.pos_clip_remainder_sum[0]
    assert correction==pytest.approx(.0365)
    assert .01+.06/(.05*7)<2/7<=.01+(.06+correction)/(.05*7)+1e-12

def test_step_202_rf_regression():
    p=PhysicalConfig(static_power_w=.002)
    sim=SimConfig(slots=1000,arrival_rate=.025,drift_mode="step",rate_error_bound=.15,seed=202)
    env=MultiCellWPTMECEnv(p,ChannelConfig(),sim)
    ctrl=CRPDOptController(p,ACIConfig(),sim.users)
    obs=env.reset()
    for _ in range(183):
        dec=ctrl.act(obs)
        obs,fb,_=env.step(dec)
        ctrl.observe_feedback(fb)
        assert np.max(env.last_rf_total_s)<=.007+1e-12
        assert np.max(env.last_rf_active_s)<=.002+1e-12
        for i,d in enumerate(dec):
            assert env.wpt_targets[i] not in d.user_ids


def test_warmup_keeps_the_clipping_correction():
    cal=OnlineConformalCalibrator(alpha_target=.01,gamma=.05,max_margin=.6,init_margin=.1,
                                  single_gamma=True,unclipped_alpha=True,min_history=5)
    for _ in range(2):
        q=cal._expert_margins().copy()
        assert q[0]==pytest.approx(.1)
        cal.update_batch(np.array([.2]),used_margins=q,used_expert_margins=q)
    assert cal.total_errors==2
    assert cal.pos_clip_remainder_sum[0]==pytest.approx(.039)


@pytest.mark.parametrize("deadline,cap", [(.002, .002), (.005, .002), (.005, .001)])
def test_independent_deadline_and_active_wpt(deadline, cap):
    from dataclasses import replace
    env = fixture()
    env.phys_cfg = replace(env.phys_cfg, deadline_s=deadline, active_wpt_max_s=cap)
    env.step([action(0, y=4000., pulse=.009)])
    assert env.deadline_violations == int(deadline == .002)
    assert env.last_rf_active_s[0] == pytest.approx(cap)
    assert env.last_rf_total_s[0] == pytest.approx(env.phys_cfg.total_wpt_max_s)
    assert env.battery[0] == pytest.approx(200e-6 - 4e-6 - .01 * .004)
