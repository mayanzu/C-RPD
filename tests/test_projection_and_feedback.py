"""Regression checks on final actions and the closed-loop sensitivity models."""
import numpy as np
import torch
import pytest
from crpd.config import PhysicalConfig, ACIConfig, SimConfig, ChannelConfig
from crpd.gnn_marl import CRPDGNNController
from crpd.env import CellObservation, CellDecision
from crpd.solver import solve_single_user, uplink_rate, SafeProjectionLayer
from experiments.feedback_sensitivity import update_feedback, SegmentedEnv

cfg=PhysicalConfig(static_power_w=.002)

def test_training_and_evaluation_share_final_resources():
    ctrl=CRPDGNNController(cfg,ACIConfig(),4,fast_prior=True)
    with torch.no_grad():
        for p in ctrl.policy.parameters():
            p.zero_()
        ctrl.policy.head[0].weight[0,1]=40
        ctrl.policy.head[0].bias[0]=-35
        ctrl.policy.head[2].weight[1,0]=3/np.tanh(5)
    obs=CellObservation(0,np.arange(4),np.array([4500.,6000.,6000.,6000.]),np.full(4,.001),
        np.full(4,1e-8),np.ones(4),np.array([1,100,100,100]),np.zeros(4),np.arange(1.,5.),
        np.zeros(4),queued_bits_sum=np.array([4500.,600000.,600000.,600000.]))
    a,b=[ctrl.act([obs],deterministic=flag)[0] for flag in (False,True)]
    for k in ('user_ids','local_bits','remote_bits','frequency_hz','bandwidth_hz','server_hz','tx_power_w'):
        np.testing.assert_array_equal(getattr(a,k),getattr(b,k))
    i=np.flatnonzero(a.user_ids==0)[0]
    assert 999<a.bandwidth_hz[i]<1000 and a.remote_bits[i]>37
    r=.9*uplink_rate(a.bandwidth_hz,a.tx_power_w,1e-8,cfg.noise_w,bandwidth_total_hz=1e6)
    assert np.all(a.remote_bits/r+737.5*a.remote_bits/a.server_hz<=.002+1e-12)
    assert np.isfinite(ctrl.train_step_surrogate())

@pytest.mark.parametrize('mode',['weighted','base_station','binary','device'])
def test_divisor_does_not_create_remote_capacity(mode):
    h=(2**(1/1e6)-1)*cfg.noise_w/.04
    a=solve_single_user(cfg,6000.,.001,.01,h,rate_scale=.9,weight=.001,objective=mode)
    assert .22<.9*uplink_rate(1e6,.01,h,cfg.noise_w)<.23
    assert a.local_bits[0]>0 and a.remote_bits[0]==0

def test_extreme_share_power_and_backward():
    raw=[torch.tensor(t,requires_grad=True) for t in
         ([1.,.01,1.,.2],[60.,-60.,3.,0.],[-40.,40.,1.,2.],[.01,.04,.04,.01])]
    bits=np.full(4,6000.)
    channel=np.array([1e-8,1e-9,1e-11,1e-10])
    x,y,f,w,F,p=SafeProjectionLayer(cfg)(*raw,bits,np.full(4,.001),channel,
        np.full(4,5e-6),np.full(4,.9),return_allocation=True)
    (x+y).sum().backward()
    assert all(torch.isfinite(t.grad).all() for t in raw)
    x,y,f,w,F,p=(v.detach().numpy() for v in (x,y,f,w,F,p))
    rate=.9*uplink_rate(w,p,channel,cfg.noise_w,bandwidth_total_hz=1e6)
    assert np.all((p>=.01)&(p<=.04))
    assert w.sum()<=1e6+1e-7 and F.sum()<=8e9+1e-5
    assert np.all(737.5*x<=f*.002+1e-7)
    assert np.all(y/rate+737.5*y/F<=.002+1e-12)
    assert np.all(4e-6+cfg.capacitance*737.5*x*f*f+p*y/rate<=.001-5e-6+1e-12)

def test_impute_only_failed_uploads():
    a=np.array([np.nan,np.nan,.12])
    fb={'rate_overestimates':a}
    mask=update_feedback(fb,np.array([True,False,True]),True)
    np.testing.assert_array_equal(mask,[True,False,False])
    np.testing.assert_allclose(fb['rate_overestimates'],[1.,np.nan,.12],equal_nan=True)
    assert np.isnan(a[0])

def test_segmented_interference_with_and_without_overlap():
    env=SegmentedEnv(cfg,ChannelConfig(),SimConfig(cells=2,users=4,slots=1,reuse_overlap=.65))
    env.reset()
    env.battery[:]=.001
    env.wpt_targets[:]=[2,3]
    env.h_ul_true[:]=1e-8
    def action(i,start):
        return CellDecision(np.array([i]),*[np.array([v]) for v in (0.,500.,0.,1e6,8e9,.01)],precharge_s=start)
    r=env._upload_rates([action(0,0.),action(1,0.)])
    z=env._upload_rates([action(0,0.),action(1,.005)])
    assert r[0]==pytest.approx(r[1]) and r[0]<z[0]
    assert z[0]==pytest.approx(uplink_rate(1e6,.01,1e-8,cfg.noise_w))
    assert z[0]==pytest.approx(z[1])

