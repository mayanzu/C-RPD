"""Development protocol gates. No new performance evaluation."""
import numpy as np
from experiments.wave_windows import windows,BLOCKS
from experiments.wave_calibration import calibration,grid,censor,event_rows,changes
from experiments.wave_cuts import assess,PROFILE,PHYS
from experiments.wave_reference import scalar,CFG
from crpd import SimConfig
from crpd.solver import solve_single_user


def test_wave_ids_and_disjoint_seeds():
    frozen=windows()
    for source,counts in zip(sorted(frozen),[(3119,2160,2160),(1166,389,389)]):
        pools=frozen[source]["pools"]
        assert tuple(v["hi"]-v["lo"] for v in pools.values())==counts
    for tag in ("D1","D2"):
        jobs=grid(tag)
        assert {j["seed"] for j in jobs}==set(range(BLOCKS[tag],BLOCKS[tag]+10))
        assert len({tuple(j.items()) for j in jobs})==len(jobs)
    assert len({v+i for v in BLOCKS.values() for i in range(10)})==40


def test_battery_only_variants_and_fixed_max():
    ctrls=[calibration(p,SimConfig()) for p in ("Opt","Equal","Max","Single01","Single05","Grid","Neff","Guard")]
    for ctrl in ctrls:
        r=ctrl.aci.rate_calibrators[0]
        assert r.decay==.96 and r.eta_mix==4 and len(r.gammas)==5
        ctrl.aci.update(np.arange(40),np.linspace(30e-6,1e-6,40),np.linspace(.01,.2,40))
    assert np.allclose(ctrls[1].aci.bat_calibrators[0].expert_weights,.2)
    assert ctrls[2].aci.bat_calibrators[0].predict_margin()==30e-6
    assert ctrls[-1].admission_guard_j==3e-6
    w=ctrls[-2].aci.bat_calibrators[0].decay**np.arange(200)
    assert w.sum()**2/(w@w)>120


def test_missing_battery_preserves_transmission_labels():
    fb={k:np.arange(3) for k in ("user_ids","bat_user_ids","rate_user_ids","battery_residuals_j",
        "used_battery_margins_j","rate_overestimates")}
    fb["used_bat_expert_margins"]=np.ones((3,5))
    censor(fb,np.array([False,True,True]))
    assert fb["bat_user_ids"].tolist()==[0]
    assert fb["used_bat_expert_margins"].shape==(1,5)
    assert fb["rate_user_ids"].tolist()==[0,1,2]


def test_empty_and_censored_recovery():
    frames=[(i,0,0,0) for i in range(35)]
    assert event_rows([(1,20.,.3)],frames)[0]["recovery"] is None
    frames[20]=(20,10,0,0)
    assert event_rows([(1,20.,.3)],frames)[0]["recovery"]==19
    assert changes("random",220001)==changes("random",220001)


def test_cut_mechanisms():
    arg=(1e6,8e9,1e-6,.9)
    assert assess(PROFILE[-1],.002,*arg,.001)[0]=="deadline"
    assert assess(PROFILE[-1],.005,*arg,5e-6)[0]=="energy"
    assert assess(PROFILE[-1],.005,*arg,.001)[0]=="feasible"
    assert PHYS.startup_energy_j==4e-6 and PHYS.active_wpt_max_s==.002


def test_scalar_reference():
    b=np.array([100e-6])
    a=solve_single_user(CFG,np.array([6000.]),b,np.array([.01]),np.array([1e-8]),
                        margin_j=5e-6,weight=100.,rate_scale=.9)
    z=scalar(6000.,91e-6,100.,1e6,8e9,.01,1e-8,.9,a.local_bits[0],a.remote_bits[0])
    assert z["admit_abs_bits"]<1e-3 and z["secondary_gap_pct"]<1e-5
