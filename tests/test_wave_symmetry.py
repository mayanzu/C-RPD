"""Wave 2A.5 protocol checks without network training."""
import numpy as np
import pandas as pd
from experiments.wave_symmetry import grid,flags,controller,choose,NAMES,SimConfig,summary


def test_paired_grid():
    a=pd.DataFrame(grid("D1",None))
    b=pd.DataFrame(grid("D2",NAMES[0]))
    assert len(a)==400 and len(b)==240
    assert a.groupby(["channel","scenario","seed"]).policy.nunique().eq(4).all()
    assert b.groupby(["stress","delay","noise","seed"]).policy.nunique().eq(3).all()
    assert set(a.seed)==set(range(220000,220010))
    assert set(b.seed)==set(range(240000,240010))


def test_channel_symmetry_and_buffer_separation():
    for p in NAMES:
        ctrl=controller(p+"+6",SimConfig())
        b=ctrl.aci.bat_calibrators[0]
        r=ctrl.aci.rate_calibrators[0]
        assert b.noise_buffer==6e-6 and r.noise_buffer==0.
        assert b.alpha_target==r.alpha_target==.01
        assert (b.eta_mix,b.sigma_share)==(r.eta_mix,r.sigma_share)
        np.testing.assert_equal(b.gammas,r.gammas)
        assert b.gammas.size==5 and b.gammas[-1]==(.10 if p.startswith("Raised") else .05)
        for k in range(25):
            ctrl.aci.update(np.arange(3),np.full(3,15e-6 if k%4 else 2e-6),
                            np.full(3,.2 if k%7 else .55))
        if p.endswith("Equal"):
            for cal in (b,r):
                np.testing.assert_array_equal(cal.expert_weights,np.full(5,.2))
        else:
            assert b.sigma_share==.05 and b.eta_mix==4.


def test_exact_counts():
    assert flags(0,0,0)==(0,0)
    assert flags(100,2,1)==(1,0)
    assert flags(100,1,1)==(1,1)
    assert flags(100,0,2)==(0,0)
    assert flags(99,2,0)==(0,0)
    assert flags(50,1,0)==(1,0)


def test_choice_without_d2():
    a=pd.DataFrame(grid("D1",None))
    for k in ("work_pct","full_pct","net_j_slot","battery_viol_pct","deadline_viol_pct",
              "scheduled_steps","empty_pct","missing","end_queued_pct","joint21","joint11"):
        a[k]=0
    a.loc[a.policy==NAMES[-1],"work_pct"]=90
    a.loc[a.policy==NAMES[1],"joint21"]=1
    assert choose(a)==NAMES[1]
    a.loc[a.policy==NAMES[2],["joint21","joint11"]]=1
    assert choose(a)==NAMES[2]
    a.loc[a.policy==NAMES[-1],["joint21","joint11"]]=1
    assert choose(a)==NAMES[-1]
