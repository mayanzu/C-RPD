"""Check every suite, execute the physical count audits and rebuild paired intervals.

Run from the repository root after generating results and running both audits.
Inputs contain one row per replicate and policy, except for learning trajectories.
"""
from __future__ import annotations
from pathlib import Path
import argparse
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("work_pct", "battery_viol_pct", "deadline_viol_pct")
OPT = "C-RPD-Opt"
FAST = "C-RPD-GNN-Fast"
PRIOR = "C-RPD-FastPrior"
GNN = "C-RPD-GNN"
COMPARISONS = [
    (1, "3gpp_inf_sl", OPT, "BinaryOFDMA"),
    *[(2, mode, OPT, other) for mode in ("stationary","step","sinusoidal")
      for other in ["WDRO-Cantelli","EmpBernstein-DRO","EmpBernstein-Exp"]+
      (["EKF-RPD","C-RPD-Opt-Rand"] if mode=="step" else [])],
    (3,None,GNN,"BinaryOFDMA"),(3,None,GNN,"SplitGreedy"),(3,None,FAST,"BinaryOFDMA"),
    (3,None,OPT,"BinaryOFDMA-Fair"),(3,None,FAST,"BinaryOFDMA-Fair"),
    *[(4,None,FAST,other) for other in ["MAPPO-GAT-Safe",PRIOR,"WDRO-Cantelli","EmpBernstein-DRO","MAPPO-GAT-Clip","MAPPO-GAT"]],
    *[(5,n,GNN,PRIOR) for n in [50,200,500,1000]],
    (6,None,OPT,"C-RPD-BatOnly"),(6,None,OPT,"C-RPD-RateDelayOnly"),
    (6,None,"C-RPD-DelayedOCV-Adap","C-RPD-DelayedOCV")]
SCHEMAS = {
    "e1_results": (100, ["channel","policy"]),
    "e2_results": (240, ["drift_mode","policy"]),
    "e3_results": (70, ["policy"]),
    "e4_results": (120, ["policy"]),
    "e5_results": (120, ["users","policy"]),
    "e6_results": (140, ["ablation"]),
    "e5_superframe": (30, ["superframe_interval"]),
    "p2110b_cutoff_results": (40, ["channel","enforce_cutoff","policy"]),
    "delta_max_sensitivity": (30, ["cap_uj","policy"]),
    "long_horizon_precharge": (40, ["arrival_rate","policy"]),
    "b_init_sensitivity": (80, ["b_init","policy"]),
    "e2_single_gamma": (30, ["gamma","policy"]),
    "low_load_stability": (200, ["drift_mode","drop_unadmitted","policy"]),
}


def aligned(f, col, val):
    x = f.loc[f[col] == val].sort_values("seed").set_index("seed")
    assert list(x.index) == list(range(10)), (col,val)
    return x


def audit(d):
    def read(name):
        return pd.read_csv(d/(name+".csv"))
    rows = []
    for name,(n,cols) in SCHEMAS.items():
        f = read(name)
        assert len(f)==n and f.groupby(cols).ngroups==n//10, name
        assert all(sorted(list(v.seed))==list(range(10)) for _,v in f.groupby(cols)), name
        for k in [*KEYS,"ontime_work_pct","partial_drop_pct","end_queued_pct","early_exit_saved_pct",
                  "offload_deadline_viol_pct","max_rf_active_ms","max_rf_total_ms"]:
            assert f[k].between(-1e-9,100+1e-9).all(), (name,k)
        assert (f.rate_labels == f.actual_tx_steps).all()
        assert (f.actual_tx_steps+f.censored_offload_steps == f.offload_steps).all()
        assert (f.censored_offload_steps>=0).all() and (f.offload_steps<=f.scheduled_steps).all()
        assert (f.ontime_work_pct <= f.work_pct+1e-9).all()
        assert (f.max_rf_active_ms<=2+1e-10).all() and (f.max_rf_total_ms<=7+1e-10).all()
        np.testing.assert_allclose(f.work_pct+f.early_exit_saved_pct+f.partial_drop_pct+f.end_queued_pct,
                                   100,rtol=0,atol=1e-7)
        assert f.conservation_err_pct.max()<1e-7
        rows.append({"file":name, "rows":n, "groups":n//10, "attempts":f.scheduled_steps.sum(),
                     "rate_labels":f.rate_labels.sum(),"censored":f.censored_offload_steps.sum(),
                     "frame_clamps":f.frame_clamps.sum(),"rf_active_max_ms":f.max_rf_active_ms.max(),
                     "rf_total_max_ms":f.max_rf_total_ms.max(),"max_conservation_error_pct":f.conservation_err_pct.max()})
    audit_table=pd.DataFrame(rows)
    print(audit_table.to_string(index=False))
    curves=read("e4_learning_curves")
    assert len(curves)==3600 and curves.groupby(["seed","policy"]).ngroups == 60
    assert all(sorted(list(g.episode))==list(range(1,61)) for _,g in curves.groupby(["seed","policy"]))
    e={i:read(f"e{i}_results") for i in range(1,7)}
    j=aligned(e[2].query("drift_mode=='step'"),"policy",OPT)
    for suite in [1,2,3,4,5,6]:
        f=e[suite].query("policy==@OPT")
        assert (f.bat_nobs==f.scheduled_steps).all() and (f.rate_nobs==f.actual_tx_steps).all()
        assert (f.battery_viol_pct*f.scheduled_steps/100<=f.bat_misses+f.rate_misses+1e-7).all(),suite
        assert (f.deadline_viol_pct*f.scheduled_steps/100<=f.rate_misses+f.censored_offload_steps+1e-7).all(),suite
    for k in ("battery","rate"):
        f=aligned(read("calibration_audit"),"channel",k)
        for col in KEYS:
            np.testing.assert_allclose(f[col],j[col],rtol=0,atol=1e-9)
        key="bat" if k=="battery" else "rate"
        assert (f.misses==j[key+"_misses"]).all() and (f.n==j[key+"_nobs"]).all()
        assert (f.misses<=f.weighted+f.disagreement+1e-8).all()
        assert (f.weighted<=f.weighted_bound+1e-8).all() and (f.misses<=f.mixture_bound+1e-8).all()
        for gamma in (0.002,0.005,0.01,0.02,0.05):
            assert (f["expert_"+str(gamma)]<=.01*f.n+(.01+gamma+j[f"{key}_clip_{gamma}"])/gamma+1e-8).all()
    for i in (3,4):
        f=aligned(read("trace_audit"),"suite",i)
        for col in [*KEYS,"actual_tx_steps","frame_clamps","mixed_steps"]:
            np.testing.assert_allclose(f[col],aligned(e[i],"policy",OPT)[col],rtol=0,atol=1e-9)
        if i==4:
            assert f.arrival_hash.nunique()==1 and f.overlap.sum()==0
            assert (f.train_binned==557).all() and (f.val_binned==184).all() and (f.eval_binned==294).all()
    import json
    ext=read("e3_disjoint").sort_values("seed")
    assert ext.seed.tolist()==list(range(10)) and (ext.overlap==0).all()
    assert np.array_equal(ext.test_arrival_hash,aligned(read("trace_audit"),"suite",3).arrival_hash)
    for row in ext.itertuples():
        starts=json.loads(row.training_starts)
        assert len(starts)==20 and row.test_end_exclusive-row.test_start==2160
        assert all(0<=v<=7439-1080 and (v+1080<=row.test_start or v>=row.test_end_exclusive) for v in starts)
    assert (ext.rate_labels==ext.actual_tx_steps).all() and (ext.max_rf_active_ms<=2+1e-10).all()
    assert (ext.max_rf_total_ms<=7+1e-10).all() and (ext.conservation_err_pct<=1e-7).all()
    for k in [*KEYS,"step_time_mean_ms","step_time_p99_ms"]:
        x=aligned(e[5].query("users==1000"),"policy",GNN)
        y=aligned(read("e5_superframe"),"superframe_interval",1)
        np.testing.assert_allclose(x[k],y[k],rtol=0,atol=1e-9)
    rows=[]
    rng=np.random.default_rng(42)
    indices=rng.choice(10,size=(5000,10),replace=True)
    for i,setting,a,b in COMPARISONS:
        f=e[i]
        if setting is not None:
            f=f.loc[f[{1:"channel",2:"drift_mode",5:"users"}[i]]==setting]
        for k in KEYS:
            z=(aligned(f,"policy",a)[k]-aligned(f,"policy",b)[k]).to_numpy()
            lo,hi=np.quantile(z[indices].mean(axis=1),(.025,.975))
            rows.append({"suite":i,"setting":setting,"A":a,"B":b,"metric":k,"mean":z.mean(),
                         "low":lo,"high":hi,"excludes_zero":bool(lo>0 or hi<0),"positive_seeds":int((z>0).sum())})
    assert len(rows)==90
    for p in (FAST,"BinaryOFDMA-Fair"):
        for k in KEYS:
            z=(ext.set_index("seed")[k]-aligned(e[3],"policy",p)[k]).to_numpy()
            lo,hi=np.quantile(z[indices].mean(axis=1),(.025,.975))
            rows.append({"suite":3,"setting":"event-disjoint","A":"Disjoint GNN-Fast","B":p,"metric":k,"mean":z.mean(),
                         "low":lo,"high":hi,"excludes_zero":bool(lo>0 or hi<0),"positive_seeds":int((z>0).sum())})
    pd.DataFrame(rows).to_csv(d/"paired_intervals.csv",index=False)
    audit_table.to_csv(d/"execution_checks.csv",index=False)
    print("PASS. 79 primary settings, 46 additional settings, 3600 training rows, 96 paired intervals, 30 independent replays.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--results",type=Path,default=ROOT/"results")
    audit(p.parse_args().results)

