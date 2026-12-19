"""Verify the archived draws and aggregate Wave 2A. Outputs stay in development."""
from pathlib import Path
import sys,json,csv,gzip,hashlib,subprocess
import numpy as np
import pandas as pd
from scipy.optimize import minimize,differential_evolution
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from crpd.provenance import Run,RESULTS,sha256
from experiments.verify_results import verify_files
from experiments.wave_windows import windows,BLOCKS
from experiments.wave_calibration import event_rows,changes
from experiments.wave_reference import A,T,L,C,CFG
from experiments.wave_polish import KEYS

F=RESULTS/"development/wave2a"
COMPONENTS=("D1","D2","D3","D5","D5_refine","exploratory/D1")


def read(source,name="episodes"):
    return pd.read_csv(F/source/(name+".csv"),float_precision="round_trip")


def check_frames(tag,m):
    folder=F/tag/"frames"
    df=read(tag)
    ev=read(tag,"events")
    assert len(m["frame_sha256"])==len(df)
    for row in df.itertuples():
        name=f"{row.id:04}.csv.gz"
        assert sha256(folder/name)==m["frame_sha256"][name]
        with gzip.open(folder/name,"rt") as f:
            a=np.loadtxt(f,skiprows=1,delimiter=",")
        assert a.shape==(400,12) and np.array_equal(a[:,0],np.arange(400))
        np.testing.assert_allclose(a[:,[1,2,3,4,9,10]].sum(axis=0),
            [row.scheduled_steps,row.bv_count,row.dv_count,row.delivered_bits,row.missing,row.observed])
        assert row.missing+row.pending+row.observed==row.scheduled_steps
        assert row.rate_labels==row.actual_tx_steps
        assert row.joint_pass==int(row.scheduled_steps>0 and max(row.bv_count,row.dv_count)<=.01*row.scheduled_steps)
        assert abs(row.cold_pct+row.cap_pct+row.maximum_pct+row.interior_pct+row.zero_pct-100)<1e-8
        assert row.conservation_err_pct<1e-7
        er=event_rows(changes(row.scenario,row.seed),a)
        assert len(er)==row.events
        if er:
            ref=ev[ev.id==row.id]
            for k in er[0]:
                np.testing.assert_allclose(ref[k],[e[k] if e[k] is not None else np.nan for e in er],equal_nan=True)
    assert df.groupby(["seed","scenario","load"]).arrived_bits.nunique().max()==1
    assert df.groupby(["seed","scenario","load","channel","delay","noise","policy","stress"]).size().max()==1
    if tag=="D2":
        for stress in (True,False):
            a0=df.loc[(df.delay==0)&(df.stress==stress)]
            for k in ("work_pct","battery_viol_pct","deadline_viol_pct"):
                np.testing.assert_allclose(a0[a0.policy=="Adaptive"][k],a0[a0.policy=="None0"][k])
        assert df.loc[~df.stress,"missing"].sum()==0


def aggregate(df,keys):
    stats=[]
    for name,g in df.groupby(keys):
        row=dict(zip(keys,name if isinstance(name,tuple) else (name,)))
        for col in ("work_pct","full_pct","net_j_slot","battery_viol_pct","deadline_viol_pct","scheduled_steps",
                    "end_queued_pct","empty_pct","first_bv_pct","recovery_slots","cold_pct","cap_pct",
                    "maximum_pct","interior_pct","zero_pct","mean_margin_uj","missing","pending"):
            row[col]=g[col].mean()
        row["runs"]=len(g)
        row["joint_count"]=g.joint_pass.sum()
        for k in ("first_attempts","first_bv","first_dv","first_empty","events","recovered","at_risk","exhausted","zero_delivery"):
            row[k]=g[k].sum(min_count=1)
        row["pooled_first_pct"]=100*row["first_bv"]/row["first_attempts"] if row["first_attempts"] else np.nan
        row["first_valid_runs"]=g.first_bv_pct.count()
        stats.append(row)
    return pd.DataFrame(stats)


def cut_diagnostics(m):
    rows=[]
    for filename,digest in m["state_sha256"].items():
        p=F/"D3/states"/filename
        assert sha256(p)==digest
        data=pd.read_csv(p)
        assert len(data)%12==0
        key=["seed","payload","slot","user","source_ms"]
        assert data.groupby(key,sort=False).size().eq(12).all()
        assert (data.loc[data.chosen==1,"result"]=="feasible").all()
        for pay,g in data.query("source_ms==5 and target_ms==5").groupby("payload"):
            panel=g.set_index(key+["cut"]).sort_index()
            z=panel.xs("split_bneck4",level="cut")
            z=z[z.chosen==1]
            for cut in ("early_exit_bneck2","full_remote"):
                alt=panel.xs(cut,level="cut").reindex(z.index)
                sel=alt.result=="feasible"
                for i in np.flatnonzero(sel):
                    rows.append(dict(index=z.index[i][0],payload=pay,alternative=cut,
                        split_device_uj=z.device_uj.iloc[i],alternative_device_uj=alt.device_uj.iloc[i],
                        split_post_uj=z.serviceable_uj.iloc[i],alternative_post_uj=alt.serviceable_uj.iloc[i]))
    return pd.DataFrame(rows)


def retry(old,g):
    # A separate derivative-free search in normalized resource coordinates
    # for the few cells without any SLSQP convergence flag.
    n=len(g)
    head,est,bm,h,rs,w=[g[k].to_numpy()[:,None] for k in
            ["task","est","margin","channel","scale","throughput_weight"]]
    bud=est-bm-CFG.startup_energy_j
    def value(z,save=False):
        b,f,p=z.reshape(3,n,-1)
        b=b/b.sum(0)
        f=f/f.sum(0)
        r=rs*CFG.bandwidth_hz*b*np.log2(1.+h*p*.01/(CFG.noise_w*b))
        cost=p*.01/r
        cap=T/(1./r+C/(CFG.server_hz*f))
        u=np.minimum(np.minimum(np.minimum(head,L),np.cbrt(bud/A)),
            np.maximum(np.sqrt(cost/(3*A)),np.cbrt(np.maximum(0.,(bud-cost*cap)/A))))
        v=np.maximum(0.,np.minimum(np.minimum(cap,(bud-A*u**3)/cost),head-u))
        if save:
            assert np.max(A*u**3+cost*v-bud)<1e-12
            assert np.max(v*(1/r+C/(CFG.server_hz*f)))<=T+1e-10
            return json.dumps(np.vstack((b,f,p,u/6000,v/6000)).ravel().tolist())
        return -np.sum(w*(u+v),axis=0)
    bounds=[(1e-8,1.)]*(2*n)+[(1.,1. if old["mode"]=="Fixed-10mW" else 4.)]*n
    start=np.array(json.loads(old["best_plan"]))[:3*n]
    de=differential_evolution(value,bounds,seed=int(old["seed"]),maxiter=1500,popsize=18,
            vectorized=True,updating="deferred",polish=False,x0=start,tol=1e-10)
    res=minimize(lambda z:value(z)[0],de.x,method="Powell",bounds=bounds,
            options=dict(xtol=1e-12,ftol=1e-12,maxiter=2000))
    best=min([start,de.x,res.x],key=lambda z:value(z)[0])
    return dict(de_success=de.success,powell_success=res.success,final_value=-value(best)[0],
                plan=value(best,True),de=-de.fun,powell=-res.fun)


def benchmarks():
    polish=read("D5_refine","polish")
    groups=read("D5","tiers").groupby(KEYS)
    extra=[]
    for i,r in polish.query("converged_starts==0 and polished_success==0").iterrows():
        ref=retry(r,groups.get_group(tuple(r[k] for k in KEYS)))
        extra.append(dict(**{k:r[k] for k in KEYS},before=r.best,**ref))
        polish.loc[i,"best"]=max(r.best,ref["final_value"])
    assert (polish.best>=polish.weighted_bits-1e-4).all() and (polish.best<=polish.relaxed_upper+1e-4).all()
    g=polish.groupby(KEYS[:4]+["mode"])[["weighted_bits","bits","dev_uj","best","relaxed_upper"]].sum()
    opt=g.xs("Opt",level="mode")
    fixed=g.xs("Fixed-10mW",level="mode")
    y=(opt-fixed).add_prefix("delta_")
    y["delta_bits_pct"]=100*(opt.bits/fixed.bits-1)
    for label,x in [("opt",opt),("fixed",fixed)]:
        y[label+"_gap_pct"]=100*(1-x.weighted_bits/x.best)
        y[label+"_upper_gap_pct"]=100*(1-x.weighted_bits/x.relaxed_upper)
    return pd.DataFrame(extra).rename(columns={"seed":"index"}),y.reset_index().rename(columns={"seed":"index"})


def tables():
    meta={}
    for tag in COMPONENTS:
        m=verify_files(F/tag)
        suite="D1" if tag.startswith("exploratory") else tag.split("_")[0]
        assert m["seeds"]==list(range(BLOCKS[suite],BLOCKS[suite]+10))
        assert not m["git_dirty"] and m["git_commit"]
        if "windows" in m["config"]:
            assert m["config"]["windows"]==windows()
            assert m["config"]["protocol_sha256"]==sha256(ROOT/"STAGE1.md")
        if "frame_sha256" in m:
            check_frames(tag,m)
        meta[tag]=m
    print("Input checks passed",flush=True)
    a=pd.concat([read("D1"),read("exploratory/D1")],ignore_index=True)
    assert a.groupby(["seed","channel","scenario","load"]).arrived_bits.nunique().max()==1
    d1=aggregate(a,["channel","scenario","load","policy"])
    d1["exploratory_extension"]=(d1.channel=="dl")&d1.policy.isin(["Equal","Single05"])
    b=read("D2")
    d3=read("D3")
    cuts=read("D3","cuts")
    assert (cuts.deadline+cuts.energy+cuts.feasible==cuts.states).all()
    assert d3.trace_hash.nunique()==1 and d3.groupby("seed").arrived_eq.nunique().max()==1
    cf=cut_diagnostics(meta["D3"])
    print("Cut comparisons complete",flush=True)
    extra,power=benchmarks()
    attempts=read("D3","attempts")
    return {"d1_profiles":d1,
            "d1_primary":aggregate(a.query("channel=='sl' and load==0.025"),["policy"]),
            "d2_profiles":aggregate(b,["stress","delay","noise","policy"]),
            "d2_summary":aggregate(b,["stress","policy"]),
            "d3_counterfactuals":cf,
            "d3_execution":attempts.groupby(["payload","ms","mode","cut"]).agg(
                actions=("user","size"),actual_energy_uj=("device_uj","mean"),post_uj=("post_uj","mean"),
                delivered_eq=("delivered_eq","sum"),physical_bits=("tx_bits","sum")).reset_index(),
            "d3_summary":d3.drop(columns=["seed","simulation_seed"]).groupby(["payload","ms","mode"]).mean(numeric_only=True).reset_index(),
            "d5_retry":extra,"d5_paired":power}


def main():
    out=tables()
    seeds=sorted(v+i for v in BLOCKS.values() for i in range(10))
    run=Run(F,"Wave2A",seeds,dict(windows=windows(),blocks=BLOCKS,protocol_sha256=sha256(ROOT/"STAGE1.md"),
               components={tag:sha256(F/tag/"manifest.json") for tag in COMPONENTS},
               audit="analytic and derivative-free coupled rechecks, matched counterfactuals and episode-level means"))
    for name,df in out.items():
        run.plan(name+".csv",len(df))
        df.to_csv(F/(name+".csv"),index=False)
    for p in (F/"tests.txt",F/"DECISIONS.md"):
        if p.exists():
            run.data["outputs"][p.name]={"sha256":sha256(p)}
    run.finish()


if __name__=="__main__":
    main()
