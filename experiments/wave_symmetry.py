"""Wave 2A.5. Paired symmetric calibration, then frozen winner x OCV buffer."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT), str(ROOT/"src")]
from experiments import wave_calibration as wc
from crpd.provenance import Run, RESULTS, sha256
from crpd import CRPDOptController, ChannelConfig, SimConfig, ACIConfig
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor,as_completed
import pandas as pd
import numpy as np
import json
import gzip

F=RESULTS/"development/wave2a5"
PREV=RESULTS/"development/wave2a"
NAMES=("Original-FS","Original-Equal","Raised-FS","Raised-Equal")
MODES=("stationary","step","random","multi","sinusoidal")
RULE="D1 only. Maximize joint 2/1 count, then joint 1/1 count, then mean Work, then declared order."
BUFFERS=(0,6,8)
WORKERS=8


def config(label):
    name,_,buffer=label.partition("+")
    assert name in NAMES
    base=ACIConfig.original_fixed_share()
    grid=(.005,.01,.02,.05,.10) if name.startswith("Raised") else base.expert_gammas
    equal=name.endswith("Equal")
    return replace(base,expert_gammas=grid,eta_mix=0. if equal else 4.,
                   sigma_share=1. if equal else .05,ocv_noise_buffer_j=float(buffer or 0)*1e-6)


def controller(label,sim):
    cfg=config(label)
    ctrl=CRPDOptController(wc.PHYS,cfg,sim.users,delay_slots=sim.feedback_delay_slots,
                           noise_std_j=sim.feedback_noise_std_j)
    for cal in [ctrl.aci.bat_calibrators[0],ctrl.aci.rate_calibrators[0]]:
        assert tuple(cal.gammas)==cfg.expert_gammas
        assert (cal.eta_mix,cal.sigma_share)==(cfg.eta_mix,cfg.sigma_share)
    assert ctrl.aci.rate_calibrators[0].noise_buffer==0.
    assert ctrl.aci.bat_calibrators[0].noise_buffer==cfg.ocv_noise_buffer_j
    return ctrl


def flags(n,bv,dv):
    return (int(n>0 and 100*bv<=2*n and 100*dv<=n),
            int(n>0 and 100*bv<=n and 100*dv<=n))


def grid(tag,winner):
    start=wc.BLOCKS[tag]
    if tag=="D1":
        cases=[(ch,mode,.025,0,0.,False,p) for ch in ("sl","dl") for mode in MODES for p in NAMES]
    else:
        assert winner in NAMES
        cases=[("sl","step",.025,delay,sigma,stress,f"{winner}+{buf}")
               for delay,sigma in wc.PAIRS for stress in (False,True) for buf in BUFFERS]
    return [dict(zip(wc.KEYS,case),id=i*10+j,seed=start+j,simulation_seed=start+j+(200 if tag=="D1" else 600))
            for i,case in enumerate(cases) for j in range(10)]


def summary(df,keys):
    g=df.groupby(keys,sort=False)
    out=g[["work_pct","full_pct","net_j_slot","battery_viol_pct","deadline_viol_pct",
           "scheduled_steps","empty_pct","missing","end_queued_pct"]].mean()
    out["runs"]=g.size()
    for k in ("joint21","joint11"):
        out[k]=g[k].sum()
        out[k+"_pct"]=100*out[k]/out.runs
    return out.reset_index()


def choose(df):
    a=summary(df,["policy"]).set_index("policy").loc[list(NAMES)]
    assert (a.runs==100).all()
    return max(NAMES,key=lambda p:tuple(a.loc[p,["joint21","joint11","work_pct"]]))


def check(row,folder):
    path=folder/"frames"/f'{row["id"]:04}.csv.gz'
    with gzip.open(path,"rt") as f:
        a=np.loadtxt(f,delimiter=",",skiprows=1)
    assert a.shape==(wc.H,12)
    n,b,d=map(int,a[:,1:4].sum(0))
    assert (n,b,d)==(row["scheduled_steps"],row["bv_count"],row["dv_count"])
    assert a[:,9].sum()==row["missing"] and a[:,10].sum()==row["observed"]
    assert n==row["missing"]+row["observed"]+row["pending"]
    assert abs(a[:,4].sum()-row["delivered_bits"])<1e-5
    row["joint21"],row["joint11"]=flags(n,b,d)
    assert row.pop("joint_pass")==row["joint11"]
    return path.name,sha256(path)


def stage(tag,winner=None):
    wc.torch.set_num_threads(1)
    folder=F/tag
    jobs=grid(tag,winner)
    seeds=sorted({j["seed"] for j in jobs})
    names=list(dict.fromkeys(j["policy"] for j in jobs))
    run=Run(folder,"Wave2A5_"+tag,seeds,dict(
        selection_rule=RULE,winner=winner,worker_count=WORKERS,channel_models=[ChannelConfig(model="3gpp_inf_"+v)
            for v in sorted({j["channel"] for j in jobs})],
        both_channels={p:config(p) for p in names},buffers_uj=BUFFERS if winner else [0],
        drift_schedules={s:{mode:wc.changes(mode,s) for mode in MODES} for s in seeds},
        simulation_base=SimConfig(slots=wc.H,arrival_rate=.025,rate_error_bound=.15),
        thresholds_pct=[[2,1],[1,1]],drop_unadmitted=True,protocol_sha256=sha256(ROOT/"STAGE1.md"),
        previous_manifest=sha256(PREV/tag/"manifest.json"),
        parent_d1=sha256(F/"D1/manifest.json") if winner else None))
    (folder/"frames").mkdir()
    run.plan("episodes.csv",len(jobs),cases=jobs)
    run.plan("events.csv",sum(2 if j["scenario"]=="multi" else int(j["scenario"] in ("step","random")) for j in jobs))
    run.plan("profiles.csv",len(jobs)//10)
    run.plan("summary.csv",len(names)*(2 if tag=="D2" else 1))
    rows,events=[],[]
    hashes={}
    with ProcessPoolExecutor(WORKERS) as pool:
        futures=[pool.submit(wc.episode,(j,folder),controller) for j in jobs]
        for fut in as_completed(futures):
            r,e=fut.result()
            name,digest=check(r,folder)
            hashes[name]=digest
            rows.append(r)
            events.extend(e)
            if len(rows)%40==0:
                print(tag,len(rows),len(jobs),flush=True)
    df=pd.DataFrame(rows).sort_values("id")
    assert df.groupby(["seed","scenario","channel"]).arrived_bits.nunique().max()==1
    assert all(sorted(g.seed)==seeds for _,g in df.groupby(wc.KEYS))
    df.to_csv(folder/"episodes.csv",index=False)
    pd.DataFrame(events).sort_values(["id","t"]).to_csv(folder/"events.csv",index=False)
    summary(df,wc.KEYS).to_csv(folder/"profiles.csv",index=False)
    result=summary(df,["policy"] if tag=="D1" else ["stress","policy"])
    result.to_csv(folder/"summary.csv",index=False)
    run.data["frame_sha256"]=dict(sorted(hashes.items()))
    if tag=="D1":
        winner=choose(df)
        run.data["selected"]=winner
        key=["channel","scenario","seed"]
        old=pd.read_csv(PREV/"D1/episodes.csv")
        old=old[(old.policy=="Opt")&(old.load==.025)].set_index(key)
        new=df[df.policy==NAMES[0]].set_index(key).loc[old.index]
        for field in ("scheduled_steps","bv_count","dv_count","work_pct","joint11"):
            np.testing.assert_allclose(new[field],old["joint_pass" if field=="joint11" else field],atol=1e-10,rtol=0)
        run.data["matched_prior_runs"]=len(old)
    run.finish()
    print(result.to_string(index=False),flush=True)
    return winner


if __name__=="__main__":
    if (F/"D1/manifest.json").exists():
        from experiments.verify_results import verify_files
        m=verify_files(F/"D1")
        winner=choose(pd.read_csv(F/"D1/episodes.csv"))
        assert winner==m["selected"] and m["config"]["selection_rule"]==RULE
    else:
        winner=stage("D1")
    stage("D2",winner)
