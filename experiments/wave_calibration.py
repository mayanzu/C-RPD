"""Development-only Wave 2A D1 and D2. No model fitting."""
from __future__ import annotations
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import sys
from pathlib import Path
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import csv, gzip, json, argparse
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"src"),str(ROOT)]
import numpy as np
import pandas as pd
import torch
from experiments.wave_windows import BLOCKS,windows
from crpd import PhysicalConfig,SimConfig,ACIConfig,ChannelConfig,MultiCellWPTMECEnv,CRPDOptController,DualChannelACI
from crpd.provenance import Run,RESULTS,sha256,describe

H=400
POLICIES=("Opt","Max","Single01","Single05","Equal","Grid","Neff","Guard")
PAIRS=((0,0.),(1,.5),(3,1.),(5,1.5))
BUFFERS={"None0":0.,"F2.5":2.5,"F6":6.,"F8":8.,"F12":12.,"Adaptive":0.}
KEYS=["channel","scenario","load","delay","noise","stress","policy"]
STATES=("cold","cap","maximum","interior","zero")
PHYS=PhysicalConfig()
BASE=ACIConfig.original_fixed_share()


def changes(mode,s):
    if mode=="step":
        return [(H//3,20.,.3)]
    if mode=="random":
        gen=np.random.default_rng(6000000+s)
        return [(int(gen.integers(90,251)),float(gen.choice([10,15,20,25,30])),.3)]
    if mode=="multi":
        return [(80,15.,.25),(160,5.,.15),(240,25.,.35),(330,10.,.2)]
    return []


class DriftEnv(MultiCellWPTMECEnv):
    def current_battery_error_bound(self):
        if not self.events:
            return super().current_battery_error_bound()
        return next((x*1e-6 for t,x,_ in reversed(self.events) if t<=self.tick),5e-6)

    def current_rate_error_bound(self):
        if not self.events:
            return super().current_rate_error_bound()
        return next((x for t,_,x in reversed(self.events) if t<=self.tick),.15)


def battery_cfg(policy):
    if policy in ("Max","Single01","Single05"):
        return replace(BASE,single_gamma=True,gamma_battery={"Max":0.,"Single01":.01,"Single05":.05}[policy])
    if policy=="Equal":
        return replace(BASE,eta_mix=0.,sigma_share=1.)
    if policy=="Grid":
        return replace(BASE,expert_gammas=(.005,.01,.02,.05,.10))
    if policy=="Neff":
        return replace(BASE,decay=.995)
    if policy in BUFFERS:
        return replace(BASE,ocv_noise_buffer_j=BUFFERS[policy]*1e-6,lag_adaptive_ocv=policy=="Adaptive")
    return BASE


def calibration(policy,sim):
    aci=battery_cfg(policy)
    ctrl=CRPDOptController(PHYS,aci if policy in BUFFERS else BASE,sim.users,
        delay_slots=sim.feedback_delay_slots,noise_std_j=sim.feedback_noise_std_j,
        admission_guard_j=3e-6 if policy=="Guard" else 0.)
    if policy in POLICIES:
        ctrl.aci.bat_calibrators=DualChannelACI(sim.users,aci).bat_calibrators
    return ctrl


def state_counts(cal,q):
    if len(cal.residuals)<cal.min_history:
        return [len(q),0,0,0,0]
    peak=max(cal.residuals)
    counts=[0]*5
    for a,v in zip(cal.expert_alphas,q):
        counts[1 if a<=0 else 4 if a>=1 else 2 if v==peak else 3]+=1
    return counts


def censor(fb,mask):
    assert len(mask)==len(fb["bat_user_ids"])
    for key in ("bat_user_ids","battery_residuals_j","used_battery_margins_j","used_bat_expert_margins"):
        if fb[key] is not None:
            fb[key]=fb[key][~mask]
    fb["user_ids"]=fb["bat_user_ids"]


def event_rows(events,frames):
    out=[]
    prev=5
    for i,(t,amplitude,_) in enumerate(events):
        if amplitude>prev:
            stop=events[i+1][0] if i+1<len(events) else len(frames)
            recovery=None
            for end in range(t+20,stop+1):
                segment=frames[end-20:end]
                n=sum(x[1] for x in segment)
                if n>=10 and max(sum(x[j] for x in segment) for j in (2,3))<=.01*n:
                    recovery=end-t-1
                    break
            out.append(dict(t=t,level_uj=amplitude,first_attempts=frames[t][1],first_bv=frames[t][2],
                            first_dv=frames[t][3],recovery=recovery,censor_horizon=stop-t))
        prev=amplitude
    return out


def episode(job, controller_factory=calibration):
    torch.set_num_threads(1)
    meta,folder=job
    s,pol=meta["seed"],meta["policy"]
    sim=SimConfig(slots=H,seed=meta["simulation_seed"],arrival_rate=meta["load"],
        drift_mode="sinusoidal" if meta["scenario"]=="sinusoidal" else "stationary",
        rate_error_bound=.15,feedback_delay_slots=meta["delay"],feedback_noise_std_j=meta["noise"]*1e-6)
    env=DriftEnv(PHYS,ChannelConfig(model="3gpp_inf_"+meta["channel"]),sim,drop_unadmitted=True)
    env.events=changes(meta["scenario"],s)
    ctrl=controller_factory(pol,sim)
    obs=env.reset()
    cal=ctrl.aci.bat_calibrators[0]
    pending=deque()
    frames=[]
    hist=np.zeros(5,dtype=int)
    for t in range(H):
        q=ctrl.aci.get_expert_margins()[0]
        if any(o.queued_user_ids.size for o in obs):
            hist+=state_counts(cal,q)
        bm=ctrl.aci.get_margins(np.array([0]))[0][0]
        actions=ctrl.act(obs)
        obs,fb,_=env.step(actions)
        ids=fb["rate_user_ids"]  # D_R=0, includes censored attempts in slot order
        exhausted=env.battery[ids]<=1e-12
        zero=fb["step_user_completed_bits"]<=1e-9
        lost=exhausted | zero
        pending.append((ids,lost))
        dropped=0
        if len(pending)>meta["delay"]:
            users,mask=pending.popleft()
            assert np.array_equal(users,fb["bat_user_ids"])
            if meta["stress"]:
                censor(fb,mask)
                dropped=int(mask.sum())
        ctrl.observe_feedback(fb)
        frames.append((t,fb["step_scheduled_users"],fb["step_battery_violations"],fb["step_deadline_violations"],
                       fb["step_completed_bits"],bm*1e6,int(exhausted.sum()),int(zero.sum()),int(lost.sum()),
                       dropped,len(fb["bat_user_ids"]),int(fb["step_user_violations"].sum())))
    m=env.metrics()
    assert m["conservation_err_pct"]<1e-7 and m["actual_tx_steps"]==m["rate_labels"]
    a=np.asarray(frames)
    assert sum(a[:,10])==cal.total_updates
    assert a[:,1].sum()==a[:,9:11].sum()+sum(len(u) for u,_ in pending)
    events=event_rows(env.events,frames)
    n=a[:,1].sum()
    row={**meta,**m,"net_j_slot":(env.total_completed_bits/6000-env.total_bs_active_j-env.total_bs_precharge_j)/H,
         "delivered_bits":env.total_completed_bits,"arrived_bits":env.total_arrived_bits,
         "empty_pct":100*np.mean(a[:,1]==0),"mean_margin_uj":np.mean(a[:,5]),
         "exhausted":a[:,6].sum(),"zero_delivery":a[:,7].sum(),"at_risk":a[:,8].sum(),
         "missing":a[:,9].sum(),"observed":a[:,10].sum(),"pending":sum(len(u) for u,_ in pending),
         "either":a[:,11].sum(),"bv_count":a[:,2].sum(),"dv_count":a[:,3].sum(),
         "joint_pass":int(n>0 and max(a[:,2].sum(),a[:,3].sum())<=.01*n),
         "events":len(events),"recovered":sum(e["recovery"] is not None for e in events)}
    if not n:
        row["battery_viol_pct"]=row["deadline_viol_pct"]=np.nan
    for k,c in zip(STATES,hist):
        row[k+"_pct"]=100*c/max(hist.sum(),1)
    for k in ("first_attempts","first_bv","first_dv"):
        row[k]=sum(e[k] for e in events) if events else np.nan
    row["first_bv_pct"]=100*row["first_bv"]/row["first_attempts"] if row["first_attempts"] else np.nan
    row["first_empty"]=sum(e["first_attempts"]==0 for e in events) if events else np.nan
    rec=[e["recovery"] for e in events if e["recovery"] is not None]
    row["recovery_slots"]=np.mean(rec) if rec else np.nan
    path=folder/"frames"/f'{meta["id"]:04}.csv.gz'
    with gzip.open(path,"wt",newline="") as f:
        w=csv.writer(f)
        w.writerow("slot attempts bv dv bits margin_uj exhausted zero at_risk dropped observed either".split())
        w.writerows(frames)
    return row,[{**meta,**e} for e in events]


def grid(tag):
    cases=[]
    if tag=="D1":
        for mode in ("stationary","step","random","multi","sinusoidal"):
            for load in ((.004,.0125,.025,.05) if mode=="step" else (.025,)):
                cases.extend(("sl",mode,load,0,0.,False,p) for p in POLICIES)
            if mode in ("step","random"):
                cases.extend(("dl",mode,.025,0,0.,False,p) for p in ("Opt","Grid","Guard"))
    else:
        cases=[("sl","step",.025,d,sig,stress,p) for d,sig in PAIRS for stress in (False,True) for p in BUFFERS]
    jobs=[]
    for case in cases:
        for s in range(BLOCKS[tag],BLOCKS[tag]+10):
            jobs.append(dict(zip(KEYS,case),id=len(jobs),seed=s,simulation_seed=s+(200 if tag=="D1" else 600)))
    return jobs


def main(tag,workers,version,jobs=None):
    if jobs is None:
        jobs=grid(tag)
    seeds=sorted({j["seed"] for j in jobs})
    folder=RESULTS/"development"/version/tag
    run=Run(folder,tag,seeds,dict(windows=windows(),protocol_sha256=sha256(ROOT/"STAGE1.md"),
        calibration={p:battery_cfg(p) for p in (POLICIES if tag=="D1" else BUFFERS)},
        simulation_base=SimConfig(slots=H,rate_error_bound=.15,arrival_rate=.025),
        channels=[ChannelConfig(model="3gpp_inf_"+v) for v in ("sl","dl")],
        rate_aci=BASE,guard_j=3e-6,workers=workers,drop_unadmitted=True,
        schedules={s:{mode:changes(mode,s) for mode in ("step","random","multi")} for s in seeds}))
    (folder/"frames").mkdir()
    count=sum(2 if j["scenario"]=="multi" else int(j["scenario"] in ("step","random")) for j in jobs)
    run.plan("episodes.csv",len(jobs),cases=jobs)
    run.plan("events.csv",count)
    run.plan("summary.csv",len(jobs)//len(seeds))
    rows,events=[],[]
    with ProcessPoolExecutor(workers) as pool:
        tasks=[pool.submit(episode,(j,folder)) for j in jobs]
        for task in as_completed(tasks):
            row,ev=task.result()
            rows.append(row)
            events.extend(ev)
            if len(rows)%25==0:
                print(tag,len(rows),len(jobs),flush=True)
    df=pd.DataFrame(rows).sort_values("id")
    df.to_csv(folder/"episodes.csv",index=False)
    pd.DataFrame(events).sort_values(["id","t"]).to_csv(folder/"events.csv",index=False)
    summary=df.drop(columns=["id","seed","simulation_seed"]).groupby(KEYS).mean(numeric_only=True)
    summary["valid_first_seeds"]=df.groupby(KEYS).first_bv_pct.count()
    summary["recovery_seeds"]=df.groupby(KEYS).recovery_slots.count()
    summary.to_csv(folder/"summary.csv")
    files=list((folder/"frames").glob("*.gz"))
    assert len(files)==len(jobs)
    run.data["frame_sha256"]={f.name:sha256(f) for f in sorted(files)}
    run.finish()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=7)
    parser.add_argument("--version",default="wave2a")
    args=parser.parse_args()
    torch.set_num_threads(1)
    for tag in ("D1","D2"):
        main(tag,args.workers,args.version)
