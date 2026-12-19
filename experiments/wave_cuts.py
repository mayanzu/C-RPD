"""D3. Paired deployment and same-state serial split feasibility sweep."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import sys
import csv
import gzip
import hashlib
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from crpd import MultiCellWPTMECEnv, PhysicalConfig, SimConfig, ChannelConfig, ACIConfig, CRPDOptController
from crpd.traces import get_split_profile,get_trace_provenance,SplitPoint
from crpd.provenance import Run,RESULTS,sha256
from experiments.wave_windows import BLOCKS,windows

PHYS=PhysicalConfig(discrete_dvfs_hz=(375e6,750e6,1.125e9,1.5e9))
SIM=SimConfig(slots=300,arrival_source="alibaba_csv",topology_source="eua_csv",
              workload_mode="split_inference",trace_split="wave2a_alibaba_dev")
PROFILE=get_split_profile(SIM.split_model)
PAYLOADS={"proxy":None,"rgb32":32*32*3*8}
FOLDER=RESULTS/"development/wave2a/D3"


def assess(sp,deadline,bw,cpu,ch,rs,usable):
    # Independent serial timing and minimum device energy at feasible DVFS levels.
    loc,edge=sp.local_madds/14,sp.edge_madds/14
    tx=sp.feature_bits
    gain=ch/(PHYS.noise_w*bw/PHYS.bandwidth_hz)
    best=float("inf")
    for freq in PHYS.discrete_dvfs_hz if loc else (1.,):
        left=deadline-loc/freq-edge/cpu
        if left < -1e-9 or (tx and left<=1e-9):
            continue
        if tx:
            p=max(.01,min(.04,(2.**min(60.,tx/(rs*bw*left))-1)/gain))
            uplink=tx/max(rs*bw*np.log2(1+p*gain),1.)
            if uplink>left+1e-9:
                continue
        else:
            p=uplink=0.
        cost=PHYS.startup_energy_j+PHYS.capacitance*loc*freq**2+p*uplink
        best=min(cost,best)
    if not np.isfinite(best):
        return "deadline",np.nan,np.nan
    if best>usable+1e-12:
        return "energy",best*1e6,np.nan
    return "feasible",best*1e6,max(0.,usable-best-PHYS.startup_energy_j)*1e6


def run_seed(s):
    sim=replace(SIM,seed=300+s)
    episodes=[]
    attempts=[]
    raw=FOLDER/"states"/f"{s}.csv.gz"
    with gzip.open(raw,"wt",newline="") as fd:
        writer=csv.writer(fd)
        writer.writerow("seed payload source_ms slot user head_eq bw cpu channel rs usable_uj target_ms cut tx_bits compute_eq result device_uj serviceable_uj chosen".split())
        for payload,rawbits in PAYLOADS.items():
            for ms in (2,5):
                for binary in (True,False):
                    cfg=replace(PHYS,deadline_s=ms/1000)
                    env=MultiCellWPTMECEnv(cfg,ChannelConfig(),sim,drop_unadmitted=False)
                    obs=env.reset()
                    trace=get_trace_provenance()
                    assert trace["arrival"]["real_csv"] and trace["topology"]["real_csv"]
                    assert trace["arrival"]["split_records"]==2160
                    ctrl=CRPDOptController(cfg,ACIConfig(),sim.users,discrete_split_model=sim.split_model,
                                           binary_only=binary,input_payload_bits=rawbits)
                    meta=dict(seed=s,payload=payload,ms=ms,mode="binary" if binary else "mixed")
                    begin=len(attempts)
                    for t in range(sim.slots):
                        decisions=ctrl.act(obs)
                        scheduled=[]
                        for cell,d in enumerate(decisions):
                            for i,uid in enumerate(d.user_ids):
                                head=env.user_queues[uid][0][1]
                                x,y=d.local_bits[i],d.remote_bits[i]
                                tx=d.tx_remote_bits[i]
                                bw,cpu=d.bandwidth_hz[i],d.server_hz[i]
                                rs=1-d.used_rate_eps[i]
                                ch=env.observed_channel[uid]
                                usable=env.observed_battery[uid]-d.used_battery_margins_j[i]
                                cut="idle"
                                if x+y>1e-9:
                                    if y<1e-9:
                                        cut="early_exit_bneck2" if x<1020 else "full_local"
                                    elif x<1e-9:
                                        cut="full_remote"
                                    else:
                                        cut=next(sp.name for sp in PROFILE if sp.feature_bits==tx)
                                    scheduled.append((uid,cut,tx,head,x+y,env.battery[uid]))
                                # Evaluate exactly the same pre-action observations,
                                # bandwidth and CPU under both deadlines. No reallocation.
                                if binary or head<=1020:
                                    continue
                                remote=SplitPoint(99,"full_remote",0.,head*cfg.cycles_per_bit*14.,
                                                  head if rawbits is None else rawbits,.674)
                                for target in (2,5):
                                    for sp in (*PROFILE,remote):
                                        status,e,post=assess(sp,target/1000,bw,cpu,ch,rs,usable)
                                        chosen=int(ms==target and cut==sp.name)
                                        if chosen:
                                            assert status=="feasible",(s,t,uid,cut,status)
                                        eq=min(head,(sp.local_madds+sp.edge_madds)/(14*cfg.cycles_per_bit))
                                        writer.writerow([s,payload,ms,t,uid,head,bw,cpu,ch,rs,usable*1e6,target,
                                                         sp.name,sp.feature_bits,eq,status,e,post,chosen])
                        obs,fb,_=env.step(decisions)
                        assert len(scheduled)==fb["step_scheduled_users"]
                        for (uid,cut,tx,head,planned,before),delivered in zip(scheduled,fb["step_user_completed_bits"]):
                            attempts.append(dict(**meta,slot=t,user=uid,cut=cut,head_eq=head,tx_bits=tx,
                                 planned_eq=planned,delivered_eq=delivered,device_uj=(before-env.battery[uid])*1e6,
                                 post_uj=env.battery[uid]*1e6,native_short=head<=1020))
                        ctrl.observe_feedback(fb)
                    m=env.metrics()
                    assert m["conservation_err_pct"]<1e-7 and (not binary or not m["mixed_steps"])
                    assert abs(sum(a["device_uj"] for a in attempts[begin:])-env.total_device_j*1e6)<1e-5
                    assert abs(sum(a["delivered_eq"] for a in attempts[begin:])-env.total_completed_bits)<1e-5
                    episodes.append(dict(**meta,**m,simulation_seed=sim.seed,arrived_eq=env.total_arrived_bits,
                                    completed_eq=env.total_completed_bits,trace_hash=hashlib.sha256(env.arrivals.tobytes()).hexdigest(),
                                    net_j_slot=(env.total_completed_bits/6000-env.total_bs_active_j-env.total_bs_precharge_j)/sim.slots))
    f=pd.read_csv(raw)
    f["deadline"]=f.result=="deadline"
    f["energy"]=f.result=="energy"
    f["feasible"]=f.result=="feasible"
    f["feasible_uj"]=f.device_uj.where(f.feasible)
    keys=["seed","payload","source_ms","target_ms","cut"]
    summary=f.groupby(keys).agg(states=("user","size"),deadline=("deadline","sum"),energy=("energy","sum"),
             feasible=("feasible","sum"),chosen=("chosen","sum"),mean_uj=("feasible_uj","mean"),
             serviceable_uj=("serviceable_uj","mean"),tx_bits=("tx_bits","mean"),compute_eq=("compute_eq","mean")).reset_index()
    return episodes,attempts,summary


def main():
    seeds=list(range(BLOCKS["D3"],BLOCKS["D3"]+10))
    run=Run(FOLDER,"D3",seeds,dict(windows=windows(),protocol_sha256=sha256(ROOT/"STAGE1.md"),
              cases=[replace(SIM,seed=300+s) for s in seeds],payloads=PAYLOADS,drop_unadmitted=False,
              profiles=PROFILE,deadline_s=[.002,.005],modes=["binary","mixed"]))
    run.data["config"].update(physical=PHYS,simulation=SIM)
    run.plan("episodes.csv",len(seeds)*len(PAYLOADS)*4)
    run.plan("cuts.csv",len(seeds)*len(PAYLOADS)*4*(len(PROFILE)+1))
    (FOLDER/"states").mkdir()
    with ProcessPoolExecutor(6) as pool:
        results=list(pool.map(run_seed,seeds))
    f=pd.DataFrame([r for rows,_,_ in results for r in rows])
    assert f.trace_hash.nunique()==1
    assert f.groupby("seed").arrived_eq.nunique().max()==1
    f.to_csv(FOLDER/"episodes.csv",index=False)
    attempts=pd.DataFrame([r for _,rows,_ in results for r in rows])
    run.plan("attempts.csv",int(f.scheduled_steps.sum()),derived_from="sum of actual attempt counts")
    attempts.to_csv(FOLDER/"attempts.csv",index=False)
    cuts=pd.concat([v for _,_,v in results])
    cuts.to_csv(FOLDER/"cuts.csv",index=False)
    run.data["state_sha256"]={p.name:sha256(p) for p in sorted((FOLDER/"states").glob("*.gz"))}
    run.finish()


if __name__=="__main__":
    main()
