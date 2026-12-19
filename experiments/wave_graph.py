"""Wave 2B paired graph study. All time ranges below are half-open event ranks."""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[key]="1"

import csv
import gzip
import hashlib
import json
from dataclasses import replace
from datetime import datetime,timezone
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import sys,time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
import numpy as np
import pandas as pd
import torch
from crpd import (ACIConfig,ChannelConfig,PhysicalConfig,SimConfig,CRPDGNNController,CRPDOptController,
                  DualChannelACI,MultiCellWPTMECEnv)
from crpd.gnn_marl import ShieldedGATMAPPOController
from crpd.safe_dual import SafeDual
from crpd.traces import _bin_events_to_matrix,load_topology,get_trace_provenance
from crpd.provenance import RESULTS,Run,sha256,source_hashes,input_hashes
from experiments.feedback_sensitivity import SegmentedEnv
from experiments.wave_windows import windows

OUT=RESULTS/"development/wave2b"
DATA=ROOT/"data/raw/bupt_shanghai_20150802.csv"
SEEDS=list(range(280000,280010))
CFG=PhysicalConfig()
ACI=ACIConfig()
CH=ChannelConfig(model="3gpp_inf_dl")
H=100
EPOCHS=60
CHECKS=(10,20,30,40,50,60)
SIM=SimConfig(slots=H,cells=9,users=90,arrival_source="shanghai_csv",topology_source="shanghai_csv",
              trace_split="train",reuse_overlap=.65,rate_error_bound=.15,drift_mode="step")
POOLS=dict(train=(0,1036),val=(1036,1166),A=(1166,1296),B=(1296,1426),C=(1426,1555))
POLICIES={"C-RPD-MLP":"mlp","GNN-SelfLoop":"self","GNN-IntraOnly":"intra","GNN-Full":"full",
    "C-RPD-MLP-NoLeak":"mlp","GNN-IntraOnly-NoLeak":"intra","GNN-Full-NoLeak":"full",
    "NeighborMean":"summary"}
SAFE="MAPPO-GAT-Safe"
DUAL=SAFE+"-Dual"
TRAIN=list(POLICIES)+[SAFE,DUAL]
ALL=TRAIN+["C-RPD-FastPrior","C-RPD-Opt"]
WORKERS=7


def init():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)


@lru_cache(None)
def trace():
    with DATA.open(encoding="utf8",newline="") as f:
        data=[(datetime.fromisoformat(r[7]).replace(tzinfo=timezone.utc).timestamp(),i,r[0].strip())
              for i,r in enumerate(csv.reader(f))]
    data.sort()
    assert len(data)==1944 and all(data[j-1][0]<data[j][0] for j in (1036,1166,1296,1426,1555))
    return data[:1555]


def pools():
    out={}
    for name,(l,r) in POOLS.items():
        idx=[i for _,i,_ in trace()[l:r]]
        out[name]=dict(lo=l,hi=r,sha256=hashlib.sha256("".join(f"{i}\n" for i in idx).encode()).hexdigest())
    assert len(set(i for _,i,_ in trace()))==1555
    return out


def seed_of(s,part,ep=0):
    assert s in SEEDS and part in POOLS
    base=400+s
    if part=="train":
        return 10000+100*base+ep
    return 5000+100*base if part=="val" else base


class Shanghai(MultiCellWPTMECEnv):
    def __init__(self,s,part,ep=0,hot=False):
        self.part,self.hot=part,hot
        super().__init__(CFG,CH,replace(SIM,seed=seed_of(s,part,ep),reuse_overlap=1. if hot else .65),
                         drop_unadmitted=True)

    def topology_loader(self,*args,**kwargs):
        stations,ue,dist=load_topology(*args,**kwargs)
        prov=get_trace_provenance()["topology"]
        assert prov["real_csv"] and prov["split"]=="train_frozen" and prov["split_records"]==1166
        if self.hot:
            # Fixed asymmetric 6:3:1 border cluster; same construction for every policy.
            k=np.arange(len(ue))%10
            home=np.where(k<6,4,np.where(k<9,5,1))
            target=np.where(home==4,5,4)
            axis=stations[target]-stations[home]
            perp=np.column_stack((-axis[:,1],axis[:,0]))
            ue=stations[home]+self.rng.uniform(.41,.49,(len(k),1))*axis+self.rng.uniform(-.12,.12,(len(k),1))*perp
            dist=np.maximum(1.,np.linalg.norm(ue[:,None]-stations[None],axis=2))
            assert np.array_equal(dist.argmin(1),home)
        return stations,ue,dist

    def arrivals_loader(self,source,users,slots,rng,**kwargs):
        l,r=POOLS[self.part]
        if self.part=="train":
            l=int(rng.integers(l,r-130+1))
            r=l+130
        self.raw_start,self.raw_stop=l,r
        ev=[(t,u) for t,_,u in trace()[l:r]]
        a,n=_bin_events_to_matrix(ev,users,slots,1.,rng)
        assert n==r-l
        if self.hot:
            a=sum(np.roll(a,k,axis=1) for k in (0,19,41,63))
        return a


class AsyncShanghai(Shanghai,SegmentedEnv):
    pass


def make(name,s):
    init_seed=seed_of(s,"A")
    if name=="C-RPD-Opt":
        return CRPDOptController(CFG,ACI,SIM.users)
    if name in (SAFE,DUAL):
        cls=SafeDual if name==DUAL else ShieldedGATMAPPOController
        return cls(CFG,ACI,SIM.users,seed=init_seed)
    return CRPDGNNController(CFG,ACI,SIM.users,fast_prior=True,structure=POLICIES.get(name,"full"),
                use_leak=not name.endswith("-NoLeak"),zero_residual=name=="C-RPD-FastPrior",
                reuse_overlap=SIM.reuse_overlap,seed=init_seed)


def actor(ctrl):
    if isinstance(ctrl,CRPDGNNController):
        return ctrl.policy
    return torch.nn.ModuleDict(dict(gat1=ctrl.gat1,gat2=ctrl.gat2,actor_mean=ctrl.actor_mean))


def update(ctrl):
    if isinstance(ctrl,CRPDGNNController):
        return ctrl.train_step_surrogate()
    return ctrl.update_ppo(epochs=6)["policy_loss"]


def episode(ctrl,name,env,*,training=False,timing=False):
    ctrl.aci=DualChannelACI(SIM.users,ACI)
    graph=isinstance(ctrl,CRPDGNNController)
    rl=isinstance(ctrl,ShieldedGATMAPPOController)
    if graph:
        ctrl.reset_superframe()
    obs=env.reset()
    attempt_counts=np.zeros(3,dtype=np.int64)
    overhead=[]
    losses=[]
    payload=nodes=multi=cross=0
    for t in range(H):
        before=time.perf_counter_ns()
        dec=ctrl.act(obs,deterministic=not training) if graph or rl else ctrl.act(obs)
        after=time.perf_counter_ns()
        obs,fb,done=env.step(dec)
        obs_time=time.perf_counter_ns()
        ctrl.observe_feedback(fb)
        elapsed=(after-before+time.perf_counter_ns()-obs_time)/1e6
        if timing:
            overhead.append(elapsed)
        attempt_counts += (fb["step_scheduled_users"],fb["step_battery_violations"],fb["step_deadline_violations"])
        if training:
            if len(ctrl.rollout_buffer if graph else ctrl.trajectory)>=30:
                losses.append(update(ctrl))
        else:
            k=sum(len(d.user_ids) for d in dec)
            nodes+=k
            multi+=int(sum(len(d.user_ids)>0 for d in dec)>1)
            if rl or POLICIES.get(name)=="full":
                # Uplink features and full measured gain vector, downlink 4 deltas.
                payload+=4*k*((7 if name.endswith("-NoLeak") else 8)+SIM.cells+4)
            elif name=="NeighborMean":
                payload+=ctrl.last_summary_bytes
            if graph:
                cross+=ctrl.last_cross_edges
    if training and (ctrl.rollout_buffer if graph else ctrl.trajectory):
        losses.append(update(ctrl))
    if not np.isfinite(losses).all():
        raise FloatingPointError(name)
    assert done
    n,b,d=map(int,attempt_counts)
    m=env.metrics()
    assert m["actual_tx_steps"]==m["rate_labels"] and m["conservation_err_pct"]<1e-7
    assert n==m["scheduled_steps"] and b==env.battery_violations and d==env.deadline_violations
    metrics={k:m[k] for k in ("work_pct","full_pct","battery_viol_pct","deadline_viol_pct","scheduled_steps",
        "actual_tx_steps","end_queued_pct","device_energy_mj","eta_tot_kbit_per_j","rate_labels","conservation_err_pct")}
    metrics.update(bv_count=b,dv_count=d,arrived=env.total_arrived_bits,delivered=env.total_completed_bits,
        net_j_slot=(env.total_completed_bits/6000-env.total_bs_active_j-env.total_bs_precharge_j)/H,
        joint21=int(n>0 and 100*b<=2*n and 100*d<=n),joint11=int(n>0 and 100*max(b,d)<=n),
        raw_start=env.raw_start,raw_stop=env.raw_stop,requests=int(env.arrivals.sum()),
        arrival_hash=hashlib.sha256(env.arrivals.tobytes()).hexdigest(),
        geometry_hash=hashlib.sha256(env.distances.tobytes()).hexdigest(),
        sim_seed=env.sim_cfg.seed,loss=float(np.mean(losses)) if losses else 0.,updates=len(losses),
        bytes_slot=payload/H,nodes_slot=nodes/H,multi_slots=multi,cross_per_slot=cross/H)
    if rl:
        lam=ctrl.multipliers if isinstance(ctrl,SafeDual) else [ctrl.lam,0.]
        metrics.update(lam_b=lam[0],lam_d=lam[1])
    return metrics,overhead


def val_score(m,ep):
    # Optimize Work among jointly compliant checkpoints; otherwise minimize excess.
    n=m["scheduled_steps"]
    excess=(max(0,100*m["bv_count"]/n-2)+max(0,100*m["dv_count"]/n-1)) if n else 1e9
    return (m["joint21"],-excess,m["work_pct"],-ep)


def train(job):
    s,name=job
    folder=OUT/"fits"/f"{s}-{name}"
    folder.mkdir(exist_ok=True)
    log=folder/"result.json"
    if log.exists():
        result=json.loads(log.read_text())
        assert result["sha256"]==sha256(folder/"actor.pt")
        return result
    ctrl=make(name,s)
    net=actor(ctrl)
    best=None
    history=[]
    total=cpu=0.
    for ep in range(1,EPOCHS+1):
        tic=time.perf_counter()
        proc=time.process_time()
        m,_=episode(ctrl,name,Shanghai(s,"train",ep-1),training=True)
        cpu+=time.process_time()-proc
        total+=time.perf_counter()-tic
        row=dict(seed=s,policy=name,episode=ep,**m)
        if ep in CHECKS:
            val,_=episode(ctrl,name,Shanghai(s,"val"))
            row.update({"val_"+k:v for k,v in val.items()})
            score=val_score(val,ep)
            if best is None or score>best:
                best=score
                chosen=ep
                torch.save(net.state_dict(),folder/"actor.pt")
        history.append(row)
    result=dict(seed=s,policy=name,train_s=total,cpu_s=cpu,selected=chosen,
        parameters=sum(p.numel() for p in net.parameters()),history=history,sha256=sha256(folder/"actor.pt"))
    tmp=folder/"progress.tmp"
    tmp.write_text(json.dumps(result,default=float,allow_nan=False))
    tmp.replace(log)
    return result


def evaluate(job):
    s,name=job
    ctrl=make(name,s)
    if name in TRAIN:
        actor(ctrl).load_state_dict(torch.load(OUT/"fits"/f"{s}-{name}"/"actor.pt",weights_only=True))
    rows=[]
    for part in ("A","B","C"):
        for hot in (False,True):
            for async_mode,cls in enumerate((Shanghai,AsyncShanghai)):
                m,_=episode(ctrl,name,cls(s,part,hot=hot))
                rows.append(dict(seed=s,policy=name,window=part,hot=hot,segmented=bool(async_mode),**m))
    return rows


def train_and_evaluate():
    jobs=[(s,name) for s in SEEDS for name in TRAIN]
    target=OUT/"runs"
    CONFIG=dict(
        protocol_sha256=sha256(OUT/"PROTOCOL.md"),windows=windows(),pools=pools(),
        train_episodes=EPOCHS,slots=H,updates_per_active_frames=30,validation_episodes=CHECKS,
        selection="max joint21, min sum of positive BV/DV excess pp, max Work, earliest",
        training_seeds={s:[seed_of(s,"train",ep) for ep in range(EPOCHS)] for s in SEEDS},
        validation_seeds=[seed_of(s,"val") for s in SEEDS],evaluation_seeds=[seed_of(s,"A") for s in SEEDS],
        hot=dict(nu=1.,cells=[4,5,1],shares=[.6,.3,.1],offsets=[0,19,41,63]),
        worker_count=WORKERS,policies=ALL,structures=POLICIES,lr=.0025,ppo_epochs=6,
        lambda_lr=.05,dual_targets=[.02,.01],single_target=.02,drop_unadmitted=True,hidden=32)
    if (target/"manifest.json").exists():
        old=json.loads((target/"manifest.json").read_text())
        assert old["source_sha256"]==source_hashes() and old["input_sha256"]==input_hashes()
        assert old["config"]["protocol_sha256"]==CONFIG["protocol_sha256"]
        if old["status"]=="complete":
            return
        run=Run.__new__(Run)
        run.data=old
        run.folder=target
        run.path=target/"manifest.json"
    else:
        run=Run(target,"D4",SEEDS,CONFIG)
        run.data["config"].update(physical=CFG,simulation=SIM,channel=CH,aci=ACI)
        run.plan("training.csv",len(jobs)*EPOCHS)
        run.plan("selected.csv",len(jobs))
        run.plan("evaluation.csv",len(ALL)*len(SEEDS)*3*4)
    (OUT/"fits").mkdir(exist_ok=True)
    tic=time.perf_counter()
    with ProcessPoolExecutor(WORKERS,initializer=init) as pool:
        results=[]
        futures=[pool.submit(train,j) for j in jobs]
        for f in as_completed(futures):
            r=f.result()
            results.append(r)
            print(f"{len(results)}/{len(jobs)} {r['seed']} {r['policy']} ep {r['selected']} train {r['train_s']:.1f}s wall {time.perf_counter()-tic:.1f}s",flush=True)
        hist=pd.DataFrame([v for r in results for v in r.pop("history")])
        hist.sort_values(["seed","policy","episode"]).to_csv(target/"training.csv",index=False)
        pd.DataFrame(results).sort_values(["seed","policy"]).to_csv(target/"selected.csv",index=False)
        tests=list(pool.map(evaluate,[(s,p) for s in SEEDS for p in ALL]))
    df=pd.DataFrame([r for block in tests for r in block])
    df.to_csv(target/"evaluation.csv",index=False)
    run.data["fit_sha256"]={p.relative_to(OUT).as_posix():sha256(p) for p in sorted((OUT/"fits").glob("*/*"))}
    run.finish()


if __name__=="__main__":
    init()
    train_and_evaluate()
