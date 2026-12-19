"""Frozen performance suite. E5 has its own isolated worker and manifest."""
from pathlib import Path
import sys,os,time,csv,hashlib,json,gzip,io,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
from datetime import datetime,timezone
from functools import lru_cache
from collections import deque
from dataclasses import replace
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from experiments.final_e5 import (BASE,SEEDS,OPT,PRIOR,MLP,FULL,PHYS,CHAN,ACI,PROTOCOL,
        torch,np,pd,init,r,sha256,open_run,windows,verify_files)
from experiments.wave_graph import val_score,SAFE,DUAL,SafeDual,SegmentedEnv
from experiments.wave_calibration import censor
from experiments.feedback_sensitivity import update_feedback
from crpd.traces import _bin_events_to_matrix,get_trace_provenance,load_arrival_trace
from crpd.provenance import encode,git
from crpd.gnn_marl import _BasePPOLagrangian

OUT=BASE/"performance"
FIX=OPT+"-FixedShare"
RAND=OPT+"-Rand"
BINARY=OPT+"-Binary"
BFAIR="BinaryOFDMA-Fair"
BO="BinaryOFDMA"
STAT="StaticRPD"
NR="NonRobustDPP"
FIFO="StaticRPD-FIFO"
DRO=["WDRO-Cantelli","EmpBernstein-DRO","EmpBernstein-Exp"]
SELF,INTRA="GNN-SelfLoop","GNN-IntraOnly"
STRUCT={MLP:"mlp",FULL:"full",SELF:"self",INTRA:"intra",PRIOR:"mlp"}
RL=[SAFE,DUAL,"MAPPO-GAT-Clip","MAPPO-GAT","PPO-Lagrangian","LyDROO"]
E4TRAIN=[MLP,SELF,INTRA,FULL,*RL]
E3TRAIN=[MLP,FULL]
CHANNELS=["3gpp_inf_sl","3gpp_inf_dl"]
NOCHARGE="C-RPD-NoPrecharge"
GAMMAS=[.01,.05,.15]
BUDGET=7
DATES={3:"alibaba_gpu_v2023_pods.csv",4:"bupt_shanghai_20150802.csv"}

def grid():
    jobs=[]
    for s in SEEDS:
        def add(e,label,policies,*,cfg=PHYS,chan=CHAN,sim=None,aci=ACI,drop=True,stress=False,clocks=("sync",)):
            for p in policies:
                ac=aci
                if p==FIX:
                    ac=r.ACIConfig.original_fixed_share()
                if p==RAND:
                    ac=replace(aci,randomized_selection=True,selection_seed=s+200)
                if p=="C-RPD-BatOnly":
                    ac=replace(aci,use_rate_channel=False)
                mode=clocks
                if (e==4 and p in (OPT,PRIOR,MLP)) or (e==2 and drift=="step" and
                      ((p==OPT and label=="base") or label=="gamma0.01")):
                    mode=("sync","segmented","impute")
                tr=60 if e==4 and p in E4TRAIN else 20 if e==3 and p in E3TRAIN else 0
                sc=replace(sim,seed=s+e*100)
                jobs.append(dict(exp="E"+str(e),condition=label,policy=p,seed=s,phys=cfg,chan=chan,
                    sim=sc,aci=ac,drop=drop,stress=stress,clocks=mode,train_epochs=tr,
                    train_seeds=[10000+sc.seed*100+i for i in range(tr)],
                    validation_seed=5000+sc.seed*100 if e==4 and tr else None))
        for ch in CHANNELS:
            chan=r.ChannelConfig(model=ch)
            e1=r.SimConfig(slots=400)
            add(1,"base",[OPT,BINARY,STAT,FIFO,BO,NR],sim=e1,chan=chan)
            add(1,"cutoff_off",[OPT],sim=e1,chan=chan,cfg=replace(PHYS,enforce_rx_sensitivity=False))
        for drift in ["stationary","sinusoidal","step"]:
            sim=r.SimConfig(slots=1000,drift_mode=drift,arrival_rate=.025,rate_error_bound=.15)
            add(2,"base",[FIX,RAND,*DRO,"EKF-RPD",STAT,NR],sim=sim)
            add(2,"base",[OPT],sim=sim,clocks=("sync","segmented") if drift=="step" else ("sync",))
            if drift!="sinusoidal":
                for drop in [True,False]:
                    add(2,"load" if drop else "retain",[OPT,*DRO,STAT]+([FIX] if drop else []),
                        sim=replace(sim,arrival_rate=.004),drop=drop)
        for load in [.0125,.05,.08]:
            add(2,"load",[OPT,FIX,*DRO,STAT],sim=replace(sim,arrival_rate=load))
        for cap in (75,150):
            add(2,f"cap{cap}",[OPT],sim=sim,aci=replace(ACI,battery_domain_cap_j=cap*1e-6))
        for tag,lo,hi in [("low_init",10,150),("high_init",500,1500)]:
            cfg=replace(PHYS,battery_initial_min_j=lo*1e-6,battery_initial_max_j=hi*1e-6)
            if cfg!=PHYS:
                add(2,tag,[OPT,*DRO],sim=sim,cfg=cfg)
        for gamma in GAMMAS:
            ac=replace(ACI,gamma_battery=gamma,gamma_rate=gamma,single_gamma=True)
            add(2,"gamma"+str(gamma),["C-RPD-SingleACI"],sim=sim,aci=ac)
        for ms in (2,5):
            sim3=r.SimConfig(slots=300,arrival_source="alibaba_csv",topology_source="eua_csv",
                           workload_mode="split_inference",trace_split="stage3_alibaba")
            add(3,f"dvfs{ms}",[OPT,MLP,PRIOR,FULL,BFAIR,"SplitGreedy",STAT,BO],sim=sim3,drop=False,
                cfg=replace(PHYS,deadline_s=ms/1000,discrete_dvfs_hz=(375e6,750e6,1.125e9,1.5e9)))
        sim4=r.SimConfig(slots=300,arrival_source="shanghai_csv",topology_source="shanghai_csv",
                   drift_mode="step",rate_error_bound=.15,reuse_overlap=.65,trace_split="test")
        add(4,"shanghai",[*E4TRAIN,OPT,PRIOR,*DRO,STAT],chan=r.ChannelConfig(model=CHANNELS[1]),
            sim=sim4,clocks=("sync","segmented"))
        sim6=r.SimConfig(slots=400,drift_mode="step",rate_error_bound=.15)
        add(6,"base",[OPT,"C-RPD-BatOnly","C-RPD-NoPowerOpt",NOCHARGE],sim=sim6)
        for gamma in GAMMAS:
            add(6,"gamma"+str(gamma),["C-RPD-SingleACI"],sim=sim6,
                aci=replace(ACI,gamma_battery=gamma,gamma_rate=gamma,single_gamma=True))
        for name,db,dr,noise,buf,adapt in [
            ("DelayOnly",3,0,0,0,False),("RateDelayOnly",0,3,0,0,False),
            ("NoiseOnly",0,0,1,0,False),("JointDelay",3,3,1,0,False),
            ("DelayedOCV",3,0,1,0,False),("DelayedOCV-2.5",3,0,1,2.5,False),
            ("DelayedOCV-6",3,0,1,6,False),("DelayedOCV-8",3,0,1,8,False),
            ("DelayedOCV-Adap",3,0,1,0,True)]:
            add(6,name,[OPT],sim=replace(sim6,feedback_delay_slots=db,rate_feedback_delay_slots=dr,
                feedback_noise_std_j=noise*1e-6),aci=replace(ACI,ocv_noise_buffer_j=buf*1e-6,lag_adaptive_ocv=adapt))
        for db,noise in [(0,0),(1,.5),(3,1),(5,1.5)]:
            for stress in (False,True):
                for name,buf,adapt in [("none",0,False),("fixed6",6,False),("fixed8",8,False),("adaptive",0,True)]:
                    add(6,"ocv-"+name,[OPT],sim=replace(sim6,arrival_rate=.025,feedback_delay_slots=db,
                        feedback_noise_std_j=noise*1e-6),stress=stress,
                        aci=replace(ACI,ocv_noise_buffer_j=buf*1e-6,lag_adaptive_ocv=adapt))
        for load in (.025,.08):
            add(6,"long",[OPT,NOCHARGE],sim=replace(sim6,slots=2500,arrival_rate=load))
    jobs.sort(key=lambda j:(-j["train_epochs"],-j["sim"].slots,j["seed"]))
    return [dict(id=i,**v) for i,v in enumerate(jobs)]


@lru_cache(None)
def events(e):
    with (ROOT/"data/raw"/DATES[e]).open(encoding="utf8",newline="") as f:
        if e==3:
            rows=[(int(row["creation_time"]),i,(row["name"] or f"pod-{i}").strip())
                  for i,row in enumerate(csv.DictReader(f))]
        else:
            rows=[(datetime.fromisoformat(row[7]).replace(tzinfo=timezone.utc).timestamp(),i,row[0].strip())
                  for i,row in enumerate(csv.reader(f))]
    rows.sort()
    assert all(u for _,_,u in rows)
    for p in windows()[DATES[e]]["pools"].values():
        assert digest("".join(f"{i}\n" for _,i,_ in rows[p["lo"]:p["hi"]]).encode())==p["row_ids_sha256"]
    return rows


def digest(b):
    return hashlib.sha256(b).hexdigest()


class Replay(r.MultiCellWPTMECEnv):
    def arrivals_loader(self,source,users,slots,rng,**kwargs):
        if self.e not in (3,4):
            return load_arrival_trace(source,users,slots,rng,**kwargs)
        pop=events(self.e)
        if self.role=="train":
            last,n=(3119,1080) if self.e==3 else (1036,130)
            l=int(rng.integers(0,last-n+1))
            h=l+n
        elif self.role=="val":
            assert self.e==4
            l,h=1036,1166
        else:
            l,h=(5279,7439) if self.e==3 else (1555,1944)
        self.span=l,h
        a,n=_bin_events_to_matrix([(t,u) for t,_,u in pop[l:h]],users,slots,1.,rng)
        assert n==h-l and n<=users*slots
        return a

    def reset(self):
        self.span=(-1,-1)
        obs=super().reset()
        if self.e in (3,4):
            top=get_trace_provenance()["topology"]
            assert top["real_csv"]
            if self.e==4:
                assert top["split"]=="train_frozen" and top["split_records"]==1166
        return obs


class SegReplay(Replay,SegmentedEnv):
    pass


def environment(j,role,ep=0,clock="sync"):
    sim=j["sim"]
    e=int(j["exp"][1])
    if role=="train":
        sim=replace(sim,slots=150 if e==3 else 100,seed=j["train_seeds"][ep],trace_split="train")
    elif role=="val":
        sim=replace(sim,slots=100,seed=j["validation_seed"],trace_split="val")
    env=(SegReplay if clock=="segmented" else Replay)(j["phys"],j["chan"],sim,drop_unadmitted=j["drop"])
    env.e,env.role=e,role
    return env


def controller(j):
    p,sim,phys,aci=j["policy"],j["sim"],j["phys"],j["aci"]
    n,s=sim.users,sim.seed
    split=sim.split_model if j["exp"]=="E3" else None
    torch.manual_seed(s)
    if p in STRUCT:
        return r.CRPDGNNController(phys,aci,n,structure=STRUCT[p],use_leak=True,fast_prior=True,
            zero_residual=p==PRIOR,reuse_overlap=sim.reuse_overlap,seed=s,discrete_split_model=split)
    if p in (SAFE,DUAL):
        return (SafeDual if p==DUAL else r.ShieldedGATMAPPOController)(phys,aci,n,seed=s)
    if p in ("MAPPO-GAT","MAPPO-GAT-Clip"):
        return r.UnshieldedGATMAPPOController(phys,adaptive_precharge=True,nominal_clip=p.endswith("Clip"),seed=s)
    if p=="PPO-Lagrangian":
        return r.PPOLagrangianBaseline(phys,adaptive_precharge=True,seed=s)
    if p=="LyDROO":
        return r.LyDROOController(phys,adaptive_precharge=True,seed=s)
    if p==BO:
        return r.BinaryOFDMAController(phys,adaptive_precharge=True,discrete_split_model=split)
    if p=="SplitGreedy":
        return r.ChannelAwareSplitController(phys,split_model=split,margin_j=phys.battery_estimation_error_j,
                                            adaptive_precharge=True,discrete_split=True)
    if p in (STAT,FIFO):
        return r.StaticRPDController(phys,margin_j=phys.battery_estimation_error_j,rate_scale=.90,
            adaptive_precharge=True,optimize_tx_power=True,fifo_single_user=p==FIFO,discrete_split_model=split)
    kw=dict(adaptive_precharge=True,optimize_tx_power=True)
    if p==NR:
        return r.NonRobustDPPController(phys,**kw)
    if p=="EKF-RPD":
        return r.EKFRPDController(phys,n,**kw)
    if p in DRO:
        if p==DRO[0]:
            return r.WDROCantelliController(phys,alpha=.01,window=aci.window,**kw)
        return r.EmpBernsteinDROController(phys,alpha=.01,window=aci.window,
                                           decay=1. if p==DRO[1] else aci.decay,**kw)
    assert p in (OPT,BFAIR,FIX,RAND,BINARY,"C-RPD-BatOnly","C-RPD-NoPowerOpt",NOCHARGE,"C-RPD-SingleACI")
    return r.CRPDOptController(phys,aci,n,delay_slots=sim.feedback_delay_slots,
        noise_std_j=sim.feedback_noise_std_j,discrete_split_model=split,binary_only=p in (BINARY,BFAIR),
        adaptive_precharge=p!=NOCHARGE,optimize_tx_power=p!="C-RPD-NoPowerOpt")


def actor(ctrl):
    if isinstance(ctrl,r.CRPDGNNController):
        return ctrl.policy
    if isinstance(ctrl,r.LyDROOController):
        return ctrl.net
    keys=["encoder","actor_mean"] if hasattr(ctrl,"encoder") else ["gat1","gat2","actor_mean"]
    return torch.nn.ModuleDict({k:getattr(ctrl,k) for k in keys})


def update(ctrl,end=False):
    if isinstance(ctrl,r.LyDROOController):
        return
    if isinstance(ctrl,r.CRPDGNNController):
        if len(ctrl.rollout_buffer)>=(1 if end else 30):
            assert np.isfinite(ctrl.train_step_surrogate())
    elif len(ctrl.trajectory)>=(1 if end else 30):
        info=ctrl.update_ppo(epochs=6)
        assert np.isfinite(info["policy_loss"])


def audit_slot(fb,store,ctrl):
    valid=np.isfinite(fb["rate_overestimates"])
    err=[]
    for i,(y,q,margin) in enumerate([
        (fb["battery_residuals_j"],fb["used_bat_expert_margins"],fb["used_battery_margins_j"]),
        (fb["rate_overestimates"][valid],fb["used_rate_expert_margins"][valid],fb["used_rate_eps"][valid])]):
        if not len(y):
            err.append(0)
            continue
        assert np.allclose(q.mean(1),margin,rtol=1e-10,atol=1e-14)
        miss=y[:,None]>q+1e-12
        mix=y>margin+1e-12
        store[i,:5]+=miss.sum(0)
        store[i,5]+=mix.sum()
        store[i,6]+=(mix[:,None]&~miss).sum()/5
        store[i,7]+=len(y)
        err.append(mix.sum())
    assert fb["step_battery_violations"]<=sum(err)


def audit_end(store,ctrl,m):
    for i,(tag,cal) in enumerate([("bat",ctrl.aci.bat_calibrators[0]),("rate",ctrl.aci.rate_calibrators[0])]):
        n,miss,dis=store[i,7],store[i,5],store[i,6]
        assert (cal.total_updates,cal.total_errors)==(n,miss)
        weighted=store[i,:5].mean()
        bound=.01*n
        assert np.array_equal(cal.expert_weights,np.full(5,.2))
        for g,k,c in zip(cal.gammas,store[i,:5],cal.pos_clip_remainder_sum):
            m[f"{tag}_err_{g}"]=int(k)
            m[f"{tag}_clip_{g}"]=float(c)
            bound+=(.01+g+c)/g/5
        assert weighted<=bound+1e-8 and miss<=weighted+dis+1e-8
        for key,v in dict(weighted=weighted,disagreement=dis,bound=bound,mixture_bound=bound+dis).items():
            m[tag+"_"+key]=v
    assert m["dv_count"]<=m["rate_misses"]+m["censored_offload_steps"]


def episode(j,ctrl,role="eval",ep=0,clock="sync"):
    env=environment(j,role,ep,clock)
    sim=env.sim_cfg
    p=j["policy"]
    train=role=="train"
    if isinstance(ctrl,(r.CRPDGNNController,r.ShieldedGATMAPPOController)):
        ctrl.aci=r.DualChannelACI(sim.users,j["aci"])
    if isinstance(ctrl,r.CRPDGNNController):
        ctrl.reset_superframe()
    obs=env.reset()
    log=(clock!="impute" and env.e==2 and j["condition"]=="base" and sim.drift_mode=="step" and p in (OPT,FIX,RAND))
    audit=log and p==OPT and clock=="sync"
    store=np.zeros((2,8))
    perturb=(role=="eval" and "impute" in j["clocks"])
    miss=intersection=either=failed=0
    curve=[]
    lostq=deque()
    missing=observed=empty=0
    payload=compute=0.
    for t in range(sim.slots):
        if log and p!=RAND:
            margin=ctrl.aci.get_margins(np.array([0]))[0][0]*1e6
        dec=ctrl.act(obs,deterministic=not train) if (p in STRUCT or p in RL) else ctrl.act(obs)
        if env.e==3 and role=="eval":
            for d in dec:
                payload+=float((d.remote_bits if d.tx_remote_bits is None else d.tx_remote_bits).sum())
                compute+=float(d.local_bits.sum()+d.remote_bits.sum())
        obs,fb,done=env.step(dec)
        if perturb:
            attempted=np.array([y>1e-9 for a in dec for x,y in zip(a.local_bits,a.remote_bits)
                                if x+y>1e-9],dtype=bool)
            assert len(attempted)==len(fb["rate_overestimates"])
            if len(attempted):
                rm=fb["rate_overestimates"]>fb["used_rate_eps"]+1e-12
                bm=fb["battery_residuals_j"]>fb["used_battery_margins_j"]+1e-12
                miss+=int(rm.sum())
                intersection+=int((rm&bm).sum())
            failed+=int(update_feedback(fb,attempted,clock=="impute").sum())
            either+=int(fb["step_user_violations"].sum())
        if j["stress"]:
            assert sim.rate_feedback_delay_slots==0
            ids=fb["rate_user_ids"]
            lostq.append((ids,(env.battery[ids]<=1e-12)|(fb["step_user_completed_bits"]<=1e-9)))
            if len(lostq)>sim.feedback_delay_slots:
                old,mask=lostq.popleft()
                assert np.array_equal(old,fb["bat_user_ids"])
                censor(fb,mask)
                missing+=int(mask.sum())
        observed+=len(fb["bat_user_ids"])
        empty+=int(not fb["step_scheduled_users"])
        if log:
            if p==RAND:
                # An extra prediction changes both RNG streams. Read the actual sampled thresholds.
                margin=float(np.mean(fb["used_battery_margins_j"])*1e6) if fb["bat_user_ids"].size else None
            curve.append([t,t-sim.slots//3,fb["step_scheduled_users"],fb["step_battery_violations"],
                          fb["step_deadline_violations"],fb["step_completed_bits"],margin])
        if audit and fb["bat_user_ids"].size:
            audit_slot(fb,store,ctrl)
        ctrl.observe_feedback(fb)
        if train:
            update(ctrl)
    if train:
        update(ctrl,True)
    assert done
    m=env.metrics()
    n,b,d=env.scheduled_user_steps,env.battery_violations,env.deadline_violations
    assert m["conservation_err_pct"]<1e-7 and m["actual_tx_steps"]==m["rate_labels"]
    assert m["max_rf_active_ms"]<=2+1e-8 and m["max_rf_total_ms"]<=7+1e-8
    if not n:
        m["battery_viol_pct"]=m["deadline_viol_pct"]=np.nan
    m.update(sim_seed=sim.seed,slots=sim.slots,clock=clock,bv_count=b,dv_count=d,
        joint21=int(n>0 and 100*b<=2*n and 100*d<=n),joint11=int(n>0 and 100*max(b,d)<=n),
        net_j_slot=(env.total_completed_bits/6000-env.total_bs_active_j-env.total_bs_precharge_j)/sim.slots,
        delivered_bits=env.total_completed_bits,arrived_bits=env.total_arrived_bits,
        empty_pct=100*empty/sim.slots,missing=missing,observed=observed,pending=n-observed-missing,
        requests=int(env.arrivals.sum()),arrival_hash=digest(env.arrivals.tobytes()),
        geometry_hash=digest(env.distances.tobytes()),raw_start=env.span[0],raw_stop=env.span[1])
    if perturb:
        assert failed==m["censored_offload_steps"]
        m.update(observed_rate_miss=miss,miss_intersection=intersection,either_violations=either)
    if env.e==3:
        m.update(planned_payload_bits=payload,planned_compute_eq_bits=compute)
    if isinstance(ctrl,r.CRPDOptController):
        for name,cal in [("bat",ctrl.aci.bat_calibrators[0]),("rate",ctrl.aci.rate_calibrators[0])]:
            m[name+"_nobs"]=cal.total_updates
            m[name+"_misses"]=cal.total_errors
    if audit:
        audit_end(store,ctrl,m)
    if j["stress"]:
        assert n==observed+missing+sum(len(u) for u,_ in lostq)
    return m,curve


def compact(x):
    if isinstance(x,dict):
        return {k:compact(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):
        return [compact(v) for v in x]
    if isinstance(x,np.generic):
        return compact(x.item())
    if isinstance(x,float) and not np.isfinite(x):
        return None
    return x


def atomic(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def save_json(path,obj):
    raw=json.dumps(compact(obj),default=encode,allow_nan=False,sort_keys=True).encode()
    atomic(path,gzip.compress(raw,mtime=0))


def read_json(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def train(j,ctrl,folder):
    """Select exclusively on the frozen training/validation blocks."""
    name=f"{j['id']:04}"
    info=folder/(name+".fit.gz")
    path=folder/(name+".pt")
    net=actor(ctrl)
    if not info.exists():
        rows=[]
        best=None
        start=time.perf_counter()
        for ep in range(j["train_epochs"]):
            m,_=episode(j,ctrl,"train",ep)
            row=dict(seed=j["seed"],policy=j["policy"],exp=j["exp"],condition=j["condition"],episode=ep+1,
                     id=j["id"],**m)
            if j["exp"]=="E4" and (ep+1)%10==0:
                val,_=episode(j,ctrl,"val")
                row.update({"val_"+k:v for k,v in val.items()})
                score=val_score(val,ep+1)
            elif j["exp"]=="E3" and ep+1==j["train_epochs"]:
                score=(1,)
            else:
                score=None
            if score is not None and (best is None or score>best):
                best=score
                selected=ep+1
                buf=io.BytesIO()
                torch.save(net.state_dict(),buf)
                atomic(path,buf.getvalue())
            rows.append(row)
        save_json(info,dict(selected=selected,train_s=time.perf_counter()-start,
                            sha256=sha256(path),history=rows))
    state=read_json(info)
    assert state["sha256"]==sha256(path)
    net.load_state_dict(torch.load(path,weights_only=True))
    return {k:v for k,v in state.items() if k!="history"}


def run_job(j):
    folder=OUT/"parts"
    path=folder/f"{j['id']:04}.json.gz"
    if not path.exists():
        sim,aci=j["sim"],j["aci"]
        ctrl=controller(j)
        details=train(j,ctrl,folder) if j["train_epochs"] else {}
        result=[]
        for clock in j["clocks"]:
            m,curve=episode(j,ctrl,clock=clock)
            row={k:j[k] for k in ("id","exp","condition","seed","policy","drop","stress","train_epochs")}
            row.update(channel=j["chan"].model,drift_mode=sim.drift_mode,load=sim.arrival_rate,
                deadline_ms=1000*j["phys"].deadline_s,delay_b=sim.feedback_delay_slots,
                delay_r=sim.rate_feedback_delay_slots,noise_uj=sim.feedback_noise_std_j*1e6,
                buffer_uj=aci.ocv_noise_buffer_j*1e6,adaptive=aci.lag_adaptive_ocv,**details,**m)
            result.append(dict(row=row,curve=curve))
        save_json(path,result)
    return j["id"],sha256(path)


def assemble(run,jobs):
    folder=OUT/"parts"
    tables={e:[] for e in [1,2,3,4,6]}
    curves,history=[],[]
    for j in jobs:
        e=int(j["exp"][1])
        name=f"{j['id']:04}"
        for item in read_json(folder/(name+".json.gz")):
            row=item["row"]
            assert row["id"]==j["id"] and row["seed"]==j["seed"] and row["policy"]==j["policy"]
            tables[e].append(row)
            for point in item["curve"]:
                curves.append([row["seed"],row["policy"],row["clock"],*point])
        if j["train_epochs"]:
            history.extend(read_json(folder/(name+".fit.gz"))["history"])
    for e,rows in tables.items():
        df=pd.DataFrame(rows)
        assert set(df.seed)==set(SEEDS)
        df.sort_values(["id","clock"]).to_csv(OUT/f"E{e}.csv",index=False)
    pd.DataFrame(curves,columns="seed policy clock slot offset attempts bv dv bits margin_uj".split()).to_csv(
        OUT/"events.csv",index=False)
    pd.DataFrame(history).to_csv(OUT/"training.csv",index=False)
    run.data["parts"]={p.name:sha256(p) for p in sorted(folder.glob("*"))}
    run.finish()


def experiment():
    init()
    jobs=grid()
    inputs=windows()
    frozen=(BASE/"FREEZE.md").read_bytes()
    assert frozen==PROTOCOL.read_bytes()
    lock=(ROOT/"STAGE1.md").read_text(encoding="utf8")
    for item in inputs.values():
        for p in item["pools"].values():
            assert p["row_ids_sha256"] in lock
    assert all(s in SEEDS for s in {j["seed"] for j in jobs})
    assert all(j["sim"].seed==j["seed"]+100*int(j["exp"][1]) for j in jobs)
    raw=json.dumps(jobs,default=encode,sort_keys=True,allow_nan=False).encode()
    cfg=dict(windows=inputs,protocol=sha256(PROTOCOL),workers=BUDGET,grid_sha256=digest(raw),
             jobs_file="jobs.json.gz",shanghai_roles=dict(train=[0,1036],val=[1036,1166],final=[1555,1944]),
             train_slots=dict(E3=150,E4=100),validation=dict(slots=100,interval=10,selection="Wave2B val_score"),
             structure=STRUCT,dual_targets=[.02,.01],dual_lr=.05,ppo_epochs=6,
             default_hidden=32,projected_lr=.0025,attempt_batch_frames=30)
    sources={str(p.relative_to(ROOT).as_posix()):sha256(p) for p in [PROTOCOL,ROOT/"STAGE1.md",Path(__file__).resolve(),ROOT/"stage3/APPENDIX.md"]}
    run=open_run(OUT,"FinalPerformance",cfg,sources)
    if run is None:
        return
    assert run.data["config"]["grid_sha256"]==digest(raw)
    (OUT/"parts").mkdir(exist_ok=True)
    atomic(OUT/"jobs.json.gz",gzip.compress(raw,mtime=0))
    run.data["outputs"]["jobs.json.gz"]=dict(sha256=sha256(OUT/"jobs.json.gz"))
    for e in [1,2,3,4,6]:
        key=f"E{e}"
        if key+".csv" not in run.data["plans"]:
            run.plan(key+".csv",sum(len(j["clocks"]) for j in jobs if j["exp"]==key))
    if "events.csv" not in run.data["plans"]:
        run.plan("events.csv",len(SEEDS)*4*1000)
    if "training.csv" not in run.data["plans"]:
        run.plan("training.csv",sum(j["train_epochs"] for j in jobs))
    done=run.data.setdefault("completed",{})
    todo=[]
    for j in jobs:
        k=str(j["id"])
        if k in done:
            assert sha256(OUT/"parts"/f"{j['id']:04}.json.gz")==done[k]
        else:
            todo.append(j)
    start=time.perf_counter()
    failures=[]
    print("Starting",len(todo),"of",len(jobs),"jobs",flush=True)
    with ProcessPoolExecutor(BUDGET,initializer=init) as pool:
        futures={pool.submit(run_job,j):j for j in todo}
        for f in as_completed(futures):
            try:
                idx,h=f.result()
                done[str(idx)]=h
            except Exception:
                failure=dict(id=futures[f]["id"],error=traceback.format_exc())
                failures.append(failure)
                run.data.setdefault("failures",[]).append(failure)
                if len(failures)<=3:
                    print(failure,flush=True)
            if len(done)%20==0:
                run.flush()
                print("Completed",len(done),"/",len(jobs),"elapsed",round(time.perf_counter()-start),flush=True)
    run.flush()
    if failures:
        raise RuntimeError(f"{len(failures)} unfinished jobs; see manifest")
    assert len(done)==len(jobs)
    for p,h in sources.items():
        assert sha256(ROOT/p)==h
    assemble(run,jobs)
    verify_files(OUT)


if __name__=="__main__":
    experiment()
