"""One-shot E5 performance and single-process timing, sharing the saved scale-up actors."""
import os,sys,subprocess,json,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from experiments.wave_graph import init,torch,np,pd
from experiments import run_suite as r
from crpd.provenance import Run,RESULTS,sha256,source_hashes,input_hashes
from dataclasses import replace
from crpd import timing
from experiments.wave_windows import windows
from experiments.verify_results import verify_files

BASE=RESULTS/"final"
OUT=BASE/"E5"
SEEDS=list(range(2100000,2100010))
OPT,PRIOR,MLP,FULL="C-RPD-Opt","C-RPD-FastPrior","C-RPD-MLP","GNN-Full"
PHYS,CHAN,ACI=r.PhysicalConfig(),r.ChannelConfig(),r.ACIConfig()
SCALES=r.E5_SCALES
WARM,SAMPLES=100,1000
POLICIES=(OPT,PRIOR,MLP,FULL)
PROTOCOL=ROOT/"stage3/FREEZE.md"

def cases():
    return [dict(seed=s,cells=c,users=u,policy=p,superframe_interval=sf)
            for i,s in enumerate(SEEDS) for c,u in SCALES
            for p in (POLICIES[i%4:]+POLICIES[:i%4])
            for sf in ((1,5,10) if u==1000 and p in (MLP,FULL) else (1,))]

def sim(case,slots):
    return r.SimConfig(cells=case["cells"],users=case["users"],slots=slots,seed=550+case["seed"])

def network(p,s):
    return r.CRPDGNNController(PHYS,ACI,90,structure="mlp" if p==MLP else "full",
              fast_prior=True,reuse_overlap=.2,seed=500+s)

def fit(p,s):
    ctrl=network(p,s)
    def env(ep):
        return r.MultiCellWPTMECEnv(PHYS,CHAN,r.SimConfig(slots=50,seed=100000+1000*s+ep))
    r._train_with_viol_stats(ctrl,env,20,aci_cfg=ACI,val_users=90)
    return ctrl.policy.state_dict()

def replay(case,ctrl,clock):
    p=case["policy"]
    cfg=sim(case,WARM+SAMPLES if clock else 100)
    if ctrl is None:
        ctrl=(r.CRPDOptController(PHYS,ACI,cfg.users) if p==OPT else
              r.CRPDGNNController(PHYS,ACI,cfg.users,fast_prior=True,zero_residual=True,seed=cfg.seed))
    if p in (MLP,FULL):
        ctrl.aci=r.DualChannelACI(cfg.users,ACI)
        ctrl.superframe_interval=case["superframe_interval"]
        ctrl.reset_superframe()
    env=r.MultiCellWPTMECEnv(PHYS,CHAN,cfg)
    obs=env.reset()
    frames=[]
    payload=0
    for t in range(cfg.slots):
        start=time.perf_counter_ns()
        dec=ctrl.act(obs)
        stop=time.perf_counter_ns()
        obs,fb,done=env.step(dec)
        mid=time.perf_counter_ns()
        ctrl.observe_feedback(fb)
        elapsed=(stop-start+time.perf_counter_ns()-mid)*1e-6
        if clock and t>=WARM:
            f=timing.frame(ctrl,elapsed)
            f["mlp_forward_ms"]=0.
            if p==MLP:
                f["mlp_forward_ms"],f["gat_forward_ms"]=f["gat_forward_ms"],0.
            assert f["barrier_ms"]<=elapsed+1e-5
            frames.append(dict(**case,slot=t,**f))
        if not clock and p==FULL and ctrl.last_backhaul_bytes>0:
            payload+=sum(len(d.user_ids) for d in dec)*4*(8+cfg.cells+4)
    assert done
    m=env.metrics()
    assert m["conservation_err_pct"]<1e-7 and m["actual_tx_steps"]==m["rate_labels"]
    if clock:
        return pd.DataFrame(frames)
    return pd.DataFrame([dict(**case,exp="E5",**m,sim_seed=cfg.seed,slots=cfg.slots,
             delivered_bits=env.total_completed_bits,arrived_bits=env.total_arrived_bits,
             net_j_slot=(env.total_completed_bits/6000-env.total_bs_active_j-env.total_bs_precharge_j)/cfg.slots,
             bv_count=env.battery_violations,dv_count=env.deadline_violations,
             bytes_slot=payload/cfg.slots)])

def open_run(folder,tag,config,sources):
    if (folder/"manifest.json").exists():
        run=Run.__new__(Run)
        run.folder=folder
        run.path=folder/"manifest.json"
        run.data=json.loads(run.path.read_text(encoding="utf8"))
        assert run.data["tag"]==tag and run.data["seeds"]==SEEDS
        assert source_hashes()==run.data["source_sha256"] and input_hashes()==run.data["input_sha256"]
        assert run.data["extra_sources"]==sources
        if run.data["status"]=="complete":
            verify_files(folder)
            return None
        run.data.setdefault("restarts",[]).append(dict(utc=time.time(),pid=os.getpid()))
    else:
        run=Run(folder,tag,SEEDS,config)
        run.data["extra_sources"]=sources
    run.flush()
    return run

def part(run,key,create,model=False):
    path=run.folder/"parts"/key
    known=run.data.setdefault("parts",{})
    if key in known:
        assert sha256(path)==known[key],key
    else:
        obj=create()
        tmp=path.with_suffix(".tmp")
        if model:
            torch.save(obj,tmp)
        else:
            obj.to_csv(tmp,index=False,compression="gzip")
        tmp.replace(path)
        known[key]=sha256(path)
        run.flush()
    if model:
        return torch.load(path,weights_only=True)
    return pd.read_csv(path,float_precision="round_trip")

def main():
    init()
    assert torch.get_num_threads()==torch.get_num_interop_threads()==1
    cfg=dict(protocol=sha256(PROTOCOL),scales=SCALES,policies=POLICIES,windows=windows(),
         cases=cases(),warmup=WARM,measured=SAMPLES,performance_slots=100,
         training=dict(init=[500+s for s in SEEDS],seeds={s:[100000+1000*s+i for i in range(20)] for s in SEEDS},
                       cells=9,users=90,slots=50,hidden=32,lr=.0025,fast_prior=True,epochs=20),
         simulations=[sim(c,100) for c in cases()],clock=[sim(c,WARM+SAMPLES) for c in cases()])
    run=open_run(OUT,"FinalE5",cfg,{"stage3/FREEZE.md":sha256(PROTOCOL)})
    if run is None:
        return
    run.data["runtime"]["parent_pid"]=os.getppid()
    (OUT/"parts").mkdir(exist_ok=True)
    jobs=cases()
    for file,n in [("e5_results.csv",len(SEEDS)*len(SCALES)*4),("e5_superframe.csv",len(SEEDS)*6),
                  ("e5_timing_frames.csv",len(jobs)*SAMPLES),("e5_timing_summary.csv",len(jobs)),
                  ("forward.csv",len(jobs))]:
        if file not in run.data["plans"]:
            extra=dict(cases=jobs,warmup=WARM,samples=SAMPLES,budget_ms=10,
                       simulation_seeds=[550+s for s in SEEDS]) if file=="e5_timing_frames.csv" else {}
            run.plan(file,n,**extra)
    perf,frames=[],[]
    start=time.perf_counter()
    for s in SEEDS:
        nets={}
        for p in (MLP,FULL):
            nets[p]=network(p,s)
            weights=part(run,f"{s}-{p}.pt",lambda:fit(p,s),True)
            nets[p].policy.load_state_dict(weights)
        for i,c in enumerate(jobs):
            if c["seed"]!=s:
                continue
            net=nets.get(c["policy"])
            perf.append(part(run,f"performance-{i:03}.csv.gz",lambda:replay(c,net,False)))
            frames.append(part(run,f"timing-{i:03}.csv.gz",lambda:replay(c,net,True)))
            print(f"E5 {i+1}/{len(jobs)} {s} {c['users']} {c['policy']} {time.perf_counter()-start:.1f}s",flush=True)
    df=pd.concat(perf,ignore_index=True)
    df[df.superframe_interval==1].to_csv(OUT/"e5_results.csv",index=False)
    df[(df.users==1000)&df.policy.isin([MLP,FULL])].to_csv(OUT/"e5_superframe.csv",index=False)
    f=pd.concat(frames,ignore_index=True)
    f.to_csv(OUT/"e5_timing_frames.csv",index=False)
    timing.summarize(f,10.).to_csv(OUT/"e5_timing_summary.csv",index=False)
    g=f.groupby(timing.GROUP).mlp_forward_ms
    g.agg(mlp_forward_mean_ms="mean",mlp_forward_p95_ms=lambda x:x.quantile(.95),
          mlp_forward_p99_ms=lambda x:x.quantile(.99),mlp_forward_timeout_pct=lambda x:100*(x>10).mean()
          ).reset_index().to_csv(OUT/"forward.csv",index=False)
    run.finish()
    verify_files(OUT)

if __name__=="__main__":
    if "--child" in sys.argv:
        main()
    else:
        BASE.mkdir(exist_ok=True)
        if not (BASE/"FREEZE.md").exists():
            (BASE/"FREEZE.md").write_bytes(PROTOCOL.read_bytes())
        assert sha256(BASE/"FREEZE.md")==sha256(PROTOCOL)
        subprocess.run([sys.executable,"-B",__file__,"--child"],check=True)
