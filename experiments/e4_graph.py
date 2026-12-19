"""Matched E4 graph ablation. Use a new output directory for each run."""
from pathlib import Path
import argparse, json, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_suite as r
from crpd.solver import uplink_rate
from crpd.provenance import scenario


def check(obs, actions, cfg, counts):
    for o,a in zip(obs,actions):
        if not len(a.user_ids):
            continue
        idx=[int(np.flatnonzero(o.queued_user_ids==u)[0]) for u in a.user_ids]
        x,y,f,w,F,p=(np.asarray(t,dtype=float) for t in (
            a.local_bits,a.remote_bits,a.frequency_hz,a.bandwidth_hz,a.server_hz,a.tx_power_w))
        rate=(1-a.used_rate_eps)*uplink_rate(w,p,o.observed_channel[idx],cfg.noise_w,
                                              bandwidth_total_hz=cfg.bandwidth_hz)
        ul=np.divide(y,rate,out=np.zeros_like(y),where=rate>0)
        local=np.divide(cfg.cycles_per_bit*x,f,out=np.zeros_like(x),where=f>0)
        deadline=np.maximum(local,ul+cfg.cycles_per_bit*y/F)
        debit=cfg.startup_energy_j+cfg.capacitance*cfg.cycles_per_bit*x*f*f+p*ul
        available=o.observed_battery_j[idx]-a.used_battery_margins_j
        assert np.all(np.isfinite(debit+deadline))
        assert np.all((p>=cfg.tx_power_min_w)&(p<=cfg.tx_power_max_w))
        assert np.all((x>=0)&(y>=0)&(x+y<=o.head_task_bits[idx]+1e-7))
        assert np.all((y==0)|(rate>0)) and np.all((x==0)|(f>0))
        assert np.all(f<=cfg.device_hz+1e-5)
        assert w.sum()<=cfg.bandwidth_hz+1e-6 and F.sum()<=cfg.server_hz+1e-4
        counts['actions']+=len(x)
        counts['late']+=int(np.sum(deadline>cfg.deadline_s+1e-9))
        counts['over']+=int(np.sum(debit>available+1e-12))
        counts['max_ms']=max(counts['max_ms'],float(deadline.max()*1e3))

def job(j,identity,out):
    torch.set_num_threads(1)
    mode='self' if identity else 'full'
    saved=r.CRPDGNNController
    stats={k:dict(actions=0,late=0,over=0,max_ms=0.) for k in ['train','eval']}
    class Instrumented(saved):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            if identity:
                self.policy.register_forward_pre_hook(
                    lambda m,args:(args[0],torch.eye(len(args[0]),device=args[1].device,dtype=args[1].dtype)))
        def act(self,observations,*,deterministic=True):
            a=super().act(observations,deterministic=deterministic)
            check(observations,a,self.cfg,stats['eval' if deterministic else 'train'])
            return a
    r.CRPDGNNController=Instrumented
    try:
        case = scenario(4, j)
        z=r.evaluate_policy('C-RPD-GNN-Fast', **case, train_episodes=60,train_slots=300,
            fair_chassis=True,record_curve=True)
    finally:
        r.CRPDGNNController=saved
    # Instrumented execution is not a latency benchmark.
    metrics=['work_pct','battery_viol_pct','deadline_viol_pct','scheduled_steps','actual_tx_steps',
             'eta_tot_kbit_per_j','eta_act_kbit_per_j','bs_active_j','bs_precharge_j','device_energy_mj']
    row=dict(seed=j,graph=mode,**{k:z[k] for k in metrics},
             **{f'{k}_{a}':v for k,x in stats.items() for a,v in x.items()})
    if out:
        (out/f'{mode}{j}.json').write_text(json.dumps(z,default=float))
    return row

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=None)
    ap.add_argument('--workers',type=int,default=5)
    ap.add_argument('--detail',type=Path)
    from crpd.provenance import auxiliary
    args, seeds, manifest, filename = auxiliary(ap, __file__, csv_path=False)
    manifest.plan(filename, len(seeds) * 2, train_episodes=60, train_slots=300, identity=[False, True])
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        fs=[pool.submit(job,j,mode,args.detail) for mode in [False,True] for j in seeds]
        for f in as_completed(fs):
            row=f.result()
            print(row,flush=True)
            rows.append(row)
    args.out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).sort_values(['graph','seed']).to_csv(args.out/'e4_graph.csv',index=False)
    manifest.finish()
