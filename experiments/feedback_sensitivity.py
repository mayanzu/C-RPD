"""Closed-loop perturbations for divisible service. All controllers get only post-slot feedback."""
from pathlib import Path
import argparse, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments import run_suite as r
from crpd.solver import uplink_rate

class SegmentedEnv(r.MultiCellWPTMECEnv):
    """Constant gain per slot. Integrate through radio starts and completions."""
    def _upload_rates(self, decisions):
        cfg=self.phys_cfg
        assert self.sim_cfg.workload_mode=='bit_divisible'
        data=[]
        for c,d in enumerate(decisions):
            start=np.clip(d.precharge_s,0,.25*cfg.precharge_max_s) if self.wpt_targets[c]>=0 else 0.
            for j,u in enumerate(d.user_ids):
                e=self.battery[u]-cfg.static_power_w*cfg.deadline_s
                y=d.remote_bits[j]
                if e<=0 or y<=1e-9:
                    continue
                local=cfg.capacitance*cfg.cycles_per_bit*d.local_bits[j]*d.frequency_hz[j]**2
                edge=cfg.cycles_per_bit*y/d.server_hz[j]
                data.append((u,c,start,y,d.bandwidth_hz[j],d.tx_power_w[j],local,edge,e))
        if not data:
            return {}
        uid,c,start,y,w,p,local,edge,e=np.array(data).T
        uid,c=uid.astype(int),c.astype(int)
        cross=self.h_ul_true[uid,:][:,c].T*(c[:,None]!=c[None,:])
        nu=self.sim_cfg.reuse_overlap if self.sim_cfg.cochannel_interference else 0.
        gain=self.h_ul_true[uid,c]
        # q = transmitted fraction. At elapsed upload time t, energy is
        # p*t + q*local and completion time including edge work is t + q*edge.
        q=np.zeros(len(data))
        elapsed=q.copy()
        done=np.zeros(len(data),dtype=bool)
        time=start.min()
        for _ in range(2*len(data)+1):
            if done.all():
                break
            later=(start>time)&~done
            active=~later&~done
            next_start=np.min(start[later],initial=np.inf)
            if not active.any():
                time=next_start
                continue
            interference=nu*(cross@(p*w*active/cfg.bandwidth_hz))
            rate=uplink_rate(w,p,gain/(1+interference/cfg.noise_w),cfg.noise_w,
                             bandwidth_total_hz=cfg.bandwidth_hz)
            assert (rate[active]>=1).all()
            dq=rate/y
            limit=np.minimum.reduce([(1-q)/dq,(e-p*elapsed-local*q)/(p+local*dq),
                                     (cfg.frame_s-start-elapsed-edge*q)/(1+edge*dq)])
            ds=max(0.,limit[active].min())
            dt=min(ds,next_start-time)
            q[active]+=dt*dq[active]
            elapsed[active]+=dt
            if ds<=next_start-time:
                done |= active & (limit<=ds+1e-16)
                time+=dt
            else:
                time=next_start
        assert done.all() and np.all(elapsed>0)
        avg=q*y/elapsed
        # The ordinary environment's proportional clamp must reproduce the event trace.
        actual=np.minimum.reduce([np.ones_like(q),e/(local+p*y/avg),(cfg.frame_s-start)/(y/avg+edge)])
        np.testing.assert_allclose(actual,q,atol=1e-10,rtol=1e-9)
        return dict(zip(uid,avg))

def update_feedback(fb, attempted, impute):
    # Zero-lag experiments only. A failed start has no measured residual.
    rate=fb['rate_overestimates']
    missing=np.isnan(rate)&attempted
    if impute:
        rate=rate.copy()
        rate[missing]=1.
        fb['rate_overestimates']=rate
    return missing

def run(args):
    suite,name,j,mode=args
    torch.set_num_threads(1)
    cfg=r.PhysicalConfig(static_power_w=.002)
    sim=(r.SimConfig(slots=1000,arrival_rate=.025,drift_mode='step',rate_error_bound=.15,seed=200+j)
         if suite==2 else r.SimConfig(slots=300,arrival_source='shanghai_csv',topology_source='shanghai_csv',
             drift_mode='step',rate_error_bound=.15,reuse_overlap=.65,trace_split='test',seed=400+j))
    chan=r.ChannelConfig(model='3gpp_inf_sl' if suite==2 else '3gpp_inf_dl')
    aci=(r.ACIConfig(gamma_battery=.01,gamma_rate=.01,single_gamma=True)
         if name=='SingleACI-0.01' else r.ACIConfig())
    ctrl=(r.CRPDGNNController(cfg,aci,sim.users,fast_prior=True,zero_residual=True,
            reuse_overlap=sim.reuse_overlap,seed=sim.seed) if name=='C-RPD-FastPrior'
          else r.CRPDOptController(cfg,aci,sim.users))
    env=(SegmentedEnv if mode=='segmented' else r.MultiCellWPTMECEnv)(cfg,chan,sim)
    obs=env.reset()
    missing=joint=missed=both=0
    for _ in range(sim.slots):
        a=ctrl.act(obs)
        uplink=np.array([y>1e-9 for d in a for x,y in zip(d.local_bits,d.remote_bits)
                         if x+y>1e-9],dtype=bool)
        obs,fb,done=env.step(a)
        assert len(uplink)==len(fb['rate_overestimates'])
        if len(uplink):
            rm=fb['rate_overestimates']>fb['used_rate_eps']+1e-12
            bm=fb['battery_residuals_j']>fb['used_battery_margins_j']+1e-12
            missed+=int(sum(rm))
            both+=int(sum(rm&bm))
        failed=update_feedback(fb,uplink,mode=='impute')
        missing+=int(sum(failed))
        joint+=int(sum(fb['step_user_violations']))
        ctrl.observe_feedback(fb)
    m=env.metrics()
    assert missing==m['censored_offload_steps']
    assert m['actual_tx_steps']==m['rate_labels']
    return dict(suite=suite,policy=name,seed=j,mode=mode,
                **{k:m[k] for k in ['work_pct','battery_viol_pct','deadline_viol_pct',
                    'scheduled_steps','offload_steps','actual_tx_steps','frame_clamps']},
                no_start=missing,rate_miss=missed,miss_intersection=both,
                either_violation=joint,either_pct=100*joint/max(1,m['scheduled_steps']))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    jobs=[(s,n,j,m) for s in (2,4) for n in ['C-RPD-Opt','SingleACI-0.01' if s==2 else 'C-RPD-FastPrior']
          for m in ['original','impute','segmented'] for j in range(10)]
    with ProcessPoolExecutor(args.workers) as pool:
        results=[]
        for i,row in enumerate(pool.map(run,jobs)):
            results.append(row)
            if i%10==9:
                print(i+1,row,flush=True)
    out=pd.DataFrame(results)
    args.out.mkdir(parents=True,exist_ok=True)
    out.to_csv(args.out/'feedback_sensitivity.csv',index=False)

