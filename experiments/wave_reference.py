"""D5. Compare fixed-plan scalar optimality, coupled scheduling and power."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import json
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize_scalar, minimize, brentq
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from crpd import PhysicalConfig,ChannelConfig,SimConfig,MultiCellWPTMECEnv,ACIConfig,CRPDOptController
from crpd.controllers import _compute_thru_weights
from crpd.solver import solve_cell_coupled
from crpd.provenance import Run,sha256,RESULTS
from experiments.wave_windows import BLOCKS,windows

CFG=PhysicalConfig(battery_initial_min_j=15e-6)
SIZES=((1,4),(2,4),(2,6),(2,8))
C=CFG.cycles_per_bit
T=CFG.deadline_s
A=CFG.capacitance*C**3/T**2
L=CFG.device_hz*T/C


def scalar(task,budget,w,band,cpu,p,channel,rs,x,y):
    # Independent primal check. For a local allocation u the largest possible
    # remote volume is the minimum of remaining task, time and energy bounds.
    r=rs*band*np.log1p(channel*p*CFG.bandwidth_hz/(CFG.noise_w*band))/np.log(2.)
    assert r>=1
    b=p/r
    cap=T/(1/r+C/cpu)
    xmax=min(L,task,(budget/A)**(1/3))
    def served(u):
        return min(task,u+cap,u+(budget-A*u**3)/b)
    res=minimize_scalar(lambda u:-served(u),method="bounded",bounds=(0,xmax),options={"xatol":1e-11})
    assert res.success
    u=max([0.,xmax,res.x],key=served)
    q=served(u)
    qprod=x+y
    assert qprod<=task+1e-6 and x<=L+1e-6 and y<=cap+1e-6 and A*x**3+b*y<=budget+1e-12
    # Compare energy on exactly the production workload (avoid a different
    # feasible set from roundoff at the peak of the admission frontier).
    def residual(z):
        return A*z**3+b*(qprod-z)-budget
    def cost(z):
        rem=qprod-z
        return 1e6*(w*(A*z**3+b*rem)+CFG.edge_j_per_bit*rem+
                    CFG.bs_power_w*max(rem/r-CFG.charge_window_s,0.))
    lo=max(0.,qprod-cap)
    hi=min(qprod,L)
    if residual(x)>0 and residual(x)<1e-12:
        # Search from a minimum of the convex device cost when necessary.
        pivot=np.clip(np.sqrt(b/(3*A)),lo,hi)
    else:
        pivot=np.clip(x,lo,hi)
    if residual(pivot)>0:
        assert residual(pivot)<1e-12
        lo=hi=pivot
    else:
        if residual(lo)>0:
            lo=brentq(residual,lo,pivot,xtol=1e-12)
        if residual(hi)>0:
            hi=brentq(residual,pivot,hi,xtol=1e-12)
    candidates=[lo,hi,x]
    mid=np.clip(qprod-r*CFG.charge_window_s,lo,hi)
    for l,h in [(lo,mid),(mid,hi)]:
        candidates.extend([l,h])
        if h-l>1e-10:
            sol=minimize_scalar(cost,method="bounded",bounds=(l,h),options={"xatol":1e-11})
            assert sol.success
            candidates.append(sol.x)
    minimum=min(map(cost,candidates))
    return dict(q_numeric=q,q_prod=qprod,admit_abs_bits=abs(q-qprod),
                cost_prod_uj=cost(x),cost_ref_uj=minimum,secondary_gap_uj=cost(x)-minimum,
                secondary_gap_pct=100*(cost(x)-minimum)/max(minimum,1e-10))


def reference(task,budget,h,rs,tw,al,fix):
    # Variables are fractions of cell bandwidth, CPU, 10 mW, and 6 kbit.
    # Multistart smooth constrained NLP. Every candidate is independently
    # repaired onto the simplex and scored using feasible per-user volumes.
    n=len(task)
    maxbits=CFG.max_bits
    def rate(b,p):
        return rs*CFG.bandwidth_hz*b*np.log2(1+h*.01*p/(CFG.noise_w*b))
    def volumes(b,f,p):
        r=rate(b,p)
        unit=.01*p/r
        limit=T/(1/r+C/(CFG.server_hz*f))
        # Independent maximization by simultaneous ternary searches.
        left=np.zeros(n)
        right=np.minimum(np.minimum(task,L),np.cbrt(budget/A))
        def total(x):
            return x+np.minimum(limit,(budget-A*x**3)/unit)
        for _ in range(85):
            a=(2*left+right)/3
            z=(left+2*right)/3
            pick=total(a)<total(z)
            left=np.where(pick,a,left)
            right=np.where(pick,right,z)
        x=left
        y=np.maximum(0.,np.minimum(task,total(x))-x)
        return x,y
    def feasible(z):
        b,f,p,x,y=z.reshape(5,n)
        x=x*maxbits
        y=y*maxbits
        r=rate(b,p)
        return np.r_[1-b.sum(),1-f.sum(),(task-x-y)/maxbits,
                     1-(y/r+C*y/(CFG.server_hz*f))/T,1-(A*x**3+.01*p*y/r)/budget]
    def objective(z):
        return -tw@(z[-2*n:-n]+z[-n:])
    best=-1.
    successes=0
    trials=[(al.bandwidth_hz/CFG.bandwidth_hz,al.server_hz/CFG.server_hz,al.tx_power_w/.01)]
    for base,pwr in [(np.ones(n),1.),(task,4.),(tw,2.5)]:
        trials.append((base/base.sum(),base/base.sum(),np.full(n,1. if fix else pwr)))
    def evaluate(b,f,p):
        nonlocal best,solution
        b=np.maximum(b,1e-6)
        f=np.maximum(f,1e-6)
        b=b/b.sum()
        f=f/f.sum()
        p=np.clip(p,1.,1. if fix else 4.)
        x,y=volumes(b,f,p)
        z=np.r_[b,f,p,x/maxbits,y/maxbits]
        assert feasible(z).min()>-1e-8 and min(z)>=0.
        val=-objective(z)*maxbits
        if val>best:
            best=val
            solution=z.tolist()
        return z
    solution=[]
    for b,f,p in trials:
        z=evaluate(b,f,p)
        res=minimize(objective,z,method="SLSQP",
           bounds=[(1e-6,1.)]*(2*n)+[(1.,1. if fix else 4.)]*n+[(0.,L/maxbits)]*n+[(0.,1.)]*n,
           constraints=[dict(type="ineq",fun=feasible)],options=dict(ftol=1e-11,maxiter=500))
        if np.isfinite(res.x).all():
            evaluate(*res.x.reshape(5,n)[:3])
        successes+=int(res.success)
    # Relax both shared budgets, bound the energy/bit by the 10 mW value
    # and the time limit by the largest permitted power.
    ones=np.ones(n)
    upper_cap=T/(1/rate(ones,ones if fix else 4*ones)+C/CFG.server_hz)
    lower_unit=.01/rate(ones,ones)
    u=np.minimum(np.minimum(L,np.cbrt(budget/A)),np.maximum(np.sqrt(lower_unit/(3*A)),
                   np.cbrt(np.maximum(0.,budget-upper_cap*lower_unit)/A)))
    upper=tw@np.minimum(task,u+np.minimum(upper_cap,np.maximum(0.,budget-A*u**3)/lower_unit))
    assert best<=upper+1e-4
    return best,upper,successes,json.dumps(solution)


def trial(job):
    seed,cells,users=job
    sim=SimConfig(seed=seed+100,cells=cells,users=users,slots=1,arrival_rate=1.)
    env=MultiCellWPTMECEnv(CFG,ChannelConfig(),sim)
    obs=env.reset()
    ctrl=CRPDOptController(CFG,ACIConfig(),users)
    items=[]
    measures=[]
    for o in obs:
        ids=o.queued_user_ids
        assert 2<=len(ids)<=4
        bm,rs=ctrl.aci.get_margins(ids)
        task=o.head_task_bits
        est=o.observed_battery_j
        budget=est-bm-CFG.startup_energy_j
        assert np.all(budget>0)
        tw=_compute_thru_weights(o,np.arange(len(ids)),CFG)
        ew=np.maximum(0,ctrl.theta_j-(est-bm))/ctrl.v_j
        for setting,factor in [("native",1.),("attenuated",.001)]:
            h=o.observed_channel*factor
            for fixed in (True,False):
                meta=dict(seed=seed,cells=cells,users=users,cell=o.cell_id,setting=setting,
                          mode="Fixed-10mW" if fixed else "Opt")
                al=solve_cell_coupled(CFG,task,est,np.full(len(ids),.01),h,margin_j=bm,weights=ew,
                                      throughput_weights=tw,rate_scale=rs,optimize_tx_power=not fixed)
                if fixed:
                    assert np.all(al.tx_power_w==.01)
                dev=0.
                for i,uid in enumerate(ids):
                    band,cpu,p=al.bandwidth_hz[i],al.server_hz[i],al.tx_power_w[i]
                    x,y=al.local_bits[i],al.remote_bits[i]
                    info=scalar(task[i],budget[i],ew[i],band,cpu,p,h[i],rs[i],x,y)
                    dev+=A*x**3+p*y/(rs[i]*band*np.log2(1+h[i]*p*CFG.bandwidth_hz/(CFG.noise_w*band)))+CFG.startup_energy_j
                    items.append(dict(**meta,user=uid,task=task[i],est=est[i],margin=bm[i],channel=h[i],scale=rs[i],
                        energy_weight=ew[i],throughput_weight=tw[i],bw=band,cpu=cpu,p=p,x=x,y=y,**info))
                best,upper,ok,solution=reference(task,budget,h,rs,tw,al,fixed)
                prod=tw@al.admitted_bits
                assert prod<=best+1e-4
                measures.append(dict(**meta,weighted_bits=prod,bits=al.admitted_bits.sum(),dev_uj=dev*1e6,
                    ref_weighted_bits=best,relaxed_upper=upper,gap_pct=100*(best-prod)/best,
                    upper_gap_pct=100*(upper-prod)/upper,converged_starts=ok,ref_plan=solution))
    return items,measures


def main():
    seeds=list(range(BLOCKS["D5"],BLOCKS["D5"]+10))
    folder=RESULTS/"development/wave2a/D5"
    run=Run(folder,"D5",seeds,dict(windows=windows(),protocol_sha256=sha256(ROOT/"STAGE1.md"),
        scipy=scipy.__version__,sizes=SIZES,simulations=[SimConfig(seed=s+100,cells=c,users=u,slots=1,arrival_rate=1.)
        for s in seeds for c,u in SIZES],attenuation=[1.,.001],starts=4,ftol=1e-11,
        reference_order="arrays of bandwidth fraction, CPU fraction, power/10mW, local/6000, remote/6000; ascending user ID"))
    run.data["config"]["physical"]=CFG
    run.plan("tiers.csv",len(seeds)*sum(u for c,u in SIZES)*4)
    run.plan("coupled.csv",len(seeds)*sum(c for c,u in SIZES)*4)
    run.plan("power.csv",len(seeds)*len(SIZES)*2)
    items=[]
    measures=[]
    with ProcessPoolExecutor(5) as pool:
        for i,(it,me) in enumerate(pool.map(trial,[(s,c,u) for s in seeds for c,u in SIZES])):
            items.extend(it)
            measures.extend(me)
            if i%5==4:
                print(i+1,flush=True)
    t=pd.DataFrame(items)
    t.to_csv(folder/"tiers.csv",index=False)
    f=pd.DataFrame(measures)
    f.to_csv(folder/"coupled.csv",index=False)
    keys=["seed","cells","users","setting"]
    data=f.groupby(keys+["mode"])[["weighted_bits","bits","dev_uj","ref_weighted_bits","relaxed_upper"]].sum()
    fixed=data.xs("Fixed-10mW",level="mode")
    opt=data.xs("Opt",level="mode")
    power=(opt-fixed).add_prefix("delta_")
    power["opt_gap_pct"]=100*(1-opt.weighted_bits/opt.ref_weighted_bits)
    power["fixed_gap_pct"]=100*(1-fixed.weighted_bits/fixed.ref_weighted_bits)
    power["bound_pct"]=100*(1-opt.weighted_bits/opt.relaxed_upper)
    power["delta_bits_pct"]=100*(opt.bits/fixed.bits-1)
    power.to_csv(folder/"power.csv")
    run.finish()


if __name__=="__main__":
    main()
