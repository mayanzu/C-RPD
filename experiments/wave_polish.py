"""D5 independent feasible frontier search with analytic Jacobian polishing."""
import os
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
    os.environ[k]="1"
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import scipy
from scipy.optimize import differential_evolution,minimize
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from experiments.wave_reference import CFG,C,T,A,L,SIZES
from crpd.provenance import Run,RESULTS,sha256
from experiments.wave_windows import BLOCKS
D=RESULTS/"development/wave2a"
KEYS=["seed","cells","users","setting","cell","mode"]


def polish(job):
    old,t=job
    fixed=old["mode"]=="Fixed-10mW"
    n=len(t)
    head,est,bm,h,rs,w=[t[k].to_numpy()[:,None] for k in
                      ["task","est","margin","channel","scale","throughput_weight"]]
    budget=est-bm-CFG.startup_energy_j
    G=.01*h/CFG.noise_w
    B=CFG.bandwidth_hz*rs/np.log(2.)
    M=CFG.max_bits
    def cap(b,f,p):
        u=p*G/b
        r=B*b*np.log1p(u)
        return r,T*r*f/(f+C*r/CFG.server_hz)
    def frontier(z,plan=False):
        b,f,p=z.reshape(3,n,-1)
        b=b/b.sum(0)
        f=f/f.sum(0)
        r,limit=cap(b,f,p)
        unit=.01*p/r
        x=np.minimum(np.minimum(np.minimum(head,L),np.cbrt(budget/A)),
          np.maximum(np.sqrt(unit/(3*A)),np.cbrt(np.maximum(0.,budget-unit*limit)/A)))
        y=np.maximum(0.,np.minimum(np.minimum(limit,(budget-A*x**3)/unit),head-x))
        if plan:
            assert np.max(A*x**3+unit*y-budget)<1e-12
            assert np.max(y*(1/r+C/(CFG.server_hz*f)))<=T+1e-10
            return np.vstack([b,f,p,x/M,y/M]).ravel()
        return -np.sum(w*(x+y),axis=0)

    def constraints(z,jac=False):
        b,f,p,x,y=z.reshape(5,n,1)
        r,lim=cap(b,f,p)
        budget_rem=budget-A*(M*x)**3
        en=budget_rem*r/(.01*p*M)
        if not jac:
            return np.r_[1-b.sum(),1-f.sum(),(head/M-x-y).ravel(),(lim/M-y).ravel(),(en-y).ravel()]
        u=p*G/b
        drb=B*(np.log1p(u)-u/(1+u))
        drp=B*G/(1+u)
        k=C/CFG.server_hz
        dr=T*(f/(f+k*r))**2/M
        df=T*k*(r/(f+k*r))**2/M
        mat=np.zeros((2+3*n,5*n))
        mat[0,:n]=-1
        mat[1,n:2*n]=-1
        for block,terms in enumerate([(0,0,0,-1,-1),(dr*drb,df,dr*drp,0,-1),
                       (en/r*drb,0,en*(drp/r-1/p),-3*A*(M*x)**2*r/(.01*p),-1)]):
            ix=np.arange(n)
            for col,val in enumerate(terms):
                mat[2+block*n+ix,col*n+ix]=np.asarray(val).reshape(-1)
        return mat

    initial=np.array(json.loads(old["ref_plan"]))[:3*n]
    bounds=[(1e-7,1.)]*(2*n)+[(1.,1. if fixed else 4.)]*n
    de=differential_evolution(frontier,bounds,seed=old["seed"],maxiter=140,popsize=10,
            vectorized=True,updating="deferred",polish=False,x0=initial,tol=1e-10)
    gradient=np.r_[np.zeros(3*n),-w.ravel(),-w.ravel()]
    best=old["ref_weighted_bits"]
    plan=old["ref_plan"]
    successful=0
    for start in (initial,de.x,np.r_[np.full(2*n,1/n),np.full(n,1.)]):
        z=frontier(start,True)
        res=minimize(lambda x:gradient@x,z,jac=lambda x:gradient,method="SLSQP",
                     constraints=[dict(type="ineq",fun=constraints,jac=lambda v:constraints(v,True))],
                     bounds=bounds+[(0.,L/M)]*n+[(0.,1.)]*n,options=dict(ftol=1e-10,maxiter=750))
        successful+=int(res.success)
        for v in [start,res.x[:3*n]]:
            candidate=frontier(v,True)
            score=-gradient@candidate*M
            if score>best:
                best=score
                plan=json.dumps(candidate.tolist())
    assert old["weighted_bits"]<=best+1e-4 and best<=old["relaxed_upper"]+.0001
    return {**old,"polished_success":successful,"de_score":-de.fun,"best":best,
            "gain_over_initial":best-old["ref_weighted_bits"],"best_plan":plan}


def main():
    folder=D/"D5_refine"
    seeds=list(range(BLOCKS["D5"],BLOCKS["D5"]+10))
    run=Run(folder,"D5_refine",seeds,dict(parent_sha256={k:sha256(D/"D5"/k) for k in
        ("manifest.json","tiers.csv","coupled.csv")},scipy=scipy.__version__,maxiter_de=140,
        population_multiplier=10,tol=1e-10,slsqp_starts=3,slsqp_ftol=1e-10))
    run.data["config"]["physical"]=CFG
    a=pd.read_csv(D/"D5/coupled.csv",float_precision="round_trip")
    t=pd.read_csv(D/"D5/tiers.csv",float_precision="round_trip")
    groups=t.groupby(KEYS)
    jobs=[(r,groups.get_group(tuple(r[k] for k in KEYS))) for r in a.to_dict("records")]
    run.plan("polish.csv",len(jobs))
    run.plan("paired.csv",len(seeds)*len(SIZES)*2)
    with ProcessPoolExecutor(5) as pool:
        results=list(pool.map(polish,jobs,chunksize=3))
    f=pd.DataFrame(results)
    f.to_csv(folder/"polish.csv",index=False)
    g=f.groupby(KEYS[:4]+["mode"])[["weighted_bits","bits","dev_uj","best","relaxed_upper"]].sum()
    opt=g.xs("Opt",level="mode")
    baseline=g.xs("Fixed-10mW",level="mode")
    m=(opt-baseline).add_prefix("delta_")
    for label,x in [("opt",opt),("fixed",baseline)]:
        m[label+"_gap_pct"]=100*(1-x.weighted_bits/x.best)
        m[label+"_upper_gap_pct"]=100*(1-x.weighted_bits/x.relaxed_upper)
    m["delta_bits_pct"]=100*(opt.bits/baseline.bits-1)
    m.to_csv(folder/"paired.csv")
    run.finish()


if __name__=="__main__":
    main()
