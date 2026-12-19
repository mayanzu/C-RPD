"""Recreate the finite-horizon objective, contrasts and physical count bounds."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

def derive(folder):
    def read(f):
        return pd.read_csv(folder/(f+'.csv'))
    def sel(f,**conditions):
        for k,v in conditions.items():
            f=f[f[k]==v]
        return f.sort_values('seed')
    def block(f,**conditions):
        z=sel(f,**conditions)
        assert list(z.seed)==list(range(10)),conditions
        return z.set_index('seed')
    def psi(z,H):
        E=z.bs_active_j+z.bs_precharge_j
        kb=z.eta_tot_kbit_per_j*(E+.001*z.device_energy_mj)
        np.testing.assert_allclose(kb,z.eta_act_kbit_per_j*z.bs_active_j,atol=1e-8,rtol=0)
        return (kb/6-E)/H
    def add(label,a,b):
        for k in ['work_pct','battery_viol_pct','deadline_viol_pct','net_j_slot','either_pct']:
            if k not in a.columns or k not in b.columns:
                continue
            x=(a[k]-b[k]).to_numpy()
            assert len(x)==10 and np.isfinite(x).all()
            l,h=np.percentile(x[idx].mean(1),[2.5,97.5])
            rows.append(dict(comparison=label,metric=k,mean=x.mean(),low=l,high=h,
                             positive=int((x>0).sum())))
    idx=np.random.default_rng(42).integers(0,10,(5000,10))
    rows=[]; detail=[]
    opt='C-RPD-Opt'
    fast='C-RPD-GNN-Fast'
    p='C-RPD-FastPrior'
    n='C-RPD-NoPrecharge'
    e2=pd.concat([sel(read('e2_results'),drift_mode='step'),read('e2_single_gamma')],ignore_index=True)
    e4=read('e4_results')
    e6=read('e6_results')
    e6['policy']=e6.ablation
    L=sel(read('long_horizon_precharge'),arrival_rate=.08)
    for suite,z,H,A,B in [
        ('E2',e2,1000,opt,['SingleACI-0.01','SingleACI-0.05','SingleACI-0.15','EmpBernstein-Exp']),
        ('E4',e4,300,fast,[p,'MAPPO-GAT-Safe',opt]),
        ('E6',e6,400,opt,['single_gamma_0.01','single_gamma_0.05','single_gamma_0.15',n]),
        ('Long',L,2500,opt,[n])]:
        z['net_j_slot']=psi(z,H)
        z['both']=(z.battery_viol_pct<=2)&(z.deadline_viol_pct<=1)
        for b in B:
            add(suite+'_'+b,block(z,policy=A),block(z,policy=b))
        part=z[['policy','seed','net_j_slot','both','work_pct','battery_viol_pct','deadline_viol_pct']].copy()
        part.insert(0,'suite',suite)
        detail.append(part)
    pd.concat(detail,ignore_index=True).to_csv(folder/'net_utility.csv',index=False)
    key=['work_pct','battery_viol_pct','deadline_viol_pct','scheduled_steps','actual_tx_steps']
    f=read('feedback_sensitivity')
    assert len(f)==120 and (f.no_start==f.offload_steps-f.actual_tx_steps).all()
    for k,z,policies in [(2,e2,[opt,'SingleACI-0.01']),(4,e4,[opt,p])]:
        for policy in policies:
            ref=block(f,suite=k,policy=policy,mode='original')
            np.testing.assert_allclose(ref[key],block(z,policy=policy)[key],atol=1e-8,rtol=0)
            for mode in ('impute','segmented'):
                add(f'E{k}_{policy}_{mode}',block(f,suite=k,policy=policy,mode=mode),ref)
        for mode in ('original','impute','segmented'):
            add(f'E{k}_pair_{mode}',block(f,suite=k,policy=opt,mode=mode),
                block(f,suite=k,policy=policies[1],mode=mode))
    c=read('calibration_audit').groupby('channel').sum(numeric_only=True)
    u=block(f,suite=2,policy=opt,mode='original')
    count=u.scheduled_steps.sum()
    fail=u.no_start.sum()
    assert count==c.loc['battery','n'] and u.actual_tx_steps.sum()==c.loc['rate','n']
    assert u.rate_miss.sum()==c.loc['rate','misses']
    bounds=[]
    for name in ['mixture_bound','misses','actual']:
        if name=='actual':
            bv,dl=[round((u[k]*u.scheduled_steps/100).sum()) for k in key[1:3]]
        else:
            bv=c.loc['battery',name]+c.loc['rate',name]
            dl=c.loc['rate',name]+fail
        bounds.append(dict(source=name,attempts=count,battery_count=bv,deadline_count=dl,
                           battery_pct=100*bv/count,deadline_pct=100*dl/count))
    pd.DataFrame(bounds).to_csv(folder/'physical_bounds.csv',index=False)
    if (folder/'e4_graph.csv').exists():
        g=read('e4_graph')
        assert len(g)==20
        assert (g[['train_late','train_over','eval_late','eval_over']]==0).all().all()
        g['net_j_slot']=psi(g,300)
        np.testing.assert_allclose(block(g,graph='full')[key],block(e4,policy=fast)[key],atol=1e-8,rtol=0)
        add('E4_full_minus_self',block(g,graph='full'),block(g,graph='self'))
    out=pd.DataFrame(rows)
    out.to_csv(folder/'diagnostic_intervals.csv',index=False)
    print('Validated',len(f),'feedback runs and',len(out),'paired diagnostics.')
    print(out[out.metric=='work_pct'].round(4).to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--results',type=Path,default=Path(__file__).resolve().parents[1]/'results')
    derive(p.parse_args().results)

