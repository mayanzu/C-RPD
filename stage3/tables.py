"""Seed-level accounting, paper tables and confirmatory family. No simulator calls."""
from stage3.suite import *
from experiments.wave_graph_report import holm
from itertools import product
from crpd.traces import get_split_profile
from crpd import timing
from crpd.provenance import describe

E5=BASE/"E5"
TABLES=BASE/"tables"
FIGS=BASE/"figures"
IDX=np.random.default_rng(73193).integers(0,10,size=(10000,10))
SIGNS=np.asarray(list(product([-1.,1.],repeat=10)))
RISK=["battery_viol_pct","deadline_viol_pct"]
METRICS=["work_pct",*RISK,"full_pct","end_queued_pct","net_j_slot","scheduled_steps",
         "ontime_work_pct","early_exit_saved_pct","partial_drop_pct","eta_tot_kbit_per_j",
         "mean_utility_acc","total_utility_acc","mean_queue_len","mean_delay_slots","p95_delay_slots",
         "p99_delay_slots","mean_aoi_slots","user_bv_p95_pct","offload_deadline_viol_pct","device_energy_mj",
         "harvest_energy_mj","native_short_completed","early_exit_count","planned_payload_bits",
         "planned_compute_eq_bits","observed","missing","pending","empty_pct","rate_above_cap",
         "delivered_bits","arrived_bits","requests","bytes_slot","training_time_s","unserved_end_tasks"]
TOTALS=["scheduled_steps","bv_count","dv_count","actual_tx_steps","offload_steps","censored_offload_steps",
        "rate_labels","frame_clamps","mixed_steps","either_violations","observed_rate_miss","miss_intersection",
        "joint21","joint11","observed","missing","pending","bat_nobs","bat_misses","rate_nobs","rate_misses"]
SCHEMA=["exp","condition","channel","drift_mode","load","deadline_ms","clock","delay_b","delay_r",
        "noise_uj","stress","users","superframe_interval"]
KEYS=SCHEMA+["policy"]


def read(path):
    return pd.read_csv(path,float_precision="round_trip")


def interval(v):
    x=np.asarray(v,dtype=float)
    if not np.isfinite(x).all():
        return np.nan,np.nan,np.nan
    assert x.shape==(len(SEEDS),)
    lo,hi=np.quantile(x[IDX].mean(1),[.025,.975])
    return float(x.mean()),float(lo),float(hi)


def attach(d,key,values):
    d[key],d[key+"_lo"],d[key+"_hi"]=interval(values)


def files(folder):
    m=verify_files(folder)
    assert m["seeds"]==SEEDS and not m["git_dirty"]
    assert m["config"]["protocol"]==sha256(BASE/"FREEZE.md")
    for p,h in m["extra_sources"].items():
        assert sha256(ROOT/p)==h,p
    assert set(m["parts"])=={p.name for p in (folder/"parts").glob("*")}
    for key,h in m["parts"].items():
        assert sha256(folder/"parts"/key)==h
    return m


def load():
    perf=files(OUT)
    clock=files(E5)
    assert perf["config"]["windows"]==clock["config"]["windows"]==windows()
    jobs=grid()
    assert sha256(OUT/"jobs.json.gz")==perf["outputs"]["jobs.json.gz"]["sha256"]
    assert read_json(OUT/"jobs.json.gz")==json.loads(json.dumps(jobs,default=encode))
    assert len(perf["completed"])==len(jobs)
    for j in jobs:
        idx=j["id"]
        assert perf["completed"][str(idx)]==perf["parts"][f"{idx:04}.json.gz"]
    raw=pd.concat([read(OUT/f"E{i}.csv") for i in (1,2,3,4,6)],ignore_index=True).copy()
    assert not raw.duplicated(["id","clock"]).any()
    raw["users"]=90
    raw["superframe_interval"]=1
    raw.rename(columns={"train_s":"training_time_s"},inplace=True)
    for row in raw.itertuples():
        j=jobs[row.id]
        assert row.seed==j["seed"] and row.sim_seed==j["sim"].seed and row.clock in j["clocks"]
        assert row.policy==j["policy"] and row.slots==j["sim"].slots
        if row.exp=="E3":
            assert (row.raw_start,row.raw_stop)==(5279,7439)
        if row.exp=="E4":
            assert (row.raw_start,row.raw_stop)==(1555,1944)
        if row.train_epochs:
            assert row.sha256==perf["parts"][f"{row.id:04}.pt"]
    tr=read(OUT/"training.csv")
    assert tr.groupby(["exp","seed","episode"])[["arrival_hash","geometry_hash","arrived_bits"]].nunique().eq(1).all().all()
    assert tr.sim_seed.eq(tr.seed*100+tr.exp.str[-1].astype(int)*10000+10000+tr.episode-1).all()
    assert tr.raw_start.ge(0).all()
    assert tr[tr.exp=="E3"].raw_stop.le(3119).all()
    e4=tr[tr.exp=="E4"]
    assert e4.raw_stop.le(1036).all()
    val=e4[e4.episode%10==0]
    assert val.val_raw_start.eq(1036).all() and val.val_raw_stop.eq(1166).all()
    assert val.groupby("seed")[["val_arrival_hash","val_geometry_hash"]].nunique().eq(1).all().all()
    seen=raw.drop_duplicates("id").set_index("id")
    for i,t in tr.groupby("id"):
        assert list(t.episode)==list(range(1,jobs[i]["train_epochs"]+1))
        if jobs[i]["exp"]=="E4":
            opts=t[t.episode%10==0].to_dict("records")
            def score(r):
                return val_score({k[4:]:v for k,v in r.items() if k.startswith("val_")},r["episode"])
            assert max(opts,key=score)["episode"]==seen.loc[i,"selected"]
        else:
            assert seen.loc[i,"selected"]==20
    assert raw.groupby(["exp","condition","seed","load","drift_mode","channel","delay_b","stress"])[
        ["arrival_hash","geometry_hash","arrived_bits"]].nunique().eq(1).all().all()
    for mode in ["sync","segmented"]:
        a,b=[raw[(raw.exp=="E4")&(raw.clock==mode)&(raw.policy==p)].sort_values("seed") for p in (MLP,SELF)]
        for col in ("work_pct","bv_count","dv_count","full_pct"):
            np.testing.assert_array_equal(a[col],b[col])
    e5=read(E5/"e5_results.csv")
    sf=read(E5/"e5_superframe.csv")
    assert e5.sim_seed.eq(e5.seed+550).all()
    both=e5.merge(sf[sf.superframe_interval==1],on=list(e5))
    assert len(both)==len(SEEDS)*2
    e5=pd.concat([e5,sf[sf.superframe_interval>1]],ignore_index=True)
    e5=e5.assign(channel=CHANNELS[0],clock="sync",condition="scale",deadline_ms=2.,noise_uj=0.,
                 drift_mode="stationary",load=.08,delay_b=0,delay_r=0,stress=False)
    df=pd.concat([raw,e5],ignore_index=True).copy()
    assert not df[KEYS].isna().any().any()
    assert df.groupby(KEYS).seed.apply(lambda x:sorted(x)==SEEDS).all()
    assert df.conservation_err_pct.max()<1e-7
    assert df.max_rf_active_ms.max()<=2+1e-8 and df.max_rf_total_ms.max()<=7+1e-8
    assert df.rate_labels.eq(df.actual_tx_steps).all()
    assert (df.actual_tx_steps+df.censored_offload_steps).eq(df.offload_steps).all()
    assert df.offload_steps.le(df.scheduled_steps).all()
    assert df[df.policy.isin([BINARY,BFAIR])].mixed_steps.eq(0).all()
    np.testing.assert_allclose(df.work_pct+df.end_queued_pct+df.early_exit_saved_pct+df.partial_drop_pct,100,atol=1e-7)
    np.testing.assert_allclose(df.work_pct,100*df.delivered_bits/df.arrived_bits)
    np.testing.assert_allclose(df.net_j_slot,(df.delivered_bits/6000-df.bs_active_j-df.bs_precharge_j)/df.slots)
    n,b,d=df.scheduled_steps,df.bv_count,df.dv_count
    for k,num in zip(RISK,[b,d]):
        df.loc[n==0,k]=np.nan
        np.testing.assert_allclose(df[k],100*num/n,equal_nan=True)
    df["joint21"]=((n>0)&(100*b<=2*n)&(100*d<=n)).astype(int)
    df["joint11"]=((n>0)&(100*b<=n)&(100*d<=n)).astype(int)
    df["either_pct"]=100*df.either_violations/n
    df["signal_kbps"]=.8*df.bytes_slot
    ev=read(OUT/"events.csv")
    for (s,p,c),t in ev.groupby(["seed","policy","clock"]):
        a=df[(df.exp=="E2")&(df.drift_mode=="step")&(df.seed==s)&(df.policy==p)&(df.clock==c)&(df.condition=="base")].iloc[0]
        assert list(t.offset)==list(range(-333,667))
        np.testing.assert_allclose(t[["attempts","bv","dv","bits"]].sum(),
            [a.scheduled_steps,a.bv_count,a.dv_count,a.delivered_bits])
    return df,tr,ev


def summaries(df):
    rows=[]
    for key,g in df.groupby(KEYS,sort=True):
        g=g.sort_values("seed")
        d=dict(zip(KEYS,key))
        for col in METRICS+["signal_kbps","either_pct"]:
            if col in g and g[col].notna().any():
                attach(d,col,g[col])
        for col in TOTALS:
            if g[col].notna().all():
                d[col+"_sum"]=g[col].sum()
        d["risk_seeds"]=int(g.scheduled_steps.gt(0).sum())
        d["max_rf_active_ms"]=g.max_rf_active_ms.max()
        d["max_rf_total_ms"]=g.max_rf_total_ms.max()
        d["max_conservation_err_pct"]=g.conservation_err_pct.max()
        rows.append(d)
    return pd.DataFrame(rows)


def contrast(df):
    """Every comparison is between whole seed blocks, aligned before resampling."""
    rows,detail=[],[]
    def pair(label,left,right,primary=None):
        a,b=[v.sort_values("seed") for v in (left,right)]
        assert list(a.seed)==list(b.seed)==SEEDS,(label,len(a),len(b))
        for k in ["work_pct",*RISK,"net_j_slot","full_pct","end_queued_pct","scheduled_steps","eta_tot_kbit_per_j"]:
            x,y=a[k].to_numpy(),b[k].to_numpy()
            z=x-y
            main=primary is not None and k in primary
            m,lo,hi=interval(z)
            n=int(np.isfinite(z).sum())
            p=np.mean(np.abs((SIGNS*z).mean(1))>=abs(m)-1e-12) if main and n==10 else np.nan
            rows.append(dict(comparison=label,metric=k,left=a.policy.iloc[0],right=b.policy.iloc[0],
                primary=main,n=n,a=x.mean(),b=y.mean(),delta=m,low=lo,high=hi,p=p))
            for seed,u,v in zip(SEEDS,x,y):
                detail.append(dict(comparison=label,metric=k,primary=main,seed=seed,a=u,b=v,delta=u-v))
    for ch in CHANNELS:
        f=df.query("exp=='E1' and condition=='base' and channel==@ch")
        for p in [BINARY,BO,STAT,FIFO,NR]:
            pair("E1-"+ch[-2:]+" Opt - "+p,f[f.policy==OPT],f[f.policy==p],
                 ["work_pct"] if ch==CHANNELS[0] and p==BINARY else None)
    f=df.query("exp=='E2' and clock=='sync' and condition=='base'")
    for drift,g in f.groupby("drift_mode"):
        for p in sorted(set(g.policy)-{OPT}):
            pair("E2-"+drift+" Opt - "+p,g[g.policy==OPT],g[g.policy==p],
                 RISK if drift=="step" and p==FIX else None)
    f=df.query("exp=='E2' and clock=='sync' and condition=='load' and drift_mode=='step'")
    for rate,g in f.groupby("load"):
        for p in sorted(set(g.policy)-{OPT}):
            pair(f"E2-load{rate} Opt - "+p,g[g.policy==OPT],g[g.policy==p])
    for deadline,g in df[df.exp=="E3"].groupby("deadline_ms"):
        for p in (BFAIR,BO,"SplitGreedy",OPT,FULL,PRIOR):
            pair(f"E3-{deadline} MLP - "+p,g[g.policy==MLP],g[g.policy==p])
        pair(f"E3-{deadline} Opt - Binary",g[g.policy==OPT],g[g.policy==BFAIR])
    for c in ("sync","segmented"):
        g=df.query("exp=='E4' and clock==@c")
        for p in sorted(set(g.policy)-{MLP}):
            pair("E4-"+c+" MLP - "+p,g[g.policy==MLP],g[g.policy==p])
        for a,b in [(FULL,INTRA),(DUAL,SAFE)]:
            pair("E4-"+c+" "+a+" - "+b,g[g.policy==a],g[g.policy==b])
    for (e,l,p),g in df[df.clock=="impute"].groupby(["exp","condition","policy"]):
        a=df[(df.exp==e)&(df.condition==l)&(df.policy==p)&(df.drift_mode=="step")]
        for c in ("impute","segmented"):
            pair(f"{e}-{l}-{p} {c} - sync",a[a.clock==c],a[a.clock=="sync"])
    for u,g in df.query("exp=='E5' and superframe_interval==1").groupby("users"):
        for p in [OPT,PRIOR,FULL]:
            pair(f"E5-{u} MLP - "+p,g[g.policy==MLP],g[g.policy==p])
    for e in ["E2","E6"]:
        f=df[(df.exp==e)&(df.clock=="sync")&(df.drift_mode=="step")]
        a=f[(f.policy==OPT)&(f.condition=="base")]
        for gamma in GAMMAS:
            pair(e+" Opt - gamma"+str(gamma),a,f[f.condition=="gamma"+str(gamma)])
    g=df[(df.exp=="E6")&(df.condition=="base")]
    for p in sorted(set(g.policy)-{OPT}):
        pair("E6 Opt - "+p,g[g.policy==OPT],g[g.policy==p])
    for rate,g in df[df.condition=="long"].groupby("load"):
        pair(f"E6-long{rate} Opt - no charge",g[g.policy==OPT],g[g.policy==NOCHARGE])
    for (delay,stress),g in df[df.condition.str.startswith("ocv-")].groupby(["delay_b","stress"]):
        for a in ("fixed6","fixed8"):
            for b in ("none","adaptive"):
                pair(f"E6-DB{delay}-stress{stress} {a} - {b}",g[g.condition=="ocv-"+a],g[g.condition=="ocv-"+b])
    out=pd.DataFrame(rows)
    main=out.primary
    assert main.sum()==3
    out.loc[main,"holm"]=holm(out.loc[main,"p"].fillna(1))
    out.loc[out.n<10,"holm"]=np.nan
    return out,pd.DataFrame(detail)


def calibration(df):
    a=df[(df.exp=="E2")&(df.drift_mode=="step")&(df.condition=="base")&(df.clock=="sync")&(df.policy==OPT)]
    assert len(a)==10
    totals=a.sum(numeric_only=True)
    clip,mix=[],[]
    for tag in ("bat","rate"):
        n=totals[tag+"_nobs"]
        assert n==totals["scheduled_steps" if tag=="bat" else "actual_tx_steps"]
        for g in ACI.expert_gammas:
            count=totals[f"{tag}_err_{g}"]
            endpoint=100*len(a)*(.01+g)/(g*n)
            correction=100*totals[f"{tag}_clip_{g}"]/(g*n)
            assert count*100/n<=1+endpoint+correction+1e-8
            clip.append(dict(channel=tag,gamma=g,n=n,misses=count,miss_pct=count*100/n,
                             endpoint_pp=endpoint,positive_pp=correction,bound_pct=1+endpoint+correction))
        mix.append(dict(channel=tag,n=n,**{key+"_pct":100*totals[tag+"_"+key]/n
                 for key in ("weighted","disagreement","bound","mixture_bound","misses")}))
    n=totals.scheduled_steps
    physical=[]
    for risk,col,extra in [("BV","bat","bat"),("DV","rate",None)]:
        observed=totals.rate_misses+(totals.bat_misses if extra else totals.censored_offload_steps)
        upper=totals.rate_mixture_bound+(totals.bat_mixture_bound if extra else totals.censored_offload_steps)
        k=totals[risk.lower()+"_count"]
        assert k<=observed<=upper+1e-8
        physical.append(dict(risk=risk,n=n,violations=k,observed=observed,bound=upper,pooled_pct=100*k/n,
              observed_pct=100*observed/n,bound_pct=100*upper/n,seed_mean_pct=a[RISK[risk=="DV"]].mean(),
              either_violations=totals.either_violations,both_violations=totals.bv_count+totals.dv_count-totals.either_violations,
              miss_intersection=totals.miss_intersection))
    return pd.DataFrame(clip),pd.DataFrame(mix),pd.DataFrame(physical)


def timed():
    a=read(E5/"e5_timing_summary.csv").merge(read(E5/"forward.csv"),on=timing.GROUP,validate="one_to_one")
    f=read(E5/"e5_timing_frames.csv")
    assert len(f)==len(a)*1000 and a.samples.eq(1000).all()
    assert f.loc[f.policy!=MLP,"mlp_forward_ms"].eq(0).all()
    assert f.loc[f.policy!=FULL,"gat_forward_ms"].eq(0).all()
    assert (f.mlp_forward_ms<=f.central_ms).all()
    by=["users","cells","policy","superframe_interval"]
    rows=[]
    for key,g in a.groupby(by):
        g=g.sort_values("seed")
        assert list(g.seed)==SEEDS
        row=dict(zip(by,key))
        for k in g.columns:
            if k.endswith(("_ms","_pct")):
                attach(row,k,g[k])
        rows.append(row)
    return pd.DataFrame(rows)


def events(ev):
    out=[]
    for (p,c,t),g in ev.groupby(["policy","clock","offset"]):
        g=g.sort_values("seed")
        assert list(g.seed)==SEEDS
        s=g.sum(numeric_only=True)
        row=dict(policy=p,clock=c,offset=t,slot=t+333,n_seeds_active=int(g.attempts.gt(0).sum()),
                 attempts=int(s.attempts),bv=int(s.bv),dv=int(s.dv),
                 pooled_bv_pct=100*s.bv/s.attempts if s.attempts else np.nan,
                 pooled_dv_pct=100*s.dv/s.attempts if s.attempts else np.nan)
        for col in ("bits","margin_uj"):
            attach(row,col,g[col])
        out.append(row)
    return pd.DataFrame(out)


def trace_audit(tr,df):
    rows=[]
    for e in (3,4):
        pools=windows()[DATES[e]]["pools"]
        h=pools["final"]
        for s in SEEDS:
            t=tr[(tr.exp=="E"+str(e))&(tr.seed==s)]
            d=df[(df.exp=="E"+str(e))&(df.seed==s)]
            used=set()
            for r0 in t.itertuples():
                used.update(range(int(r0.raw_start),int(r0.raw_stop)))
            intersection=used.intersection(range(h["lo"],h["hi"]))
            assert not intersection
            assert d.arrival_hash.nunique()==d.geometry_hash.nunique()==1
            rows.append(dict(seed=s,exp=f"E{e}",train_unique=len(used),validation_rows=130 if e==4 else 0,
                train_stop=max(used)+1,dev_stop=pools["development"]["hi"],final_start=h["lo"],
                final_stop=h["hi"],final_events=h["hi"]-h["lo"],overlap=len(intersection),
                requests=d.requests.iloc[0],events_sha256=h["row_ids_sha256"],bins_sha256=d.arrival_hash.iloc[0]))
    return pd.DataFrame(rows)


def selection_log(df,tr):
    rows=[]
    for i,t in tr.groupby("id"):
        result=df[df.id==i].iloc[0]
        selected=t[t.episode==result.selected].iloc[0]
        rows.append(dict(id=i,exp=result.exp,seed=result.seed,policy=result.policy,condition=result.condition,
            selected=result.selected,train_s=result.training_time_s,weights=result.sha256,
            train_bv_pct=100*t.bv_count.sum()/t.scheduled_steps.sum(),
            train_dv_pct=100*t.dv_count.sum()/t.scheduled_steps.sum(),val_work_pct=selected.val_work_pct,
            val_bv=selected.val_battery_viol_pct,val_dv=selected.val_deadline_viol_pct,val_pass=selected.val_joint21))
    return pd.DataFrame(rows)




def timing_activity():
    """Post-run diagnostic only. A network forward is observable, service cannot be inferred from it."""
    f=read(E5/"e5_timing_frames.csv")
    f=f[f.policy.isin([MLP,FULL])].copy()
    f["forward_ms"]=f.mlp_forward_ms+f.gat_forward_ms
    def rows(keys):
        out=[]
        for key,g in f.groupby(keys):
            v=g[g.forward_ms>0]
            row=dict(zip(keys,key))
            row.update(total_slots=len(g),forward_slots=len(v),fraction_pct=100*len(v)/len(g))
            for metric in ("forward","barrier","serial"):
                x=v[metric+"_ms"]
                row[metric+"_mean_ms"]=x.mean()
                row[metric+"_p95_ms"]=x.quantile(.95)
                row[metric+"_p99_ms"]=x.quantile(.99)
                row[metric+"_timeout_pct"]=100*x.gt(10).mean()
            out.append(row)
        return pd.DataFrame(out)
    return rows(timing.GROUP),rows(timing.GROUP[1:])


def arrival_coverage(ev):
    """Exact unbinned denominators at the shock. Recovery is right-censored if not observed."""
    block=[]
    for (s,p,c),g in ev.groupby(["seed","policy","clock"]):
        g=g.sort_values("offset")
        b=g[g.offset==0].iloc[0]
        z=g[g.offset>=0].set_index("offset")
        sums=z[["bv","dv","attempts"]].rolling(20,min_periods=20).sum()
        eligible=sums[(sums.attempts>=10)&(sums.bv*100<=sums.attempts)&(sums.dv*100<=sums.attempts)]
        block.append(dict(seed=s,policy=p,clock=c,first_bv=b.bv,first_dv=b.dv,first_attempts=b.attempts,
            first_bv_pct=100*b.bv/b.attempts if b.attempts else np.nan,first_bits=b.bits,
            first_margin_uj=b.margin_uj,empty_pct=100*g.attempts.eq(0).mean(),
            recovery_offset=eligible.index.min() if len(eligible) else np.nan,censored=int(not len(eligible)),
            right_boundary=z.index.max()))
    return pd.DataFrame(block)

def summarize():
    df,tr,ev=load()
    s=summaries(df)
    contrasts,pairs=contrast(df)
    e1=s[(s.exp=="E1")&(s.condition=="base")]
    e2=s[(s.exp=="E2")&(s.condition=="base")&(s.clock=="sync")]
    e3=s[s.exp=="E3"]
    e4=s[(s.exp=="E4")&(s.clock!="impute")]
    e5=s[s.exp=="E5"]
    e6=s[s.exp=="E6"]
    subset=s.condition.str.startswith("ocv-")
    loadscan=s[(s.exp=="E2")&(s.clock=="sync")&(s.drift_mode=="step")&
               (s.condition.isin(["load","base"]))&s.policy.isin([OPT,FIX,*DRO,STAT])]
    assert len(loadscan)==5*6
    gamma=s[s.condition.str.startswith("gamma")&(s.clock=="sync")]
    robust=s[((s.exp=="E1")&(s.policy==OPT))|((s.exp=="E2")&s.condition.isin(
        ["cap75","cap150","low_init","high_init"]))|((s.exp=="E2")&(s.drift_mode=="step")&
        (s.clock=="sync")&(s.condition=="base")&s.policy.isin([OPT,*DRO]))|(s.condition=="long")]
    perturb=s[s.clock.eq("impute")][["exp","condition","policy"]].merge(
        s[s.drift_mode=="step"],on=["exp","condition","policy"])
    audit=s[KEYS+[c for c in s.columns if c.endswith("_sum") or c.startswith("max_")]]
    clip,mix,physical=calibration(df)
    times=timed()
    active,pooled=timing_activity()
    clocks=e5.merge(times,on=["policy","users","superframe_interval"],validate="one_to_one")
    assert len(clocks)==20
    profiles=pd.DataFrame([vars(p) for p in get_split_profile("mobilenetv3_small")])
    return dict(timing_active_by_seed=active,timing_active_pooled=pooled,shock=arrival_coverage(ev),summary=s,primary=contrasts[contrasts.primary],paired_intervals=contrasts,
        seed_deltas=pairs,by_seed=df,events_aligned=events(ev),timing=clocks,
        E1=e1,E2=e2,E3=e3,E4=e4,E5=e5,E6=e6,matched_load=loadscan,buffers=s[subset],
        low_load=s[(s.exp=="E2")&s.load.eq(.004)],single_gamma=gamma,
        sensitivity=robust,perturbations=perturb,execution_audit=audit,
        calibration_experts=clip,calibration_mixture=mix,physical=physical,
        utility=contrasts[contrasts.metric=="net_j_slot"],trace_isolation=trace_audit(tr,df),
        model_selection=selection_log(df,tr),split_profile=profiles,
        learning=tr.groupby(["exp","condition","policy","episode"],as_index=False)[
            ["work_pct","battery_viol_pct","deadline_viol_pct","val_work_pct",
             "val_battery_viol_pct","val_deadline_viol_pct"]].mean())


SHORT={OPT:"Opt",BINARY:"Opt-Binary",STAT:"Static",FIFO:"Static FIFO",BO:"Binary OFDMA",
       NR:"Nonrobust",FIX:"Fixed-Share",RAND:"Random expert",MLP:"MLP",PRIOR:"FastPrior",
       SELF:"SelfLoop",INTRA:"IntraOnly",FULL:"Full",DUAL:"Safe-Dual",SAFE:"Safe",
       "MAPPO-GAT-Clip":"GAT-Clip",BFAIR:"Opt-Binary",NOCHARGE:"No precharge",
       "C-RPD-NoPowerOpt":"No power opt.", "C-RPD-BatOnly":"Battery only",
       "C-RPD-SingleACI":"Single step",DRO[0]:"Cantelli",DRO[1]:"Emp. Bernstein",DRO[2]:"Exp. Bernstein"}


def tex_tables(data):
    def ci(x,k):
        return f"{x[k]:.2f} [{x[k+'_lo']:.2f}, {x[k+'_hi']:.2f}]" if pd.notna(x[k]) else "--"
    for e in ("E1","E2","E3","E4","E5","E6"):
        lines=[r"% Booktabs fragment. Work, BV and DV show seed means and 95\% intervals.",
               r"\begin{tabular}{llrrrrrrr}\toprule",
               r"Setting & Controller & Work & BV & DV & Full & Backlog & Net (J/slot) & Joint \\ \midrule"]
        for _,x in data[e].iterrows():
            label={"E1":x.channel[-2:].upper(),"E2":x.drift_mode,"E3":f"{x.deadline_ms:g} ms",
                   "E4":x.clock,"E5":f"{x.users} / {x.superframe_interval}","E6":x.condition}[e]
            if e=="E6" and x.condition.startswith("ocv-"):
                label+=f" D{x.delay_b}"+(" lost" if x.stress else "")
            if x.condition=="long":
                label+=f" {x.load:g}"
            parts=[label,SHORT.get(x.policy,x.policy),ci(x,"work_pct"),ci(x,RISK[0]),ci(x,RISK[1]),
                f"{x.full_pct:.2f}",f"{x.end_queued_pct:.2f}",f"{x.net_j_slot:.4f}",f"{int(x.joint21_sum)}/10"]
            lines.append(" & ".join(v.replace("_",r"\_") for v in parts)+r" \\")
        lines.append(r"\bottomrule\end{tabular}")
        (TABLES/(e+".tex")).write_text("\n".join(lines)+"\n",encoding="utf8")


def build():
    if (BASE/"manifest.json").exists():
        raise FileExistsError("Sealed output")
    TABLES.mkdir(exist_ok=True)
    data=summarize()
    for name,g in data.items():
        assert len(g)
        g.to_csv(TABLES/(name+".csv"),index=False)
    tex_tables(data)
    print(data["primary"].to_string(index=False))


if __name__=="__main__":
    build()
