"""Wave 2B analysis. Keep primary inference paired by seed, not by event/window."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments.wave_graph import (OUT, SEEDS, ALL, TRAIN, H, CHECKS, EPOCHS, DUAL, SAFE,
    POOLS, init, sha256, Run, make, actor, episode, Shanghai, seed_of, pools, torch, np, pd, json)
from experiments.verify_results import verify_files
from itertools import product

MLP, SELF, INTRA, FULL = ALL[:4]
SCENE = ["hot","segmented"]
GROUP = SCENE+["policy"]
METRICS = ["work_pct","full_pct","end_queued_pct","net_j_slot","bytes_slot",
           "nodes_slot","multi_slots","cross_per_slot","eta_tot_kbit_per_j"]
COUNTS = ["scheduled_steps","bv_count","dv_count","actual_tx_steps"]
B = 10000
RNG = 73193


def audit_inputs():
    folder = OUT/"runs"
    m = verify_files(folder)
    assert m["seeds"] == SEEDS and m["config"]["pools"] == pools()
    hist, chosen, ev = (pd.read_csv(folder/(n+".csv"),float_precision="round_trip")
                        for n in ("training","selected","evaluation"))
    for df, keys, policies in [(hist,["seed","episode"],TRAIN),(ev,["seed","window","hot"],ALL)]:
        assert set(df.policy) == set(policies) and set(df.seed) == set(SEEDS)
        hashes = ["arrival_hash","geometry_hash","sim_seed","requests","arrived","raw_start","raw_stop"]
        assert df.groupby(keys)[hashes].nunique().eq(1).all().all()
        assert df.conservation_err_pct.max() < 1e-7 and df.actual_tx_steps.eq(df.rate_labels).all()
        assert df.scheduled_steps.gt(0).all()
        np.testing.assert_allclose(df.work_pct,100*df.delivered/df.arrived)
        for key,col in [("bv_count","battery_viol_pct"),("dv_count","deadline_viol_pct")]:
            np.testing.assert_allclose(df[col],100*df[key]/df.scheduled_steps)
        assert df.joint21.eq((100*df.bv_count<=2*df.scheduled_steps)&(100*df.dv_count<=df.scheduled_steps)).all()
        assert df.joint11.eq((100*df.bv_count<=df.scheduled_steps)&(100*df.dv_count<=df.scheduled_steps)).all()
    assert set(ev.window) == set("ABC") and ev.sim_seed.eq(ev.seed+400).all()
    assert ev.groupby(["window",*SCENE,"policy"]).ngroups == 12*len(ALL)
    assert ev.groupby(["window",*SCENE,"policy"]).seed.apply(lambda v: sorted(v)==SEEDS).all()
    for w,g in ev.groupby("window"):
        assert g.raw_start.eq(POOLS[w][0]).all() and g.raw_stop.eq(POOLS[w][1]).all()
    assert hist.raw_start.ge(0).all() and hist.raw_stop.le(POOLS["train"][1]).all()
    assert (hist.raw_stop-hist.raw_start).eq(130).all()
    assert hist.sim_seed.eq(10000+100*(hist.seed+400)+hist.episode-1).all()
    assert hist.loss.notna().all() and np.isfinite(hist.loss).all()
    assert hist.val_work_pct.notna().eq(hist.episode.isin(CHECKS)).all()
    checks = hist.loc[hist.episode.isin(CHECKS)].copy()
    assert checks.val_sim_seed.eq(5000+100*(checks.seed+400)).all()
    assert checks.val_raw_start.eq(POOLS["val"][0]).all() and checks.val_raw_stop.eq(POOLS["val"][1]).all()
    assert checks.groupby("seed")[["val_geometry_hash","val_arrival_hash"]].nunique().eq(1).all().all()
    assert checks.val_scheduled_steps.gt(0).all()
    checks["excess"] = ((100*checks.val_bv_count/checks.val_scheduled_steps-2).clip(lower=0)
                        +(100*checks.val_dv_count/checks.val_scheduled_steps-1).clip(lower=0))
    assert checks.val_joint21.eq(checks.excess.eq(0)).all()
    best = checks.sort_values(["excess","val_work_pct","episode"],ascending=[True,False,True])
    best = best.drop_duplicates(["seed","policy"])
    selection = chosen.merge(best, on=["seed","policy"], validate="one_to_one")
    assert len(selection)==len(SEEDS)*len(TRAIN) and selection.selected.eq(selection.episode).all()
    for r in selection.itertuples():
        assert sha256(OUT/"fits"/f"{r.seed}-{r.policy}"/"actor.pt")==r.sha256
    assert hist.groupby(["seed","policy"]).episode.apply(lambda v: sorted(v)==list(range(1,EPOCHS+1))).all()
    sel = selection[["seed","policy","selected","val_joint21","val_work_pct","excess","parameters",
                     "train_s","cpu_s","lam_b","lam_d"]].copy()
    # Multipliers only participate in training. Deterministic inference restores actor parameters only.
    sel.loc[sel.policy==SAFE,"lam_d"] = np.nan
    sel = sel.merge(hist.groupby(["seed","policy"],as_index=False).updates.sum(),on=["seed","policy"],validate="one_to_one")
    for df,idx in [(hist,["seed","episode"]),(ev,["seed","window",*SCENE])]:
        a,b = [df.loc[df.policy==p].set_index(idx).sort_index() for p in (MLP,SELF)]
        pd.testing.assert_frame_equal(a[METRICS+COUNTS],b[METRICS+COUNTS],check_exact=True)
    return m,ev,sel


def aggregate(df,keys):
    g = df.groupby(keys,sort=False)
    a = g[METRICS].mean().join(g[COUNTS].sum())
    n,b,d = a.scheduled_steps,a.bv_count,a.dv_count
    a["bv_pct"],a["dv_pct"] = 100*b/n,100*d/n
    a["joint21_pct"] = 100*((n>0)&(100*b<=2*n)&(100*d<=n))
    a["joint11_pct"] = 100*((n>0)&(100*b<=n)&(100*d<=n))
    return a.reset_index()


def holm(raw):
    p = np.asarray(raw)
    order = p.argsort()
    adjusted = np.empty(len(p))
    adjusted[order] = np.minimum(1.,np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return adjusted


def contrasts(seeds):
    indices = np.random.default_rng(RNG).integers(len(SEEDS),size=(B,len(SEEDS)))
    signs = np.array(list(product([-1.,1.],repeat=len(SEEDS))))
    rows,other,paired = [],[],[]
    for (hot,seg),frame in seeds.groupby(SCENE):
        x = frame.pivot(index="seed",columns="policy",values="work_pct").loc[SEEDS]
        def diff(left,right):
            z = (x[left]-x[right]).to_numpy()
            low,high = np.quantile(z[indices].mean(1),[.025,.975])
            row = dict(hot=hot,segmented=seg,left=left,right=right,delta_pp=z.mean(),
                       low=low,high=high,wins=int((z>0).sum()),ties=int((z==0).sum()))
            return row,z
        family = []
        for suffix in ("","-NoLeak"):
            for left,right in [(INTRA,MLP),(FULL,INTRA)]:
                row,z = diff(left+suffix,right+suffix)
                p = np.mean(np.abs((signs*z).mean(1))>=abs(z.mean())-1e-12)
                row.update(p=p,primary=not hot and not seg)
                family.append(row)
                for s,v in zip(SEEDS,z):
                    paired.append(dict(hot=hot,segmented=seg,left=left+suffix,right=right+suffix,seed=s,delta_pp=v))
        for row,padj in zip(family,holm([r["p"] for r in family])):
            rows.append(dict(**row,p_holm=padj))
        for a,b in [(SELF,MLP),(FULL,MLP),("NeighborMean",MLP),(DUAL,SAFE),
                    *[(p,p+"-NoLeak") for p in (MLP,INTRA,FULL)],
                    *[(p,q) for p in (MLP,INTRA,FULL) for q in (DUAL,SAFE,*ALL[-2:],"NeighborMean")]]:
            other.append(diff(a,b)[0])
    return pd.DataFrame(rows),pd.DataFrame(other),pd.DataFrame(paired)


def leak_interactions(seeds):
    """Exploratory change of paired graph contrast after removing the Leak terms."""
    indices = np.random.default_rng(RNG).integers(len(SEEDS),size=(B,len(SEEDS)))
    rows = []
    for (hot,seg),g in seeds.groupby(SCENE):
        pivot = g.pivot(index="seed",columns="policy",values="work_pct").loc[SEEDS]
        for left,right in ((INTRA,MLP),(FULL,INTRA)):
            diff = (pivot[left+"-NoLeak"]-pivot[right+"-NoLeak"])-(pivot[left]-pivot[right])
            lo,hi = np.quantile(diff.to_numpy()[indices].mean(1),[.025,.975])
            rows.append(dict(hot=hot,segmented=seg,left=left,right=right,
                             noleak_minus_leak_pp=diff.mean(),low=lo,high=hi))
    return pd.DataFrame(rows)


class OverlapCheck(Shanghai):
    """Compute both deadline indicators on the same decisions, execute only synchronous."""
    def _upload_rates(self, decisions):
        from experiments.feedback_sensitivity import SegmentedEnv
        cfg = self.phys_cfg
        alt = SegmentedEnv._upload_rates(self,decisions)
        active = []
        for c,d in enumerate(decisions):
            assert d.tx_remote_bits is None
            for j,u in enumerate(d.user_ids):
                y = d.remote_bits[j]
                if y>1e-9 and self.battery[u]>cfg.startup_energy_j:
                    p = np.clip(d.tx_power_w[j],cfg.tx_power_min_w,cfg.tx_power_max_w)
                    active.append((c,u,p*(d.bandwidth_hz[j]/cfg.bandwidth_hz)))
        assert {u for _,u,_ in active}==set(alt)
        for c,d in enumerate(decisions):
            interference = self.sim_cfg.reuse_overlap * sum(
                power*self.h_ul_true[u,c] for home,u,power in active if home!=c)
            for j,u in enumerate(d.user_ids):
                x,y = d.local_bits[j],d.remote_bits[j]
                if x+y<=1e-9:
                    continue
                local = cfg.cycles_per_bit*x/max(1.,d.frequency_hz[j]) if x>1e-9 else 0.
                remote = alt_remote = 0.
                if y>1e-9:
                    p = np.clip(d.tx_power_w[j],cfg.tx_power_min_w,cfg.tx_power_max_w)
                    w = d.bandwidth_hz[j]
                    noise = max(1e-24,cfg.noise_w*w/cfg.bandwidth_hz)
                    rate = w*np.log2(1+p*self.h_ul_true[u,c]/((1+interference/cfg.noise_w)*noise))
                    edge = cfg.cycles_per_bit*y/max(1.,d.server_hz[j])
                    remote = edge+y/max(rate,1.)
                    alt_remote = edge+y/max(alt.get(u,rate),1.)
                a = max(local,remote)>cfg.deadline_s+1e-9
                b = max(local,alt_remote)>cfg.deadline_s+1e-9
                self.counts += [1,int(a),int(b),int(a and not b),int(b and not a)]
        return {}


def same_actions(ev):
    rows = []
    for r in ev.loc[~ev.hot & ~ev.segmented].itertuples():
        ctrl = make(r.policy,r.seed)
        if r.policy in TRAIN:
            path = OUT/"fits"/f"{r.seed}-{r.policy}"/"actor.pt"
            actor(ctrl).load_state_dict(torch.load(path,weights_only=True))
        env = OverlapCheck(r.seed,r.window)
        env.counts = np.zeros(5,dtype=np.int64)
        m,_ = episode(ctrl,r.policy,env)
        n,d,alt,removed,added = env.counts
        assert n==r.scheduled_steps and d==r.dv_count and d-removed+added==alt
        np.testing.assert_allclose(m["work_pct"],r.work_pct,rtol=1e-11)
        rows.append(dict(seed=r.seed,policy=r.policy,window=r.window,attempts=n,
                         sync_dv=d,seg_same_state_dv=alt,removed=removed,added=added))
    return pd.DataFrame(rows)


def benchmark(ev):
    # Benchmarked separately after exiting the process pool, on CPU with one thread.
    ref = ev.loc[(ev.window=="B") & ~ev.hot & ~ev.segmented].set_index(["seed","policy"])
    rows = []
    for i,s in enumerate(SEEDS):
        for pos,p in enumerate(ALL[i:]+ALL[:i]):
            ctrl = make(p,s)
            if p in TRAIN:
                path = OUT/"fits"/f"{s}-{p}"/"actor.pt"
                actor(ctrl).load_state_dict(torch.load(path,weights_only=True))
            episode(ctrl,p,Shanghai(s,"val"))
            m,ms = episode(ctrl,p,Shanghai(s,"B"),timing=True)
            assert len(ms)==H and min(ms)>0
            for key in METRICS+COUNTS:
                np.testing.assert_allclose(m[key],ref.loc[(s,p),key],rtol=1e-11,atol=1e-10)
            rows.extend(dict(seed=s,policy=p,position=pos,slot=t,ms=v) for t,v in enumerate(ms))
        print("Single-thread B, replay checked:",s,flush=True)
    return pd.DataFrame(rows)


def tables(ev,sel):
    seeds = aggregate(ev,GROUP+["seed"])
    summary = seeds.groupby(GROUP,sort=False).mean().drop(columns="seed").reset_index()
    win = aggregate(ev,GROUP+["window","seed"])
    windows = win.groupby(GROUP+["window"],sort=False).mean().drop(columns="seed").reset_index()
    tests,comparisons,deltas = contrasts(seeds)
    return dict(summary=summary,windows=windows,by_seed=seeds,primary_and_stress=tests,
                paired_deltas=deltas,descriptive=comparisons,selection=sel,leak_interactions=leak_interactions(seeds))


def decision_note(data):
    mlp = data["same_actions"].query("policy == 'C-RPD-MLP'").sum(numeric_only=True)
    lines = [
        "# Wave 2B · D4 开发判决",
        "",
        "建议选用 C-RPD-MLP，保留 Leak、快先验和安全投影。Full、IntraOnly 和去 Leak 作为归因消融。"
        "保留 FastPrior、Opt 和双乘子 MAPPO 对照。没有证据支持将跨站消息传递作为独立收益贡献。"
        "局部推理仍依赖共同的物理观测和干扰估计，通信列只计新增模型协调量。",
        "",
        "常规同步主场景全部策略的联合达标为 0/10。分段模型下 MLP 为 10/10，严格档为 7/10。"
        "不以分段结果替代预设主场景。同步与分段分别代表持续重叠假设和按实际上传活动重算干扰。"
        "事后将 MLP 同步轨迹的每次状态和动作固定，仅重算上传时序，"
        f"共 {int(mlp.attempts)} 次尝试，时限违约由 {int(mlp.sync_dv)} 次变为 {int(mlp.seg_same_state_dv)} 次。"
        "此处汇总计数与各自滚动仿真的种子等权风险口径不同。",
        "",
        "## 常规同步主比较",
        "",
        "| Work 差，百分点 | 配对均值 | 逐项 95% 区间 | Holm p | 正向种子 |",
        "|---|---:|---:|---:|---:|"]
    for r in data["primary_and_stress"].query("primary").itertuples():
        lines.append(f"| {r.left} − {r.right} | {r.delta_pp:+.5f} | [{r.low:+.5f}, {r.high:+.5f}] | {r.p_holm:.5f} | {r.wins}/10 |")
    lines += ["","## 控制器比较",
        "",
        "前三个指标与耗时、通信均为常规同步，另列三种压力条件的 Work。训练为每次拟合的平均墙钟秒数，多进程并发。"
        "推理为 B 窗预热后每槽串行决策与反馈，单位 ms。通信为估算字节/槽。完整率、期末积压、净效用、"
        "尝试量和两档达标率见 summary.csv。训练乘子见 selection.csv，评价仅载入确定性演员。",
        "",
        "| 控制器 | Work % | BV % | DV % | 常规分段 % | 热点同步 % | 热点分段 % | 训练 s | 均值 / P95 | B/槽 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for p in ALL:
        a = data["summary"]
        g = a[a.policy==p].sort_values(SCENE)
        r = g.iloc[0]
        c = data["cost"].set_index("policy").loc[p]
        sec = f"{c.train_s:.2f}" if p in TRAIN else "—"
        sides = " | ".join(f"{v:.4f}" for v in g.work_pct.iloc[1:])
        lines.append(f"| {p} | {r.work_pct:.4f} | {r.bv_pct:.4f} | {r.dv_pct:.4f} | {sides} | {sec} | {c.mean_ms:.3f} / {c.p95_ms:.3f} | {c.regular_B_slot:.2f} |")
    lines += ["","## 解释范围","",
        "三窗共享种子，先按种子平均 Work 并合并违约与尝试计数。仅常规同步四项构成开发主族。"
        "其余场景各自校正，仅供探索。热点为固定合成压力，不能外推为上海实网热点。"
        "去 Leak 同时移除输入和显式惩罚，保留物理干扰和 Full 建边。"
        "这里的单线程时间仅供开发比较。正式 E5 与最终留出尚未运行。"
        "原短时回归算例的性能损失见 REGRESSION.md。",""]
    (OUT/"DECISIONS.md").write_text("\n".join(lines),encoding="utf8")


def main():
    init()
    m,ev,sel = audit_inputs()
    data = tables(ev,sel)
    print(data["primary_and_stress"].round(5).to_string(index=False),flush=True)
    cfg = dict(posthoc="Regular synchronous path only. Recompute segmented DV on frozen decisions.",
               components={"runs":sha256(OUT/"runs/manifest.json")},paired_unit="seed",
               bootstrap=dict(draws=B,seed=RNG,percentiles=[.025,.975]),
               test="exact two-sided paired sign flips, Holm within each set of four",
               primary="regular synchronous Work pp, windows averaged within seed",
               risks="sum counts within seed across 3 windows, then average rates across seeds",
               timing=dict(window="B",warmup="val",slots=H,rotation="seed index",
                           includes="act and observe_feedback",excludes="environment, network, waiting"),
               checkpoint="actor only; evaluation lam_b/lam_d are inactive initial values. See selection.csv for training multipliers")
    run = Run(OUT,"Wave2B",SEEDS,cfg)
    run.data["config"].update(m["config"])
    run.flush()
    times = benchmark(ev)
    data['same_actions'] = same_actions(ev)
    cost = times.groupby("policy").ms.agg(mean_ms="mean",p95_ms=lambda x:x.quantile(.95))
    cost = cost.join(sel.groupby("policy")[["train_s","cpu_s","parameters","val_joint21","updates"]].mean())
    cost = cost.join(ev[~ev.segmented].groupby(["policy","hot"]).bytes_slot.mean()
                     .unstack().rename(columns={False:"regular_B_slot",True:"hot_B_slot"}))
    data.update(timing_frames=times,cost=cost.loc[ALL].reset_index())
    decision_note(data)
    for name,table in data.items():
        file = name+".csv"
        run.plan(file,len(table))
        table.to_csv(OUT/file,index=False)
    for name in ("PROTOCOL.md","tests.txt","initial-tests.txt","REGRESSION.md","DECISIONS.md"):
        if (OUT/name).exists():
            run.data["outputs"][name] = dict(sha256=sha256(OUT/name))
    run.finish()
    verify_files(OUT)


if __name__=="__main__":
    main()
