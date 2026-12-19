"""Read-only manifest verification, physical accounting and paired replay checks."""
from __future__ import annotations
from pathlib import Path
import argparse
import sys
import json
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from crpd.provenance import sha256, describe
from crpd import timing

KEYS = ("work_pct", "battery_viol_pct", "deadline_viol_pct")
OPT = "C-RPD-Opt"
FAST = "C-RPD-GNN-Fast"
PRIOR = "C-RPD-FastPrior"
GNN = "C-RPD-GNN"
COMPARISONS = [
    (1, "3gpp_inf_sl", OPT, "BinaryOFDMA"),
    *[(2, mode, OPT, other) for mode in ("stationary","step","sinusoidal")
      for other in ["WDRO-Cantelli","EmpBernstein-DRO","EmpBernstein-Exp"]+
      (["EKF-RPD","C-RPD-Opt-Rand"] if mode=="step" else [])],
    (3,None,GNN,"BinaryOFDMA"),(3,None,GNN,"SplitGreedy"),(3,None,FAST,"BinaryOFDMA"),
    (3,None,OPT,"BinaryOFDMA-Fair"),(3,None,FAST,"BinaryOFDMA-Fair"),
    *[(4,None,FAST,other) for other in ["MAPPO-GAT-Safe",PRIOR,"WDRO-Cantelli","EmpBernstein-DRO","MAPPO-GAT-Clip","MAPPO-GAT"]],
    *[(5,n,GNN,PRIOR) for n in [50,200,500,1000]],
    (6,None,OPT,"C-RPD-BatOnly"),(6,None,OPT,"C-RPD-RateDelayOnly"),
    (6,None,"C-RPD-DelayedOCV-Adap","C-RPD-DelayedOCV")]
SCHEMAS = {
    "pilot_results": ["channel","policy"],
    "e1_results": ["channel","policy"],
    "e2_results": ["drift_mode","policy"],
    "e3_results": ["policy"],
    "e4_results": ["policy"],
    "e5_results": ["users","policy"],
    "e6_results": ["ablation"],
    "e5_superframe": ["superframe_interval"],
    "p2110b_cutoff_results": ["channel","enforce_cutoff","policy"],
    "delta_max_sensitivity": ["cap_uj","policy"],
    "long_horizon_precharge": ["arrival_rate","policy"],
    "b_init_sensitivity": ["b_init","policy"],
    "e2_single_gamma": ["gamma","policy"],
    "low_load_stability": ["drift_mode","drop_unadmitted","policy"],
}


def verify_timing(d, plan, runtime):
    f = pd.read_csv(d / "e5_timing_frames.csv", float_precision="round_trip")
    assert runtime["torch_threads"] == runtime["interop_threads"] == 1
    assert runtime["parent_pid"] != runtime["pid"]
    assert all(v == "1" for v in runtime["thread_env"].values())
    groups = f.groupby(timing.GROUP)
    assert set(groups.groups) == {tuple(c[k] for k in timing.GROUP) for c in plan["cases"]}
    for _, part in groups:
        start = plan["warmup"]
        assert list(part.slot) == list(range(start, start + plan["samples"]))
    for row in f.itertuples():
        for times, maximum in [(row.phase_a_ms, row.a_max_ms), (row.phase_b_ms, row.b_max_ms)]:
            v = json.loads(times)
            assert len(v) == row.cells and min(v) >= 0 and max(v) == maximum
        assert 0 <= row.gat_forward_ms <= row.central_ms
        assert row.barrier_ms <= row.serial_ms + 1e-6
    np.testing.assert_allclose(f.barrier_ms, f.a_max_ms + f.central_ms + f.b_max_ms, atol=1e-9)
    expected = timing.summarize(f, plan["budget_ms"])
    pd.testing.assert_frame_equal(expected, pd.read_csv(d / "e5_timing_summary.csv"),
                                  check_dtype=False, atol=1e-9, rtol=1e-10)


def verify_files(d):
    if not __debug__:
        raise RuntimeError("Run without -O so physical assertions are enabled")
    m = json.loads((d / "manifest.json").read_text(encoding="utf8"))
    assert m["schema"] == 1 and m["status"] == "complete" and m["plans"]
    assert m["seeds"] and sorted(set(m["seeds"])) == m["seeds"]
    assert set(m["plans"]) == {p.name for p in d.glob("*.csv")}
    assert set(m["plans"]) <= set(m["outputs"])
    if m["tag"] in ("Stage3", "FinalPerformance", "FinalE5"):
        for rel, digest in m["extra_sources"].items():
            path = (ROOT / rel).resolve()
            assert path.is_relative_to(ROOT.resolve()) and sha256(path) == digest, rel
        if m["tag"] == "Stage3":
            assert m["config"]["protocol"] == sha256(d / "FREEZE.md")
            assert set(m["config"]["components"]) == {"performance", "E5"}
            actual = {p.relative_to(d).as_posix() for directory in ("figures","tables")
                      for p in (d / directory).glob("*") if p.is_file()}
            assert actual == set(m["assets"])
            for rel, info in m["assets"].items():
                path = (d / rel).resolve()
                assert path.is_relative_to(d.resolve()) and describe(path) == info, rel
            assert all(m["assets"]["tables/"+k] == m["outputs"][k] for k in m["plans"])
        else:
            parts = (d / "parts").resolve()
            assert parts.is_relative_to(d.resolve())
            assert set(m["parts"]) == {p.name for p in parts.iterdir()}
            for name, digest in m["parts"].items():
                path = (parts/name).resolve()
                assert path.is_relative_to(parts) and sha256(path)==digest, name
            if m["tag"] == "FinalPerformance":
                import gzip, hashlib
                payload = gzip.decompress((d/"jobs.json.gz").read_bytes())
                assert hashlib.sha256(payload).hexdigest() == m["config"]["grid_sha256"]
                jobs = json.loads(payload)
                assert len(m["completed"]) == len(jobs)
                for j in jobs:
                    assert m["parts"][f"{j['id']:04}.json.gz"] == m["completed"][str(j["id"])]
                    assert j["seed"] in m["seeds"]
            else:
                frames = pd.read_csv(d/"e5_timing_frames.csv",float_precision="round_trip")
                assert (frames.mlp_forward_ms <= frames.central_ms).all()
                assert (frames.loc[frames.policy!="C-RPD-MLP","mlp_forward_ms"]==0).all()
                assert (frames.loc[frames.policy!="GNN-Full","gat_forward_ms"]==0).all()
    if m["tag"] == "D4":
        base = d.parent.resolve()
        fits = m["fit_sha256"]
        assert sha256(base / "PROTOCOL.md") == m["config"]["protocol_sha256"]
        assert fits and set(fits) == {f.relative_to(base).as_posix() for f in (base / "fits").glob("*/*")}
        assert len(fits) == 2 * m["plans"]["selected.csv"]["expected_rows"]
        for rel, digest in fits.items():
            path = (base / rel).resolve()
            assert path.is_relative_to(base / "fits") and sha256(path) == digest, rel
    if m["tag"] in ("Wave2A", "Wave2A5", "Wave2B", "Stage3"):
        for subfolder, expected in m["config"]["components"].items():
            child = (d / subfolder).resolve()
            assert child.is_relative_to(d.resolve()) and child != d.resolve()
            assert sha256(child / "manifest.json") == expected
            component = verify_files(child)
            if m["tag"] == "Stage3":
                assert component["tag"] == {"E5":"FinalE5","performance":"FinalPerformance"}[subfolder]
                assert component["seeds"] == m["seeds"] and component["input_sha256"] == m["input_sha256"]
                for key in ("protocol","windows"):
                    assert component["config"][key] == m["config"][key]
            if m["tag"] == "Wave2B":
                assert component["tag"] == "D4" and component["seeds"] == m["seeds"]
                assert all(m["config"][k] == v for k, v in component["config"].items())
    for part, key in [("frames", "frame_sha256"), ("states", "state_sha256")]:
        if key in m:
            recorded = m[key]
            assert recorded and set(recorded) == {p.name for p in (d / part).glob("*.gz")}
            for filename, digest in recorded.items():
                assert sha256(d / part / filename) == digest, filename
    if m["tag"] != "legacy":
        from crpd.provenance import source_hashes
        if m["source_sha256"] != source_hashes():
            print("Source tree differs from run snapshot. Reproduce at", m["git_commit"])
    for name, h in m["input_sha256"].items():
        path = (ROOT / name).resolve()
        assert path.is_relative_to((ROOT / "data").resolve()) and sha256(path) == h, name
    for name, info in m["outputs"].items():
        assert Path(name).name == name and describe(d / name) == info, name
        if name not in m["plans"]:
            continue
        plan = m["plans"][name]
        assert info["rows"] == plan["expected_rows"] > 0, name
        if "seeds" in info:
            assert info["seeds"] == m["seeds"], name
        if "jobs" in plan:
            expected = pd.DataFrame([job["meta"] for job in plan["jobs"]])
            actual = pd.read_csv(d / name)
            # Mixed numeric/categorical sweep labels round-trip through CSV as text.
            if name == "e6_results.csv":
                expected["gamma"] = expected.gamma.astype(str)
            pd.testing.assert_frame_equal(actual[list(expected)], expected,
                                          check_dtype=False, check_exact=False, rtol=1e-12)
            assert sorted({j["sim"]["seed"] for j in plan["jobs"]}) == plan["simulation_seeds"]
        if name == "e5_timing_frames.csv":
            verify_timing(d, plan, m["runtime"])
    return m


def audit(d):
    m = verify_files(d)
    if m["tag"] in ("FinalE5", "FinalPerformance", "Stage3"):
        print(f"PASS {m['tag']} | {len(m['seeds'])} paired seeds | artifacts, inputs and manifest tree")
        return
    seeds = m["seeds"]
    cfg = m["config"]
    phys = cfg["physical"]
    active = 1000 * phys["active_wpt_max_s"]
    total = active + 1000 * phys["precharge_max_s"]

    def aligned(f, col, val):
        x = f.loc[f[col] == val].sort_values("seed").set_index("seed")
        assert list(x.index) == seeds, (col, val)
        return x

    def read(name):
        return pd.read_csv(d / (name + ".csv"))

    rows = []
    for name, cols in SCHEMAS.items():
        if name + ".csv" not in m["plans"]:
            continue
        f = read(name)
        n = len(f)
        assert all(sorted(v.seed) == seeds for _, v in f.groupby(cols)), name
        assert n == f.groupby(cols).ngroups * len(seeds)
        for k in [*KEYS,"ontime_work_pct","partial_drop_pct","end_queued_pct","early_exit_saved_pct",
                  "offload_deadline_viol_pct","max_rf_active_ms","max_rf_total_ms"]:
            assert f[k].between(-1e-9,100+1e-9).all(), (name,k)
        assert (f.rate_labels == f.actual_tx_steps).all()
        assert (f.actual_tx_steps+f.censored_offload_steps == f.offload_steps).all()
        assert (f.censored_offload_steps>=0).all() and (f.offload_steps<=f.scheduled_steps).all()
        assert (f.ontime_work_pct <= f.work_pct+1e-9).all()
        if "policy" in f:
            assert (f.loc[f.policy == "C-RPD-Opt-Binary","mixed_steps"] == 0).all()
        assert (f.max_rf_active_ms<=active+1e-10).all() and (f.max_rf_total_ms<=total+1e-10).all()
        np.testing.assert_allclose(f.work_pct+f.early_exit_saved_pct+f.partial_drop_pct+f.end_queued_pct,
                                   100,rtol=0,atol=1e-7)
        assert f.conservation_err_pct.max()<1e-7
        rows.append({"file":name, "rows":n, "groups":n//len(seeds), "attempts":f.scheduled_steps.sum(),
                     "rate_labels":f.rate_labels.sum(),"censored":f.censored_offload_steps.sum(),
                     "frame_clamps":f.frame_clamps.sum(),"rf_active_max_ms":f.max_rf_active_ms.max(),
                     "rf_total_max_ms":f.max_rf_total_ms.max(),"max_conservation_error_pct":f.conservation_err_pct.max()})
    audit_table=pd.DataFrame(rows)
    if rows:
        print(audit_table.to_string(index=False))
    if "e4_learning_curves.csv" in m["plans"]:
        curves = read("e4_learning_curves")
        episodes = m["plans"]["e4_learning_curves.csv"]["episodes"]
        assert all(sorted(g.episode) == list(range(1, episodes+1)) for _,g in curves.groupby(["seed","policy"]))
        assert all(sorted(g.seed.unique()) == seeds for _,g in curves.groupby("policy"))
    e = {i:read(f"e{i}_results") for i in range(1,7) if f"e{i}_results.csv" in m["plans"]}
    for suite in e:
        f=e[suite].query("policy==@OPT")
        assert (f.bat_nobs==f.scheduled_steps).all() and (f.rate_nobs==f.actual_tx_steps).all()
        assert (f.battery_viol_pct*f.scheduled_steps/100<=f.bat_misses+f.rate_misses+1e-7).all(),suite
        assert (f.deadline_viol_pct*f.scheduled_steps/100<=f.rate_misses+f.censored_offload_steps+1e-7).all(),suite
    if 5 in e:
        for k in [*KEYS,"step_time_mean_ms","step_time_p99_ms"]:
            x=aligned(e[5].query("users==1000"),"policy",GNN)
            y=aligned(read("e5_superframe"),"superframe_interval",1)
            np.testing.assert_allclose(x[k],y[k],rtol=0,atol=1e-9)
    if "e3_disjoint.csv" in m["plans"]:
        ext=read("e3_disjoint").sort_values("seed")
        assert ext.seed.tolist()==seeds and (ext.overlap==0).all()
        spec=cfg["e3_disjoint"]
        width=spec["train_events"]
        for row in ext.itertuples():
            starts=json.loads(row.training_starts)
            assert len(starts)==spec["episodes"] and row.test_end_exclusive-row.test_start==spec["evaluation_events"]
            assert all(0<=v<=spec["source_count"]-width and
                       (v+width<=row.test_start or v>=row.test_end_exclusive) for v in starts)
        assert (ext.rate_labels==ext.actual_tx_steps).all() and (ext.max_rf_active_ms<=active+1e-10).all()
        assert (ext.max_rf_total_ms<=total+1e-10).all() and (ext.conservation_err_pct<=1e-7).all()
    print(f"PASS {m['tag']} | {len(m['plans'])} tables | {len(seeds)} replicate(s) | hashes and accounting")
    if m["tag"] != "legacy":
        return
    j=aligned(e[2].query("drift_mode=='step'"),"policy",OPT)
    for k in ("battery","rate"):
        f=aligned(read("calibration_audit"),"channel",k)
        for col in KEYS:
            np.testing.assert_allclose(f[col],j[col],rtol=0,atol=1e-9)
        key="bat" if k=="battery" else "rate"
        assert (f.misses==j[key+"_misses"]).all() and (f.n==j[key+"_nobs"]).all()
        assert (f.misses<=f.weighted+f.disagreement+1e-8).all()
        assert (f.weighted<=f.weighted_bound+1e-8).all() and (f.misses<=f.mixture_bound+1e-8).all()
        for gamma in cfg["aci"]["expert_gammas"]:
            assert (f["expert_"+str(gamma)]<=.01*f.n+(.01+gamma+j[f"{key}_clip_{gamma}"])/gamma+1e-8).all()
    for i in (3,4):
        f=aligned(read("trace_audit"),"suite",i)
        for col in [*KEYS,"actual_tx_steps","frame_clamps","mixed_steps"]:
            np.testing.assert_allclose(f[col],aligned(e[i],"policy",OPT)[col],rtol=0,atol=1e-9)
        if i==4:
            assert f.arrival_hash.nunique()==1 and f.overlap.sum()==0
            for key,value in cfg["shanghai"].items():
                assert (f[key]==value).all()
    assert np.array_equal(ext.test_arrival_hash,aligned(read("trace_audit"),"suite",3).arrival_hash)
    rows=[]
    rng=np.random.default_rng(42)
    indices=rng.choice(len(seeds),size=(5000,len(seeds)),replace=True)
    for i,setting,a,b in COMPARISONS:
        f=e[i]
        if setting is not None:
            f=f.loc[f[{1:"channel",2:"drift_mode",5:"users"}[i]]==setting]
        for k in KEYS:
            z=(aligned(f,"policy",a)[k]-aligned(f,"policy",b)[k]).to_numpy()
            lo,hi=np.quantile(z[indices].mean(axis=1),(.025,.975))
            rows.append({"suite":i,"setting":setting,"A":a,"B":b,"metric":k,"mean":z.mean(),
                         "low":lo,"high":hi,"excludes_zero":bool(lo>0 or hi<0),"positive_seeds":int((z>0).sum())})
    for p in (FAST,"BinaryOFDMA-Fair"):
        for k in KEYS:
            z=(ext.set_index("seed")[k]-aligned(e[3],"policy",p)[k]).to_numpy()
            lo,hi=np.quantile(z[indices].mean(axis=1),(.025,.975))
            rows.append({"suite":3,"setting":"event-disjoint","A":"Disjoint GNN-Fast","B":p,"metric":k,"mean":z.mean(),
                         "low":lo,"high":hi,"excludes_zero":bool(lo>0 or hi<0),"positive_seeds":int((z>0).sum())})
    expected = read("paired_intervals")
    rebuilt = pd.DataFrame(rows)
    rebuilt["setting"] = rebuilt.setting.map(lambda x: str(x) if x is not None else np.nan)
    pd.testing.assert_frame_equal(rebuilt, expected, check_dtype=False, atol=1e-9, rtol=1e-10)
    pd.testing.assert_frame_equal(audit_table.query("file != 'pilot_results'").reset_index(drop=True),
                                  read("execution_checks"), check_dtype=False, atol=1e-9, rtol=1e-10)
    print(f"PASS | {len(rows)} paired intervals and independent archived replays")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--results",type=Path,default=ROOT/"results"/"legacy")
    audit(p.parse_args().results)
