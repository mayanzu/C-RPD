"""Verify the public release or the full evidence archive, and rebuild article assets."""
from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys

root = Path(__file__).resolve().parent
full = (root / "audit.py").is_file()
if not __debug__:
    raise RuntimeError("Enable assertions")
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"


def development():
    from stage3.tables import read
    from experiments.wave_graph_report import contrasts

    def data(name):
        return read(root / "results/development" / (name + ".csv"))

    text = Path("paper/main.tex").read_text(encoding="utf8").replace(" ", "") if full else ""
    counts = {"Original-FS": (83,63), "Original-Equal": (91,79),
              "Raised-FS": (90,73), "Raised-Equal": (93,87)}
    for label, group in data("wave2a5/D1/episodes").groupby("policy"):
        assert len(group) == 100
        grid, rule = label.split("-")
        row = [grid, "Fixed-Share" if rule == "FS" else rule]
        cols = ["work_pct", "full_pct", "battery_viol_pct", "deadline_viol_pct"]
        row.extend(f"{x:.3f}" for x in group[cols].mean())
        row.extend(str(int(group[c].sum())) for c in ("joint21", "joint11"))
        assert tuple(map(int, row[-2:])) == counts.pop(label)
        if full:
            assert "&".join(row) in text, row
    assert not counts
    d2 = data("wave2a5/D2/episodes")
    for suffix, work, count in [("6",35.019,39), ("8",34.294,40)]:
        g = d2[d2.policy == "Raised-Equal+" + suffix]
        a, b = g[~g.stress], g[g.stress]
        assert len(a) == len(b) == a.joint21.sum() == 40
        assert round(a.work_pct.mean(),3) == work and b.joint11.sum() == count
    cuts = data("wave2a/D3/cuts").query("payload=='proxy' and source_ms==2 and cut=='split_bneck4'")
    z = cuts.groupby("target_ms")[["states","deadline","energy","feasible"]].sum()
    assert z.loc[2].tolist() == [54474,53439,1035,0] and z.loc[5,"feasible"] == 418
    states = data("wave2a/d3_counterfactuals").query("payload=='rgb32' and alternative=='early_exit_bneck2'")
    cols = ["split_device_uj","alternative_device_uj","split_post_uj","alternative_post_uj"]
    assert states[cols].mean().round(2).tolist() == [64.87,14.55,28.71,78.83]
    runs = data("wave2a/D3/episodes").query("payload=='rgb32' and ms==5")
    assert runs.groupby("mode").work_pct.mean().round(3).tolist() == [5.104,4.956]
    actions = data("wave2a/d3_execution").query("payload=='rgb32' and ms==5")
    t = actions.pivot(index="cut",columns="mode",values="actions").fillna(0)
    assert (t.mixed-t.binary).to_dict() == {"early_exit_bneck2":-868,"full_remote":-175,"split_bneck4":311}
    g = contrasts(data("wave2b/by_seed"))[0].query("primary")
    assert g.delta_pp.round(3).tolist() == [-.038,-.049,0.,.009]
    assert g.p_holm.round(3).iloc[-1] == .461
    assert g[["low","high"]].round(3).values[[0,1,3]].tolist() == [[-.233,.130],[-.127,.003],[.001,.019]]
    tiers = data("wave2a/D5/tiers")
    assert len(tiers) == 880 and tiers.admit_abs_bits.abs().max() < 4.42e-5
    assert tiers.secondary_gap_pct.abs().max() < 4.02e-7
    f = data("wave2a/d5_paired").query("setting=='native'")
    assert len(f) == 40 and (f.delta_bits > 1e-7).sum() == 17
    assert len(data("wave2a/d5_retry")) == 3 and round(f.delta_bits_pct.mean(),2) == .56
    for frame, vals in [(f,[2.73,5.58]), (f[f.users==8],[5.71,12.04])]:
        assert frame[["opt_gap_pct","opt_upper_gap_pct"]].mean().round(2).tolist() == vals
    print("PASS development table and Appendix D checks D1-D5", flush=True)


def aggregate():
    from stage3.tables import summarize, read, TABLES, init, pd
    init()
    if full:
        out = summarize()
        assert set(TABLES.glob("*.csv")) == {TABLES/(n+".csv") for n in out}
        rows = out["by_seed"]
    else:
        from stage3.tables import contrast, summaries, calibration, events, arrival_coverage, OUT
        rows = read(TABLES / "by_seed.csv")
        assert len(rows) == 2210 and rows.rate_labels.eq(rows.actual_tx_steps).all()
        assert rows.conservation_err_pct.abs().max() < 1e-7
        paired, seeds = contrast(rows)
        experts, mixture, physical = calibration(rows)
        ev = read(OUT / "events.csv")
        out = dict(summary=summaries(rows), paired_intervals=paired, primary=paired[paired.primary],
                   seed_deltas=seeds, calibration_experts=experts, calibration_mixture=mixture,
                   physical=physical, events_aligned=events(ev), shock=arrival_coverage(ev))
    for name, df in out.items():
        pd.testing.assert_frame_equal(df.reset_index(drop=True),read(TABLES/(name+".csv")),
                                      check_dtype=False,rtol=1e-10,atol=1e-10)
    print("PASS",len(out),"recomputed CSVs,",len(rows),"rows",flush=True)
    print(out["primary"][["a","b","delta","low","high","holm"]].to_string(index=False),flush=True)


def publish():
    expected = json.loads(Path("provenance/article.json").read_bytes())
    out = root / "build"
    if out.exists():
        raise FileExistsError("Keep existing output safe. Rename build/ first.")
    shutil.copytree("paper",out/"paper",ignore=shutil.ignore_patterns("__pycache__"))
    (out/"paper/figures").mkdir(exist_ok=True)
    inputs = out / "results/final"
    shutil.copytree("results/final/tables",inputs/"tables")
    (inputs/"performance").mkdir()
    for n in ["events.csv", "training.csv"]:
        shutil.copyfile("results/final/performance/"+n,inputs/"performance"/n)
    for script in ("typeset.py", "plot_figures.py"):
        subprocess.run([sys.executable,"-B",str(out/"paper"/script)],cwd=out,check=True)
    differences = [n for n,h in expected.items() if hashlib.sha256((out/n).read_bytes()).hexdigest()!=h]
    assert all(n.startswith("paper/figures/") and not n.endswith("fig1_architecture.pdf") for n in differences), differences
    if differences:
        print("WARNING: plot PDF bytes differ from the reference environment. Inspect:",differences,flush=True)
    else:
        print("PASS",len(expected),"current LaTeX inputs and generated assets",flush=True)
    for name in (("main","scis_supplementary") if full else ()):
        subprocess.run(["latexmk","-pdf","-interaction=nonstopmode","-halt-on-error",name+".tex"],
                       cwd=out/"paper",check=True)
    if differences:
        raise RuntimeError("Exact plot file comparison failed. Check font and library versions.")


if __name__ == "__main__":
    import argparse
    os.chdir(root)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Skip figure rendering and typesetting.")
    args = parser.parse_args()
    if full:
        subprocess.run([sys.executable,"-B","audit.py","--require-inputs"],check=True)
    else:
        entries = Path("SHA256SUMS").read_text(encoding="utf8").splitlines()
        for line in entries:
            digest, name = line.split("  ", 1)
            path = (root / name).resolve()
            assert path.is_relative_to(root) and hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
        print("PASS", len(entries), "release files", flush=True)
    development()
    aggregate()
    if not args.check_only:
        publish()

