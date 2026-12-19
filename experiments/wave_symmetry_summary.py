"""Crosscheck the two finite-window risk criteria and the previous paired D2 arms."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"src")]
from experiments.wave_symmetry import F,PREV,RULE,NAMES,BUFFERS,flags,choose,summary,grid,wc
from experiments.verify_results import verify_files
from crpd.provenance import Run,sha256
import pandas as pd
import numpy as np


def read(tag,winner=None):
    m=verify_files(F/tag)
    assert m["plans"]["episodes.csv"]["cases"]==grid(tag,winner)
    df=pd.read_csv(F/tag/"episodes.csv",float_precision="round_trip")
    meta=pd.DataFrame(grid(tag,winner))
    pd.testing.assert_frame_equal(df[list(meta)],meta,check_dtype=False)
    for r in df.itertuples():
        assert flags(r.scheduled_steps,r.bv_count,r.dv_count)==(r.joint21,r.joint11)
        assert r.joint11<=r.joint21
        assert r.scheduled_steps==r.missing+r.pending+r.observed
        assert r.missing<=r.at_risk and (r.stress or r.missing==0)
        assert r.actual_tx_steps==r.rate_labels
        assert r.conservation_err_pct<1e-7
    if tag=="D1":
        assert choose(df)==m["selected"]
    else:
        assert winner==m["config"]["winner"] and m["config"]["parent_d1"]==sha256(F/"D1/manifest.json")
    return df


def interactions(df):
    old=PREV/"D2"
    verify_files(old)
    ref=pd.read_csv(old/"episodes.csv",float_precision="round_trip")
    labels={"None0":0,"F6":6,"F8":8}
    ref=ref[ref.policy.isin(labels)].copy()
    ref["buffer"]=ref.policy.map(labels)
    ref["joint21"],ref["joint11"]=zip(*(flags(r.scheduled_steps,r.bv_count,r.dv_count) for r in ref.itertuples()))
    new=df.copy()
    new["buffer"]=new.policy.str.split("+",regex=False).str[-1].astype(int)
    keys=["seed","delay","noise","stress","buffer"]
    measures=["work_pct","full_pct","net_j_slot","scheduled_steps","battery_viol_pct","deadline_viol_pct","joint21","joint11"]
    y=new.set_index(keys).sort_index()
    x=ref.set_index(keys).sort_index()
    pd.testing.assert_index_equal(x.index,y.index)
    for k in ["arrived_bits","simulation_seed","load"]:
        np.testing.assert_allclose(x[k],y[k],rtol=0,atol=1e-8)
    z=y[measures]-x[measures]
    # Difference-in-differences on the same seed, error pair and censoring condition.
    base=z.xs(0,level="buffer")
    diff=z-base.reindex(z.index.droplevel("buffer")).to_numpy()
    matched=pd.concat([x[measures].add_prefix("previous_"),y[measures].add_prefix("current_"),
                       z.add_prefix("delta_"),diff.add_prefix("interaction_")],axis=1)
    return matched.reset_index().rename(columns={"seed":"d2_index"})


def main():
    d1=read("D1")
    winner=choose(d1)
    d2=read("D2",winner)
    contrasts=interactions(d2)
    a=summary(d1,["policy"])
    for ch in ("sl","dl"):
        sub=summary(d1[d1.channel==ch],["policy"]).set_index("policy")
        for k in ["joint21","joint11","work_pct"]:
            a[ch+"_"+k]=a.policy.map(sub[k])
    a.insert(0,"stage","D1")
    b=summary(d2,["stress","policy"])
    b.insert(0,"stage",np.where(b.stress,"D2 missing","D2 normal"))
    data=pd.concat([a,b.drop(columns="stress")],ignore_index=True)
    run=Run(F,"Wave2A5",sorted(set(d1.seed)|set(d2.seed)),dict(
            selection_rule=RULE,winner=winner,components={t:sha256(F/t/"manifest.json") for t in ("D1","D2")},
            prior_d2=sha256(PREV/"D2/manifest.json"),thresholds_pct=[[2,1],[1,1]],
            interaction_definition="(winner-originalFS) at buffer b minus (winner-originalFS) at zero buffer, same D2 index and scenario"))
    run.plan("summary.csv",len(NAMES)+2*len(BUFFERS))
    run.plan("interaction.csv",len(d2))
    data.to_csv(F/"summary.csv",index=False)
    contrasts.to_csv(F/"interaction.csv",index=False)
    for name in ("PROTOCOL.md","tests.txt"):
        run.data["outputs"][name]=dict(sha256=sha256(F/name))
    run.finish()
    verify_files(F)
    print(data[["stage","policy","joint21","joint11","work_pct","full_pct","battery_viol_pct","deadline_viol_pct","sl_joint21","dl_joint21","sl_joint11","dl_joint11"]].round(4).to_string(index=False))


if __name__=="__main__":
    main()
