"""Check actual trace paths, overlap of pre-binning event windows, and Opt replay."""
from pathlib import Path
import sys, hashlib, csv, argparse, copy
import numpy as np
from dataclasses import replace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from crpd.config import SimConfig, PhysicalConfig, ChannelConfig, ACIConfig
from crpd.env import MultiCellWPTMECEnv
from crpd.controllers import CRPDOptController
from crpd import traces


def check(suite, i):
    split = suite == 3
    cfg = PhysicalConfig(static_power_w=.002, discrete_dvfs_hz=(375e6,750e6,1.125e9,1.5e9) if split else None)
    ch = ChannelConfig(model="3gpp_inf_sl" if split else "3gpp_inf_dl")
    sim = (SimConfig(slots=300,workload_mode="split_inference",arrival_source="alibaba_csv",
                     topology_source="eua_csv",seed=300+i) if split else
           SimConfig(slots=300,arrival_source="shanghai_csv",topology_source="shanghai_csv",
                     drift_mode="step",rate_error_bound=.15,reuse_overlap=.65,trace_split="test",seed=400+i))
    original = traces._bin_events_to_matrix
    windows = []
    def track(events, num_users, slots, arrival_rate, gen, *, trace_split="all"):
        if split:
            assert trace_split=="all"
            target = max(int(round(arrival_rate*slots*num_users)),slots)
            start = int(copy.deepcopy(gen).integers(0,len(events)-target+1))
            windows.append(set(range(start,start+target)))
        return original(events,num_users,slots,arrival_rate,gen,trace_split=trace_split)
    traces._bin_events_to_matrix = track
    record = {"suite":suite,"seed":i}
    def reset(simulation):
        env = MultiCellWPTMECEnv(cfg,ch,simulation,drop_unadmitted=not split)
        obs = env.reset()
        tr = traces.get_trace_provenance()
        assert all(tr[key]["real_csv"] for key in ("arrival","topology"))
        return env,obs,tr["arrival"]
    try:
        env,obs,meta = reset(sim)
        record.update(arrival=meta['source'],topology=sim.topology_source,source_count=meta["records"],
                      eval_count=meta["split_records"],eval_binned=meta["binned_arrivals"],
                      arrival_hash=hashlib.sha256(env.arrivals.tobytes()).hexdigest())
        if split:
            evaluation = windows[-1]
            training = set()
            for e in range(20):
                reset(replace(sim,slots=150,seed=10000+100*sim.seed+e))
                training.update(windows[-1])
            record.update(eval_window=len(evaluation),overlap=len(evaluation&training),
                          train_binned="",val_binned="")
        else:
            _,_,a = reset(replace(sim, trace_split="train",seed=10000+100*sim.seed))
            _,_,b = reset(replace(sim, trace_split="val",seed=5000+100*sim.seed))
            record.update(eval_window=meta['split_records'],overlap=0,train_binned=a['binned_arrivals'],val_binned=b['binned_arrivals'])
    finally:
        traces._bin_events_to_matrix = original
    ctrl = CRPDOptController(cfg,ACIConfig(),sim.users,discrete_split_model=sim.split_model if split else None)
    for _ in range(sim.slots):
        obs,fb,done = env.step(ctrl.act(obs))
        ctrl.observe_feedback(fb)
    metrics = env.metrics()
    for k in ["work_pct","battery_viol_pct","deadline_viol_pct","actual_tx_steps","frame_clamps","mixed_steps"]:
        record[k] = metrics[k]
    return record


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out", type=Path,default=ROOT/"results"/"trace_audit.csv")
    path=parser.parse_args().out
    rows=[]
    for suite in (4,3):
        for i in range(10):
            rows.append(check(suite,i))
            print(suite,i,rows[-1]['overlap'],rows[-1]['eval_binned'],flush=True)
    with path.open('w',encoding='utf-8',newline='') as fd:
        writer=csv.DictWriter(fd,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

