"""E3 event-disjoint sensitivity. Refit GNN-Fast keeping its original evaluation episode."""
from __future__ import annotations
from pathlib import Path
import argparse, copy, hashlib, sys, json
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from experiments.run_suite import (PhysicalConfig,SimConfig,ChannelConfig,MultiCellWPTMECEnv,
                                    evaluate_policy,torch)
from crpd import traces

from crpd.provenance import scenario


def run(seed):
    torch.set_num_threads(1)
    case = scenario(3, seed)
    cfg, chan, sim = case["phys"], case["chan"], case["sim"]
    bin_fn=traces._bin_events_to_matrix
    test=[]
    starts=[]
    hashes=[]

    def disjoint(events,num_users,slots,arrival_rate,gen,*,trace_split="all"):
        # Indices are positions in a stable sort by creation time before user hashing.
        assert trace_split=="all" and len(events)==7439
        count=max(int(round(arrival_rate*slots*num_users)),slots)
        if slots == 300:
            offset=int(copy.deepcopy(gen).integers(0,len(events)-count+1))
            test.append((offset,offset+count))
            mat,raw=bin_fn(events,num_users,slots,arrival_rate,gen)
            hashes.append(hashlib.sha256(mat.tobytes()).hexdigest())
            return mat,raw
        assert slots==150 and count==1080
        lo,hi=test[0]
        # All valid contiguous starts, keeping both earlier and later non-test records.
        left=max(0,lo-count+1)
        right=max(0,len(events)-hi-count+1)
        rank=int(gen.integers(0,left+right))
        start=rank if rank<left else hi+rank-left
        assert start+count<=lo or start>=hi
        starts.append(start)
        events.sort(key=lambda pair:pair[0])
        # Exact length prevents a second RNG draw in the standard binner.
        return bin_fn(events[start:start+count],num_users,slots,arrival_rate,gen)

    traces._bin_events_to_matrix=disjoint
    try:
        reference=MultiCellWPTMECEnv(cfg,chan,sim,drop_unadmitted=False)
        reference.reset()
        measures=evaluate_policy("C-RPD-GNN-Fast",cfg,chan,sim,train_episodes=20,
                                 train_slots=150,fair_chassis=True,discrete_split=True,
                                 drop_unadmitted=False)
    finally:
        traces._bin_events_to_matrix=bin_fn
    assert len(test)==2 and test[0]==test[1] and hashes[0]==hashes[1] and len(starts)==20
    print("Verified disjoint windows and retrained seed",seed,flush=True)
    return {"exp":"E3-disjoint","seed":seed,"policy":"C-RPD-GNN-Fast","test_start":test[0][0],
            "test_end_exclusive":test[0][1],"training_starts":json.dumps(starts),
            "test_arrival_hash":hashes[0],"overlap":0,**measures}


def fingerprint():
    # Opt-in resume. Key by this experiment, the simulator, raw inputs and runtime.
    import platform
    h=hashlib.sha256(repr((platform.platform(),sys.version,np.__version__,torch.__version__)).encode())
    for f in [Path(__file__),ROOT/'experiments/run_suite.py',
              *sorted((ROOT/'src/crpd').glob('*.py')),*sorted((ROOT/'data/raw').rglob('*.csv'))]:
        h.update(f.relative_to(ROOT).as_posix().encode())
        h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()

def cached(seed,folder):
    if folder is None:
        return run(seed)
    out=folder/f'{seed}.json'
    if out.exists():
        result=json.loads(out.read_text(encoding='utf8'))
        assert result['seed']==seed and result['overlap']==0
        return result
    result=run(seed)
    tmp=out.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,default=float),encoding='utf8')
    tmp.replace(out)
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=4)
    parser.add_argument("--out",type=Path,default=None)
    parser.add_argument("--checkpoint",action='store_true',help='Enable resume in .e3_cache next to the output CSV')
    from crpd.provenance import auxiliary
    args, seeds, manifest, filename = auxiliary(parser, __file__, csv_path=True)
    manifest.data["config"]["e3_disjoint"] = dict(episodes=20, train_events=1080,
        evaluation_events=2160, source_count=7439)
    manifest.plan(filename, len(seeds) * 1)
    folder=args.out.parent/'.e3_cache'
    if args.checkpoint or folder.is_dir():
        folder=folder/fingerprint()
        folder.mkdir(parents=True,exist_ok=True)
        print('Using E3 checkpoints',folder,flush=True)
    else:
        folder=None
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(cached,s,folder) for s in seeds]
        rows=[f.result() for f in as_completed(futures)]
    pd.DataFrame(rows).sort_values("seed").to_csv(args.out,index=False)
    manifest.finish()
