"""Frozen chronological pools. The row ID is zero based after header removal."""
import csv
import hashlib
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CUTS = {"alibaba_gpu_v2023_pods.csv": (0,3119,5279,7439),
        "bupt_shanghai_20150802.csv": (0,1166,1555,1944)}
BLOCKS = dict(D1=220000,D2=240000,D3=260000,D5=300000)


def windows():
    frozen = {}
    for line in (ROOT/"data/trace_sha256.txt").read_text().splitlines():
        h, name = line.split()
        p = ROOT/"data/raw"/name
        assert hashlib.sha256(p.read_bytes()).hexdigest() == h
        if name not in CUTS:
            continue
        cuts = CUTS[name]
        with p.open(encoding="utf8",newline="") as fd:
            rows = list(csv.reader(fd))
        if name.startswith("alibaba"):
            assert rows.pop(0)[8] == "creation_time"
            times = [int(r[8]) for r in rows]
        else:
            times = [datetime.fromisoformat(r[7]) for r in rows]
        assert len(times) == cuts[-1]
        ids = sorted(range(len(rows)),key=times.__getitem__)
        pools = {}
        seen = set()
        for key, lo, hi in zip(("train","development","final"),cuts,cuts[1:]):
            index = ids[lo:hi]
            assert not seen.intersection(index)
            seen.update(index)
            if lo:
                assert times[ids[lo-1]] < times[index[0]]
            digest = hashlib.sha256("".join(f"{i}\n" for i in index).encode()).hexdigest()
            pools[key] = dict(lo=lo,hi=hi,row_ids_sha256=digest)
        assert len(seen)==len(rows)
        frozen[name] = dict(sha256=h,pools=pools)
    assert len(frozen)==2
    return frozen


if __name__ == "__main__":
    for name, spec in windows().items():
        print(name, spec["sha256"])
        for pool, meta in spec["pools"].items():
            print(pool,meta)
