"""Exploratory DL replication of the two D1 challengers highlighted by SL."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiments import wave_calibration as wc


def extra_jobs(tag):
    jobs=[]
    for scenario in ("step","random"):
        for p in ("Equal","Single05"):
            for s in range(220000,220010):
                jobs.append(dict(channel="dl",scenario=scenario,load=.025,delay=0,noise=0.,stress=False,
                                 policy=p,id=len(jobs),seed=s,simulation_seed=s+200))
    return jobs


if __name__=="__main__":
    wc.torch.set_num_threads(1)
    wc.main("D1",6,"wave2a/exploratory",extra_jobs("D1"))
