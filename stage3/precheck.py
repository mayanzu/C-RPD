"""Check all controller interfaces on synthetic or training-only observations before evaluation."""
from stage3.suite import *


def precheck():
    init()
    jobs=grid()
    assert sorted({j["seed"] for j in jobs})==SEEDS
    assert all(j["sim"].seed==j["seed"]+100*int(j["exp"][1]) for j in jobs)
    signatures=set()
    tested=set()
    for j in jobs:
        ident=json.dumps({k:v for k,v in j.items() if k not in ("id","condition")},sort_keys=True,default=encode)
        assert ident not in signatures
        signatures.add(ident)
        if j["seed"]!=SEEDS[0]:
            continue
        e=int(j["exp"][1])
        # Training windows are used even for checking the interface to a held-out trace.
        s=200000+100*e
        j=dict(j,seed=200000,sim=replace(j["sim"],seed=s,slots=30),train_seeds=[10000+100*s],
               validation_seed=5000+100*s)
        p=j["policy"]
        key=e,p,j["condition"] if e in (3,6) else j["sim"].drift_mode,j["stress"]
        if key in tested:
            continue
        tested.add(key)
        ctrl=controller(j)
        if e in (3,4):
            if j["train_epochs"]:
                episode(j,ctrl,"train")
                actor(ctrl).state_dict()
            if e==4:
                for clock in j["clocks"]:
                    episode(j,ctrl,"val",clock=clock)
            elif not j["train_epochs"]:
                env=environment(j,"train")
                obs=env.reset()
                for _ in range(12):
                    obs,fb,_=env.step(ctrl.act(obs))
                    ctrl.observe_feedback(fb)
        else:
            for clock in j["clocks"]:
                episode(j,ctrl,clock=clock)
    print("Training-only preflight OK",len(jobs),len(tested),flush=True)


if __name__=="__main__":
    precheck()
