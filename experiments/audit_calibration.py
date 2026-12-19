"""Replay unbuffered E2 step runs and verify expert and mixture accounting."""
from pathlib import Path
import argparse, csv, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from crpd.config import SimConfig, PhysicalConfig, ACIConfig, ChannelConfig
from crpd.env import MultiCellWPTMECEnv
from crpd.controllers import CRPDOptController

from crpd.provenance import scenario


def replay(seed):
    case = scenario(2, seed)
    cfg, sim = case["phys"], case["sim"]
    env = MultiCellWPTMECEnv(cfg, case["chan"], sim)
    ctrl = CRPDOptController(cfg, ACIConfig(), sim.users)
    obs = env.reset()
    experts = [ctrl.aci.bat_calibrators[0], ctrl.aci.rate_calibrators[0]]
    paths = [[], []]
    for t in range(sim.slots):
        actions = ctrl.act(obs)
        w = [c.expert_weights.copy() for c in experts]
        a = [c.expert_alphas.copy() for c in experts]
        b = env.battery.copy()
        targets, radios = [], []
        for cell, action in enumerate(actions):
            ids = [u for u in env.cell_users[cell] if env.user_queues[u] and u not in action.user_ids]
            targets.append(min(ids, key=lambda u: env.observed_battery[u]) if ids else -1)
            radios.extend(u for u,y in zip(action.user_ids,action.remote_bits)
                          if y > 1e-9 and b[u] > cfg.startup_energy_j)
        obs, fb, done = env.step(actions)
        assert np.array_equal(env.wpt_targets, targets)
        assert (env.last_rf_active_s <= cfg.active_wpt_max_s+1e-14).all()
        assert (env.last_rf_total_s <= cfg.total_wpt_max_s+1e-14).all()
        valid = np.isfinite(fb["rate_overestimates"])
        assert np.array_equal(fb["rate_user_ids"][valid], radios)
        gain = sum(env.battery[u]-b[u] for u in targets if u >= 0)
        assert abs((b-env.battery).sum()+gain-fb["step_device_energy_j"]) < 1e-12
        ctrl.observe_feedback(fb)
        if not fb["bat_user_ids"].size:
            continue
        errors = []
        for h, (key,res,used,usedq,mask) in enumerate([
            ("battery","battery_residuals_j","used_battery_margins_j","used_bat_expert_margins",np.ones(len(valid),dtype=bool)),
            ("rate","rate_overestimates","used_rate_eps","used_rate_expert_margins",valid)
        ]):
            y = fb[res][mask]
            c = experts[h]
            if not len(y):
                errors.append(0)
                continue
            q = fb[usedq][mask]
            margins = fb[used][mask]
            assert np.allclose(q @ w[h],margins,rtol=1e-10,atol=1e-14)
            misses = y[:,None] > q+1e-12
            mix = y > margins+1e-12
            errors.append(int(mix.sum()))
            gap = (mix[:,None] & ~misses) @ w[h]
            count = misses.sum(axis=0)
            clip = c.expert_alphas-a[h]-c.gammas*(len(y)*c.alpha_target-count)
            paths[h].append((len(y),w[h],a[h],count,clip,int(mix.sum()),gap.sum()))
        assert fb["step_battery_violations"] <= sum(errors)
        assert fb["step_deadline_violations"] <= errors[1]+sum(
            int(np.sum(dec.remote_bits > 1e-9)) for dec in actions)-len(radios)
    metrics = env.metrics()
    for k, path in enumerate(paths):
        n,w,a,err,c,mix,gap = map(np.asarray,zip(*path))
        expert = experts[k]
        gam = expert.gammas
        z = a + gam
        assert mix.sum()==expert.total_errors and n.sum()==expert.total_updates
        assert np.allclose(np.maximum(c,0).sum(0),expert.pos_clip_remainder_sum,atol=1e-12)
        assert np.allclose(gam*(err.sum(0)-.01*n.sum()),a[0]-expert.expert_alphas+c.sum(0),atol=1e-12)
        cost = (w[0]*z[0]+(np.maximum(np.diff(w,axis=0),0)*z[1:]).sum(0)+(w*np.maximum(c,0)).sum(0))/gam
        bound = n.sum()*.01+cost.sum()
        weighted = (w*err).sum()
        assert weighted <= bound+1e-9 and mix.sum() <= weighted + gap.sum()+1e-9
        yield dict(seed=seed,channel=("battery","rate")[k],n=int(n.sum()),misses=int(mix.sum()),
                   weighted=weighted,disagreement=gap.sum(),weighted_bound=bound,mixture_bound=bound+gap.sum(),
                   work_pct=metrics["work_pct"],battery_viol_pct=metrics["battery_viol_pct"],
                   deadline_viol_pct=metrics["deadline_viol_pct"],
                   **{f"expert_{g}":int(v) for g,v in zip(gam,err.sum(0))})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=None)
    from crpd.provenance import auxiliary
    args, seeds, manifest, filename = auxiliary(parser, __file__, csv_path=True)
    manifest.plan(filename, len(seeds) * 2)
    records = []
    for s in seeds:
        records.extend(replay(s))
        print("Verified E2 seed",s,flush=True)
    with args.out.open("w", newline="",encoding="utf-8") as fd:
        writer = csv.DictWriter(fd,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    manifest.finish()
