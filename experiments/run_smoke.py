"""Fast end-to-end smoke test comparing C-RPD and CCF-B robust/learning baselines."""

from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from crpd.config import ACIConfig, ChannelConfig, PhysicalConfig, SimConfig
from crpd.conformal import DualChannelACI
from crpd.controllers import (
    CRPDOptController,
    EKFRPDController,
    NonRobustDPPController,
    StaticRPDController,
    WDROCantelliController,
)
from crpd.env import MultiCellWPTMECEnv
from crpd.gnn_marl import (
    CRPDGNNController,
    LyDROOController,
    PPOLagrangianBaseline,
    UnshieldedGATMAPPOController,
)


def build_trained_learning_pool(phys: PhysicalConfig, chan: ChannelConfig, sim: SimConfig, episodes: int = 5) -> dict[str, object]:
    """Pre-train learning controllers on independent training seeds before evaluation."""
    def make_train_env(ep: int) -> MultiCellWPTMECEnv:
        tsim = replace(sim, slots=50, drift_mode="stationary", rate_error_bound=0.05, seed=10_000 + sim.seed * 100 + ep)
        return MultiCellWPTMECEnv(phys, chan, tsim)

    lydroo = LyDROOController(phys, seed=sim.seed)
    lydroo.train_episodes(make_train_env, episodes=episodes)

    ppo_lag = PPOLagrangianBaseline(phys, seed=sim.seed)
    ppo_lag.train_episodes(make_train_env, episodes=episodes)

    mappo_gat = UnshieldedGATMAPPOController(phys, seed=sim.seed)
    mappo_gat.train_episodes(make_train_env, episodes=episodes)

    crpd_gnn = CRPDGNNController(phys, ACIConfig(alpha_battery=0.01, alpha_rate=0.01), sim.users, seed=sim.seed)
    crpd_gnn.train_episodes(make_train_env, episodes=episodes)
    return {
        "LyDROO": lydroo,
        "PPO-Lagrangian": ppo_lag,
        "MAPPO-GAT": mappo_gat,
        "C-RPD-GNN": crpd_gnn,
    }


def run_episode(
    controller_name: str,
    phys: PhysicalConfig,
    chan: ChannelConfig,
    sim: SimConfig,
    trained_pool: dict[str, object],
) -> dict[str, float]:
    env = MultiCellWPTMECEnv(phys, chan, sim)
    obs = env.reset()
    if controller_name == "NonRobustDPP":
        ctrl = NonRobustDPPController(phys, adaptive_precharge=True, optimize_tx_power=True)
    elif controller_name == "StaticRPD":
        ctrl = StaticRPDController(
            phys,
            margin_j=phys.battery_estimation_error_j,
            rate_scale=0.90,
            adaptive_precharge=True,
            optimize_tx_power=True,
        )
    elif controller_name == "EKF-RPD":
        ctrl = EKFRPDController(phys, sim.users, adaptive_precharge=True, optimize_tx_power=True)
    elif controller_name == "WDRO-Cantelli":
        ctrl = WDROCantelliController(phys, adaptive_precharge=True, optimize_tx_power=True)
    elif controller_name == "C-RPD-Opt":
        ctrl = CRPDOptController(phys, ACIConfig(alpha_battery=0.01, alpha_rate=0.01), sim.users)
    elif controller_name in trained_pool:
        ctrl = trained_pool[controller_name]
        if hasattr(ctrl, "aci"):
            ctrl.aci = DualChannelACI(sim.users, ACIConfig(alpha_battery=0.01, alpha_rate=0.01), per_user=False)
    else:
        raise ValueError(controller_name)

    t0 = time.perf_counter()
    done = False
    while not done:
        decisions = ctrl.act(obs)
        obs, fb, done = env.step(decisions)
        ctrl.observe_feedback(fb)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    m = env.metrics()
    m["ms_per_slot"] = elapsed_ms / max(sim.slots, 1)
    return m


def main() -> None:
    import pandas as pd
    from crpd.provenance import Run, default_folder, PILOT_INDEX
    phys = PhysicalConfig()
    chan = ChannelConfig(model="3gpp_inf_sl")
    base_sim = SimConfig(cells=4, users=40, slots=90, arrival_rate=0.08, seed=PILOT_INDEX + 7)
    run = Run(default_folder("smoke"), "smoke", [base_sim.seed],
              dict(base_sim=base_sim, training_seeds=[10000 + 100 * base_sim.seed + ep for ep in range(5)]))
    rows = []
    t_train = time.perf_counter()
    trained_pool = build_trained_learning_pool(phys, chan, base_sim, episodes=5)
    print(f"Pre-trained 4 learning models in {time.perf_counter() - t_train:.2f}s")

    order = (
        "NonRobustDPP",
        "StaticRPD",
        "EKF-RPD",
        "WDRO-Cantelli",
        "LyDROO",
        "PPO-Lagrangian",
        "MAPPO-GAT",
        "C-RPD-Opt",
        "C-RPD-GNN",
    )
    regimes = (
        ("Stationary (delta=5uJ, rate_err=5%)", "stationary", 0.05),
        ("Step Drift (5uJ -> 20uJ, rate_err=15%)", "step", 0.15),
    )
    run.plan("smoke.csv", len(regimes) * len(order), policies=order, regimes=regimes)
    for regime_name, drift_mode, rate_err in regimes:
        print(f"\n=== {regime_name} ===")
        print(f"{'Controller':<16} {'Work%':>7} {'BatViol%':>9} {'DLViol%':>8} {'Delay':>7} {'EtaTot':>9} {'ms/slot':>8}")
        sim = replace(base_sim, drift_mode=drift_mode, rate_error_bound=rate_err)
        for name in order:
            m = run_episode(name, phys, chan, sim, trained_pool)
            rows.append(dict(policy=name, seed=sim.seed, drift_mode=drift_mode, **m))
            print(
                f"{name:<16} {m['work_pct']:7.2f} {m['battery_viol_pct']:9.2f} "
                f"{m['deadline_viol_pct']:8.2f} {m['mean_delay_slots']:7.2f} "
                f"{m['eta_tot_kbit_per_j']:9.1f} {m['ms_per_slot']:8.2f}"
            )


    pd.DataFrame(rows).to_csv(run.folder / "smoke.csv", index=False)
    run.finish()


if __name__ == "__main__":
    main()
