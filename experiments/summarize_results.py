"""Summarize E1-E6 CSV results into Markdown and paper-ready LaTeX tables with 5000x Bootstrap CI."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from experiments.run_suite import bootstrap_ci, paired_bootstrap_ci

METRICS = (
    "work_pct",
    "ontime_work_pct",
    "battery_viol_pct",
    "deadline_viol_pct",
    "offload_deadline_viol_pct",
    "eta_tot_kbit_per_j",
    "mean_delay_slots",
    "p95_delay_slots",
    "p99_delay_slots",
    "mean_queue_len",
    "mean_aoi_slots",
    "partial_drop_pct",
    "rate_above_cap",
    "actual_tx_steps", "censored_offload_steps", "mixed_steps", "frame_clamps",
    "active_users_ge5",
    "step_time_mean_ms",
    "step_time_p99_ms",
    "central_mean_ms",
    "central_p99_ms",
    "local_proj_per_bs_ms",
    "max_per_bs_p99_ms",
    "unaccounted_time_ms",
)
HEADERS = (
    "Work%",
    "OnTime%",
    "BatViol%",
    "DLViol%",
    "OffDLViol%",
    "EtaTot(kb/J)",
    "Delay",
    "P95Delay",
    "P99Delay",
    "MeanQ",
    "MeanAoI",
    "PartDrop%",
    "RateOverCap",
    "Transmissions", "FailedStarts", "Mixed", "FrameLimits",
    "ActU>=5",
    "TimeMean(ms)",
    "TimeP99(ms)",
    "CentMean(ms)",
    "CentP99(ms)",
    "PerBS(ms)",
    "MaxBSP99(ms)",
    "Other(ms)",
)


def _fmt_ci(vals: np.ndarray) -> str:
    """Format mean [lo, hi] asymmetric 95% percentile bootstrap CI (guarantees non-negative lower bounds)."""
    if vals.size == 1:
        return f"{vals[0]:.2f}"
    mean, lo, hi = bootstrap_ci(vals, n_boot=5000, seed=42)
    return f"{mean:.2f} [{lo:.2f}, {hi:.2f}]"


def summarize(results_dir: Path) -> None:
    md_lines = ["# C-RPD Benchmark Summary (mean and 95% percentile intervals, 5,000 bootstrap draws)\n"]
    tex_lines = ["% Auto-generated paper-ready C-RPD benchmark tables\n"]

    for idx in range(1, 7):
        exp_id = f"E{idx}"
        csv_path = results_dir / f"e{idx}_results.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        group_cols = [c for c in ("channel", "drift_mode", "ablation", "gamma", "cells", "users") if c in df.columns]
        if "policy" not in df.columns:
            continue

        use_metrics = list(METRICS)
        use_headers = list(HEADERS)
        if "train_bat_viol_pct" in df.columns and df["train_bat_viol_pct"].max() > 0:
            use_metrics.append("train_bat_viol_pct")
            use_headers.append("TrainBatViol%")

        avail = [
            (m, h)
            for m, h in zip(use_metrics, use_headers)
            if m in df.columns and (m not in ("central_mean_ms", "central_p99_ms") or float(df[m].max()) > 0.0)
        ]
        use_metrics = [m for m, _ in avail]
        use_headers = [h for _, h in avail]

        md_lines.append(f"## {exp_id} ({len(df)} rows)\n")
        header_cols = group_cols + ["policy", *use_headers]
        md_lines.append("| " + " | ".join(header_cols) + " |")
        md_lines.append("| " + " | ".join(["---"] * len(header_cols)) + " |")

        tex_lines.append(f"\\begin{{table}}[t]\n\\centering\n\\caption{{Summary of {exp_id}}}\n")
        tex_lines.append("\\begin{tabular}{" + "l" * (len(group_cols) + 1) + "r" * len(use_metrics) + "}\n\\toprule")
        tex_lines.append(" & ".join(header_cols).replace("%", "\\%").replace("_","\\_") + " \\\\\n\\midrule")

        by_cols = group_cols + ["policy"]
        for keys, grp in df.groupby(by_cols, sort=False):
            key_list = list(keys) if isinstance(keys, tuple) else [keys]
            cells_str = [str(k) for k in key_list]
            vals_str = [_fmt_ci(grp[m].to_numpy(dtype=np.float64)) for m in use_metrics]
            md_lines.append("| " + " | ".join(cells_str + vals_str) + " |")
            tex_row = " & ".join([c.replace("_", "\\_") for c in cells_str] + [v.replace("+/-", "$\\pm$") for v in vals_str]) + " \\\\"
            tex_lines.append(tex_row)

        md_lines.append("")
        tex_lines.append("\\bottomrule\n\\end{tabular}\n\\end{table}\n")

    for name, fname, gcols in (
        ("E3_Event_Disjoint", "e3_disjoint.csv", ["policy"]),
        ("E5_Superframe", "e5_superframe.csv", ["superframe_interval"]),
        ("LOW_LOAD", "low_load_stability.csv", ["drop_unadmitted", "drift_mode", "policy"]),
        ("P2110B", "p2110b_cutoff_results.csv", ["channel", "enforce_cutoff", "policy"]),
        ("DELTA_CAP", "delta_max_sensitivity.csv", ["cap_uj", "policy"]),
        ("LONG_HORIZON", "long_horizon_precharge.csv", ["arrival_rate", "policy"]),
        ("B_INIT_SENS", "b_init_sensitivity.csv", ["b_init", "policy"]),
        ("E2_SINGLE_GAMMA", "e2_single_gamma.csv", ["gamma", "policy"]),
    ):
        fpath = results_dir / fname
        if not fpath.exists():
            continue
        df_s = pd.read_csv(fpath)
        gcols = [c for c in gcols if c in df_s.columns]
        extra_m = [m for m in ("work_pct", "battery_viol_pct", "deadline_viol_pct", "eta_tot_kbit_per_j", "mean_delay_slots", "p95_delay_slots", "p99_delay_slots", "step_time_p99_ms", "backhaul_kbps") if m in df_s.columns]
        md_lines.append(f"## {name} ({len(df_s)} rows)\n")
        md_lines.append("| " + " | ".join(gcols + extra_m) + " |")
        md_lines.append("| " + " | ".join(["---"] * (len(gcols) + len(extra_m))) + " |")
        for keys, grp in df_s.groupby(gcols, sort=False):
            key_list = list(keys) if isinstance(keys, tuple) else [keys]
            vals_str = [_fmt_ci(grp[m].to_numpy(dtype=np.float64)) for m in extra_m]
            md_lines.append("| " + " | ".join([str(k) for k in key_list] + vals_str) + " |")
        md_lines.append("")

    md_out = results_dir / "SUMMARY_TABLES.md"
    tex_out = results_dir / "summary_tables.tex"
    md_out.write_text("\n".join(md_lines), encoding="utf-8")
    tex_out.write_text("\n".join(tex_lines), encoding="utf-8")
    print(f"Wrote {md_out} and {tex_out}")


if __name__ == "__main__":
    summarize(ROOT / "results")
