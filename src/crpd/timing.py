"""E5 compute timings. All values in ms. Excludes simulation and transport."""
import json
import numpy as np
import pandas as pd

GROUP = ["seed", "cells", "users", "policy", "superframe_interval"]
MEASURES = ("a_max", "central", "gat_forward", "b_max", "barrier", "serial")


def frame(ctrl, serial_ms):
    a, b = ctrl.last_phase_a_ms, ctrl.last_phase_b_ms
    central = ctrl.last_central_ms
    return dict(phase_a_ms=json.dumps(a), phase_b_ms=json.dumps(b),
                a_max_ms=max(a), b_max_ms=max(b), central_ms=central,
                gat_forward_ms=getattr(ctrl, "last_gat_ms", 0.0),
                barrier_ms=max(a) + central + max(b), serial_ms=serial_ms)


def summarize(frames, budget_ms):
    rows = []
    for values, part in frames.groupby(GROUP, sort=True):
        stats = dict(zip(GROUP, values))
        stats.update(samples=len(part), budget_ms=budget_ms)
        for key in MEASURES:
            times = part[key + "_ms"].to_numpy()
            stats[key + "_mean_ms"] = times.mean()
            stats[key + "_p95_ms"], stats[key + "_p99_ms"] = np.percentile(times, [95, 99])
            stats[key + "_timeout_pct"] = 100 * np.mean(times > budget_ms)
        rows.append(stats)
    return pd.DataFrame(rows)
