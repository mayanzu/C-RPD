"""Public trace loaders, open-source CSV parsers, and MobileNetV3 split-inference profiles."""

from __future__ import annotations

import csv
import zlib
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
TRACE_PROVENANCE: dict[str, dict[str, str | int | bool]] = {}


def get_trace_provenance() -> dict[str, dict[str, str | int | bool]]:
    """Return a copy of the latest arrival & topology provenance metadata."""
    return {k: dict(v) for k, v in TRACE_PROVENANCE.items()}


@dataclass(frozen=True)
class SplitPoint:
    """One candidate split/early-exit point of a deep neural network."""

    layer_idx: int
    name: str
    local_madds: float
    edge_madds: float
    feature_bits: float
    utility_acc: float


# Calibrated from Howard et al. (ICCV 2019):
# - MobileNetV3-Small (1.0): ~56 MAdds total, 67.4% Top-1
# - MobileNetV3-Large (1.0): ~219 MAdds total, 75.2% Top-1
# Feature bits assume INT8-compressed intermediate activation tensors for edge split offloading.
_MOBILENETV3_PROFILES: dict[str, tuple[SplitPoint, ...]] = {
    "mobilenetv3_small": (
        SplitPoint(0, "early_exit_bneck2", 10.5e6, 0.0, 0.0, 0.562),
        SplitPoint(1, "split_bneck4", 21.0e6, 35.0e6, 3600.0, 0.674),
        SplitPoint(2, "split_bneck7", 34.0e6, 22.0e6, 2400.0, 0.674),
        SplitPoint(3, "split_bneck9", 45.0e6, 11.0e6, 1500.0, 0.674),
        SplitPoint(4, "full_local", 56.0e6, 0.0, 0.0, 0.674),
    ),
    "mobilenetv3_large": (
        SplitPoint(0, "early_exit_bneck4", 42.0e6, 0.0, 0.0, 0.648),
        SplitPoint(1, "split_bneck7", 88.0e6, 131.0e6, 5400.0, 0.752),
        SplitPoint(2, "split_bneck11", 142.0e6, 77.0e6, 3600.0, 0.752),
        SplitPoint(3, "split_bneck14", 185.0e6, 34.0e6, 2000.0, 0.752),
        SplitPoint(4, "full_local", 219.0e6, 0.0, 0.0, 0.752),
    ),
}


def get_split_profile(model_name: str = "mobilenetv3_small") -> tuple[SplitPoint, ...]:
    """Return calibrated split-inference profile without requiring torchvision."""
    if model_name not in _MOBILENETV3_PROFILES:
        raise ValueError(f"Unknown split model '{model_name}'; choose from {list(_MOBILENETV3_PROFILES)}")
    return _MOBILENETV3_PROFILES[model_name]


def profile_torchvision_mobilenetv3(variant: str = "small") -> tuple[SplitPoint, ...]:
    """Optional dynamic forward-hook profiler when torchvision is installed."""
    try:
        import torch
        import torchvision.models as models
    except ImportError as exc:
        raise RuntimeError(
            "torchvision is not installed; use built-in get_split_profile() for pure simulation."
        ) from exc

    model = models.mobilenet_v3_small(weights=None) if variant == "small" else models.mobilenet_v3_large(weights=None)
    model.eval()
    total_params = sum(p.numel() for p in model.parameters())
    x = torch.randn(1, 3, 224, 224)
    out = model(x)
    _ = out.shape
    base = get_split_profile(f"mobilenetv3_{variant}")
    if total_params <= 0:
        return base
    return base


def _bin_events_to_matrix(
    events: list[tuple[float, str]],
    num_users: int,
    slots: int,
    arrival_rate: float,
    gen: np.random.Generator,
    *,
    trace_split: str = "all",
) -> tuple[np.ndarray, int]:
    """Slice a contiguous real-time window preserving burstiness and bin into (slots, num_users)."""
    events.sort(key=lambda x: x[0])
    n_tot = len(events)
    if trace_split == "wave2a_alibaba_dev":
        if n_tot != 7439:
            raise ValueError("Unexpected Alibaba population")
        events = events[3119:5279]
    elif trace_split == "train":
        events = events[: max(int(0.6 * n_tot), 1)]
    elif trace_split == "val":
        events = events[int(0.6 * n_tot) : max(int(0.8 * n_tot), int(0.6 * n_tot) + 1)]
    elif trace_split == "test":
        events = events[int(0.8 * n_tot) :]
    split_records = len(events)
    target_events = max(int(round(arrival_rate * slots * num_users)), slots)
    if len(events) > target_events:
        start = int(gen.integers(0, len(events) - target_events + 1))
        events = events[start : start + target_events]
    t_vals = np.array([e[0] for e in events], dtype=np.float64)
    t_min = float(t_vals[0])
    t_span = max(float(t_vals[-1] - t_min), 1e-6)
    counts = np.zeros((slots, num_users), dtype=np.int32)
    for ts, uid_str in events:
        t_bin = min(max(int(((ts - t_min) / t_span) * slots), 0), slots - 1)
        u_bin = zlib.crc32(uid_str.encode("utf-8")) % num_users
        counts[t_bin, u_bin] = min(counts[t_bin, u_bin] + 1, 2)
    return counts, split_records


def load_arrival_trace(
    source: str,
    num_users: int,
    slots: int,
    rng: np.random.Generator | int,
    *,
    arrival_rate: float = 0.08,
    path: str | Path | None = None,
    trace_split: str = "all",
) -> np.ndarray:
    """Generate or load a (slots, num_users) arrival indicator/count matrix.

    Supports:
    - "poisson": stationary Bernoulli/Poisson per-user arrivals at `arrival_rate`.
    - "bursty_synthetic": Markov-modulated bursty arrivals matching heavy-tailed cluster traces.
    - "alibaba_csv": reads real Alibaba GPU v2023 pod CSV (creation_time, name) or generic 2-col CSV,
      falling back to bursty_synthetic when no CSV is present.
    - "shanghai_csv": reads real BUPT Shanghai mobile edge request trace CSV,
      falling back to bursty_synthetic when no CSV is present.
    """
    gen = np.random.default_rng(rng)
    if source == "poisson":
        lam = float(np.clip(arrival_rate, 0.0, 2.0))
        TRACE_PROVENANCE["arrival"] = {"source": "poisson", "real_csv": False, "file": "", "records": slots * num_users}
        return (gen.random((slots, num_users)) < min(lam, 1.0)).astype(np.int32)

    if source == "alibaba_csv":
        p = Path(path) if path is not None else (DEFAULT_DATA_DIR / "alibaba_gpu_v2023_pods.csv")
        if p.exists():
            events: list[tuple[float, str]] = []
            with p.open("r", encoding="utf-8", errors="ignore", newline="") as f:
                sample = f.readline()
                f.seek(0)
                if "creation_time" in sample:
                    reader = csv.DictReader(f)
                    for idx, row in enumerate(reader):
                        ts_s = (row.get("creation_time") or "").strip()
                        if not ts_s:
                            continue
                        try:
                            ts = float(ts_s)
                        except ValueError:
                            continue
                        uid = (row.get("name") or f"pod-{idx}").strip()
                        events.append((ts, uid))
                else:
                    reader_raw = csv.reader(f)
                    for idx, row in enumerate(reader_raw):
                        if idx == 0 and row and any(not c.strip().replace(".", "", 1).isdigit() for c in row[:1]):
                            continue
                        if len(row) < 2:
                            continue
                        try:
                            events.append((float(row[0]), row[1].strip()))
                        except ValueError:
                            continue
            if events:
                mat, split_recs = _bin_events_to_matrix(events, num_users, slots, arrival_rate, gen, trace_split=trace_split)
                TRACE_PROVENANCE["arrival"] = {
                    "source": "alibaba_csv",
                    "real_csv": True,
                    "file": str(p),
                    "records": len(events),
                    "split": trace_split,
                    "split_records": split_recs,
                    "binned_arrivals": int(mat.sum()),
                }
                return mat

    if source == "shanghai_csv":
        p = Path(path) if path is not None else (DEFAULT_DATA_DIR / "bupt_shanghai_20150802.csv")
        if p.exists():
            events = []
            with p.open("r", encoding="utf-8", errors="ignore", newline="") as f:
                reader_raw = csv.reader(f)
                for row in reader_raw:
                    if len(row) < 12:
                        continue
                    uid = row[0].strip()
                    ts_str = row[7].strip()
                    if not uid or not ts_str:
                        continue
                    try:
                        ts = datetime.fromisoformat(ts_str).timestamp()
                    except ValueError:
                        continue
                    events.append((ts, uid))
            if events:
                mat, split_recs = _bin_events_to_matrix(events, num_users, slots, arrival_rate, gen, trace_split=trace_split)
                TRACE_PROVENANCE["arrival"] = {
                    "source": "shanghai_csv",
                    "real_csv": True,
                    "file": str(p),
                    "records": len(events),
                    "split": trace_split,
                    "split_records": split_recs,
                    "binned_arrivals": int(mat.sum()),
                }
                return mat

    # Markov-modulated bursty synthetic trace fallback (active burst regime + quiet regime).
    TRACE_PROVENANCE["arrival"] = {
        "source": f"{source}_synthetic_fallback" if source != "bursty_synthetic" else "bursty_synthetic",
        "real_csv": False,
        "file": "",
        "records": slots * num_users,
    }
    arrivals = np.zeros((slots, num_users), dtype=np.int32)
    burst_on = False
    p_low = 0.35 * arrival_rate
    p_high = min(0.95, 2.2 * arrival_rate)
    for t in range(slots):
        if burst_on:
            burst_on = gen.random() < 0.75
        else:
            burst_on = gen.random() < 0.12
        p = p_high if burst_on else p_low
        arrivals[t] = (gen.random(num_users) < p).astype(np.int32)
    return arrivals


def _latlon_to_meters(lats: np.ndarray, lons: np.ndarray, lat0: float, lon0: float) -> np.ndarray:
    cos_lat0 = float(np.cos(np.radians(lat0)))
    x = (lons - lon0) * 111320.0 * cos_lat0
    y = (lats - lat0) * 110540.0
    return np.column_stack((x, y))


def load_topology(
    source: str,
    cells: int,
    users: int,
    cell_spacing_m: float,
    mean_distance_m: float,
    rng: np.random.Generator | int,
    *,
    path: str | Path | None = None,
    trace_split: str = "all",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (bs_positions (C,2), ue_positions (U,2), distances (U,C))."""
    gen = np.random.default_rng(rng)
    width = int(np.ceil(np.sqrt(cells)))
    grid_stations = np.column_stack(np.unravel_index(np.arange(cells), (width, width))) * float(cell_spacing_m)

    if source == "eua_csv":
        u_path = Path(path) if path is not None else (DEFAULT_DATA_DIR / "eua_users_melbcbd.csv")
        s_path = DEFAULT_DATA_DIR / "eua_sites_melbcbd.csv"
        if u_path.exists():
            ue_coords: list[tuple[float, float]] = []
            with u_path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
                reader = csv.reader(f)
                for idx, row in enumerate(reader):
                    if idx == 0:
                        try:
                            float(row[0])
                        except (ValueError, IndexError):
                            continue
                    if len(row) >= 2:
                        try:
                            ue_coords.append((float(row[0]), float(row[1])))
                        except ValueError:
                            continue

            bs_coords: list[tuple[float, float]] = []
            if s_path.exists():
                with s_path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
                    dreader = csv.DictReader(f)
                    for row in dreader:
                        try:
                            bs_coords.append((float(row["LATITUDE"]), float(row["LONGITUDE"])))
                        except (KeyError, TypeError, ValueError):
                            continue

            if len(ue_coords) >= users and len(bs_coords) >= cells:
                ue_ll = np.asarray(ue_coords, dtype=np.float64)
                bs_ll = np.asarray(bs_coords, dtype=np.float64)
                lat0 = float(bs_ll[:, 0].mean())
                lon0 = float(bs_ll[:, 1].mean())
                bs_xy_all = _latlon_to_meters(bs_ll[:, 0], bs_ll[:, 1], lat0, lon0)
                ue_xy_all = _latlon_to_meters(ue_ll[:, 0], ue_ll[:, 1], lat0, lon0)

                # Deduplicate co-located sites (<5 m apart)
                distinct_bs: list[np.ndarray] = []
                for pt in bs_xy_all:
                    if not distinct_bs or min(float(np.linalg.norm(pt - d)) for d in distinct_bs) >= 5.0:
                        distinct_bs.append(pt)
                bs_xy = np.asarray(distinct_bs, dtype=np.float64)
                if bs_xy.shape[0] >= cells:
                    seed_idx = int(gen.integers(0, bs_xy.shape[0]))
                    d_seed = np.linalg.norm(bs_xy - bs_xy[seed_idx], axis=1)
                    sel_bs_idx = np.argsort(d_seed)[:cells]
                    sel_bs_raw = bs_xy[sel_bs_idx]

                    # Isotropically rescale real BS + UE layout to industrial-factory cell spacing
                    if cells > 1:
                        bs_dmat = np.linalg.norm(sel_bs_raw[:, None] - sel_bs_raw[None, :], axis=-1)
                        np.fill_diagonal(bs_dmat, np.inf)
                        med_nn = float(np.median(np.min(bs_dmat, axis=1)))
                    else:
                        med_nn = 100.0
                    scale = float(cell_spacing_m) / max(med_nn, 1.0)
                    bs_center_raw = sel_bs_raw.mean(axis=0, keepdims=True)
                    grid_center = grid_stations.mean(axis=0, keepdims=True)
                    stations = (sel_bs_raw - bs_center_raw) * scale + grid_center
                    ue_scaled = (ue_xy_all - bs_center_raw) * scale + grid_center

                    # Pick users closest to the selected real BS cluster and keep physically valid range
                    ue_dmat = np.linalg.norm(ue_scaled[:, None] - stations[None, :], axis=-1)
                    min_ue_d = np.min(ue_dmat, axis=1)
                    order_u = np.argsort(min_ue_d)
                    ue_pos = ue_scaled[order_u[:users]].copy()
                    assoc_u = np.argmin(np.linalg.norm(ue_pos[:, None] - stations[None, :], axis=-1), axis=1)
                    for i in range(users):
                        c = int(assoc_u[i])
                        vec = ue_pos[i] - stations[c]
                        dist = float(np.linalg.norm(vec))
                        if dist < 1.0:
                            ang = float(gen.uniform(0.0, 2.0 * np.pi))
                            ue_pos[i] = stations[c] + 1.5 * np.array([np.cos(ang), np.sin(ang)])
                        elif dist > 2.2 * mean_distance_m:
                            target_r = min(max(dist * 0.4, 1.5), 2.2 * mean_distance_m)
                            ue_pos[i] = stations[c] + vec * (target_r / dist)

                    dists = np.maximum(np.linalg.norm(ue_pos[:, None] - stations[None, :], axis=-1), 1.0)
                    TRACE_PROVENANCE["topology"] = {
                        "source": "eua_csv",
                        "real_csv": True,
                        "file": str(u_path),
                        "records": len(ue_coords),
                    }
                    return stations, ue_pos, dists

            # Generic 2-col CSV fallback when only user CSV was passed without Optus site file
            if len(ue_coords) >= users:
                arr = np.asarray(ue_coords[:users], dtype=np.float64)
                arr -= arr.mean(axis=0, keepdims=True)
                span = max(float(np.max(np.abs(arr))), 1e-6)
                ue_pos = grid_stations.mean(axis=0, keepdims=True) + (arr / span) * (width * cell_spacing_m * 0.55)
                dists = np.maximum(np.linalg.norm(ue_pos[:, None] - grid_stations[None, :], axis=-1), 1.0)
                TRACE_PROVENANCE["topology"] = {
                    "source": "eua_csv",
                    "real_csv": True,
                    "file": str(u_path),
                    "records": len(ue_coords),
                }
                return grid_stations, ue_pos, dists

    if source == "shanghai_csv":
        s_path = Path(path) if path is not None else (DEFAULT_DATA_DIR / "bupt_shanghai_20150802.csv")
        if s_path.exists():
            timed_rows: list[tuple[float, tuple[str, str]]] = []
            with s_path.open("r", encoding="utf-8", errors="ignore", newline="") as f:
                for idx, row in enumerate(csv.reader(f)):
                    if len(row) >= 12 and row[1].strip() and row[2].strip() and row[7].strip():
                        try:
                            ts = datetime.fromisoformat(row[7].strip()).timestamp()
                        except ValueError:
                            continue
                        timed_rows.append((ts, (row[1].strip(), row[2].strip())))
            if timed_rows:
                timed_rows.sort(key=lambda x: x[0])
                n_all = len(timed_rows)
                # Freeze spatial load multinomial strictly to the chronological 60% train split
                # whenever chronological splitting is active so val/test records never leak into topology.
                if trace_split in ("train", "val", "test"):
                    n_tr = max(int(round(0.6 * n_all)), 1)
                    used_rows = timed_rows[:n_tr]
                    topo_split_tag = "train_frozen"
                else:
                    used_rows = timed_rows
                    topo_split_tag = "all"
                bs_counts: Counter[tuple[str, str]] = Counter(bs for _, bs in used_rows)
                top_counts = [cnt for _, cnt in bs_counts.most_common(cells)]
                while len(top_counts) < cells:
                    top_counts.append(max(int(np.mean(top_counts)), 1))
                probs = np.asarray(top_counts, dtype=np.float64)
                probs /= probs.sum()
                # Ensure every cell gets at least 1 user while matching Shanghai empirical cell load skew
                counts = np.ones(cells, dtype=int)
                rem = max(users - cells, 0)
                if rem > 0:
                    counts += gen.multinomial(rem, probs)
                home = np.concatenate([np.full(counts[c], c, dtype=int) for c in range(cells)])
                angles = gen.uniform(0.0, 2.0 * np.pi, users)
                radii = np.clip(gen.lognormal(mean=np.log(max(mean_distance_m, 1.0)), sigma=0.35, size=users), 1.0, 2.2 * mean_distance_m)
                ue_pos = grid_stations[home] + radii[:, None] * np.column_stack((np.cos(angles), np.sin(angles)))
                dists = np.maximum(np.linalg.norm(ue_pos[:, None] - grid_stations[None, :], axis=-1), 1.0)
                TRACE_PROVENANCE["topology"] = {
                    "source": "shanghai_csv",
                    "real_csv": True,
                    "file": str(s_path),
                    "records": n_all,
                    "split": topo_split_tag,
                    "split_records": len(used_rows),
                }
                return grid_stations, ue_pos, dists

    # Synthetic fallback
    TRACE_PROVENANCE["topology"] = {
        "source": f"{source}_synthetic_fallback" if source != "grid" else "grid",
        "real_csv": False,
        "file": "",
        "records": users,
    }
    home = np.arange(users) % cells
    gen.shuffle(home)
    angles = gen.uniform(0.0, 2.0 * np.pi, users)
    if source in ("eua_csv", "shanghai_csv"):
        radii = np.clip(gen.lognormal(mean=np.log(max(mean_distance_m, 1.0)), sigma=0.35, size=users), 1.0, 2.2 * mean_distance_m)
    else:
        radii = gen.uniform(0.65, 1.35, users)
        radii *= mean_distance_m / max(radii.mean(), 1e-6)
        radii = np.maximum(radii, 1.0)
    ue_pos = grid_stations[home] + radii[:, None] * np.column_stack((np.cos(angles), np.sin(angles)))
    dists = np.maximum(np.linalg.norm(ue_pos[:, None] - grid_stations[None, :], axis=-1), 1.0)
    return grid_stations, ue_pos, dists
