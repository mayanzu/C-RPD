"""Run-level, write-once provenance. Imported archives keep their original bytes."""
from __future__ import annotations

import dataclasses
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

from crpd.config import ACIConfig, ChannelConfig, PhysicalConfig, SimConfig

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
PILOT_INDEX = 200_000


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL,
                                       text=True, encoding="utf8").strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def encode(x):
    if dataclasses.is_dataclass(x):
        return dataclasses.asdict(x)
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def default_folder(tag, stage="pilot"):
    return RESULTS / stage / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ-") + tag)


def runtime():
    return dict(python=sys.version, pytorch=str(torch.__version__), numpy=np.__version__,
                pandas=pd.__version__, os=platform.platform(), cpu=platform.processor(),
                machine=platform.machine(), logical_cpus=os.cpu_count(), pid=os.getpid(),
                gpu=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                torch_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
                thread_env={k: os.environ.get(k) for k in
                            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})


def source_hashes():
    return {p.relative_to(ROOT).as_posix(): sha256(p)
            for folder in ("src/crpd", "experiments", "scripts")
            for p in sorted((ROOT / folder).glob("*.py"))}


def input_hashes():
    files = [ROOT / "data/trace_sha256.txt", *sorted((ROOT / "data/raw").glob("*.csv"))]
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in files if p.is_file()}


def require_inputs(suites):
    for line in (ROOT / "data/trace_sha256.txt").read_text().splitlines():
        expected, name = line.split()
        suite = 4 if "shanghai" in name else 3
        if suite in suites and sha256(ROOT / "data/raw" / name) != expected:
            raise ValueError(f"Raw trace hash mismatch: {name}")


def describe(path):
    info = {"sha256": sha256(path)}
    if path.suffix == ".csv":
        df = pd.read_csv(path)
        info.update(rows=len(df), columns=list(df))
        if "seed" in df:
            info["seeds"] = sorted(map(int, df.seed.unique()))
    return info


class Run:
    def __init__(self, folder, tag, seeds, config, *, archive=False):
        self.folder = Path(folder).resolve()
        legacy = (RESULTS / "legacy").resolve()
        if not archive and (self.folder == RESULTS.resolve() or self.folder.is_relative_to(legacy)):
            raise ValueError("Choose a new run directory outside legacy and the results root")
        self.folder.mkdir(parents=True, exist_ok=True)
        self.path = self.folder / "manifest.json"
        if self.path.exists() or (not archive and any(self.folder.glob("*.csv"))):
            raise FileExistsError(f"Run already exists: {self.folder}")
        self.path.touch(exist_ok=False)
        self.data = dict(schema=1, status="running", tag=tag, created_utc=datetime.now(timezone.utc).isoformat(),
                         rng_offsets={"channel": 700000, "rate": 900000, "ocv": 300003},
                         command=sys.argv, git_commit=git("rev-parse", "HEAD"),
                         git_dirty=bool(git("status", "--porcelain", "--untracked-files=no")),
                         source_sha256=source_hashes(), input_sha256=input_hashes(), runtime=runtime(),
                         seeds=list(seeds), config=dict(physical=PhysicalConfig(), aci=ACIConfig(),
                         channel=ChannelConfig(), simulation=SimConfig(), **config),
                         plans={}, outputs={})
        self.flush()

    def flush(self):
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, default=encode, ensure_ascii=False, indent=2,
                                  allow_nan=False) + "\n", encoding="utf8")
        tmp.replace(self.path)

    def plan(self, name, count, **more):
        if name in self.data["plans"] or Path(name).name != name or count < 1:
            raise ValueError(name)
        self.data["plans"][name] = dict(expected_rows=count, **more)
        self.flush()

    def jobs(self, name, jobs):
        seeds = sorted({j["sim"].seed for j in jobs})
        training = {}
        validation = set()
        for job in jobs:
            sim = job["sim"]
            if job["policy_name"] in {"C-RPD-GNN", "C-RPD-GNN-Fast", "MAPPO-GAT-Safe",
                                      "MAPPO-GAT-Clip", "MAPPO-GAT", "LyDROO", "PPO-Lagrangian"}:
                start = 10_000 + sim.seed * 100
                training[str(sim.seed)] = list(range(start, start + job["train_episodes"]))
                if job.get("record_curve"):
                    validation.add(5_000 + sim.seed * 100 if sim.trace_split == "test" else sim.seed)
        self.plan(name, len(jobs), jobs=jobs, simulation_seeds=seeds,
                  training_seeds=training, validation_seeds=sorted(validation))

    def finish(self):
        plans = self.data["plans"]
        if not plans or set(plans) != {p.name for p in self.folder.glob("*.csv")}:
            raise ValueError("Incomplete or unexpected tables")
        for name, plan in plans.items():
            info = describe(self.folder / name)
            if info["rows"] != plan["expected_rows"]:
                raise ValueError(f"Unexpected row count for {name}")
            if "seeds" in info and info["seeds"] != self.data["seeds"]:
                raise ValueError(f"Unexpected seeds for {name}")
            self.data["outputs"][name] = info
        if self.data["source_sha256"] != source_hashes() or self.data["input_sha256"] != input_hashes():
            raise ValueError("Source or inputs changed during execution")
        self.data.update(status="complete", finished_utc=datetime.now(timezone.utc).isoformat())
        self.flush()
        print(f"Manifest: {self.path}")


def auxiliary(parser, script, *, csv_path=False):
    """Standalone replay/diagnostic entry points share the same isolation rules."""
    tag = Path(script).stem
    name = {"audit_traces": "trace_audit", "audit_calibration": "calibration_audit"}.get(tag, tag) + ".csv"
    parser.add_argument("--seed-start", type=int, default=PILOT_INDEX)
    parser.add_argument("--seeds", type=int, default=1)
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    seeds = range(args.seed_start, args.seed_start + args.seeds)
    if args.out is None:
        args.out = default_folder(tag)
        if csv_path:
            args.out /= name
    if csv_path:
        name = args.out.name
    folder = args.out.parent if csv_path else args.out
    run = Run(folder, tag, seeds, {"arguments": vars(args)})
    suites = {"audit_calibration": [2], "audit_traces": [3, 4], "e3_disjoint": [3],
              "e4_graph": [4], "feedback_sensitivity": [2, 4]}[tag]
    require_inputs(suites)
    run.data["config"]["scenarios"] = [scenario(i, j) for i in suites for j in seeds]
    return args, seeds, run, name


def scenario(suite, index):
    """Shared construction for the fixed E2/E3/E4 replay protocols."""
    params = dict(seed=100 * suite + index)
    if suite == 2:
        params.update(slots=1000, arrival_rate=.025, drift_mode="step", rate_error_bound=.15)
    elif suite == 3:
        params.update(slots=300, workload_mode="split_inference", arrival_source="alibaba_csv",
                      topology_source="eua_csv")
    elif suite == 4:
        params.update(slots=300, arrival_source="shanghai_csv", topology_source="shanghai_csv",
                      drift_mode="step", rate_error_bound=.15, reuse_overlap=.65, trace_split="test")
    else:
        raise ValueError(suite)
    return dict(phys=PhysicalConfig(discrete_dvfs_hz=(375e6,750e6,1.125e9,1.5e9) if suite==3 else None),
                chan=ChannelConfig(model="3gpp_inf_dl" if suite==4 else "3gpp_inf_sl"),
                sim=SimConfig(**params))
