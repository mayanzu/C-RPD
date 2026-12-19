"""Download public open-source MEC and cluster trace datasets into data/raw/."""

from __future__ import annotations

import urllib.request
import hashlib
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

DATASETS: dict[str, tuple[str, str]] = {
    "eua_sites_melbcbd.csv": (
        "https://raw.githubusercontent.com/PhuLai/eua-dataset/master/edge-servers/site-optus-melbCBD.csv",
        "EUA Melbourne CBD Optus Base Stations (125 sites)",
    ),
    "eua_users_melbcbd.csv": (
        "https://raw.githubusercontent.com/PhuLai/eua-dataset/master/users/users-melbcbd-generated.csv",
        "EUA Melbourne CBD Edge Users (816 users)",
    ),
    "alibaba_gpu_v2023_pods.csv": (
        "https://raw.githubusercontent.com/alibaba/clusterdata/master/cluster-trace-gpu-v2023/csv/openb_pod_list_cpu050.csv",
        "Alibaba Cluster Trace GPU v2023 Pod Arrival Trace",
    ),
    "bupt_shanghai_20150802.csv": (
        "https://raw.githubusercontent.com/BuptMecMigration/Edge-Computing-Dataset/master/Data/shanghai/BY_USER_20_XJL_20150802.csv",
        "BUPT Shanghai Mobile Edge Computing Request Trace (2015-08-02)",
    ),
}


def verify_source(name: str, payload: bytes) -> None:
    manifest = RAW_DIR.parent / "trace_sha256.txt"
    expected = {n: h for h,n in (line.split() for line in manifest.read_text("utf-8").splitlines())}
    if hashlib.sha256(payload).hexdigest() != expected[name]:
        raise ValueError(f"Different trace version for {name}. Check the upstream snapshot and the checksum manifest.")


def download_all(*, force: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for fname, (url, desc) in DATASETS.items():
        dst = RAW_DIR / fname
        if dst.exists() and dst.stat().st_size > 1024 and not force:
            verify_source(fname, dst.read_bytes())
            n_lines = sum(1 for _ in dst.open("rb"))
            print(f"[SKIP] {fname} ({dst.stat().st_size / 1024:.1f} KB, {n_lines} lines) - {desc}")
            continue
        print(f"[FETCH] {fname} <- {url}")
        req = urllib.request.Request(url, headers={"User-Agent": "CRPD-Dataset-Fetcher/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = resp.read()
        if len(payload) <= 256:
            raise RuntimeError(f"Downloaded payload too small for {fname}: {len(payload)} bytes")
        verify_source(fname, payload)
        dst.write_bytes(payload)
        n_lines = payload.count(b"\n")
        print(f"[OK]   {fname} ({len(payload) / 1024:.1f} KB, ~{n_lines} lines) - {desc}")


if __name__ == "__main__":
    download_all()
