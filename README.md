# C-RPD: Conformal Risk Calibration for Partial Dispatch

Minimal reproducibility package accompanying the manuscript:
**"C-RPD: Conformal Risk Calibration for Partial Dispatch in Multi-Cell Wireless-Powered Edge Intelligence"**.

All experiments run in pure Python / PyTorch CPU simulation with deterministic seeds and zero proprietary hardware dependencies. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for detailed audit and run-provenance notes.

## Minimal Closure Layout

```text
C-RPD/
├── src/crpd/                   # Core simulation & algorithm library
│   ├── config.py               # Physical, 3GPP TR 38.901, DtACI, and simulation configs
│   ├── channel_3gpp_inf.py     # 3GPP TR 38.901 InF-SL / InF-DL channels & AR(1) fading
│   ├── solver.py               # Exact RF-breakpoint split, closed-form power, SafeProjectionLayer
│   ├── conformal.py            # Clipped Dual-Channel DtACI (Fixed-Share + weighted quantiles) & EKF
│   ├── controllers.py          # C-RPD-Opt, WDRO-Cantelli, EmpBernstein-DRO/-Exp, EKF-RPD, StaticRPD(-K1), BinaryOFDMA(-Fair), SplitGreedy
│   ├── gnn_marl.py             # C-RPD-GNN(-Fast/-FastPrior), MAPPO-GAT-Safe/-Clip/-Unshielded, PPO-Lag, LyDROO
│   ├── env.py                  # Multi-cell WPT-MEC simulator with delayed noisy OCV & selective rate feedback
│   └── traces.py               # Loaders for EUA Melbourne CBD, Alibaba GPU v2023, BUPT Shanghai, and MobileNetV3 profiles
├── experiments/                # Verification, diagnostics, audits, benchmarks, and plotting
│   ├── run_smoke.py            # Fast (<15 s) end-to-end smoke verification
│   ├── verify_results.py       # Checks all schemas, physical audits, and 96 paired bootstrap intervals
│   ├── diagnostics.py          # Recomputes Theorems 2/3 bounds, net utility, and diagnostic intervals (Tables G7-G15)
│   ├── summarize_results.py    # Generates summary tables (SUMMARY_TABLES.md & summary_tables.tex)
│   ├── run_suite.py            # Full E1-E6 + ROBUST (P2110B cutoff & sweeps) benchmark runner
│   ├── audit_calibration.py    # Reconstructs per-expert clipping & mixture bounds (Tables G7 & G10)
│   ├── audit_traces.py         # Independent trace provenance & overlap audit
│   ├── e3_disjoint.py          # E3 zero-event-overlap retraining sensitivity (Table G11)
│   ├── feedback_sensitivity.py # Closed-loop missing-label imputation & segmented interference (Table 6 / G14)
│   ├── e4_graph.py             # E4 matched self-loop vs. full-graph ablation & tuple audit (Table G15)
│   └── generate_figures.py     # Generates publication Figures 1-5 and Supplementary Figure S1
├── tests/                      # 66 automated unit, conservation, projection, and trace-isolation tests
├── scripts/
│   └── download_datasets.py    # Upstream trace downloader & SHA-256 verifier
├── data/
│   ├── README.md
│   ├── trace_sha256.txt        # Verified SHA-256 checksums for the 4 public CSV traces
│   └── raw/                    # Included public trace CSVs (EUA Melbourne CBD, Alibaba v2023, BUPT Shanghai)
├── results/                    # Supplied paper CSVs, paired intervals, and summary tables
├── REPRODUCIBILITY.md          # Detailed reproducibility protocol & provenance notes
├── requirements.txt
├── pyproject.toml
└── LICENSE
```

## Quick Start

### 1. Environment Setup (Python >= 3.10, tested on 3.12)

```bash
pip install -r requirements.txt
pip install -e . --no-deps
```

### 2. Run All 66 Automated Tests & Fast Smoke Check

```bash
pytest -q
python -B experiments/run_smoke.py
```

### 3. Verify All Paper Tables, Bounds, and Figures from Supplied Results

```bash
python -B experiments/verify_results.py
python -B experiments/diagnostics.py
python -B experiments/summarize_results.py
python -B experiments/generate_figures.py --out figures_out
```

### 4. Full From-Scratch Simulation Reproduction (10 Seeds)

To avoid overwriting the supplied `results/` directory, write full reruns to a separate folder (e.g. `rerun/`):

```bash
# Verify raw trace integrity against data/trace_sha256.txt
python -B scripts/download_datasets.py

# For single-thread CPU timing parity (E5/E6), set thread caps to 1 before running:
#   PowerShell: $env:OMP_NUM_THREADS=1; $env:MKL_NUM_THREADS=1; $env:OPENBLAS_NUM_THREADS=1
#   Bash:       export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python -B experiments/run_suite.py --exp all --train-episodes 20 --seeds 10 --workers 8 --out rerun
python -B experiments/run_suite.py --exp ROBUST --train-episodes 20 --seeds 10 --workers 8 --out rerun
python -B experiments/audit_calibration.py --out rerun/calibration_audit.csv
python -B experiments/audit_traces.py --out rerun/trace_audit.csv
python -B experiments/e3_disjoint.py --workers 4 --out rerun/e3_disjoint.csv
python -B experiments/feedback_sensitivity.py --workers 4 --out rerun
python -B experiments/e4_graph.py --workers 5 --out rerun
python -B experiments/diagnostics.py --results rerun
python -B experiments/verify_results.py --results rerun
python -B experiments/summarize_results.py --results rerun
python -B experiments/generate_figures.py --results rerun --out rerun/figures
```

## License

MIT License (see [LICENSE](LICENSE)).
