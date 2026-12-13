# C-RPD reproducibility guide

The simulation studies selective feedback in wireless-powered edge computing. C-RPD-Opt uses a fixed-resource analytical split with a multiplicative allocation heuristic. C-RPD-GNN uses a graph model and projection onto estimated constraints. The constraints concern the calibrated planning problem. Physical coverage is measured on the closed-loop simulation.

## Inspect the supplied results

Use Python 3.12. Install dependencies from the repository root. The recorded environment uses CPU PyTorch 2.12.0, NumPy 2.4.6, SciPy 1.17.1, pandas 3.0.3, Matplotlib 3.10.9, NetworkX 3.6.1 and pytest 9.1.1. For a CPU-only environment use the CPU wheel for PyTorch. No GPU, radio hardware or pretrained network is required.

~~~sh
python -m pip install -r requirements.txt
python -B experiments/verify_results.py
python -B experiments/diagnostics.py
python -B experiments/summarize_results.py
~~~

The verifier reads the supplied CSVs without downloading any trace. It checks the main experiments, sensitivity runs, calibration replay, disjoint-window evaluation, controller timing reuse, accounting and the 96 paired intervals. Each of the first 90 intervals corresponds in order to the three columns of Supplementary Table G4. The remaining six correspond to the two paired contrasts in G11. Each paired interval uses 5,000 whole-seed resamples, generator seed 42 and unadjusted percentile limits. The three columns in the paper are Work, BatViol and DLViol. All paired differences are in percentage points. Experiments use replicates 0 through 9.

## Run the simulation

Raw trace records are excluded. The downloader retrieves four files from the three original upstream repositories. Check their terms of use before redistributing the files. The script verifies SHA-256 hashes against data/trace_sha256.txt and stops on a mismatch. Trace loading outside the workflow can fall back to synthetic inputs if files are missing. Run the downloader and tests before any reproduction and check the trace audit afterwards.

~~~sh
python -B scripts/download_datasets.py
python -B -m pytest -q
python -B experiments/run_suite.py --exp all --train-episodes 20 --seeds 10 --workers 8 --out rerun
python -B experiments/run_suite.py --exp ROBUST --train-episodes 20 --seeds 10 --workers 8 --out rerun
python -B experiments/audit_calibration.py --out rerun/calibration_audit.csv
python -B experiments/audit_traces.py --out rerun/trace_audit.csv
python -B experiments/e3_disjoint.py --workers 4 --out rerun/e3_disjoint.csv
python -B experiments/feedback_sensitivity.py --workers 4 --out rerun
python -B experiments/e4_graph.py --workers 5 --out rerun
python -B experiments/diagnostics.py --results rerun
python -B experiments/verify_results.py --results rerun
python -B experiments/generate_figures.py --results rerun --out rerun/figures
~~~

For comparable timings, set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1 before launching Python. The E5 and E6 runners use one worker. Run timing experiments without other compute jobs. The CPU time covers the controller decision and feedback update. Transport, synchronization and environment execution are excluded. Absolute times are host dependent. Results from parallel training runs should not be used as timing benchmarks. To regenerate just the figures from supplied measurements, run python -B experiments/generate_figures.py. Figure 3 replays its own 300-slot synthetic illustration using seed 7.

## What to check

* E1 and E2 compare channel models and drift. E2 uses ten 1,000-slot simulations per policy and drift. calibration_audit.csv independently reconstructs decision weights, per-expert errors, variation terms, threshold disagreements and the physical event inequalities for the E2 step setting. For each rate in Table G10 sum the corresponding count across seeds before dividing by the sum of n. The diagnostic bounds use feedback already observed.
* E3 uses a scenario model of serial inference. Work, dropped bits, early-exit savings and terminal backlog partition arrived bits. The accuracy weights are assigned profile values. In the original protocol the Alibaba raw-event pool is shared. e3_disjoint.py separately refits GNN-Fast with the original test records excluded from that replicate's training windows. The procedure permits both earlier and later training events. Each training window has 1,080 sorted records and the evaluation window has 2,160. The hash is over the binned arrival array before simulation. The 20 starts in e3_disjoint.csv are zero-based.
* E4 uses 60 training episodes per learned policy. Shanghai is divided chronologically before user hashing, with topology statistics estimated on the first partition. The ten replications share one test arrival window. trace_audit.csv checks the physical file sources, overlaps and 20 Opt replays under E3 and E4. A parent process can print empty provenance when its workers loaded the traces. The independent audit requires actual CSV use in every replay.
* E5 uses 20 training episodes with 50 slots. Its 1,000-user case schedules at most 100 nodes. Superframe interval one reuses the same run. E6 uses a 400-slot step shift and separates lag, readout noise, single-channel and actuator choices. ROBUST generates the six auxiliary sweeps other than the E5 superframe test and event-disjoint E3.
* The default 2 ms service deadline is distinct from the 10 ms frame. Work may be late, and illumination is capped at 2 ms of activity plus 5 ms of pre-charge. Every attempt generates a battery residual and every actual transmission generates a rate residual. A failed radio start remains in the attempted-offload denominator and has no rate label. OnTime counts only delivered bits from plans meeting the service deadline. The rate controller never observes a failed start's counterfactual radio rate.
* The E2 simulation and bootstrap uncertainty concern the specified environment. Simulated labels do not establish hardware observability. The drift theorem assumes simultaneous service and energy slack as well as a scheduling and execution gap bound.


## Additional checks for Tables G12 to G15

Run diagnostics.py on the supplied files without simulation. It matches ten seeds per setting, checks the original rows of all four feedback controls and the full-graph rows against E4, and writes physical_bounds.csv, net_utility.csv and diagnostic_intervals.csv. The latter has 108 additional exploratory comparisons, with 5,000 paired resamples using NumPy seed 42. No multiplicity correction is applied. Work and risk differences are percentage points. Net utility differences are joules per slot. The joint flag in net_utility.csv compares the two empirical rates with 2% and 1%. For 0.08 load the short and long runs have different seeds and shift times.

The feedback experiment uses 120 closed-loop evaluations. The three modes share the initial inputs for each policy and seed. Impute inserts a synthetic error of one at failed radio starts before the updater processes feedback. It never counts the synthetic value as a measured label. Segmented integrates changing interference across transmission start and stop events, with fixed sub-band overlap and proportional energy use. Both variants allow subsequent control actions and states to change. Each reference must reproduce the corresponding main-run metrics.

The graph experiment separately trains each of 20 models. A self-loop ablation replaces adjacency with the identity throughout training, validation and testing. The loss retains the coupling between cells. The projection audit checks final dispatched tuples for positive bandwidth, CPU limits, battery use, deadline, and power. Training counts include only selected actions. Evaluation counts include validation as well as final test. Times for instrumented E4 runs are not deployment benchmarks. In E4 only LyDROO continues to update neural weights on test inputs. Its validation path is deterministic. The PPO variants use one multiplier for a step-averaged combined cost as documented in Appendix E.

Continuous projection returns the same double-precision allocation used to compute service. Below 1 bit/s of calibrated rate a remote branch has zero capacity. The finite-difference derivative and the bandwidth straight-through derivative are training approximations. See tests/test_projection_and_feedback.py. The completed_requests counter includes dequeues after drops. Use full_pct for the complete-request fraction and interpret delay as time to dequeue.

Optional E3 checkpointing is enabled with --checkpoint on e3_disjoint.py. If a .e3_cache directory exists next to the output, the script checks the input and source fingerprint for a matching run. Use a new output folder to force retraining.

## Run provenance

The release retains the original E3 main table, which uses the separate discrete enumerator. The ten E3 event-disjoint fits were repeated after the continuous projection change. Their non-timing outputs agreed with the earlier values. The original E3 main suite was not fully rerun for this release. E4 GNN-Fast was refitted with its final tuples audited, alongside the ten independently trained self-loop controls. Other E4 policy rows retain their original runs. E5 uses ten refitted controllers, with their weights saved before serial evaluation. The standard runner performs that training in process. Absolute timing values will vary. E1, E2, E6 and the earlier sensitivity sweeps are retained. The new closed-loop runs independently reproduce four reference settings for E2 and E4.
