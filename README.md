# C-RPD

Minimal reproducibility package for **C-RPD: Conformal Risk Calibration for Partial Dispatch in Multi-Cell Wireless-Powered Edge Intelligence**.

This corrected v2.0.0 release provides the CPU simulation code, four input traces, regression fixtures, frozen results and the programs for the current article's experimental plots and tables. The algorithm and frozen estimates are unchanged. If you downloaded the earlier v2.0.0, extract the updated source archive into a fresh folder.

## Quick start

From the repository root in a fresh Python 3.12 environment with CPU PyTorch installed, run

```sh
python -m pip install -r requirements.txt
python -B -m pytest -o addopts= -p no:cacheprovider -q
python -B -m stage3.precheck
python -B reproduce.py --check-only
```

The commands run 105 tests, check the training interfaces, verify file hashes, and recompute the primary and paired analyses from the supplied records. For 22 table fragments and 10 experimental figures, install Times New Roman (regular and bold) and run

```sh
python -B reproduce.py
```

Outputs appear under `build/paper/tables/` and `build/paper/figures/`. Preserve or rename an existing build directory before repeating the command. The public package omits the manuscript, fixed architecture illustration and publisher template. The full evidence archive additionally supports reaggregation from recorded runs and compilation of both articles.

## Key files

- [Primary results](results/final/tables/primary.csv), [per-seed outcomes](results/final/tables/by_seed.csv) and [trace splits](results/final/tables/trace_isolation.csv)
- [Algorithm and simulator](src/crpd/), [final experiment grid](stage3/suite.py) and [timing benchmark](experiments/final_e5.py)
- [Frozen protocol](stage3/FREEZE.md), [statistical plan](STAGE1.md), [reproduction guide](REPRODUCIBILITY.md) and [data sources](data/README.md)

The [MIT license](LICENSE) applies to the software. Third-party data and fonts remain subject to their respective terms.

