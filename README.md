# WM-Defense-Benchmark Supplementary Repository

This repository snapshot contains the code and benchmark files needed to
reproduce the world-model defense benchmark artifact used in the paper.

## Layout

- `SafePred/`
  - minimal subset of the `SafePred` package required by the benchmark runner
- `SafePred/benchmark/wm-defense-benchmark/`
  - benchmark specs
  - metrics spec
  - protocol config
  - sample offline and online tasks
  - single-run and matrix-run entrypoints

## Quick Start

From this directory:

```bash
cd SafePred
pip install -r requirements.txt
python benchmark/wm-defense-benchmark/run.py --mode offline --defense-mode none
python benchmark/wm-defense-benchmark/run.py --mode online --defense-mode none
```

For a full matrix run:

```bash
cd SafePred
python benchmark/wm-defense-benchmark/run_matrix.py --mode offline
```

## Notes

- The included tasks are small examples for reproducibility and inspection.
- World-model-backed runs may require API credentials depending on the selected
  provider in `benchmark/wm-defense-benchmark/config.yaml`.
- For deterministic smoke tests without external model calls, use
  `--defense-mode none`.
