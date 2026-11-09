# OrbitEdit

This directory contains the final inference-time comparison and ablation
pipelines for OrbitEdit. It contains source code only; model weights,
datasets, generated images, and experiment tables are intentionally excluded.

## Layout

```text
OrbitEdit/
├── run_pie_bench.py          # unified generation entry point
├── utils.py                  # dataset/config helpers
├── pipelines/                # baseline, OrbitEdit, and ablation pipelines
└── README.md
```

The `pipelines/` directory includes the three one-step baselines and their
OrbitEdit variants, the multi-step/few-step comparison implementations, and
`evaluate_results.py` for the unified metric report.

## Local paths

Set `ORBITEDIT_CHECKPOINT_ROOT` to the directory containing the local CLIP
and DINO checkpoints. The Stable Diffusion component root is supplied to the
runner with `--model-root` (or defaults to `/sd-turbo`). No checkpoint is
committed to this repository.

## Run generation

```bash
export ORBITEDIT_CHECKPOINT_ROOT=/path/to/checkpoints
python run_pie_bench.py \
  --pie-root /path/to/pie_bench \
  --model-root /path/to/sd-turbo \
  --pipeline-name orbitedit_chordedit \
  --method-name OrbitEdit-ChordEdit \
  --device cuda:0
```

Pipeline names are resolved from `pipelines/` by the unified runner. Use
`python run_pie_bench.py --help` to inspect dataset and edit options.

## Run evaluation

```bash
python pipelines/evaluate_results.py \
  --results-root /path/to/results \
  --dataset-root /path/to/pie_bench \
  --method OrbitEdit-ChordEdit \
  --output-root /path/to/evaluation
```

The evaluator writes per-sample CSV, summary CSV/JSON/TXT, and a compact
method TXT row. It does not require ground-truth target images for the
background PSNR/MSE and CLIP metrics used by this project.

