# TAMFuse code release (local staging copy)

This directory is a clean, local-only staging copy for the manuscript
**“TAMFuse for Lightweight Infrared and Visible Image Fusion with
Temperature-Aware Masking, Adaptive Residual Enhancement, and Highlight
Suppression”**.

It was prepared on 2026-12-11. It has **not** been committed or pushed.

## Module naming

The historical code names and the manuscript names correspond as follows:

| Manuscript name | Code class/module |
|---|---|
| TAM (temperature-aware masking) | `LTSM` / `mask_net` |
| ARHE (adaptive residual enhancement) | `RCEM` / `res_net` |
| HSM (highlight suppression) | highlight-repair branch in `forward()` |
| Learnable fusion coefficients | `res_w`, `ir_w`, `theta` / AFHS |
| TAMFuse full model | `MaskResModel` and `MaskResModelV2` |

`MaskResModelV2` additionally provides the `no_highlight` ablation. The
`no_afhs`, `no_rcm`, `no_ltsm`, and `no_multi` switches are retained for the
reported ablation history.

## Directory layout

- `code/`: model, loss, dataset, metrics, training, evaluation, and data preparation scripts.
- `experiments/`: multi-seed training, pipeline driver, ablation aggregation, efficiency and detection evaluation.
- `data/`: original pair manifests only; no image data.
- `results/multi_seed_summary/`: actual CSV/JSON summaries copied from the local runs.
- `requirements.txt`: tested Python package versions.
- `LICENSE`: MIT license.

## Quick start

From the repository root:

```powershell
# Full model, one seed (the legacy single-seed entry uses seed 42)
python code/train_fusion.py --ablation full --epochs 100 `
  --out runs/seed42_full

# Three-seed pipeline: training, TNO/RoadScene evaluation, mean +/- std aggregation
python experiments/run_pipeline.py --ablation full --seeds 42 36 66 `
  --epochs 100 --select-by val

# Evaluate an existing checkpoint
python code/eval_fusion.py `
  --run runs/seed42_full `
  --manifest data/tno.csv `
  --out results/seed42_full_tno
```

The pipeline writes checkpoints, logs, fused images, per-image metrics, and
aggregate summaries under `runs/` and `results/`. Those binary/generated
artifacts are ignored by `.gitignore`.

## Reproducibility notes

- The tested environment was Python 3.12.13, PyTorch 2.11.0+cu128, and CUDA 12.8.
- The included manifests preserve the original local absolute paths. They
  must be regenerated or edited before running on another machine.
- Checkpoints and fused images are not included because of size and dataset
  licensing constraints. They can be attached as GitHub Release assets if
  desired.
- The detection scripts require an independently annotated detection dataset
  and external detector outputs. Missing GT or weights cause the script to
  stop rather than produce placeholder metrics.
- `results/multi_seed_summary/` contains only files actually produced by the
  local runs; missing seeds or failed stages are not imputed.

## Before pushing

1. Review `data/*.csv` and any remaining external paths.
2. Confirm that no dataset images, checkpoints, logs, tokens, or private data
   are staged.
3. Run `python -m compileall code experiments`.
4. Commit and push through the preferred branch strategy.
