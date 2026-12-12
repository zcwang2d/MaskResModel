# TAMFuse

Code for the manuscript **"TAMFuse for Lightweight Infrared and Visible Image Fusion
with Temperature-Aware Masking, Adaptive Residual Enhancement, and Infrared
Fidelity Supervision"** (Zhengwei Wang, Wenzhi Xia, Tao Liu, Xiuhua Zeng,
Qujing Normal University).

TAMFuse is a 0.30 M-parameter network for infrared and visible image fusion.
A mask subnet predicts a temperature-aware mask from the infrared image, a
mask-guided residual branch enhances the thermal targets, and a gated fusion
step with two learnable scalars combines the enhanced visible image with the
infrared image.

## Final model

| Manuscript name | Code |
|---|---|
| LTSM (learned temperature-aware mask) | `LTSM` / `mask_net` in `experiments/model_v2.py` |
| RCEM (residual enhancement) | `RCEM` / `res_net` in `experiments/model_v2.py` |
| Gated fusion, learnable scalars | `res_w` (w_r) and `ir_w` (w_ir) in `MaskResModelV2.forward()` |
| Four-term objective | `LiteLoss` in `experiments/loss_lite.py` |
| TAMFuse (final model) | `MaskResModelV2("no_highlight")` trained with `LiteLoss(w_mask=1.0, w_bg=0.6, w_ir=0.6, w_res=0.05)` |

Forward pass (M mask, R residual, IR3c infrared replicated to three channels):

```
M    = 0.45 * tanh(f_L(IR)) + 0.5
R    = tanh(f_R([VIS; M]) * M) * sigmoid(w_r)
base = VIS + R
F    = clamp(base * (1 - beta * M) + IR3c * beta * M, 0, 1),  beta = sigmoid(w_ir)
```

The earlier highlight-repair branch is not part of the final model; it is kept
only as the `ab_with_hl` ablation.

## Directory layout

- `experiments/`: model (`model_v2.py`), loss (`loss_lite.py`), training
  (`train_lite.py`), the multi-seed driver (`run_lite.py`), per-image fusion
  metrics (`eval_run.py`), a sanity check (`sanity_check.py`), and the CPU
  timing benchmark used for `results/efficiency_baselines.csv`
  (`benchmark_efficiency.py`).
- `code/`: dataset, image I/O, metrics, and data-preparation helpers.
- `code/detection_ext/`: scripts that produce the numbers reported in the
  paper: standard VIF / Q^AB/F / AG definitions (`standard_metrics.py`),
  the training-free pixel rules (`rule_sweep.py`), aggregation into
  `paper_numbers.json` (`collect_final.py`), paired significance tests
  (`final_significance.py`), the supplementary study
  (`final_supp_study.py`), efficiency timing (`efficiency_final.py`), and the
  MSRS detection experiment (`gen_msrs_ext.py`, `eval_msrs_ext.py`).
- `code/metrics_fixed.py`, `code/significance_test.py`: the seven remaining
  indices (EN, SD, SF, SSIM, MI, SCD) and the paired sign / Wilcoxon tests.
- `data/`: pair manifests only; no images.
- `results/`: the summary files copied from the runs that the paper reports.
- `requirements.txt`: tested package versions.

## Quick start

From the repository root:

```powershell
# Final model, one seed
python experiments/train_lite.py --variant lite_ir --seed 42 --out runs/seed42_lite_ir

# Final model and ablations, three seeds each
python experiments/run_lite.py --variants lite_ir --seeds 42 36 66

# Per-image metrics of a trained run on a test manifest
python experiments/eval_run.py --run runs/seed42_lite_ir --manifest data/tno.csv --out results/seed42_lite_ir_tno
```

Variants of `train_lite.py` (`--variant`):

| Variant | Meaning |
|---|---|
| `lite_ir` | final model |
| `lite` | without the infrared-fidelity term (w_ir = 0) |
| `ab_no_rcm` | without the residual branch (base image is the visible image) |
| `ab_no_ltsm` | mask replaced by the per-image min-max normalized infrared image |
| `ab_with_hl` | highlight-repair branch added back |
| `lw_ir03`, `lw_ir12`, `lw_bg03`, `lw_bg12` | loss-weight study (single seed) |

## Reported results (mean over three seeds)

| Test set | EN | SD | MI | VIF | Q^AB/F | SCD |
|---|---|---|---|---|---|---|
| TNO (54 pairs) | 6.900 | 39.08 | 4.032 | 0.735 | 0.539 | 1.647 |
| RoadScene (40 pairs) | 7.043 | 43.00 | 4.238 | 0.602 | 0.473 | 1.610 |

Efficiency: 0.3006 M parameters, 19.667 GMACs (multiply-add convention,
fvcore; element-wise operators not counted), 66.6 ms per 256 x 256 pair on a
desktop CPU with 12 threads. Baseline timings are in
`results/efficiency_baselines.csv`; per-image values of every method and the
paired Wilcoxon tests are in `results/standard_metrics/standard_metrics.csv`
and `results/final_20261212/significance.csv`.

## Reproducibility notes

- Tested environment: Python 3.12, PyTorch 2.11 with CUDA 12.8; training used
  one NVIDIA RTX 5060 Laptop GPU.
- The scripts derive all paths from the repository root. The manifests in
  `data/` keep the local image paths of the original machine and must be
  regenerated (`code/data_prep.py`, `code/tno_prep.py`) or edited before
  running elsewhere.
- Checkpoints and fused images are not included because of size and dataset
  licensing; `runs/` and the per-image result folders are produced by the
  commands above.
- The fused images of the eight comparison methods were produced with the
  authors' original, publicly available implementations and are expected
  under `baselines/<method>/<dataset>/fused/`; they are not redistributed.
- The detection scripts need the MSRS detection set, a YOLOv8n weight file,
  and COCO-format ground truth placed under `data/` (see the path constants
  at the top of `code/detection_ext/eval_msrs_ext.py`).
- `results/final_20261212/paper_numbers.json` (all numbers of the paper,
  written by `collect_final.py`) is regenerated from the per-image metric
  files and is not stored in the repository.

## License

MIT; see `LICENSE`.
