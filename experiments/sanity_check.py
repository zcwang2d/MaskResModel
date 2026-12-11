# -*- coding: utf-8 -*-
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
"""Smoke test: every ablation variant forwards, computes loss, and backprops one step."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = str(_REPO_ROOT / "code")
sys.path.insert(0, CODE)
sys.path.insert(0, HERE)

import torch  # noqa: E402
from model_v2 import MaskResModelV2, ABLATIONS  # noqa: E402
from loss import MaskResLoss  # noqa: E402

B, H, W = 2, 256, 256
ir = torch.rand(B, 1, H, W)
vis = torch.rand(B, 3, H, W)

for ab in ABLATIONS:
    model = MaskResModelV2(ab)
    crit = MaskResLoss(ab)
    fused, mask, res = model(ir, vis)
    loss, *_ = crit(ir, vis, mask, res, fused)
    loss.backward()
    n_params = sum(p.numel() for p in model.parameters())
    assert fused.shape == (B, 3, H, W), fused.shape
    assert mask.shape[0] == B
    print(f"[sanity] {ab:14s} loss {loss.item():.4f} params {n_params} "
          f"fused {tuple(fused.shape)} OK")

print("[sanity] ALL VARIANTS OK")
