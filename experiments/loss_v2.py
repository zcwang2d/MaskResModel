# -*- coding: utf-8 -*-
import os as _os
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[1]
"""
MaskResLossV2 — base objective + structural fidelity auxiliary losses.

This variant keeps every original term from ``code/loss.py`` unchanged and adds
two structure-preservation terms aimed at the weak non-reference metrics
(SSIM_IR, SCD, Q^AB/F):

  * L_grad  : mean absolute finite-difference gradient mismatch between the
              fused image and each source (IR gray, VIS gray).
  * L_ssim  : (1 - SSIM(F, IR)) [+ (1 - SSIM(F, VIS))] on grayscale.
              ``ssim_side="ir"`` drops the VIS SSIM term so the structural
              fidelity targets only the weak IR side.

The architecture is untouched; only the training objective changes. The
6-tuple return interface of ``MaskResLoss`` is preserved so the existing
training loop keeps working unchanged.
"""
import sys
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

CODE = str(_REPO_ROOT / "code")
if CODE not in sys.path:
    sys.path.insert(0, CODE)
from loss import MaskResLoss  # noqa: E402


def _gray(x):
    """Reduce an RGB tensor to single-channel gray if needed."""
    if x.dim() == 4 and x.shape[1] == 3:
        return x.mean(dim=1, keepdim=True)
    return x


def _gradient_mismatch(a, b):
    """L1 mismatch of horizontal/vertical finite-difference gradients."""
    def grad(x):
        gx = x[:, :, :, 1:] - x[:, :, :, :-1]
        gy = x[:, :, 1:, :] - x[:, :, :-1, :]
        return gx, gy
    ax, ay = grad(a)
    bx, by = grad(b)
    return F.l1_loss(ax, bx) + F.l1_loss(ay, by)


def _gaussian_window(channels, window_size=11, sigma=1.5, device=None):
    coords = torch.arange(window_size, dtype=torch.float32, device=device)
    coords -= window_size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g /= g.sum()
    window = g.unsqueeze(0) * g.unsqueeze(1)
    return window.expand(channels, 1, window_size, window_size).contiguous()


def _ssim(x, y, window_size=11, sigma=1.5, C1=0.01 ** 2, C2=0.03 ** 2):
    """Mean SSIM between two grayscale [B,1,H,W] tensors in [0,1]."""
    channels = x.shape[1]
    window = _gaussian_window(channels, window_size, sigma, x.device)
    pad = window_size // 2
    mu_x = F.conv2d(x, window, padding=pad, groups=channels)
    mu_y = F.conv2d(y, window, padding=pad, groups=channels)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y

    sigma_x = F.conv2d(x * x, window, padding=pad, groups=channels) - mu_x2
    sigma_y = F.conv2d(y * y, window, padding=pad, groups=channels) - mu_y2
    cov = F.conv2d(x * y, window, padding=pad, groups=channels) - mu_xy

    num = (2 * mu_xy + C1) * (2 * cov + C2)
    den = (mu_x2 + mu_y2 + C1) * (sigma_x + sigma_y + C2)
    return (num / den).mean()


class MaskResLossV2(nn.Module):
    """Objective = original MaskResLoss + weighted gradient/SSIM terms."""

    def __init__(self, ablation="full", w_grad=0.15, w_ssim=0.15, ssim_side="both"):
        super().__init__()
        self.base = MaskResLoss(ablation)
        self.w_grad = w_grad
        self.w_ssim = w_ssim
        self.ssim_side = ssim_side

    def forward(self, ir, vis, mask, res, fused):
        total, lm, lr_, lb, rr, rre = self.base(ir, vis, mask, res, fused)

        f_gray = _gray(fused)
        v_gray = _gray(vis)
        ir_gray = ir

        loss_grad = _gradient_mismatch(f_gray, ir_gray) + _gradient_mismatch(f_gray, v_gray)
        loss_ssim = 1.0 - _ssim(f_gray, ir_gray)
        if self.ssim_side == "both":
            loss_ssim = loss_ssim + (1.0 - _ssim(f_gray, v_gray))

        total = total + self.w_grad * loss_grad + self.w_ssim * loss_ssim
        # keep the 6-tuple interface; auxiliary terms are diagnostics only
        return total, lm, lr_, lb, rr, rre
