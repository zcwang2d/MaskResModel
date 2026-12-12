# -*- coding: utf-8 -*-
"""
LiteLoss — objective of the highlight-free variants (optimisation round 20261212).

Architecture = MaskResModelV2("no_highlight"):
    F = (VIS + res) * (1 - w * M) + IR * (w * M),   w = sigmoid(ir_w)

Differences from the legacy objective in code/loss.py:
  * the residual is no longer pulled towards the constant 0.2 inside the mask
    (Reviewer 1, Scientific Reports); it is only L1-regularised, so it stays
    near zero unless another term rewards it;
  * optional infrared-fidelity, visible-SSIM and visible-gradient terms;
  * the mask target is the per-sample min-max normalised infrared image (the
    same normalisation as the training-free closed-form rule).

    L = w_mask*L_mask + w_bg*L_bg + w_ir*L_ir + w_res*|res|
        + w_ssim_vis*(1-SSIM(F, VIS)) + w_grad_vis*L_grad(F, VIS)
"""
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

CODE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code")
if CODE not in sys.path:
    sys.path.insert(0, CODE)
HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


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


class LiteLoss(nn.Module):
    def __init__(self, w_mask=1.0, w_bg=0.6, w_ir=0.0, w_res=0.05,
                 w_ssim_vis=0.0, w_grad_vis=0.0):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.w_mask = w_mask
        self.w_bg = w_bg
        self.w_ir = w_ir
        self.w_res = w_res
        self.w_ssim_vis = w_ssim_vis
        self.w_grad_vis = w_grad_vis

    def forward(self, ir, vis, mask, res, fused):
        b = ir.shape[0]
        flat = ir.view(b, -1)
        mn = flat.min(dim=1).values.view(b, 1, 1, 1)
        mx = flat.max(dim=1).values.view(b, 1, 1, 1)
        ir_norm = (ir - mn) / (mx - mn + 1e-8)

        loss_mask = self.l1(mask, ir_norm)
        m3 = mask.repeat(1, 3, 1, 1)
        ir3 = ir.repeat(1, 3, 1, 1)
        loss_bg = self.l1(fused * (1 - m3), vis * (1 - m3))
        loss_ir = self.l1(fused * m3, ir3 * m3)
        reg_res = torch.mean(torch.abs(res))

        loss_ssim = 1.0 - _ssim(_gray(fused), _gray(vis))
        loss_grad = _gradient_mismatch(_gray(fused), _gray(vis))

        total = (self.w_mask * loss_mask + self.w_bg * loss_bg + self.w_ir * loss_ir
                 + self.w_res * reg_res + self.w_ssim_vis * loss_ssim
                 + self.w_grad_vis * loss_grad)
        # 6-tuple interface of MaskResLoss: total, mask, res, bg, range(=ir here), res-reg
        return total, loss_mask, reg_res, loss_bg, loss_ir, loss_ssim + loss_grad
