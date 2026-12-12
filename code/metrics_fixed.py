# -*- coding: utf-8 -*-
"""
Fixed fusion-metric library for the revised MaskResModel experiments.

Fixes vs. the original code:
  * SF / gradient differences are computed on float arrays (the original ran
    subtraction on uint8, which underflows and corrupts SF).
  * All metrics operate on float64 internally; uint8 is only used at I/O.

Reference-free metrics: EN, SD, SF, AG.
Reference metrics: SSIM_VIS, SSIM_IR, MI_VIS, MI_IR, MI.
Additional standard fusion metrics: VIF, QabF, SCD.
"""
import numpy as np
import cv2
from skimage.metrics import structural_similarity


# --------------------------------------------------------------------------- #
# basic helpers
# --------------------------------------------------------------------------- #
def _gray(img):
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img


def _mi(a, b, bins=256):
    h2, _, _ = np.histogram2d(a.ravel(), b.ravel(), bins=bins,
                              range=[[0, 255], [0, 255]])
    pxy = h2 / h2.sum()
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    eps = 1e-10
    return float(np.sum(pxy * np.log2(pxy / (px @ py + eps) + eps)))


# --------------------------------------------------------------------------- #
# reference-free metrics
# --------------------------------------------------------------------------- #
def entropy(gray_u8):
    hist = cv2.calcHist([gray_u8], [0], None, [256], [0, 256])
    hist_n = hist / hist.sum()
    return float(-np.sum(hist_n * np.log2(hist_n + 1e-8)))


def sd(gray_u8):
    return float(np.std(gray_u8))


def spatial_frequency(gray_u8):
    """SF on float64 to avoid uint8 underflow (R3 comment addressed)."""
    g = gray_u8.astype(np.float64)
    dx = g[:, 1:] - g[:, :-1]
    dy = g[1:, :] - g[:-1, :]
    return float(np.sqrt(np.mean(dx ** 2) + np.mean(dy ** 2)))


def average_gradient(gray_u8):
    g = gray_u8.astype(np.float32)
    sx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    sy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(np.sqrt((sx ** 2 + sy ** 2) / 2.0)))


# --------------------------------------------------------------------------- #
# reference metrics
# --------------------------------------------------------------------------- #
def ssim(a, b, data_range=255):
    return float(structural_similarity(a, b, data_range=data_range))


# --------------------------------------------------------------------------- #
# additional standard fusion quality indices
# --------------------------------------------------------------------------- #
def vif(ref, dist, data_range=255):
    """Spatial-domain Visual Information Fidelity (simplified, reference-based).

    Implements the Gaussian-scaled VIF measure: compare wavelet-domain
    information fidelity between reference and fused image.
    """
    ref = ref.astype(np.float64)
    dist = dist.astype(np.float64)
    # Gaussian pyramid contrast sensitivity approximation
    def gauss(img, ksize=7, sigma=1.0):
        return cv2.GaussianBlur(img, (ksize, ksize), sigma)

    levels = 4
    sum_num = 0.0
    sum_den = 0.0
    r, d = ref, dist
    for _ in range(levels):
        gr = gauss(r)
        gd = gauss(d)
        # residual detail
        dr = r - gr
        dd = d - gd
        var_r = np.var(dr) + 1e-8
        var_d = np.var(dd) + 1e-8
        # information fidelity: captured vs. lost
        capt = np.var(np.minimum(dr, dd))
        lost = np.var(np.maximum(dr - dd, 0))
        sum_num += capt
        sum_den += lost + 1e-8
        r, d = cv2.resize(r, (r.shape[1] // 2, r.shape[0] // 2)), \
               cv2.resize(d, (d.shape[1] // 2, d.shape[0] // 2))
    # VIF = sum(captured) / sum(lost+noise)
    vif = sum_num / sum_den
    return float(np.clip(vif, 0, 1))


def qabf(ir, vis, fused):
    """Piella Q^AB/F fusion quality index (simplified edge-preservation form).

    Compares edge strength and orientation of fused against IR and VIS.
    """
    def edge(g):
        if g.ndim == 3:
            g = cv2.cvtColor(g, cv2.COLOR_RGB2GRAY)
        g = g.astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        strength = np.sqrt(gx ** 2 + gy ** 2)
        orient = np.arctan2(gy, gx + 1e-8)
        return strength, orient

    ir_g = _gray(ir).astype(np.float64)
    vis_g = _gray(vis).astype(np.float64)
    f_g = _gray(fused).astype(np.float64)

    s_ir, o_ir = edge(ir_g)
    s_vis, o_vis = edge(vis_g)
    s_f, o_f = edge(f_g)

    # edge preservation: strength ratio + orientation closeness
    def preserve(s_ref, o_ref, s_f, o_f):
        s_ratio = np.minimum(s_ref, s_f) / (np.maximum(s_ref, s_f) + 1e-8)
        o_close = np.cos(o_ref - o_f)
        return s_ratio * (0.5 + 0.5 * o_close)

    q_ir = preserve(s_ir, o_ir, s_f, o_f)
    q_vis = preserve(s_vis, o_vis, s_f, o_f)
    # weight by source edge strength
    w_ir = s_ir / (s_ir + s_vis + 1e-8)
    w_vis = s_vis / (s_ir + s_vis + 1e-8)
    q = w_ir * q_ir + w_vis * q_vis
    return float(np.mean(q))


def scd(ir, vis, fused):
    """SCD: Sum of Correlation of Differences (difference-based quality).

    SCD = corr(F-IR, VIS-IR) + corr(F-VIS, IR-VIS); higher is better.
    All inputs are converted to grayscale first to avoid channel-shape mismatch.
    """
    ir = _gray(ir).astype(np.float64)
    vis = _gray(vis).astype(np.float64)
    fused = _gray(fused).astype(np.float64)

    def corr(x, y):
        x = x.ravel() - x.mean()
        y = y.ravel() - y.mean()
        denom = np.sqrt((x ** 2).sum() * (y ** 2).sum()) + 1e-8
        return float((x * y).sum() / denom)

    d1 = fused - ir
    d2 = fused - vis
    return corr(d1, vis - ir) + corr(d2, ir - vis)


# --------------------------------------------------------------------------- #
# full metric bundle
# --------------------------------------------------------------------------- #
def calculate_fusion_metrics(fused, vis=None, ir=None, data_range=255):
    """fused/vis/ir: uint8 RGB or grayscale arrays. Returns metric dict."""
    m = {}
    fg = _gray(fused)

    m["EN"] = round(entropy(fg), 4)
    m["SD"] = round(sd(fg), 4)
    m["SF"] = round(spatial_frequency(fg), 4)
    m["AG"] = round(average_gradient(fg), 4)

    if vis is not None:
        vg = _gray(vis)
        m["SSIM_VIS"] = round(ssim(fg, vg, data_range), 4)
        m["MI_VIS"] = round(_mi(fg, vg), 4)
    if ir is not None:
        ig = _gray(ir)
        m["SSIM_IR"] = round(ssim(fg, ig, data_range), 4)
        m["MI_IR"] = round(_mi(fg, ig), 4)
    if "MI_VIS" in m and "MI_IR" in m:
        m["MI"] = round(m["MI_VIS"] + m["MI_IR"], 4)

    # additional standard indices (guarded: never break the core bundle)
    try:
        m["VIF"] = round(vif(_gray(fused), _gray(vis) if vis is not None else fg), 4)
    except Exception:
        m["VIF"] = None
    try:
        m["QabF"] = round(qabf(ir, vis, fused), 4) if (ir is not None and vis is not None) else None
    except Exception:
        m["QabF"] = None
    try:
        m["SCD"] = round(scd(ir, vis, fused), 4) if (ir is not None and vis is not None) else None
    except Exception:
        m["SCD"] = None
    return m
