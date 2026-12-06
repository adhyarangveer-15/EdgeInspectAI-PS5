"""Freeze validated textile/packaging/automotive heads, fix textile ch33 broadcast,
and train an upgraded multi-scale spatial Pharma head on disjoint MVTec pharma data.

No test/val/card/camera-card images are used in training or threshold calibration.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_surface_v2 import (
    DOMAIN_SPECS,
    MultiScaleSurfaceHeads,
    _conv_bn_relu,
    focal_bce_with_logits,
    set_seed,
)


class PharmaSpatialHeadV2(nn.Module):
    """High-resolution dedicated Pharma spatial + contextual head.

    Receives frozen shared features (32x32x96), raw RGB image (256x256x3),
    fine stride-4 backbone features b1 (64x64x24), and semantic b4 (16x16x112).
    """

    def __init__(self, num_named: int = 9):
        super().__init__()
        self.num_named = num_named

        # Dedicated fine RGB edge/imprint/contrast branch (preserving 4x4 / 8x8 detail)
        self.ph_rgb = nn.Sequential(
            _conv_bn_relu(3, 16, k=3, s=2, p=1),
            _conv_bn_relu(16, 24, k=3, s=2, p=1),
            _conv_bn_relu(24, 32, k=3, s=2, p=1),
        )
        # Dedicated trainable b1 alignment (64->32) for hairline cracks & imprints
        self.ph_b1 = _conv_bn_relu(24, 48, k=3, s=2, p=1)
        # Semantic capsule-vs-pill + global tone context from b4
        self.b4_avg = nn.AvgPool2d(16)
        self.b4_max = nn.MaxPool2d(16)
        self.b4_ctx = nn.Sequential(
            nn.Conv2d(224, 128, kernel_size=1),
            nn.ReLU(inplace=True),
        )

        # Combine shared(96) + ph_rgb(32) + ph_b1(48) = 176 -> 128 + b4_ctx(128)
        self.proj_in = nn.Conv2d(176, 128, kernel_size=1, bias=False)
        self.norm_in = nn.Sequential(
            nn.BatchNorm2d(128, momentum=0.05),
            nn.ReLU(inplace=True),
        )

        # Multi-receptive-field spatial refinement (3x3 standard + 3x3 dilated d=2)
        self.branch_local = _conv_bn_relu(128, 64, k=3, s=1, p=1)
        self.branch_ctx = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(64, momentum=0.05),
            nn.ReLU(inplace=True),
        )
        self.skip_1x1 = nn.Conv2d(128, 128, kernel_size=1, bias=False)
        self.merge = _conv_bn_relu(128, 96, k=3, s=1, p=1)

        self.spatial_cls = nn.Conv2d(96, num_named + 1, kernel_size=1)
        self.global_avg = nn.AvgPool2d(32)
        self.global_max = nn.MaxPool2d(32)
        self.global_mlp = nn.Sequential(
            nn.Conv2d(192, 96, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(96, num_named + 1, kernel_size=1),
        )

        self.anom_conv = nn.Sequential(
            nn.Conv2d(96, 48, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 1, kernel_size=1),
        )
        self.anom_global = nn.Sequential(
            nn.Conv2d(192, 48, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 1, kernel_size=1),
        )

        self.rev_conv = nn.Sequential(
            nn.Conv2d(96, 48, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 1, kernel_size=1),
        )
        self.rev_global = nn.Sequential(
            nn.Conv2d(192, 64, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
        )

    def forward(self, shared: torch.Tensor, image: torch.Tensor, b1: torch.Tensor, b4: torch.Tensor):
        f_rgb = self.ph_rgb(image)
        f_b1 = self.ph_b1(b1)
        g4 = torch.cat([self.b4_avg(b4), self.b4_max(b4)], dim=1)
        ctx = self.b4_ctx(g4)
        x0 = self.norm_in(self.proj_in(torch.cat([shared, f_rgb, f_b1], dim=1)) + ctx)

        h = torch.cat([self.branch_local(x0), self.branch_ctx(x0)], dim=1) + self.skip_1x1(x0)
        feat = self.merge(h)

        g = torch.cat([self.global_avg(feat), self.global_max(feat)], dim=1)
        logits_sp = self.spatial_cls(feat)
        logits_gl = self.global_mlp(g)
        logits = logits_sp + 0.40 * logits_gl
        probs = F.softmax(logits, dim=1)
        named_probs = probs[:, 1:, :, :]

        anom_logit = self.anom_conv(feat) + 0.50 * self.anom_global(g)
        p_anom = torch.sigmoid(anom_logit)

        rev_logit = self.rev_conv(feat) + 0.65 * self.rev_global(g)
        p_rev = torch.sigmoid(rev_logit)

        return {
            "logits": logits,
            "logits_gl": logits_gl.flatten(1),
            "named_probs": named_probs,
            "anom_logit": anom_logit,
            "p_anom": p_anom,
            "p_rev": p_rev,
        }


class SplicedSurfaceV2Model(nn.Module):
    """Combines frozen SurfaceV2 trunk/textile/packaging/automotive + PharmaV2 + scalar textile ch33."""

    def __init__(self, base_heads: MultiScaleSurfaceHeads, pharma_head: PharmaSpatialHeadV2):
        super().__init__()
        self.base = base_heads
        self.pharma = pharma_head

    def forward(self, image: torch.Tensor, b1: torch.Tensor, b2: torch.Tensor, b4: torch.Tensor, cat1: torch.Tensor):
        shared = self.base.encode_shared(image, b1, b2, b4, cat1)
        ot = self.base.head_textile(shared)
        op = self.base.head_packaging(shared)
        oa = self.base.head_automotive(shared, cat1=cat1)
        oh = self.pharma(shared, image, b1, b4)

        # Broadcast textile ch33 max cleanly to all 32x32 cells so gate_map[0, 0] == max(p_rev)
        t_rev_scalar = torch.max_pool2d(ot["p_rev"], kernel_size=32)  # (B, 1, 1, 1)
        t_rev_map = (ot["p_rev"] * 0.0) + t_rev_scalar

        return torch.cat(
            [
                ot["named_probs"],   # 0..7
                ot["p_anom"],        # 8
                op["named_probs"],   # 9..15
                op["p_anom"],        # 16
                oa["named_probs"],   # 17..20
                oa["p_kol"],         # 21
                oa["p_anom"],        # 22
                oh["named_probs"],   # 23..31
                oh["p_anom"],        # 32
                t_rev_map,           # 33 (scalar-broadcasted for SurfaceDetector & inspect_edge)
                oh["p_rev"],         # 34 (spatial top3 review map for pharma)
            ],
            dim=1,
        )


def pharma_augment_pair(
    rgb: np.ndarray,
    mask: np.ndarray | None,
    rng: np.random.Generator,
    is_defective: bool,
    card_prob: float = 0.58,
    out_size: int = 256,
):
    """Pharma-tuned augmentation: preserves cracks & pill colors while faithfully simulating
    printed-card mobile video capture (portrait aspect ratios, margins, JPEG/MP4 compression, paper tones)."""
    k_rot = int(rng.integers(0, 4))
    if k_rot:
        rgb = np.rot90(rgb, k_rot).copy()
        if mask is not None:
            mask = np.rot90(mask, k_rot).copy()
    if rng.random() < 0.5:
        rgb = np.fliplr(rgb).copy()
        if mask is not None:
            mask = np.fliplr(mask).copy()

    h, w = rgb.shape[:2]
    if rng.random() < 0.45:
        scale = float(rng.uniform(0.84, 1.0))
        ch = int(round(h * scale))
        cw = int(round(w * scale))
        y0 = int(rng.integers(0, max(1, h - ch + 1)))
        x0 = int(rng.integers(0, max(1, w - cw + 1)))
        crop_m = mask[int(round(y0 * mask.shape[0] / h)):int(round((y0 + ch) * mask.shape[0] / h)),
                      int(round(x0 * mask.shape[1] / w)):int(round((x0 + cw) * mask.shape[1] / w))] if mask is not None else None
        if mask is None or mask.sum() == 0 or (crop_m is not None and crop_m.sum() >= 0.70 * mask.sum()):
            rgb = rgb[y0:y0 + ch, x0:x0 + cw]
            if crop_m is not None:
                mask = crop_m

    do_card = rng.random() < card_prob
    if do_card:
        # Include portrait ~0.45..0.65 (matching 480x1066 video aspect) & landscape 1.1..1.6
        if rng.random() < 0.85:
            ar = float(rng.uniform(0.45, 1.55))
            nh = out_size
            nw = max(84, int(round(out_size * ar)))
            rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
            if mask is not None:
                mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)

        # Simulated A4 card / desk margins around pill/capsule
        if rng.random() < 0.85:
            bh, bw = rgb.shape[:2]
            pt = int(rng.uniform(0.02, 0.28) * bh)
            pb = int(rng.uniform(0.02, 0.28) * bh)
            pl = int(rng.uniform(0.02, 0.25) * bw)
            pr = int(rng.uniform(0.02, 0.25) * bw)
            if rng.random() < 0.40:
                edge_med = np.median(
                    np.concatenate([rgb[:4, :, :].reshape(-1, 3), rgb[-4:, :, :].reshape(-1, 3)], axis=0),
                    axis=0,
                )
                bg_col = tuple(int(np.clip(c + rng.integers(-10, 11), 20, 248)) for c in edge_med)
            elif rng.random() < 0.75:
                v = int(rng.integers(195, 246))
                bg_col = (v, int(np.clip(v - rng.integers(0, 10), 175, 248)), int(np.clip(v - rng.integers(0, 16), 165, 248)))
            else:
                base = int(rng.integers(55, 130))
                bg_col = (int(np.clip(base + rng.integers(-8, 16), 30, 160)),
                          int(np.clip(base + rng.integers(-12, 8), 25, 150)),
                          int(np.clip(base + rng.integers(-20, 5), 20, 145)))
            rgb = cv2.copyMakeBorder(rgb, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=bg_col)
            # Optional nested outer brighter A4 sheet border + shadow edge (printed square inside A4 sheet)
            if rng.random() < 0.50:
                v2 = int(rng.integers(215, 248))
                a4_col = (v2, int(np.clip(v2 - rng.integers(0, 6), 205, 248)), int(np.clip(v2 - rng.integers(0, 10), 200, 248)))
                opt_t, opt_b = int(rng.uniform(0.05, 0.16) * bh), int(rng.uniform(0.05, 0.16) * bh)
                opt_l, opt_r = int(rng.uniform(0.04, 0.12) * bw), int(rng.uniform(0.04, 0.12) * bw)
                rgb = cv2.copyMakeBorder(rgb, opt_t, opt_b, opt_l, opt_r, cv2.BORDER_CONSTANT, value=a4_col)
                pt += opt_t; pb += opt_b; pl += opt_l; pr += opt_r
            # Optional mild camera hand-tilt (-5..+5 deg)
            if rng.random() < 0.35:
                ang_deg = float(rng.uniform(-5.0, 5.0))
                rh, rw = rgb.shape[:2]
                M = cv2.getRotationMatrix2D((rw * 0.5, rh * 0.5), ang_deg, 1.0)
                rgb = cv2.warpAffine(rgb, M, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            else:
                M = None
            # Optional thin rectangular printed card box frame near outer margin
            if rng.random() < 0.25:
                rh, rw = rgb.shape[:2]
                cv2.rectangle(rgb, (max(2, pl // 2), max(2, pt // 2)), (rw - max(3, pr // 2), rh - max(3, pb // 2)), (70, 70, 75), thickness=2)
            if rng.random() < 0.55:
                grain = rng.normal(0.0, float(rng.uniform(1.5, 4.0)), size=rgb.shape[:2] + (1,)).astype(np.float32)
                rgb = np.clip(rgb.astype(np.float32) + grain, 0, 255).astype(np.uint8)
            if mask is not None:
                if mask.shape[:2] != (bh, bw):
                    mask = cv2.resize(mask, (bw, bh), interpolation=cv2.INTER_NEAREST)
                mask = cv2.copyMakeBorder(mask, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=0)
                if M is not None:
                    mh, mw = mask.shape[:2]
                    mask = cv2.warpAffine(mask, M, (mw, mh), flags=cv2.INTER_NEAREST, borderValue=0)

        # Optional camera downscale -> video compression (mimics 480x1066 phone MP4 + inkjet capture)
        if rng.random() < 0.70:
            ds = float(rng.uniform(0.55, 0.92))
            dh, dw = max(96, int(rgb.shape[0] * ds)), max(96, int(rgb.shape[1] * ds))
            rgb = cv2.resize(rgb, (dw, dh), interpolation=cv2.INTER_AREA)

        if rng.random() < 0.75:
            q = int(rng.integers(52, 93))
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), q])
            if ok:
                rgb = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    rgb_256 = cv2.resize(rgb, (out_size, out_size), interpolation=cv2.INTER_AREA)
    img_f = rgb_256.astype(np.float32) / 255.0

    # Mild photometric & tone-curve shifts preserving true pill/discoloration contrast
    if rng.random() < 0.85:
        # Tight +/-4% channel tint; wider scalar brightness & paper black-level lift!
        gain_rgb = rng.uniform(0.96, 1.04, size=(1, 1, 3)).astype(np.float32)
        global_gain = float(rng.uniform(0.84, 1.12))
        black_lift = float(rng.uniform(0.0, 0.11)) if do_card else float(rng.uniform(-0.04, 0.04))
        gamma = float(rng.uniform(0.90, 1.12))
        img_f = np.clip(img_f, 0.0, 1.0) ** gamma
        img_f = np.clip(img_f * (gain_rgb * global_gain) + black_lift, 0.0, 1.0)

    # Light camera blur ONLY (sigma <= 0.55, avoiding erasing 2px hairline cracks)
    if rng.random() < (0.20 if is_defective else 0.35):
        sigma = float(rng.uniform(0.25, 0.55))
        img_f = cv2.GaussianBlur(img_f, (0, 0), sigmaX=sigma, sigmaY=sigma)

    # Mild subtle halftone/sensor texture (amp <= 0.015)
    if do_card and rng.random() < 0.45:
        amp = float(rng.uniform(0.004, 0.014))
        freq = float(rng.uniform(0.4, 0.9))
        phase = float(rng.uniform(0.0, 2 * math.pi))
        yy, xx = np.mgrid[0:out_size, 0:out_size].astype(np.float32)
        ang = float(rng.uniform(0.0, math.pi))
        moire = amp * np.sin((xx * math.cos(ang) + yy * math.sin(ang)) * freq + phase)[:, :, None]
        noise = rng.normal(0.0, float(rng.uniform(0.003, 0.010)), size=img_f.shape).astype(np.float32)
        img_f = np.clip(img_f + moire + noise, 0.0, 1.0)

    if mask is None:
        m32 = np.zeros((32, 32), dtype=np.float32)
    else:
        m128 = cv2.resize(mask, (128, 128), interpolation=cv2.INTER_AREA)
        m_bin = (m128 >= 24).astype(np.float32)
        if m_bin.max() == 0 and mask.max() > 0:
            m128_n = cv2.resize(mask, (128, 128), interpolation=cv2.INTER_NEAREST)
            m_bin = (m128_n > 0).astype(np.float32)
        m32 = m_bin.reshape(32, 4, 32, 4).max(axis=(1, 3))

    return np.transpose(img_f, (2, 0, 1)).astype(np.float32), m32


def load_pharma_cal_views(records: list[dict], data_dir: Path):
    """Build clean studio + compressed portrait card-sim clean + defective cal views."""
    views = []
    start = DOMAIN_SPECS["pharma"]["start"]
    for r in records:
        if r["domain"] != "pharma" or r["split"] != "cal":
            continue
        rgb = np.asarray(Image.open(data_dir / "images" / r["key"]).convert("RGB"))
        img256 = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        local_idx = 0 if r["kind"] == "good" else (r["label_idx"] - start + 1)
        views.append({
            "kind": r["kind"],
            "label": r["label"],
            "local_idx": local_idx,
            "is_defective": r["kind"] != "good",
            "x": np.transpose(img256, (2, 0, 1)).astype(np.float32),
            "is_card_sim": False,
        })
        if r["kind"] == "good":
            # Deterministic portrait 9:20 / card-bordered / JPEG camera-sim clean control
            rect = cv2.resize(rgb, (240, 320), interpolation=cv2.INTER_AREA)
            padded = cv2.copyMakeBorder(rect, 60, 60, 48, 48, cv2.BORDER_CONSTANT, value=(224, 221, 214))
            ok, buf = cv2.imencode(".jpg", cv2.cvtColor(padded, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), 72])
            if ok:
                padded = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            sq = cv2.resize(padded, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            sq = np.clip(sq * 0.94 + 0.04, 0.0, 1.0)
            views.append({
                "kind": r["kind"],
                "label": r["label"],
                "local_idx": 0,
                "is_defective": False,
                "x": np.transpose(sq, (2, 0, 1)).astype(np.float32),
                "is_card_sim": True,
            })
    return views


def compute_pharma_loss(out: dict, local_targets: torch.Tensor, masks: torch.Tensor):
    logits = out["logits"]
    b, _, h, w = logits.shape
    is_def = (local_targets > 0).float()

    patch_tgt = torch.zeros((b, h, w), dtype=torch.long)
    m_dil = F.max_pool2d(masks.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1)
    for i in range(b):
        tc = int(local_targets[i].item())
        if tc > 0:
            pos = masks[i] > 0.5
            if not pos.any():
                patch_tgt[i].fill_(-100)
            else:
                border = (m_dil[i] > 0.5) & (~pos)
                patch_tgt[i] = torch.where(pos, torch.full_like(patch_tgt[i], tc), torch.zeros_like(patch_tgt[i]))
                patch_tgt[i][border] = -100

    ce_map = F.cross_entropy(logits, patch_tgt, ignore_index=-100, reduction="none")
    valid = patch_tgt >= 0
    pos_mask = patch_tgt > 0
    neg_mask = patch_tgt == 0

    pos_loss = (ce_map * pos_mask.float()).sum() / pos_mask.float().sum().clamp(min=1.0)
    neg_ce = torch.where(neg_mask, ce_map, torch.zeros_like(ce_map)).flatten(1)
    hard_neg_loss = torch.topk(neg_ce, k=max(1, (h * w) // 4), dim=1).values.mean()
    mean_neg_loss = (ce_map * neg_mask.float()).sum() / neg_mask.float().sum().clamp(min=1.0)

    probs = F.softmax(logits, dim=1)
    named = probs[:, 1:, :, :]
    img_cls_prob = torch.topk(named.flatten(2), k=3, dim=2).values.mean(dim=2).clamp(1e-5, 1.0 - 1e-5)

    tgt_onehot = torch.zeros_like(img_cls_prob)
    for i in range(b):
        tc = int(local_targets[i].item())
        if tc > 0:
            tgt_onehot[i, tc - 1] = 1.0

    img_bce = -(
        tgt_onehot * ((1.0 - img_cls_prob) ** 1.5) * torch.log(img_cls_prob) * 3.5
        + (1.0 - tgt_onehot) * (img_cls_prob ** 1.5) * torch.log(1.0 - img_cls_prob) * 1.5
    ).mean()

    gl_loss = F.cross_entropy(out["logits_gl"], local_targets)

    anom_logit = out["anom_logit"].squeeze(1)
    anom_tgt = masks.clamp(0.0, 1.0)
    l_anom_patch = focal_bce_with_logits(anom_logit[valid], anom_tgt[valid], pos_weight=2.0, gamma=1.5)
    anom_img_logit = torch.topk(anom_logit.flatten(1), k=3, dim=1).values.mean(dim=1)
    l_anom_img = focal_bce_with_logits(anom_img_logit, is_def, pos_weight=1.3, gamma=1.5)

    # Review channel (top3 matching SurfaceDetector & inspect_edge)
    p_rev = out["p_rev"].squeeze(1).clamp(1e-5, 1.0 - 1e-5)
    rev_top3 = torch.topk(p_rev.flatten(1), k=3, dim=1).values.mean(dim=1)
    l_rev_img = -(
        is_def * ((1.0 - rev_top3) ** 1.5) * torch.log(rev_top3) * 1.8
        + (1.0 - is_def) * (rev_top3 ** 1.5) * torch.log(1.0 - rev_top3) * 2.2
    ).mean()
    rev_patch_target = (anom_tgt > 0.5).float()
    l_rev_patch = (
        -(rev_patch_target * torch.log(p_rev) * 1.6 + (1.0 - rev_patch_target) * torch.log(1.0 - p_rev))
        * valid.float()
    ).sum() / valid.float().sum().clamp(min=1.0)

    # Clean-hinge penalty actively suppressing clean outliers & opening clean-vs-defect gap
    clean_mask = (is_def < 0.5)
    l_clean_hinge = torch.tensor(0.0)
    if clean_mask.any():
        l_clean_hinge = (
            ((rev_top3[clean_mask] - 0.12).clamp(min=0.0) ** 2).mean() * 3.5
            + ((img_cls_prob[clean_mask].max(dim=1).values - 0.12).clamp(min=0.0) ** 2).mean() * 3.5
        )

    return (
        1.25 * pos_loss
        + 0.85 * hard_neg_loss
        + 0.5 * mean_neg_loss
        + 1.6 * img_bce
        + 0.5 * gl_loss
        + 0.6 * l_anom_patch
        + 0.9 * l_anom_img
        + 1.6 * l_rev_img
        + 0.5 * l_rev_patch
        + l_clean_hinge
    )


def calibrate_pharma(preds_ch23_32: np.ndarray, rev34: np.ndarray, views: list[dict]):
    """Calibrate pharma thresholds + review_threshold on cal using area>=2 component matching."""
    n_cls = 10
    is_def = np.array([v["is_defective"] for v in views], dtype=bool)
    is_clean = ~is_def
    true_local = np.array([-1 if not v["is_defective"] else (v["local_idx"] - 1) for v in views], dtype=int)

    # Mirror Android/Python top3 review score + max connected spatial confidence
    flat_r = rev34.reshape(len(views), -1)
    rev_scores = np.sort(flat_r, axis=1)[:, -3:].mean(axis=1)

    # Also precompute spatial >=2-cell max scores for accuracy matching detect_surface
    # Use 2nd-highest value across 32x32? Wait max is fast for grid search, refine with CC >=2!
    def eval_with_cc(thrs, r_t):
        tp = fp = fn = tn = typed = 0
        for idx, v in enumerate(views):
            if rev_scores[idx] < r_t:
                hits = []
            else:
                hits = []
                for c in range(n_cls):
                    m = preds_ch23_32[idx, c]
                    nc, ids, stats, _ = cv2.connectedComponentsWithStats((m >= thrs[c]).astype(np.uint8), connectivity=4)
                    for k in range(1, nc):
                        if stats[k, cv2.CC_STAT_AREA] >= 2:
                            hits.append((c, float(m[ids == k].max()) / thrs[c]))
                if not hits:
                    nc, ids, stats, _ = cv2.connectedComponentsWithStats((rev34[idx] >= r_t).astype(np.uint8), connectivity=4)
                    for k in range(1, nc):
                        if stats[k, cv2.CC_STAT_AREA] >= 2:
                            hits.append((9, float(rev34[idx][ids == k].max()) / r_t))
                hits.sort(key=lambda z: -z[1])
            if v["is_defective"]:
                if hits:
                    tp += 1
                    if hits[0][0] == true_local[idx]:
                        typed += 1
                else:
                    fn += 1
            else:
                if hits:
                    fp += 1
                else:
                    tn += 1
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        fpr = fp / max(1, fp + tn)
        t_rec = typed / max(1, int(is_def.sum()))
        return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "precision": prec, "recall": rec, "F1": f1, "normal_fpr": fpr, "typed_recall": t_rec}

    # Pick optimal review_threshold
    cands_r = np.unique(np.concatenate([np.linspace(0.30, 0.88, 59), np.clip(rev_scores, 0.25, 0.92)]))
    scored_r = []
    for t in cands_r:
        pos = rev_scores >= t
        tp = int((pos & is_def).sum())
        fp = int((pos & is_clean).sum())
        fn = int((~pos & is_def).sum())
        tn = int((~pos & is_clean).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        fpr = fp / max(1, fp + tn)
        obj = f1 - 1.2 * max(0.0, fpr - 0.015) - 0.15 * fpr
        scored_r.append((float(t), float(obj)))
    best_ro = max(o for _, o in scored_r)
    plat_r = [t for t, o in scored_r if o >= best_ro - 1e-5]
    rev_thr = float(np.clip(0.5 * (min(plat_r) + max(plat_r)), 0.32, 0.88))

    # Approximate max score of >=2-cell regions per image & class: top-2 pixel value!
    second_max = np.sort(preds_ch23_32.reshape(len(views), n_cls, -1), axis=2)[:, :, -2]
    thresholds = [0.45] * n_cls
    gate_pass = rev_scores >= rev_thr
    for c in range(n_cls):
        if c == 9:
            q_cl = float(np.quantile(second_max[is_clean, c], 0.99)) if is_clean.any() else 0.55
            cands = np.linspace(max(0.50, q_cl), 0.90, 21)
            best_sc = -1e9
            best_u = 0.72
            for t in cands:
                fp = int(((second_max[:, c] >= t) & is_clean & gate_pass).sum())
                tp = int(((second_max[:, c] >= t) & is_def).sum())
                sc = (tp / max(1, int(is_def.sum()))) - 1.8 * (fp / max(1, int(is_clean.sum())))
                if sc > best_sc:
                    best_sc = sc
                    best_u = float(t)
            thresholds[c] = float(np.clip(best_u, 0.52, 0.90))
        else:
            pos_c = true_local == c
            other_cl = is_clean & gate_pass
            cands = np.unique(np.concatenate([
                np.linspace(0.25, 0.85, 41),
                np.clip(second_max[pos_c, c] - 1e-3, 0.2, 0.90) if pos_c.any() else [],
            ]))
            scored_c = []
            for t in cands:
                rec_c = int((second_max[pos_c, c] >= t).sum()) / max(1, int(pos_c.sum()))
                fpr_c = int((second_max[other_cl, c] >= t).sum()) / max(1, int(other_cl.sum()))
                scored_c.append((float(t), rec_c - 0.5 * fpr_c))
            best_sc = max(s for _, s in scored_c)
            plat_c = [t for t, s in scored_c if s >= best_sc - 1e-5]
            thresholds[c] = float(np.clip(0.5 * (min(plat_c) + max(plat_c)), 0.26, 0.86))

    # Coordinate polish using exact connected-components evaluator
    cur_t = list(thresholds)
    cur_r = rev_thr
    for _ in range(2):
        for c in range(n_cls):
            grid = np.unique(np.concatenate([np.linspace(0.24, 0.88, 25), [cur_t[c]]]))
            scored_g = []
            for g in grid:
                tr = list(cur_t); tr[c] = float(g)
                m = eval_with_cc(tr, cur_r)
                val = m["F1"] + 0.50 * m["typed_recall"] - 1.5 * max(0.0, m["normal_fpr"] - 0.015) - 0.2 * m["normal_fpr"]
                scored_g.append((float(g), val))
            bv = max(v for _, v in scored_g)
            pg = [g for g, v in scored_g if v >= bv - 1e-5]
            cur_t[c] = float(np.clip(0.5 * (min(pg) + max(pg)), 0.25, 0.88))

        rgrid = np.unique(np.concatenate([np.linspace(0.30, 0.88, 30), [cur_r]]))
        scored_rg = []
        for rg in rgrid:
            m = eval_with_cc(cur_t, float(rg))
            val = m["F1"] + 0.50 * m["typed_recall"] - 1.5 * max(0.0, m["normal_fpr"] - 0.015) - 0.2 * m["normal_fpr"]
            scored_rg.append((float(rg), val))
        brv = max(v for _, v in scored_rg)
        prg = [g for g, v in scored_rg if v >= brv - 1e-5]
        cur_r = float(np.clip(0.5 * (min(prg) + max(prg)), 0.32, 0.88))

    final_m = eval_with_cc(cur_t, cur_r)
    return cur_t, cur_r, final_m


def export_spliced_onnx(model: SplicedSurfaceV2Model, pyr_static: Path, out_onnx: Path, example_img: np.ndarray, pyr_sess: ort.InferenceSession):
    model.eval()
    b1, b2, b4, cat1 = pyr_sess.run(None, {"image": example_img})
    dummy = (
        torch.from_numpy(example_img),
        torch.from_numpy(b1),
        torch.from_numpy(b2),
        torch.from_numpy(b4),
        torch.from_numpy(cat1),
    )
    with torch.no_grad():
        pt_out = model(*dummy).numpy()

    heads_only = out_onnx.parent / "heads_spliced_only.onnx"
    torch.onnx.export(
        model,
        dummy,
        str(heads_only),
        input_names=["image", "b1", "b2", "b4", "cat1"],
        output_names=["triageScores"],
        opset_version=17,
        dynamo=False,
    )
    mp = onnx.load(str(pyr_static))
    mh = onnx.load(str(heads_only))
    mh_pref = onnx.compose.add_prefix(mh, prefix="v2/", rename_inputs=True, rename_outputs=True)
    merged = onnx.compose.merge_models(
        mp,
        mh_pref,
        io_map=[
            ("/pyramid/backbone/blocks.1/blocks.1.1/Add_output_0", "v2/b1"),
            ("/pyramid/backbone/blocks.2/blocks.2.1/Add_output_0", "v2/b2"),
            ("/pyramid/backbone/blocks.4/blocks.4.2/Add_output_0", "v2/b4"),
            ("/pyramid/Concat_1_output_0", "v2/cat1"),
        ],
    )
    for n in merged.graph.node:
        for idx, inp in enumerate(n.input):
            if inp == "v2/image":
                n.input[idx] = "image"
    kept_inputs = [i for i in merged.graph.input if i.name != "v2/image"]
    del merged.graph.input[:]
    merged.graph.input.extend(kept_inputs)
    for n in merged.graph.node:
        for idx, out in enumerate(n.output):
            if out == "v2/triageScores":
                n.output[idx] = "triageScores"
    merged.graph.output[0].name = "triageScores"
    onnx.checker.check_model(merged)
    onnx.save(merged, str(out_onnx))

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    onnx_out = sess.run(None, {"image": example_img})[0]
    diff = float(np.max(np.abs(pt_out - onnx_out)))
    print(f"Exported {out_onnx} ({out_onnx.stat().st_size / 1e6:.2f} MB), max_diff={diff:.2e}", flush=True)
    assert diff < 1e-4, f"ONNX mismatch: {diff}"
    return sess


def main():
    repo_root = Path(__file__).resolve().parent.parent
    audit_root = repo_root.parent / "ps5-audit"
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=audit_root / "mvtec_train_v2")
    parser.add_argument("--v2-dir", type=Path, default=audit_root / "surface-v2-candidate")
    parser.add_argument("--baseline-onnx", type=Path, default=audit_root / "baseline-assets" / "surface.onnx")
    parser.add_argument("--out-dir", type=Path, default=audit_root / "surface-v2-refined")
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--steps-per-epoch", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(8)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Load frozen v2 shared encoder & textile/packaging/automotive heads
    orig = onnx.load(str(args.baseline_onnx))
    inits = {i.name: onnx.numpy_helper.to_array(i).copy() for i in orig.graph.initializer}
    kolektor_weights = {
        "w0": inits["heads.2.classifier.0.weight"],
        "b0": inits["heads.2.classifier.0.bias"],
        "w2": inits["heads.2.classifier.2.weight"],
        "b2": inits["heads.2.classifier.2.bias"],
    }
    base_heads = MultiScaleSurfaceHeads(kolektor_weights)
    base_heads.load_state_dict(torch.load(str(args.v2_dir / "heads_v2_best.pt"), map_location="cpu", weights_only=True))
    base_heads.eval()
    for p in base_heads.parameters():
        p.requires_grad = False

    pyr_static = args.v2_dir / "pyramid_static.onnx"
    pyr_dyn = args.v2_dir / "pyramid_dyn.onnx"
    so = ort.SessionOptions()
    so.intra_op_num_threads = 12
    so.inter_op_num_threads = 1
    pyr_sess = ort.InferenceSession(str(pyr_dyn), sess_options=so, providers=["CPUExecutionProvider"])
    pyr_b1_sess = ort.InferenceSession(str(pyr_static), sess_options=so, providers=["CPUExecutionProvider"])

    manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))
    ph_fit = [r for r in manifest if r["domain"] == "pharma" and r["split"] == "fit"]
    fit_clean = [r for r in ph_fit if r["kind"] == "good"]
    fit_def_cls: dict[int, list[dict]] = defaultdict(list)
    start = DOMAIN_SPECS["pharma"]["start"]
    for r in ph_fit:
        if r["kind"] != "good":
            fit_def_cls[r["label_idx"] - start + 1].append(r)

    rgb_cache: dict[str, np.ndarray] = {}
    mask_cache: dict[str, np.ndarray | None] = {}
    for r in ph_fit:
        k = r["key"]
        rgb_cache[k] = np.asarray(Image.open(args.data_dir / "images" / k).convert("RGB"))
        mp = args.data_dir / "masks" / k
        mask_cache[k] = np.asarray(Image.open(mp).convert("L")) if r["mask_key"] and mp.exists() else None
    print(f"Loaded {len(fit_clean)} clean + {sum(len(v) for v in fit_def_cls.values())} defect pharma fit images", flush=True)

    cal_views = load_pharma_cal_views(manifest, args.data_dir)
    cal_x = np.stack([v["x"] for v in cal_views], axis=0)
    cal_b1, cal_b4, cal_shared = [], [], []
    with torch.no_grad():
        for i0 in range(0, len(cal_views), 16):
            xb = cal_x[i0:i0 + 16]
            b1, b2, b4, cat1 = pyr_sess.run(None, {"image": xb})
            sh = base_heads.encode_shared(torch.from_numpy(xb), torch.from_numpy(b1), torch.from_numpy(b2), torch.from_numpy(b4), torch.from_numpy(cat1))
            cal_b1.append(torch.from_numpy(b1))
            cal_b4.append(torch.from_numpy(b4))
            cal_shared.append(sh)
    cal_x_t = torch.from_numpy(cal_x)
    cal_b1_t = torch.cat(cal_b1, dim=0)
    cal_b4_t = torch.cat(cal_b4, dim=0)
    cal_shared_t = torch.cat(cal_shared, dim=0)
    print(f"Precomputed cal tensors: {len(cal_views)} pharma cal views", flush=True)

    pharma_head = PharmaSpatialHeadV2(num_named=9)
    opt = torch.optim.AdamW(pharma_head.parameters(), lr=1.8e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=5e-5)
    rng = np.random.default_rng(args.seed)

    cls_keys = sorted(fit_def_cls.keys())
    best_obj = -1e9
    best_state = None
    best_cal = None

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        pharma_head.train()
        losses = []
        card_p = 0.45 if epoch <= 6 else 0.62

        for _ in range(args.steps_per_epoch):
            n_clean = args.batch_size // 2
            n_def = args.batch_size - n_clean
            chosen = []
            for ci in rng.integers(0, len(fit_clean), size=n_clean):
                chosen.append((fit_clean[int(ci)], 0))
            for lc in rng.choice(cls_keys, size=n_def, replace=(len(cls_keys) < n_def)):
                pool_c = fit_def_cls[int(lc)]
                chosen.append((pool_c[int(rng.integers(0, len(pool_c)))], int(lc)))

            bx, bm, bt = [], [], []
            for rec, lc in chosen:
                xa, ma = pharma_augment_pair(rgb_cache[rec["key"]], mask_cache[rec["key"]], rng, is_defective=(lc > 0), card_prob=card_p)
                bx.append(xa); bm.append(ma); bt.append(lc)

            x_np = np.stack(bx, axis=0)
            b1_np, b2_np, b4_np, cat1_np = pyr_sess.run(None, {"image": x_np})
            x_t = torch.from_numpy(x_np)
            b1_t = torch.from_numpy(b1_np)
            b4_t = torch.from_numpy(b4_np)
            with torch.no_grad():
                sh_t = base_heads.encode_shared(x_t, b1_t, torch.from_numpy(b2_np), b4_t, torch.from_numpy(cat1_np))

            opt.zero_grad(set_to_none=True)
            out = pharma_head(sh_t, x_t, b1_t, b4_t)
            loss = compute_pharma_loss(out, torch.tensor(bt, dtype=torch.long), torch.from_numpy(np.stack(bm, axis=0)))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pharma_head.parameters(), 3.0)
            opt.step()
            losses.append(float(loss.item()))

        sched.step()
        pharma_head.eval()
        with torch.no_grad():
            p_preds = []
            r_preds = []
            for i0 in range(0, len(cal_views), 64):
                oh = pharma_head(cal_shared_t[i0:i0 + 64], cal_x_t[i0:i0 + 64], cal_b1_t[i0:i0 + 64], cal_b4_t[i0:i0 + 64])
                p_preds.append(torch.cat([oh["named_probs"], oh["p_anom"]], dim=1).numpy())
                r_preds.append(oh["p_rev"].squeeze(1).numpy())
            p_np = np.concatenate(p_preds, axis=0)
            r_np = np.concatenate(r_preds, axis=0)

        thrs, r_thr, m = calibrate_pharma(p_np, r_np, cal_views)
        obj = m["F1"] + 0.50 * m["typed_recall"] - 1.5 * max(0.0, m["normal_fpr"] - 0.015) - 0.2 * m["normal_fpr"]
        if (epoch >= 6 and obj > best_obj) or best_state is None:
            if epoch >= 6 or best_state is None:
                best_obj = obj if epoch >= 6 else best_obj
                best_state = {k: v.cpu().clone() for k, v in pharma_head.state_dict().items()}
                best_cal = {"thresholds": thrs, "review_threshold": r_thr, "metrics": m}

        dt = time.perf_counter() - t_ep
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) loss={np.mean(losses):.3f} "
            f"cal[TP={m['TP']} FP={m['FP']} FN={m['FN']} TN={m['TN']} F1={m['F1']:.3f} tr={m['typed_recall']:.3f} fpr={m['normal_fpr']:.3f} rthr={r_thr:.3f}]",
            flush=True,
        )

    assert best_state is not None and best_cal is not None
    pharma_head.load_state_dict(best_state)
    torch.save(best_state, str(args.out_dir / "pharma_head_v2_best.pt"))

    spliced = SplicedSurfaceV2Model(base_heads, pharma_head).eval()

    # Build final updated surface.json:
    # - Keep packaging & automotive thresholds exactly as calibrated in v2-candidate
    # - Keep textile thresholds & review_threshold, OMIT review_reduction (uses scalar ch33[0,0])
    # - Update pharma thresholds & review_threshold with review_reduction="top3"
    cand_json = json.loads((args.v2_dir / "surface.json").read_text(encoding="utf-8"))
    cand_json["textile"].pop("review_reduction", None)
    cand_json["pharma"]["thresholds"] = [float(x) for x in best_cal["thresholds"]]
    cand_json["pharma"]["review_threshold"] = float(best_cal["review_threshold"])
    cand_json["pharma"]["review_reduction"] = "top3"
    cand_json["pharma"]["resize"] = "area"

    (args.out_dir / "surface.json").write_text(json.dumps(cand_json, indent=2), encoding="utf-8")
    (args.out_dir / "pharma_cal_report.json").write_text(json.dumps(best_cal, indent=2), encoding="utf-8")

    sess = export_spliced_onnx(spliced, pyr_static, args.out_dir / "surface.onnx", cal_x[:1], pyr_b1_sess)
    t0 = time.perf_counter()
    for _ in range(30):
        sess.run(None, {"image": cal_x[:1]})
    print(f"Refined surface.onnx desktop CPU latency: {(time.perf_counter()-t0)*1000/30:.2f} ms/img", flush=True)
    print("Best pharma cal report:", json.dumps(best_cal, indent=2), flush=True)


if __name__ == "__main__":
    main()
