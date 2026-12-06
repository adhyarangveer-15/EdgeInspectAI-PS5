"""Train and calibrate Surface v2 multi-scale spatial heads on strictly disjoint MVTec AD.

Architecture:
  - Frozen EfficientDet /pyramid backbone extracted from baseline surface.onnx
    producing b1 (64x64x24), b2 (32x32x40), b4 (16x16x112), cat1 (32x32x128).
  - Compact 256->32 high-resolution RGB edge/contrast stem (32 ch @ 32x32).
  - Multi-scale feature fusion with global context injection -> shared 96 ch @ 32x32.
  - Per-domain 3x3 spatial + global context heads (textile, packaging, automotive, pharma).
  - Exact preservation of Kolektor ch 21 (automotive surface crack) from baseline heads.2.
  - Joint spatial + MIL focal losses + realistic camera/card-margin/aspect-warp/halftone
    augmentations on strictly disjoint fit images.
  - Automated calibration on strictly disjoint cal images -> candidate surface.onnx + surface.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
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

DOMAIN_SPECS = {
    "textile": {
        "start": 0,
        "labels": [
            "bent",
            "broken strand",
            "cut",
            "discoloration",
            "foreign material",
            "glue",
            "hole",
            "thread irregularity",
            "unclassified surface anomaly",
        ],
        "review_channel": 33,
        "review_reduction": "max",
    },
    "packaging": {
        "start": 9,
        "labels": [
            "broken wall",
            "closure damage",
            "closure edge damage",
            "closure fabric damage",
            "contamination",
            "mixed surface damage",
            "rough",
            "unclassified surface anomaly",
        ],
    },
    "automotive": {
        "start": 17,
        "labels": [
            "bent",
            "discoloration",
            "orientation mismatch",
            "scratch",
            "surface crack",
            "unclassified surface anomaly",
        ],
        # local index 4 (ch 21 = surface crack) is preserved from Kolektor heads.2
        "preserved_kolektor_local_idx": 4,
    },
    "pharma": {
        "start": 23,
        "labels": [
            "appearance mismatch",
            "contamination",
            "crack",
            "deformation",
            "discoloration",
            "imprint defect",
            "mixed surface damage",
            "puncture",
            "scratch",
            "unclassified surface anomaly",
        ],
        "review_channel": 34,
        "review_reduction": "top3",
    },
}

DOMAINS = ("textile", "packaging", "automotive", "pharma")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def extract_pyramid_and_kolektor(baseline_onnx: Path, out_dir: Path):
    pyr_static = out_dir / "pyramid_static.onnx"
    pyr_dyn = out_dir / "pyramid_dyn.onnx"
    out_names = [
        "/pyramid/backbone/blocks.1/blocks.1.1/Add_output_0",
        "/pyramid/backbone/blocks.2/blocks.2.1/Add_output_0",
        "/pyramid/backbone/blocks.4/blocks.4.2/Add_output_0",
        "/pyramid/Concat_1_output_0",
    ]
    onnx.utils.extract_model(str(baseline_onnx), str(pyr_static), ["image"], out_names)
    mp = onnx.load(str(pyr_static))
    for inp in mp.graph.input:
        d0 = inp.type.tensor_type.shape.dim[0]
        d0.ClearField("dim_value")
        d0.dim_param = "batch"
    for out in mp.graph.output:
        d0 = out.type.tensor_type.shape.dim[0]
        d0.ClearField("dim_value")
        d0.dim_param = "batch"
    for vi in mp.graph.value_info:
        if vi.type.tensor_type.HasField("shape") and len(vi.type.tensor_type.shape.dim) > 0:
            d0 = vi.type.tensor_type.shape.dim[0]
            if d0.dim_value == 1:
                d0.ClearField("dim_value")
                d0.dim_param = "batch"
    onnx.save(mp, str(pyr_dyn))

    orig = onnx.load(str(baseline_onnx))
    inits = {i.name: onnx.numpy_helper.to_array(i).copy() for i in orig.graph.initializer}
    kolektor_weights = {
        "w0": inits["heads.2.classifier.0.weight"],
        "b0": inits["heads.2.classifier.0.bias"],
        "w2": inits["heads.2.classifier.2.weight"],
        "b2": inits["heads.2.classifier.2.bias"],
    }
    orig_json = json.loads((baseline_onnx.parent / "surface.json").read_text(encoding="utf-8"))
    kolektor_thresh = float(orig_json["automotive"]["thresholds"][4])
    return pyr_static, pyr_dyn, kolektor_weights, kolektor_thresh


def _conv_bn_relu(cin: int, cout: int, k: int = 3, s: int = 1, p: int = 1, groups: int = 1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=k, stride=s, padding=p, groups=groups, bias=False),
        nn.BatchNorm2d(cout, momentum=0.05),
        nn.ReLU(inplace=True),
    )


class DomainSpatialHead(nn.Module):
    """Per-domain 3x3 spatial + global contextual head producing named + anomaly/review maps."""

    def __init__(
        self,
        in_ch: int,
        num_named: int,
        has_review: bool = False,
        kolektor_weights: dict[str, np.ndarray] | None = None,
    ):
        super().__init__()
        self.num_named = num_named
        self.has_review = has_review
        self.has_kolektor = kolektor_weights is not None

        self.stem_dw = _conv_bn_relu(in_ch, in_ch, k=3, s=1, p=1, groups=in_ch)
        self.stem_pw = _conv_bn_relu(in_ch, 80, k=1, s=1, p=0)
        self.skip = nn.Conv2d(in_ch, 80, kernel_size=1, bias=False)
        self.spatial_refine = _conv_bn_relu(80, 64, k=3, s=1, p=1)

        # Named classes + index 0 = clean background
        self.spatial_cls = nn.Conv2d(64, num_named + 1, kernel_size=1)
        self.global_pool_avg = nn.AvgPool2d(32)
        self.global_pool_max = nn.MaxPool2d(32)
        self.global_mlp = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, num_named + 1, kernel_size=1),
        )

        # Generic anomaly head (feeds unclassified channel + optional review channel)
        self.anom_conv = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        self.anom_global = nn.Sequential(
            nn.Conv2d(128, 32, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
        )

        if has_review:
            self.rev_conv = nn.Sequential(
                nn.Conv2d(64, 32, kernel_size=3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 1, kernel_size=1),
            )
            self.rev_global = nn.Sequential(
                nn.Conv2d(128, 32, kernel_size=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(32, 1, kernel_size=1),
            )

        if kolektor_weights is not None:
            k0 = nn.Conv2d(128, 64, kernel_size=1)
            k2 = nn.Conv2d(64, 6, kernel_size=1)
            with torch.no_grad():
                k0.weight.copy_(torch.from_numpy(kolektor_weights["w0"]))
                k0.bias.copy_(torch.from_numpy(kolektor_weights["b0"]))
                k2.weight.copy_(torch.from_numpy(kolektor_weights["w2"]))
                k2.bias.copy_(torch.from_numpy(kolektor_weights["b2"]))
            self.kolektor_net = nn.Sequential(k0, nn.ReLU(inplace=True), k2)
            for p in self.kolektor_net.parameters():
                p.requires_grad = False

    def forward(self, shared: torch.Tensor, cat1: torch.Tensor | None = None):
        x = self.stem_pw(self.stem_dw(shared)) + self.skip(shared)
        feat = self.spatial_refine(x)

        g = torch.cat([self.global_pool_avg(feat), self.global_pool_max(feat)], dim=1)
        logits_sp = self.spatial_cls(feat)
        logits_gl = self.global_mlp(g)
        logits = logits_sp + 0.45 * logits_gl
        probs = F.softmax(logits, dim=1)
        named_probs = probs[:, 1:, :, :]

        anom_logit = self.anom_conv(feat) + 0.50 * self.anom_global(g)
        # Blend direct anomaly sigmoid with 1 - clean_prob for coherent anomaly scoring
        p_anom = torch.sigmoid(anom_logit)

        p_rev = None
        if self.has_review:
            rev_logit = self.rev_conv(feat) + 0.65 * self.rev_global(g)
            p_rev = torch.sigmoid(rev_logit)

        p_kol = None
        if self.has_kolektor and cat1 is not None:
            with torch.no_grad():
                k_probs = F.softmax(self.kolektor_net(cat1), dim=1)
                p_kol = k_probs[:, 5:6, :, :]

        return {
            "logits": logits,
            "logits_gl": logits_gl.flatten(1),
            "named_probs": named_probs,
            "anom_logit": anom_logit,
            "p_anom": p_anom,
            "p_rev": p_rev,
            "p_kol": p_kol,
        }


class MultiScaleSurfaceHeads(nn.Module):
    """Multi-scale spatial surface triage heads fusing RGB stem + EfficientDet pyramid."""

    def __init__(self, kolektor_weights: dict[str, np.ndarray]):
        super().__init__()
        # High-resolution RGB edge/contrast stem (256 -> 128 -> 64 -> 32)
        self.rgb_stem = nn.Sequential(
            _conv_bn_relu(3, 16, k=3, s=2, p=1),
            _conv_bn_relu(16, 24, k=3, s=2, p=1),
            _conv_bn_relu(24, 32, k=3, s=2, p=1),
        )
        # Multi-scale pyramid alignment -> 32x32
        self.proj_b1 = _conv_bn_relu(24, 32, k=3, s=2, p=1)
        self.proj_b2 = _conv_bn_relu(40, 32, k=1, s=1, p=0)
        self.proj_b4 = _conv_bn_relu(112, 48, k=1, s=1, p=0)
        self.proj_cat1 = _conv_bn_relu(128, 64, k=1, s=1, p=0)

        self.b4_avg = nn.AvgPool2d(16)
        self.b4_max = nn.MaxPool2d(16)
        self.global_ctx = nn.Sequential(
            nn.Conv2d(224, 96, kernel_size=1),
            nn.ReLU(inplace=True),
        )

        # 32 + 32 + 32 + 48 + 64 = 208 -> 96
        self.fuse_spatial = nn.Conv2d(208, 96, kernel_size=1, bias=False)
        self.fuse_norm = nn.Sequential(
            nn.BatchNorm2d(96, momentum=0.05),
            nn.ReLU(inplace=True),
        )

        # Domain heads matching exact channel counts in surface.json:
        # textile: 8 named + 1 unclassified + ch33 review
        self.head_textile = DomainSpatialHead(96, num_named=8, has_review=True)
        # packaging: 7 named + 1 unclassified
        self.head_packaging = DomainSpatialHead(96, num_named=7, has_review=False)
        # automotive: 4 named (metal_nut) + 1 preserved (ch21 surface crack) + 1 unclassified
        self.head_automotive = DomainSpatialHead(96, num_named=4, has_review=False, kolektor_weights=kolektor_weights)
        # pharma: 9 named + 1 unclassified + ch34 review
        self.head_pharma = DomainSpatialHead(96, num_named=9, has_review=True)

    def encode_shared(self, image: torch.Tensor, b1: torch.Tensor, b2: torch.Tensor, b4: torch.Tensor, cat1: torch.Tensor):
        s_rgb = self.rgb_stem(image)
        p1 = self.proj_b1(b1)
        p2 = self.proj_b2(b2)
        p4_low = self.proj_b4(b4)
        p4 = F.interpolate(p4_low, size=(32, 32), mode="bilinear", align_corners=False)
        pc = self.proj_cat1(cat1)
        g4 = torch.cat([self.b4_avg(b4), self.b4_max(b4)], dim=1)
        ctx = self.global_ctx(g4)
        fused = self.fuse_spatial(torch.cat([s_rgb, p1, p2, p4, pc], dim=1)) + ctx
        return self.fuse_norm(fused)

    def forward_domain(self, domain: str, shared: torch.Tensor, cat1: torch.Tensor | None = None):
        if domain == "textile":
            return self.head_textile(shared)
        if domain == "packaging":
            return self.head_packaging(shared)
        if domain == "automotive":
            return self.head_automotive(shared, cat1=cat1)
        if domain == "pharma":
            return self.head_pharma(shared)
        raise ValueError(f"Unknown domain {domain}")

    def forward(self, image: torch.Tensor, b1: torch.Tensor, b2: torch.Tensor, b4: torch.Tensor, cat1: torch.Tensor):
        shared = self.encode_shared(image, b1, b2, b4, cat1)
        ot = self.head_textile(shared)
        op = self.head_packaging(shared)
        oa = self.head_automotive(shared, cat1=cat1)
        oh = self.head_pharma(shared)
        return torch.cat(
            [
                ot["named_probs"],   # 0..7
                ot["p_anom"],        # 8
                op["named_probs"],   # 9..15
                op["p_anom"],        # 16
                oa["named_probs"],   # 17..20
                oa["p_kol"],         # 21 (preserved Kolektor surface crack)
                oa["p_anom"],        # 22
                oh["named_probs"],   # 23..31
                oh["p_anom"],        # 32
                ot["p_rev"],         # 33
                oh["p_rev"],         # 34
            ],
            dim=1,
        )


def augment_pair(
    rgb: np.ndarray,
    mask: np.ndarray | None,
    rng: np.random.Generator,
    card_prob: float = 0.50,
    out_size: int = 256,
):
    """Apply realistic camera/printed-card/geometry augmentations consistently to image & mask."""
    # Random dihedral symmetry (8-way D4)
    k_rot = int(rng.integers(0, 4))
    if k_rot:
        rgb = np.rot90(rgb, k_rot).copy()
        if mask is not None:
            mask = np.rot90(mask, k_rot).copy()
    if rng.random() < 0.5:
        rgb = np.fliplr(rgb).copy()
        if mask is not None:
            mask = np.fliplr(mask).copy()

    # Optional center/slight-offset zoom crop when safe (keep full mask or preserve aspect)
    h, w = rgb.shape[:2]
    if rng.random() < 0.45:
        scale = float(rng.uniform(0.84, 1.0))
        ch = int(round(h * scale))
        cw = int(round(w * scale))
        y0 = int(rng.integers(0, max(1, h - ch + 1)))
        x0 = int(rng.integers(0, max(1, w - cw + 1)))
        crop_m = mask[int(round(y0 * mask.shape[0] / h)):int(round((y0 + ch) * mask.shape[0] / h)),
                      int(round(x0 * mask.shape[1] / w)):int(round((x0 + cw) * mask.shape[1] / w))] if mask is not None else None
        # Only take crop if defective pixels remain preserved (>= 65% of original mask)
        if mask is None or mask.sum() == 0 or (crop_m is not None and crop_m.sum() >= 0.65 * mask.sum()):
            rgb = rgb[y0:y0 + ch, x0:x0 + cw]
            if crop_m is not None:
                mask = crop_m

    # Simulated camera / printed-card geometry + paper margins + halftone/WB
    if rng.random() < card_prob:
        # Anisotropic aspect distortion BEFORE squashing to 256x256 (simulates 16:9 / 4:3 cards)
        if rng.random() < 0.8:
            ar = float(rng.uniform(0.62, 1.55))
            nh = out_size
            nw = max(96, int(round(out_size * ar)))
            rgb = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
            if mask is not None:
                mask = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)

        # Printed-card / desk margins around object (both clean margins & soft studio borders)
        if rng.random() < 0.75:
            bh, bw = rgb.shape[:2]
            pt = int(rng.uniform(0.0, 0.14) * bh)
            pb = int(rng.uniform(0.0, 0.14) * bh)
            pl = int(rng.uniform(0.0, 0.22) * bw)
            pr = int(rng.uniform(0.0, 0.22) * bw)
            # Sample paper/edge color near image border or off-white/warm card paper
            if rng.random() < 0.50:
                edge_med = np.median(
                    np.concatenate([rgb[:4, :, :].reshape(-1, 3), rgb[-4:, :, :].reshape(-1, 3)], axis=0),
                    axis=0,
                )
                bg_col = tuple(int(np.clip(c + rng.integers(-8, 9), 15, 250)) for c in edge_med)
            elif rng.random() < 0.72:
                v = int(rng.integers(205, 248))
                bg_col = (v, int(np.clip(v - rng.integers(0, 12), 180, 250)), int(np.clip(v - rng.integers(0, 18), 170, 250)))
            else:
                # Simulated dark/wood/slate desk edge around a printed card
                base = int(rng.integers(55, 130))
                bg_col = (int(np.clip(base + rng.integers(-10, 20), 30, 160)),
                          int(np.clip(base + rng.integers(-15, 10), 25, 150)),
                          int(np.clip(base + rng.integers(-25, 5), 20, 145)))
            rgb = cv2.copyMakeBorder(rgb, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=bg_col)
            # Soft paper grain on padded canvas
            if rng.random() < 0.5:
                grain = rng.normal(0.0, float(rng.uniform(1.5, 4.5)), size=rgb.shape[:2] + (1,)).astype(np.float32)
                rgb = np.clip(rgb.astype(np.float32) + grain, 0, 255).astype(np.uint8)
            if mask is not None:
                # Re-resize mask to match pre-pad rgb size then pad with 0
                if mask.shape[:2] != (bh, bw):
                    mask = cv2.resize(mask, (bw, bh), interpolation=cv2.INTER_NEAREST)
                mask = cv2.copyMakeBorder(mask, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=0)

    # Final resize via INTER_AREA matching SurfaceDetector / inspect_edge
    rgb_256 = cv2.resize(rgb, (out_size, out_size), interpolation=cv2.INTER_AREA)

    # Photometric / halftone / camera optics augmentations on 256x256 RGB
    img_f = rgb_256.astype(np.float32) / 255.0
    if rng.random() < 0.85:
        # Brightness + contrast + white-balance gain
        gain_rgb = rng.uniform(0.84, 1.16, size=(1, 1, 3)).astype(np.float32)
        global_gain = float(rng.uniform(0.80, 1.20))
        bias = float(rng.uniform(-0.06, 0.06))
        gamma = float(rng.uniform(0.86, 1.16))
        img_f = np.clip(img_f, 0.0, 1.0) ** gamma
        img_f = np.clip(img_f * (gain_rgb * global_gain) + bias, 0.0, 1.0)

    if rng.random() < 0.45:
        # Mild phone camera blur / defocus
        sigma = float(rng.uniform(0.35, 1.05))
        img_f = cv2.GaussianBlur(img_f, (0, 0), sigmaX=sigma, sigmaY=sigma)

    if rng.random() < 0.40:
        # Subtle print halftone / moire texture + sensor shot noise
        amp = float(rng.uniform(0.008, 0.028))
        freq = float(rng.uniform(0.35, 0.85))
        phase = float(rng.uniform(0.0, 2 * math.pi))
        yy, xx = np.mgrid[0:out_size, 0:out_size].astype(np.float32)
        angle = float(rng.uniform(0.0, math.pi))
        proj = xx * math.cos(angle) + yy * math.sin(angle)
        moire = amp * np.sin(proj * freq + phase)[:, :, None]
        noise = rng.normal(0.0, float(rng.uniform(0.004, 0.015)), size=img_f.shape).astype(np.float32)
        img_f = np.clip(img_f + moire + noise, 0.0, 1.0)

    if mask is None:
        m32 = np.zeros((32, 32), dtype=np.float32)
    else:
        # Preserve thin cracks accurately at 32x32 via 128->32 max-pooling
        m128 = cv2.resize(mask, (128, 128), interpolation=cv2.INTER_AREA)
        m_bin = (m128 >= 24).astype(np.float32)
        if m_bin.max() == 0 and mask.max() > 0:
            m128_n = cv2.resize(mask, (128, 128), interpolation=cv2.INTER_NEAREST)
            m_bin = (m128_n > 0).astype(np.float32)
        m32 = m_bin.reshape(32, 4, 32, 4).max(axis=(1, 3))

    return np.transpose(img_f, (2, 0, 1)).astype(np.float32), m32


def load_cal_views(records: list[dict], data_dir: Path):
    """Load clean INTER_AREA cal views plus deterministic card-margin negative controls."""
    views = []
    for rec in records:
        if rec["split"] != "cal":
            continue
        rgb = np.asarray(Image.open(data_dir / "images" / rec["key"]).convert("RGB"))
        img256 = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        local_idx = 0 if rec["kind"] == "good" else (rec["label_idx"] - DOMAIN_SPECS[rec["domain"]]["start"] + 1)
        views.append({
            "domain": rec["domain"],
            "category": rec["category"],
            "kind": rec["kind"],
            "label": rec["label"],
            "local_idx": local_idx,
            "is_defective": rec["kind"] != "good",
            "x": np.transpose(img256, (2, 0, 1)).astype(np.float32),
            "is_card_sim": False,
        })
        # Also include a deterministic rectangular card-margin negative view of clean cal samples
        # to verify calibration immunity under 16:9 compression + off-white card margins.
        if rec["kind"] == "good":
            rect = cv2.resize(rgb, (384, 256), interpolation=cv2.INTER_AREA)
            padded = cv2.copyMakeBorder(rect, 24, 24, 48, 48, cv2.BORDER_CONSTANT, value=(234, 233, 228))
            img_card = cv2.resize(padded, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            views.append({
                "domain": rec["domain"],
                "category": rec["category"],
                "kind": rec["kind"],
                "label": rec["label"],
                "local_idx": 0,
                "is_defective": False,
                "x": np.transpose(img_card, (2, 0, 1)).astype(np.float32),
                "is_card_sim": True,
            })
    return views


def focal_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor, pos_weight: float = 1.0, gamma: float = 1.5):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = targets * probs + (1.0 - targets) * (1.0 - probs)
    mod = (1.0 - pt).clamp(min=1e-4) ** gamma
    weights = torch.where(targets > 0.5, torch.full_like(targets, pos_weight), torch.ones_like(targets))
    return (mod * weights * bce).mean()


def compute_domain_loss(out: dict, local_targets: torch.Tensor, masks: torch.Tensor, domain: str):
    """Compute joint patch + image MIL + anomaly/review loss for one domain batch."""
    logits = out["logits"]  # (B_d, C+1, 32, 32)
    b, c_plus1, h, w = logits.shape
    is_def = (local_targets > 0).float()

    # 1. Patch-level supervised Cross-Entropy:
    #    - Clean images: all 32x32 cells target 0 (clean)
    #    - Defective images: inside mask M==1 target = local_targets[b];
    #      outside dilated M (certain normal surroundings) target = 0; 1-ring border ignored (-100)
    patch_tgt = torch.zeros((b, h, w), dtype=torch.long)
    m_4d = masks.unsqueeze(1)
    m_dil = F.max_pool2d(m_4d, kernel_size=3, stride=1, padding=1).squeeze(1)
    for i in range(b):
        tgt_c = int(local_targets[i].item())
        if tgt_c > 0:
            # Handle automotive ch21 (local_idx 5 = surface crack) not present in MVTec; MVTec indices are 1..4
            if domain == "automotive" and tgt_c > 4:
                continue
            pos = masks[i] > 0.5
            if not pos.any():
                # Fallback if tiny defect: keep ignore outside center
                patch_tgt[i].fill_(-100)
            else:
                border = (m_dil[i] > 0.5) & (~pos)
                patch_tgt[i] = torch.where(pos, torch.full_like(patch_tgt[i], tgt_c), torch.zeros_like(patch_tgt[i]))
                patch_tgt[i][border] = -100

    # Emphasize defect patches + hard negative clean patches
    ce_map = F.cross_entropy(logits, patch_tgt, ignore_index=-100, reduction="none")
    valid = (patch_tgt >= 0)
    pos_mask = (patch_tgt > 0)
    neg_mask = (patch_tgt == 0)

    pos_loss = (ce_map * pos_mask.float()).sum() / pos_mask.float().sum().clamp(min=1.0)
    # Hard negative mining on top-25% highest-loss normal patches (teaches pill "FF" / capsule "500" / card margins!)
    neg_ce = torch.where(neg_mask, ce_map, torch.zeros_like(ce_map)).flatten(1)
    neg_k = max(1, (h * w) // 4)
    hard_neg_loss = torch.topk(neg_ce, k=neg_k, dim=1).values.mean()
    mean_neg_loss = (ce_map * neg_mask.float()).sum() / neg_mask.float().sum().clamp(min=1.0)

    # 2. Image-level Multiple Instance Learning (MIL) over named probabilities + clean global logits:
    #    Ensures clean images stay cleanly < threshold on EVERY defect channel everywhere in 32x32,
    #    while defective images activate their true defect class strongly at peak regions!
    probs = F.softmax(logits, dim=1)  # (B_d, C+1, 32, 32)
    named = probs[:, 1:, :, :]  # (B_d, C, 32, 32)
    # Top-3 spatial max probability per class
    named_flat = named.flatten(2)  # (B_d, C, 1024)
    img_cls_prob = torch.topk(named_flat, k=3, dim=2).values.mean(dim=2).clamp(1e-5, 1.0 - 1e-5)

    tgt_onehot = torch.zeros_like(img_cls_prob)
    for i in range(b):
        tc = int(local_targets[i].item())
        if tc > 0:
            tgt_onehot[i, tc - 1] = 1.0
    # Focal BCE on image-level class max probabilities
    img_bce = -(
        tgt_onehot * ((1.0 - img_cls_prob) ** 1.5) * torch.log(img_cls_prob) * 3.0
        + (1.0 - tgt_onehot) * (img_cls_prob ** 1.5) * torch.log(1.0 - img_cls_prob) * 1.5
    ).mean()

    # Global image-level head direct supervision
    # (note logits_gl is shape (B_d, C+1), clean=0 or defect=tc)
    gl_loss = F.cross_entropy(out["logits_gl"], local_targets)

    # 3. Generic anomaly channel loss (patch + top-3/max image defectness)
    anom_logit = out["anom_logit"].squeeze(1)  # (B_d, 32, 32)
    anom_tgt = masks.clamp(0.0, 1.0)
    l_anom_patch = focal_bce_with_logits(
        anom_logit[valid],
        anom_tgt[valid],
        pos_weight=2.0,
        gamma=1.5,
    )
    anom_img_logit = torch.topk(anom_logit.flatten(1), k=3, dim=1).values.mean(dim=1)
    l_anom_img = focal_bce_with_logits(anom_img_logit, is_def, pos_weight=1.5, gamma=1.5)

    total = 1.2 * pos_loss + 0.8 * hard_neg_loss + 0.5 * mean_neg_loss + 1.4 * img_bce + 0.45 * gl_loss + 0.6 * l_anom_patch + 0.9 * l_anom_img

    # 4. Dedicated Review Channel supervision matching exact Android reduction (max vs top3)
    if out["p_rev"] is not None:
        p_rev = out["p_rev"].squeeze(1).clamp(1e-5, 1.0 - 1e-5)
        if domain == "pharma":
            rev_img = torch.topk(p_rev.flatten(1), k=3, dim=1).values.mean(dim=1)
        else:
            rev_img = p_rev.flatten(1).max(dim=1).values
        l_rev_img = -(
            is_def * ((1.0 - rev_img) ** 1.5) * torch.log(rev_img) * 1.6
            + (1.0 - is_def) * (rev_img ** 1.5) * torch.log(1.0 - rev_img) * 1.8
        ).mean()
        # Spatial localization guidance on review map too
        rev_patch_target = (anom_tgt > 0.5).float()
        l_rev_patch = (
            -(rev_patch_target * torch.log(p_rev) * 1.5 + (1.0 - rev_patch_target) * torch.log(1.0 - p_rev))
            * valid.float()
        ).sum() / valid.float().sum().clamp(min=1.0)
        total = total + 1.3 * l_rev_img + 0.4 * l_rev_patch

    return total


def eval_domain_scores(preds: np.ndarray, views: list[dict], domain: str, kolektor_thresh: float):
    """Evaluate predictions & calibrate thresholds strictly on cal split."""
    spec = DOMAIN_SPECS[domain]
    start = spec["start"]
    labels = spec["labels"]
    n_cls = len(labels)
    dom_indices = [i for i, v in enumerate(views) if v["domain"] == domain]
    sub_views = [views[i] for i in dom_indices]
    # Note: for automotive, local channels in model output correspond to labels indexing start..start+5
    sub_preds = preds[dom_indices, start:start + n_cls]  # (N, C, 32, 32)
    max_per_cls = sub_preds.max(axis=(2, 3))  # (N, C)

    is_def = np.array([v["is_defective"] for v in sub_views], dtype=bool)
    is_clean = ~is_def
    rev_ch = spec.get("review_channel")
    rev_scores = None
    review_thr = None

    if rev_ch is not None:
        rev_map = preds[dom_indices, rev_ch]  # (N, 32, 32)
        if spec.get("review_reduction") == "top3":
            flat = rev_map.reshape(len(dom_indices), -1)
            rev_scores = np.sort(flat, axis=1)[:, -3:].mean(axis=1)
        else:
            rev_scores = rev_map.max(axis=(1, 2))

        # Calibrate review_thr strictly on cal split with strong penalty against clean FPR > 0
        cand_ts = np.unique(np.concatenate([
            np.linspace(0.25, 0.90, 66),
            np.clip(np.concatenate([rev_scores[is_clean], rev_scores[is_def]]), 0.2, 0.95),
        ]))
        scored_rt = []
        for t in cand_ts:
            pos = rev_scores >= t
            tp = int((pos & is_def).sum())
            fp = int((pos & is_clean).sum())
            fn = int((~pos & is_def).sum())
            tn = int((~pos & is_clean).sum())
            prec = tp / max(1, tp + fp)
            rec = tp / max(1, tp + fn)
            f1 = 2 * prec * rec / max(1e-9, prec + rec)
            fpr = fp / max(1, fp + tn)
            obj = f1 - 0.65 * max(0.0, fpr - 0.015) - 0.15 * fpr
            scored_rt.append((float(t), float(obj)))
        best_rt_obj = max(o for _, o in scored_rt)
        plateau_rt = [t for t, o in scored_rt if o >= best_rt_obj - 1e-5]
        review_thr = float(np.clip(0.5 * (min(plateau_rt) + max(plateau_rt)), 0.30, 0.90))

    # Calibrate per-class thresholds strictly on cal split
    thresholds = [0.55] * n_cls
    true_local = np.array([
        -1 if not v["is_defective"] else (v["local_idx"] - 1) for v in sub_views
    ], dtype=int)

    # Active gate mask when calibrating class thresholds
    gate_pass = np.ones(len(sub_views), dtype=bool) if rev_scores is None else (rev_scores >= review_thr)

    for c in range(n_cls):
        lbl = labels[c]
        if domain == "automotive" and lbl == "surface crack":
            # Preserve exact Kolektor threshold (pure metal_nut/cal max=0.9666 < 0.96874)
            thresholds[c] = kolektor_thresh
            continue
        if lbl == "unclassified surface anomaly":
            # Set higher than named classes on clean so known subtypes lead whenever present,
            # while remaining sensitive if generic defect fires without specific subtype
            c_clean = max_per_cls[is_clean & gate_pass, c] if (is_clean & gate_pass).any() else max_per_cls[is_clean, c]
            q_clean = float(np.quantile(max_per_cls[is_clean, c], 0.99)) if is_clean.any() else 0.55
            c_def = max_per_cls[is_def, c]
            cand = np.linspace(max(0.45, q_clean), 0.92, 24)
            best_u = 0.68
            best_sc = -1e9
            for t in cand:
                fp = int(((max_per_cls[:, c] >= t) & is_clean & gate_pass).sum())
                tp = int(((max_per_cls[:, c] >= t) & is_def).sum())
                sc = (tp / max(1, is_def.sum())) - 1.5 * (fp / max(1, is_clean.sum()))
                if sc > best_sc:
                    best_sc = sc
                    best_u = float(t)
            thresholds[c] = float(np.clip(best_u, 0.50, 0.92))
            continue

        # Named defect channel c
        pos_c = (true_local == c)
        other_clean = is_clean & gate_pass
        cands = np.unique(np.concatenate([
            np.linspace(0.25, 0.92, 45),
            np.clip(max_per_cls[pos_c, c] - 1e-3, 0.2, 0.95) if pos_c.any() else [],
        ]))
        scored_c = []
        for t in cands:
            hits_on_pos = int((max_per_cls[pos_c, c] >= t).sum())
            fp_on_clean = int((max_per_cls[other_clean, c] >= t).sum())
            rec_c = hits_on_pos / max(1, int(pos_c.sum()))
            fpr_c = fp_on_clean / max(1, int(other_clean.sum()))
            fp_pen = 0.45 if rev_ch is not None else 1.80
            sc = rec_c - fp_pen * fpr_c
            scored_c.append((float(t), float(sc)))
        best_c_sc = max(s for _, s in scored_c)
        plateau_c = [t for t, s in scored_c if s >= best_c_sc - 1e-5]
        thresholds[c] = float(np.clip(0.5 * (min(plateau_c) + max(plateau_c)), 0.30, 0.92))

    # Coordinate refinement over thresholds (+ review_thr if present) optimizing full cal F1 & typed_recall & 0..1% FPR
    def score_metrics(thrs, r_t):
        ratios = max_per_cls / np.array(thrs, dtype=np.float32)[None, :]
        best_cls = ratios.argmax(axis=1)
        flagged = ratios.max(axis=1) >= 1.0
        if rev_scores is not None and r_t is not None:
            flagged = flagged & (rev_scores >= r_t)
        tp = int((flagged & is_def).sum())
        fp = int((flagged & is_clean).sum())
        fn = int((~flagged & is_def).sum())
        tn = int((~flagged & is_clean).sum())
        typed = int(((flagged & is_def) & (best_cls == true_local)).sum())
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        fpr = fp / max(1, fp + tn)
        t_rec = typed / max(1, int(is_def.sum()))
        return {
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "precision": prec, "recall": rec, "F1": f1,
            "normal_fpr": fpr, "typed_recall": t_rec,
        }

    # Coordinate polish on thresholds so no single channel causes clean FP spikes
    cur_t = list(thresholds)
    cur_r = review_thr
    for _ in range(2):
        for c in range(n_cls):
            if domain == "automotive" and labels[c] == "surface crack":
                continue
            grid = np.unique(np.concatenate([np.linspace(0.28, 0.94, 34), [cur_t[c]]]))
            scored_g = []
            for g in grid:
                trial = list(cur_t)
                trial[c] = float(g)
                m = score_metrics(trial, cur_r)
                val = m["F1"] + 0.45 * m["typed_recall"] - 1.2 * max(0.0, m["normal_fpr"] - 0.015) - 0.15 * m["normal_fpr"]
                scored_g.append((float(g), float(val)))
            best_val = max(v for _, v in scored_g)
            plat_g = [g for g, v in scored_g if v >= best_val - 1e-5]
            # Stay near center of plateau, avoiding extreme drift
            cur_t[c] = float(np.clip(0.5 * (min(plat_g) + max(plat_g)), 0.30, 0.92))
        if rev_scores is not None:
            rgrid = np.unique(np.concatenate([np.linspace(0.25, 0.92, 40), [cur_r]]))
            scored_r = []
            for rg in rgrid:
                m = score_metrics(cur_t, float(rg))
                val = m["F1"] + 0.45 * m["typed_recall"] - 1.2 * max(0.0, m["normal_fpr"] - 0.015) - 0.15 * m["normal_fpr"]
                scored_r.append((float(rg), float(val)))
            best_rv = max(v for _, v in scored_r)
            plat_r = [rg for rg, v in scored_r if v >= best_rv - 1e-5]
            cur_r = float(np.clip(0.5 * (min(plat_r) + max(plat_r)), 0.30, 0.90))

    # Separate cal metrics on pure MVTec studio vs synthetic card-sim clean controls
    pure_idx = [i for i, v in enumerate(sub_views) if not v["is_card_sim"]]
    pure_preds = sub_preds[pure_idx]
    pure_max = pure_preds.max(axis=(2, 3))
    pure_def = np.array([sub_views[i]["is_defective"] for i in pure_idx], dtype=bool)
    pure_clean = ~pure_def
    pure_tl = np.array([-1 if not sub_views[i]["is_defective"] else (sub_views[i]["local_idx"] - 1) for i in pure_idx])
    p_ratios = pure_max / np.array(cur_t, dtype=np.float32)[None, :]
    p_flag = p_ratios.max(axis=1) >= 1.0
    if rev_scores is not None:
        p_flag = p_flag & (rev_scores[pure_idx] >= cur_r)
    pure_metrics = {
        "TP": int((p_flag & pure_def).sum()),
        "FP": int((p_flag & pure_clean).sum()),
        "FN": int((~p_flag & pure_def).sum()),
        "TN": int((~p_flag & pure_clean).sum()),
        "typed_recall": float(((p_flag & pure_def) & (p_ratios.argmax(axis=1) == pure_tl)).sum() / max(1, int(pure_def.sum()))),
    }

    return {
        "thresholds": cur_t,
        "review_threshold": cur_r,
        "cal_all_metrics": score_metrics(cur_t, cur_r),
        "cal_pure_metrics": pure_metrics,
    }


def export_merged_onnx(
    heads: MultiScaleSurfaceHeads,
    pyr_static_path: Path,
    out_onnx: Path,
    example_img: np.ndarray,
    pyr_sess: ort.InferenceSession,
):
    heads_eval = heads.eval()
    b1, b2, b4, cat1 = pyr_sess.run(None, {"image": example_img})
    dummy = (
        torch.from_numpy(example_img),
        torch.from_numpy(b1),
        torch.from_numpy(b2),
        torch.from_numpy(b4),
        torch.from_numpy(cat1),
    )
    with torch.no_grad():
        pt_out = heads_eval(*dummy).numpy()

    heads_only = out_onnx.parent / "heads_v2_only.onnx"
    torch.onnx.export(
        heads_eval,
        dummy,
        str(heads_only),
        input_names=["image", "b1", "b2", "b4", "cat1"],
        output_names=["triageScores"],
        opset_version=17,
        dynamo=False,
    )

    mp = onnx.load(str(pyr_static_path))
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

    # Verify numerical parity between PyTorch heads_eval and standalone merged ONNX
    merged_sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    onnx_out = merged_sess.run(None, {"image": example_img})[0]
    max_diff = float(np.max(np.abs(pt_out - onnx_out)))
    print(f"Exported {out_onnx} ({out_onnx.stat().st_size / 1e6:.2f} MB), PyTorch vs ONNX max_diff={max_diff:.2e}", flush=True)
    assert max_diff < 1e-4, f"ONNX parity mismatch: {max_diff}"
    return merged_sess


def main():
    repo_root = Path(__file__).resolve().parent.parent
    audit_root = repo_root.parent / "ps5-audit"
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=audit_root / "mvtec_train_v2")
    parser.add_argument("--baseline-onnx", type=Path, default=repo_root / "app" / "src" / "main" / "assets" / "surface.onnx")
    parser.add_argument("--out-dir", type=Path, default=audit_root / "surface-v2-candidate")
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--steps-per-epoch", type=int, default=32)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(8)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))
    fit_records = [r for r in manifest if r["split"] == "fit"]

    # Index fit records by domain -> clean list & per-class defect lists for balanced sampling
    fit_clean: dict[str, list[dict]] = defaultdict(list)
    fit_defects_by_cls: dict[str, dict[int, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in fit_records:
        if r["kind"] == "good":
            fit_clean[r["domain"]].append(r)
        else:
            local_c = r["label_idx"] - DOMAIN_SPECS[r["domain"]]["start"] + 1
            fit_defects_by_cls[r["domain"]][local_c].append(r)

    print("Loaded disjoint fit counts per domain:", {d: (len(fit_clean[d]), sum(len(v) for v in fit_defects_by_cls[d].values())) for d in DOMAINS}, flush=True)

    # Preload RGB images and masks into RAM (1,529 fit images * 384x384x3 is ~650 MB -> ultra fast!)
    rgb_cache: dict[str, np.ndarray] = {}
    mask_cache: dict[str, np.ndarray | None] = {}
    for r in fit_records:
        k = r["key"]
        rgb_cache[k] = np.asarray(Image.open(args.data_dir / "images" / k).convert("RGB"))
        mpath = args.data_dir / "masks" / k
        mask_cache[k] = np.asarray(Image.open(mpath).convert("L")) if r["mask_key"] and mpath.exists() else None
    print(f"Preloaded {len(rgb_cache)} fit images into RAM", flush=True)

    pyr_static, pyr_dyn, kolektor_weights, kolektor_thresh = extract_pyramid_and_kolektor(args.baseline_onnx, args.out_dir)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 12
    so.inter_op_num_threads = 1
    pyr_sess = ort.InferenceSession(str(pyr_dyn), sess_options=so, providers=["CPUExecutionProvider"])
    pyr_b1_sess = ort.InferenceSession(str(pyr_static), sess_options=so, providers=["CPUExecutionProvider"])

    # Precompute frozen pyramid features for all cal views cleanly once
    cal_views = load_cal_views(manifest, args.data_dir)
    cal_x = np.stack([v["x"] for v in cal_views], axis=0)
    cal_b1, cal_b2, cal_b4, cal_cat1 = [], [], [], []
    for i0 in range(0, len(cal_views), 16):
        xb = cal_x[i0:i0 + 16]
        b1, b2, b4, c1 = pyr_sess.run(None, {"image": xb})
        cal_b1.append(b1); cal_b2.append(b2); cal_b4.append(b4); cal_cat1.append(c1)
    cal_b1 = torch.from_numpy(np.concatenate(cal_b1, axis=0))
    cal_b2 = torch.from_numpy(np.concatenate(cal_b2, axis=0))
    cal_b4 = torch.from_numpy(np.concatenate(cal_b4, axis=0))
    cal_cat1 = torch.from_numpy(np.concatenate(cal_cat1, axis=0))
    cal_x_t = torch.from_numpy(cal_x)
    print(f"Cached pyramid features for {len(cal_views)} cal views (clean studio + card-sim + defects)", flush=True)

    heads = MultiScaleSurfaceHeads(kolektor_weights)
    optimizer = torch.optim.AdamW([p for p in heads.parameters() if p.requires_grad], lr=1.5e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=5e-5)
    rng = np.random.default_rng(args.seed)

    # Batch composition per step: 8 samples per domain = 32 images/step (4 clean + 4 class-balanced defect)
    per_dom_bs = 8
    best_cal_score = -1e9
    best_state = None
    best_cal_report = None

    for epoch in range(1, args.epochs + 1):
        t_ep = time.perf_counter()
        heads.train()
        ep_losses = {d: [] for d in DOMAINS}
        # Ramp card/camera simulation probability smoothly
        card_prob = 0.40 if epoch <= 5 else 0.58

        for step in range(args.steps_per_epoch):
            batch_x = []
            batch_m = []
            batch_dom_slices: dict[str, tuple[int, int, list[int]]] = {}
            offset = 0

            for dom in DOMAINS:
                clean_pool = fit_clean[dom]
                def_cls_dict = fit_defects_by_cls[dom]
                cls_keys = sorted(def_cls_dict.keys())
                chosen: list[tuple[dict, int]] = []
                # 4 clean + 4 defects per domain per step
                clean_idx = rng.integers(0, len(clean_pool), size=4)
                for ci in clean_idx:
                    chosen.append((clean_pool[int(ci)], 0))
                sampled_cls = rng.choice(cls_keys, size=4, replace=(len(cls_keys) < 4))
                for lc in sampled_cls:
                    pool_c = def_cls_dict[int(lc)]
                    rec = pool_c[int(rng.integers(0, len(pool_c)))]
                    chosen.append((rec, int(lc)))

                tgts = []
                for rec, lc in chosen:
                    x_aug, m_aug = augment_pair(rgb_cache[rec["key"]], mask_cache[rec["key"]], rng, card_prob=card_prob)
                    batch_x.append(x_aug)
                    batch_m.append(m_aug)
                    tgts.append(lc)
                batch_dom_slices[dom] = (offset, offset + len(chosen), tgts)
                offset += len(chosen)

            x_np = np.stack(batch_x, axis=0)
            b1_np, b2_np, b4_np, cat1_np = pyr_sess.run(None, {"image": x_np})

            x_t = torch.from_numpy(x_np)
            b1_t = torch.from_numpy(b1_np)
            b2_t = torch.from_numpy(b2_np)
            b4_t = torch.from_numpy(b4_np)
            cat1_t = torch.from_numpy(cat1_np)
            m_t = torch.from_numpy(np.stack(batch_m, axis=0))

            optimizer.zero_grad(set_to_none=True)
            shared = heads.encode_shared(x_t, b1_t, b2_t, b4_t, cat1_t)
            total_loss = 0.0
            for dom in DOMAINS:
                s0, s1, tgts = batch_dom_slices[dom]
                out_d = heads.forward_domain(dom, shared[s0:s1], cat1=cat1_t[s0:s1] if dom == "automotive" else None)
                l_d = compute_domain_loss(out_d, torch.tensor(tgts, dtype=torch.long), m_t[s0:s1], dom)
                # Weight pharma slightly higher for fine imprint discrimination
                w_dom = 1.25 if dom == "pharma" else 1.0
                total_loss = total_loss + w_dom * l_d
                ep_losses[dom].append(float(l_d.item()))

            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(heads.parameters(), 3.0)
            optimizer.step()

        scheduler.step()

        # Evaluate and calibrate on cal split
        heads.eval()
        with torch.no_grad():
            cal_preds = []
            for i0 in range(0, len(cal_views), 64):
                cal_preds.append(heads(
                    cal_x_t[i0:i0 + 64],
                    cal_b1[i0:i0 + 64],
                    cal_b2[i0:i0 + 64],
                    cal_b4[i0:i0 + 64],
                    cal_cat1[i0:i0 + 64],
                ).numpy())
            cal_preds_np = np.concatenate(cal_preds, axis=0)

        cal_report = {}
        agg_obj = 0.0
        summary_parts = []
        for dom in DOMAINS:
            res = eval_domain_scores(cal_preds_np, cal_views, dom, kolektor_thresh)
            cal_report[dom] = res
            m = res["cal_all_metrics"]
            agg_obj += (m["F1"] + 0.45 * m["typed_recall"] - 1.2 * m["normal_fpr"])
            summary_parts.append(f"{dom[:4]}:F1={m['F1']:.3f}/tr={m['typed_recall']:.3f}/fpr={m['normal_fpr']:.3f}")

        if agg_obj > best_cal_score or best_state is None:
            if epoch >= 4 or best_state is None:
                best_cal_score = agg_obj if epoch >= 4 else best_cal_score
                best_state = {k: v.cpu().clone() for k, v in heads.state_dict().items()}
                best_cal_report = cal_report

        dt = time.perf_counter() - t_ep
        loss_str = " ".join(f"{d[:4]}={np.mean(ep_losses[d]):.3f}" for d in DOMAINS)
        print(f"Epoch {epoch:02d}/{args.epochs} ({dt:.1f}s) loss[{loss_str}] cal[{' '.join(summary_parts)}] obj={agg_obj:.3f}", flush=True)

    assert best_state is not None and best_cal_report is not None
    heads.load_state_dict(best_state)
    heads.eval()

    # Save PyTorch checkpoint
    torch.save(best_state, str(args.out_dir / "heads_v2_best.pt"))

    # Build final calibrated surface.json matching all schema rules + INTER_AREA on all 4 domains
    surface_json = {}
    for dom in DOMAINS:
        spec = DOMAIN_SPECS[dom]
        rep = best_cal_report[dom]
        entry = {
            "start": spec["start"],
            "labels": spec["labels"],
            "thresholds": [float(x) for x in rep["thresholds"]],
            "resize": "area",
        }
        if "review_channel" in spec:
            entry["review_channel"] = spec["review_channel"]
            entry["review_threshold"] = float(rep["review_threshold"])
        if "review_reduction" in spec:
            entry["review_reduction"] = spec["review_reduction"]
        surface_json[dom] = entry

    (args.out_dir / "surface.json").write_text(json.dumps(surface_json, indent=2), encoding="utf-8")
    (args.out_dir / "cal_report.json").write_text(json.dumps(best_cal_report, indent=2), encoding="utf-8")

    # Export fused single-file surface.onnx and verify PyTorch <-> ONNX parity & CPU latency
    example_img = cal_x[:1]
    out_onnx = args.out_dir / "surface.onnx"
    merged_sess = export_merged_onnx(heads, pyr_static, out_onnx, example_img, pyr_b1_sess)

    t0 = time.perf_counter()
    for _ in range(30):
        merged_sess.run(None, {"image": example_img})
    ms_cpu = (time.perf_counter() - t0) * 1000.0 / 30.0
    print(f"Final candidate surface.onnx desktop CPU latency (12 threads): {ms_cpu:.2f} ms/img", flush=True)
    print("Best cal summary:", json.dumps(best_cal_report, indent=2), flush=True)


if __name__ == "__main__":
    main()
