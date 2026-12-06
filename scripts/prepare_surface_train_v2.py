"""Prepare a strictly disjoint MVTec AD training & calibration cache for Surface v2.

Excludes every sample appearing in:
  - ps5-audit/mvtec/manifest.json (audit val & test) by key, sha256, and pixel_hash
  - scripts/surface_training/split.json (subset == "holdout") by key
  - Six Area Print Cards & ps5-audit camera/card artifacts by sha256, pixel_hash,
    and 32x32 normalized grayscale similarity (to catch re-encoded source images).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import requests
from PIL import Image
from requests.adapters import HTTPAdapter

HF_REV = "c75b39616f84db43677bcc8228caaafaf5096d7f"
HF_API = f"https://huggingface.co/api/datasets/foersben/mvtec-ad/tree/{HF_REV}"
HF_RAW = f"https://huggingface.co/datasets/foersben/mvtec-ad/resolve/{HF_REV}"

CATEGORIES = {
    "carpet": "textile",
    "grid": "textile",
    "bottle": "packaging",
    "zipper": "packaging",
    "metal_nut": "automotive",
    "capsule": "pharma",
    "pill": "pharma",
}

KIND_TO_LABEL = {
    ("carpet", "color"): (3, "discoloration"),
    ("carpet", "cut"): (2, "cut"),
    ("carpet", "hole"): (6, "hole"),
    ("carpet", "metal_contamination"): (4, "foreign material"),
    ("carpet", "thread"): (7, "thread irregularity"),
    ("grid", "bent"): (0, "bent"),
    ("grid", "broken"): (1, "broken strand"),
    ("grid", "glue"): (5, "glue"),
    ("grid", "metal_contamination"): (4, "foreign material"),
    ("grid", "thread"): (7, "thread irregularity"),
    ("bottle", "broken_large"): (9, "broken wall"),
    ("bottle", "broken_small"): (9, "broken wall"),
    ("bottle", "contamination"): (13, "contamination"),
    ("zipper", "broken_teeth"): (10, "closure damage"),
    ("zipper", "split_teeth"): (10, "closure damage"),
    ("zipper", "squeezed_teeth"): (10, "closure damage"),
    ("zipper", "fabric_border"): (11, "closure edge damage"),
    ("zipper", "fabric_interior"): (12, "closure fabric damage"),
    ("zipper", "combined"): (14, "mixed surface damage"),
    ("zipper", "rough"): (15, "rough"),
    ("metal_nut", "bent"): (17, "bent"),
    ("metal_nut", "color"): (18, "discoloration"),
    ("metal_nut", "flip"): (19, "orientation mismatch"),
    ("metal_nut", "scratch"): (20, "scratch"),
    ("capsule", "crack"): (25, "crack"),
    ("capsule", "faulty_imprint"): (28, "imprint defect"),
    ("capsule", "poke"): (30, "puncture"),
    ("capsule", "scratch"): (31, "scratch"),
    ("capsule", "squeeze"): (26, "deformation"),
    ("pill", "pill_type"): (23, "appearance mismatch"),
    ("pill", "contamination"): (24, "contamination"),
    ("pill", "crack"): (25, "crack"),
    ("pill", "faulty_imprint"): (28, "imprint defect"),
    ("pill", "combined"): (29, "mixed surface damage"),
    ("pill", "scratch"): (31, "scratch"),
    ("pill", "color"): (27, "discoloration"),
}


_tls = threading.local()


def _session() -> requests.Session:
    sess = getattr(_tls, "sess", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
        sess.mount("https://", adapter)
        sess.headers.update({"User-Agent": "EdgeInspectAI/prepare_v2"})
        _tls.sess = sess
    return sess


def fetch_json(url: str) -> object:
    resp = _session().get(url, timeout=30)
    resp.raise_for_status()
    return resp.json()


def fetch_bytes(url: str, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for _ in range(retries):
        try:
            resp = _session().get(url, timeout=45)
            resp.raise_for_status()
            return resp.content
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(f"Failed fetching {url}: {last_err}")


def thumb32(rgb: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)


def load_exclusions(repo_root: Path, audit_manifest_path: Path, cards_dir: Path, audit_dir: Path):
    audit_manifest = json.loads(audit_manifest_path.read_text(encoding="utf-8"))
    excluded_keys = {x["key"] for x in audit_manifest}
    excluded_hashes = {x["sha256"] for x in audit_manifest} | {x["pixel_hash"] for x in audit_manifest}

    orig_split = json.loads((repo_root / "scripts/surface_training/split.json").read_text(encoding="utf-8"))
    for item in orig_split:
        if item.get("subset") == "holdout":
            excluded_keys.add(item["key"])

    card_thumbs: list[tuple[str, np.ndarray]] = []
    extra_roots = [
        cards_dir,
        audit_dir / "imprint" / "camera",
        audit_dir / "cards",
    ]
    for root in extra_roots:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*")):
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                continue
            raw = path.read_bytes()
            excluded_hashes.add(hashlib.sha256(raw).hexdigest())
            rgb = np.asarray(Image.open(BytesIO(raw)).convert("RGB"))
            excluded_hashes.add(hashlib.sha256(rgb.tobytes()).hexdigest())
            card_thumbs.append((f"{path.parent.name}/{path.name}", thumb32(rgb)))

    for single_name in ("contact.jpg", "recording-frame.jpg", "unmarked.jpg"):
        p = audit_dir / single_name
        if p.exists():
            raw = p.read_bytes()
            excluded_hashes.add(hashlib.sha256(raw).hexdigest())
            rgb = np.asarray(Image.open(BytesIO(raw)).convert("RGB"))
            excluded_hashes.add(hashlib.sha256(rgb.tobytes()).hexdigest())
            card_thumbs.append((single_name, thumb32(rgb)))

    return excluded_keys, excluded_hashes, card_thumbs


def enumerate_remote_items(excluded_keys: set[str]):
    items: list[dict[str, str | None]] = []
    for cat, domain in CATEGORIES.items():
        gt_masks: dict[str, str] = {}
        for gd in fetch_json(f"{HF_API}/{cat}/ground_truth"):
            if gd["type"] != "directory":
                continue
            kind = gd["path"].split("/")[-1]
            for entry in fetch_json(f"{HF_API}/{gd['path']}"):
                if entry["type"] == "file" and entry["path"].endswith(".png"):
                    stem = Path(entry["path"]).name.replace("_mask.png", "")
                    gt_masks[f"{cat}/{kind}/{stem}"] = entry["path"]

        for entry in fetch_json(f"{HF_API}/{cat}/train/good"):
            if entry["type"] != "file" or not entry["path"].endswith(".png"):
                continue
            key = entry["path"]
            if key in excluded_keys:
                continue
            items.append({
                "key": key,
                "category": cat,
                "domain": domain,
                "kind": "good",
                "source_split": "train",
                "mask_key": None,
            })

        for td in fetch_json(f"{HF_API}/{cat}/test"):
            if td["type"] != "directory":
                continue
            kind = td["path"].split("/")[-1]
            for entry in fetch_json(f"{HF_API}/{td['path']}"):
                if entry["type"] != "file" or not entry["path"].endswith(".png"):
                    continue
                key = entry["path"]
                if key in excluded_keys:
                    continue
                stem = Path(key).stem
                mask_key = None if kind == "good" else gt_masks.get(f"{cat}/{kind}/{stem}")
                items.append({
                    "key": key,
                    "category": cat,
                    "domain": domain,
                    "kind": kind,
                    "source_split": "test",
                    "mask_key": mask_key,
                })
    return items


def process_one(
    item: dict[str, str | None],
    out_dir: Path,
    excluded_hashes: set[str],
    card_thumbs: list[tuple[str, np.ndarray]],
    img_size: int = 384,
    mask_size: int = 128,
) -> tuple[str, dict | None, str | None]:
    key = str(item["key"])
    img_out = out_dir / "images" / key
    mask_out = out_dir / "masks" / key if item["mask_key"] else None

    if img_out.exists() and (mask_out is None or mask_out.exists()):
        # Already cached from prior run; load cached RGB checksum info stored or quick read
        # Note: prior run already verified excluded_hashes & card similarity before writing.
        return "cached", dict(item), None

    raw = fetch_bytes(f"{HF_RAW}/{key}")
    sha = hashlib.sha256(raw).hexdigest()
    if sha in excluded_hashes:
        return "excluded_sha", None, f"{key} matched excluded sha256"

    rgb = np.asarray(Image.open(BytesIO(raw)).convert("RGB"))
    pix_hash = hashlib.sha256(rgb.tobytes()).hexdigest()
    if pix_hash in excluded_hashes:
        return "excluded_pixel", None, f"{key} matched excluded pixel_hash"

    t = thumb32(rgb)
    for cname, cthumb in card_thumbs:
        if float(np.mean(np.abs(t - cthumb))) < 0.40:
            return "excluded_card_sim", None, f"{key} matched card thumb {cname}"

    # Resize image cleanly to 384x384 using INTER_AREA for storage & crisp area downsampling
    resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA) if (rgb.shape[0] != img_size or rgb.shape[1] != img_size) else rgb
    img_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_img = img_out.with_suffix(".tmp.png")
    Image.fromarray(resized).save(tmp_img, format="PNG")
    tmp_img.replace(img_out)

    if mask_out is not None and item["mask_key"]:
        mraw = fetch_bytes(f"{HF_RAW}/{item['mask_key']}")
        mgray = np.asarray(Image.open(BytesIO(mraw)).convert("L"))
        # Dilate tiny single-pixel hairlines slightly only during downscale via max pooling / area > 16
        m_resized = cv2.resize(mgray, (mask_size, mask_size), interpolation=cv2.INTER_AREA)
        m_bin = np.where(m_resized >= 16, 255, 0).astype(np.uint8)
        if m_bin.max() == 0 and mgray.max() > 0:
            # Ensure tiny defects never vanish under area downsampling
            m_max = cv2.resize(mgray, (mask_size, mask_size), interpolation=cv2.INTER_NEAREST)
            m_bin = np.where(m_max > 0, 255, 0).astype(np.uint8)
        mask_out.parent.mkdir(parents=True, exist_ok=True)
        tmp_mask = mask_out.with_suffix(".tmp.png")
        Image.fromarray(m_bin, mode="L").save(tmp_mask, format="PNG")
        tmp_mask.replace(mask_out)

    rec = dict(item)
    rec["sha256"] = sha
    rec["pixel_hash"] = pix_hash
    return "downloaded", rec, None


def assign_fit_cal_split(records: list[dict], seed: int = 20261206):
    rng = random.Random(seed)
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rec in records:
        label_idx, label_name = (
            (-1, "clean") if rec["kind"] == "good" else KIND_TO_LABEL[(rec["category"], rec["kind"])]
        )
        rec["label_idx"] = label_idx
        rec["label"] = label_name
        groups[(rec["category"], rec["kind"])].append(rec)

    for (cat, kind), group in sorted(groups.items()):
        group.sort(key=lambda r: r["key"])
        rng.shuffle(group)
        if kind == "good":
            # Keep ~20% of clean images (including any test/good) in cal for unbiased calibration
            n_cal = max(4, round(0.20 * len(group)))
        else:
            # Keep ~25% (at least 2 if len >= 6 else 1) in cal
            n_cal = max(2 if len(group) >= 6 else 1, round(0.25 * len(group)))
        for idx, rec in enumerate(group):
            rec["split"] = "cal" if idx < n_cal else "fit"


def main():
    repo_root = Path(__file__).resolve().parent.parent
    workspace_root = repo_root.parent
    audit_root = workspace_root / "ps5-audit"
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", type=Path, default=repo_root)
    parser.add_argument("--audit-dir", type=Path, default=audit_root)
    parser.add_argument("--cards-dir", type=Path, default=workspace_root / "arm bharat" / "reports" / "Six Area Print Cards")
    parser.add_argument("--out-dir", type=Path, default=audit_root / "mvtec_train_v2")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for leftover in args.out_dir.rglob("*.tmp.png"):
        leftover.unlink(missing_ok=True)
    excluded_keys, excluded_hashes, card_thumbs = load_exclusions(
        args.repo_root,
        args.audit_dir / "mvtec" / "manifest.json",
        args.cards_dir,
        args.audit_dir,
    )
    print(f"Loaded exclusions: {len(excluded_keys)} keys, {len(excluded_hashes)} hashes, {len(card_thumbs)} card/camera thumbs", flush=True)

    items_cache = args.out_dir / "remote_items.json"
    if items_cache.exists():
        items = json.loads(items_cache.read_text(encoding="utf-8"))
    else:
        items = enumerate_remote_items(excluded_keys)
        items_cache.write_text(json.dumps(items, indent=2), encoding="utf-8")
    print(f"Remote candidate items after key exclusion: {len(items)}", flush=True)

    records: list[dict] = []
    excluded_extra: list[str] = []
    status_counts: Counter[str] = Counter()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(process_one, it, args.out_dir, excluded_hashes, card_thumbs) for it in items]
        done = 0
        for fut in as_completed(futs):
            done += 1
            status, rec, note = fut.result()
            status_counts[status] += 1
            if rec is not None:
                records.append(rec)
            if note is not None:
                excluded_extra.append(note)
            if done % 100 == 0 or done == len(items):
                print(f"  progress: {done}/{len(items)} {dict(status_counts)}", flush=True)

    assign_fit_cal_split(records)
    records.sort(key=lambda r: r["key"])

    # Final safety verification against excluded_keys
    leak_keys = {r["key"] for r in records} & excluded_keys
    assert not leak_keys, f"LEAKAGE DETECTED: {leak_keys}"

    summary = {
        "total": len(records),
        "by_split": dict(Counter(r["split"] for r in records)),
        "by_domain_split": {
            f"{d}:{s}": n for (d, s), n in sorted(Counter((r["domain"], r["split"]) for r in records).items())
        },
        "excluded_extra": excluded_extra,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Done:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
