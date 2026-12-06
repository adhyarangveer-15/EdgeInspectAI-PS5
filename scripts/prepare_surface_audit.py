"""Build a small source-key-disjoint validation/test replay from the pinned MVTec AD mirror."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from calibrate_domains import REV, REPO, DOMAINS, digest

CATEGORIES = {"metal_nut": "automotive", "bottle": "packaging", "zipper": "packaging",
              **{category: domain for domain, cats in DOMAINS.items() for category in cats}}


def select(keys, old):
    groups = defaultdict(list)
    for key in sorted(set(keys) - old):
        parts = key.split("/")
        if len(parts) == 4 and parts[0] in CATEGORIES and parts[1] in ("train", "test") and key.endswith(".png"):
            groups[(parts[0], parts[2])].append(key)
    rows = []
    for (category, kind), pool in sorted(groups.items()):
        domain = CATEGORIES[category]
        if domain in DOMAINS:
            # Reconstruct calibrate_domains.py's reserved cal half (also used by patch fitting).
            ordered = sorted(pool, key=lambda k: digest("factory-v1/" + k))
            used = set(ordered[:70 if kind == "good" else 10:2])
            pool = [k for k in pool if k not in used]
        ordered = sorted(pool, key=lambda k: digest("ps5-replay-v1/" + k))
        for i, key in enumerate(ordered[:16 if kind == "good" else 4]):
            rows.append(dict(key=key, domain=domain, kind=kind, split="test" if i % 2 else "val"))
    return rows


def download(cache,key):
    path = cache/key
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with requests.Session() as http:
            http.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1,
                       status_forcelist=(429, 500, 502, 503, 504))))
            for attempt in range(4):
                try:
                    r = http.get(f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{key}",
                                 params={"download":"true","attempt":attempt}, timeout=(15,35))
                    r.raise_for_status()
                    break
                except requests.RequestException:
                    if attempt == 3:
                        raise
            tmp = path.with_suffix(".part")
            tmp.write_bytes(r.content)
            if cv2.imread(str(tmp)) is None:
                raise ValueError(key)
            tmp.replace(path)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path)
    args = ap.parse_args()
    url = f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}"
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    meta = response.json()
    assert meta["sha"] == REV
    old = json.loads((Path(__file__).parent/"surface_training/split.json").read_text())
    rows = select((x["rfilename"] for x in meta["siblings"]), {r["key"] for r in old})

    def fetch(row):
        path = download(args.cache,row["key"])
        row["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        row["pixel_hash"] = hashlib.sha256(cv2.imread(str(path)).tobytes()).hexdigest()
        return row

    with ThreadPoolExecutor(10) as workers:
        rows = list(workers.map(fetch, rows))
    if len({r["pixel_hash"] for r in rows}) != len(rows):
        raise ValueError("Duplicate audit pixels")
    (args.cache/"manifest.json").write_text(json.dumps(rows, indent=2))
    print(f"Prepared {len(rows)} cases, revision {REV}")


if __name__ == "__main__":
    main()
