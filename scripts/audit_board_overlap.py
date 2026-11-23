"""Count exact pixel overlap between a PCB evaluation folder and the two training manifests."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import cv2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("images", "parent_membership", "tile_membership", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    owners = {}
    for path, field in [(args.parent_membership, "pixel_sha256"), (args.tile_membership, "sha256_pixels")]:
        for row in json.loads(path.read_text()):
            owners.setdefault(row[field], set()).add(row["split"])
    rows = []
    for image in sorted(args.images.glob("*.jpg")):
        digest = hashlib.sha256(cv2.imread(str(image)).tobytes()).hexdigest()
        rows.append(dict(image=image.name, pixel_sha256=digest, matched_splits=sorted(owners.get(digest, ()))))
    counts = Counter("train" if "train" in r["matched_splits"] else "val" if "val" in r["matched_splits"]
                     else "test" if r["matched_splits"] else "unmatched" for r in rows)
    args.output.write_text(json.dumps({"counts":counts, "images":rows}, indent=2))
    print(counts)


if __name__ == "__main__":
    main()
