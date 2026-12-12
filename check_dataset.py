"""Check the YOLO dataset before training.

Usage: python check_dataset.py [data/dataset.yaml]

Reports, per split: image count, label count, images without labels,
labels without images, bad lines, out-of-range class ids, and boxes per class.
Exits with code 1 if it finds errors.
"""
import sys
from collections import Counter
from pathlib import Path

import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def check(yaml_path="data/dataset.yaml"):
    cfg = yaml.safe_load(open(yaml_path))
    root = Path(cfg["path"])
    names = cfg["names"]
    n_cls = len(names)
    errors = 0

    for split in ("train", "val", "test"):
        if split not in cfg:
            continue
        img_dir = root / cfg[split]
        lbl_dir = Path(str(img_dir).replace("images", "labels", 1))
        print(f"\n== {split}: {img_dir}")
        if not img_dir.is_dir():
            print("  ERROR: folder missing")
            errors += 1
            continue

        imgs = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT}
        lbls = {p.stem: p for p in lbl_dir.glob("*.txt")} if lbl_dir.is_dir() else {}
        print(f"  images: {len(imgs)}  labels: {len(lbls)}")
        if not imgs:
            print("  ERROR: no images")
            errors += 1

        no_label = sorted(set(imgs) - set(lbls))
        orphans = sorted(set(lbls) - set(imgs))
        if no_label:
            print(f"  WARN: {len(no_label)} images without labels (treated as background), e.g. {no_label[:3]}")
        if orphans:
            print(f"  ERROR: {len(orphans)} labels without images, e.g. {orphans[:3]}")
            errors += 1

        counts = Counter()
        for stem, lp in lbls.items():
            for i, line in enumerate(lp.read_text().splitlines(), 1):
                parts = line.split()
                if not parts:
                    continue
                try:
                    c = int(parts[0])
                    xywh = [float(v) for v in parts[1:]]
                except ValueError:
                    print(f"  ERROR: {lp.name}:{i} not numeric")
                    errors += 1
                    continue
                if len(xywh) != 4:
                    print(f"  ERROR: {lp.name}:{i} expected 5 values, got {len(parts)}")
                    errors += 1
                elif not all(0 <= v <= 1 for v in xywh):
                    print(f"  ERROR: {lp.name}:{i} coordinates not normalised to 0-1")
                    errors += 1
                if not 0 <= c < n_cls:
                    print(f"  ERROR: {lp.name}:{i} class id {c} outside 0-{n_cls - 1}")
                    errors += 1
                else:
                    counts[c] += 1

        for c in range(n_cls):
            flag = "  <- no examples" if counts[c] == 0 and lbls else ""
            print(f"  {c:>2} {names[c]:<10} {counts[c]}{flag}")

    print(f"\n{'OK' if errors == 0 else f'{errors} error(s) found'}")
    return errors


if __name__ == "__main__":
    sys.exit(1 if check(*sys.argv[1:2]) else 0)
