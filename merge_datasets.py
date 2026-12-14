"""Add another YOLO-format dataset (e.g. a Roboflow export) to data/.

Usage:
    python merge_datasets.py path/to/extracted_dataset short_name          (dry run: report only)
    python merge_datasets.py path/to/extracted_dataset short_name --apply  (copy into data/)

What it does:
- Reads the dataset's data.yaml and maps each of its class names to one of our
  14 classes (see SYNONYMS). Classes with no match (chair, plant, ...) are dropped.
- Converts polygon (segmentation) labels to boxes.
- Keeps the source split (train / valid -> val / test). If the source has only
  one split, it is divided 70 / 20 / 10.
- Skips images that are already in data/ (same file content).
- Prefixes file names with short_name so nothing is overwritten.
- Warns when the source does not label one of our core classes: those objects
  would then be learned as "background", so fill them in first (pseudo-labels).
"""
import argparse
import hashlib
import random
import shutil
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path("data")
OURS = yaml.safe_load((ROOT / "dataset.yaml").read_text())["names"]
OURS = [OURS[i] for i in sorted(OURS)] if isinstance(OURS, dict) else list(OURS)
CORE = ["people", "waiter", "table", "plate of food", "bowl of food"]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# lower-case source name -> our class name (None = drop)
SYNONYMS = {
    "people": "people", "person": "people", "persons": "people", "human": "people", "customer": "people",
    "customers": "people", "guest": "people", "diner": "people", "man": "people", "woman": "people",
    "child": "people", "pedestrian": "people", "head": None,
    "waiter": "waiter", "waitress": "waiter", "server": "waiter", "staff": "waiter", "employee": "waiter",
    "worker": "waiter",
    "table": "table", "tables": "table", "dining table": "table", "dining-table": "table",
    "dining_table": "table", "dining-tables": "table", "dining tables": "table", "empty table": "table", "occupied table": "table", "dirty table": "table",
    "clean table": "table", "dirty_table_no_people": "table", "dirty_table_with_people": "table",
    "dirty table no people": "table", "dirty table with people": "table",
    "plate of food": "plate of food", "plate": "plate of food", "food": "plate of food",
    "dish": "plate of food", "meal": "plate of food", "pizza": "plate of food", "sandwich": "plate of food",
    "burger": "plate of food", "cake": "plate of food", "basket of food": "plate of food",
    "pan of food": "plate of food", "tray of food": "plate of food", "tray": "plate of food",
    "bowl of food": "bowl of food", "bowl": "bowl of food", "soup": "bowl of food",
    "cup": "cup", "coffee cup": "cup", "tea cup": "cup", "mug": "cup",
    "glass": "glass", "wine glass": "glass", "beer mug": "glass", "drinking glass": "glass",
    "bottle": "bottle", "soda can": "bottle", "can": "bottle", "jug": "bottle",
    "cutlery": "cutlery", "fork": "cutlery", "knife": "cutlery", "spoon": "cutlery",
    "chopstick": "cutlery", "chopsticks": "cutlery",
    "menu": "menu",
    "qr code": "QR code", "qr": "QR code", "blue qr code": "QR code",
    "mobile": "mobile", "phone": "mobile", "cell phone": "mobile", "cellphone": "mobile",
    "smartphone": "mobile",
    "bag": "bag", "handbag": "bag", "backpack": "bag", "bag with straw": "bag",
    "napkin": "napkin", "tissue": "napkin",
}


def to_box(parts):
    """YOLO line values (after class id) -> (cx, cy, w, h). Polygons become their bounding box."""
    v = [float(x) for x in parts]
    if len(v) == 4:
        return v
    xs, ys = v[0::2], v[1::2]
    x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
    return [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]


def find_splits(src):
    found = {}
    for name, ours in (("train", "train"), ("valid", "val"), ("val", "val"), ("test", "test")):
        d = src / name / "images"
        if d.is_dir() and ours not in found:
            found[ours] = d
    if not found and (src / "images").is_dir():
        found["all"] = src / "images"
    return found


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def main(src, short, apply=False, seed=0):
    src = Path(src)
    yml = next(iter(sorted(src.glob("*.yaml"))), None)
    if yml is None:
        raise SystemExit(f"No data.yaml in {src}")
    names = yaml.safe_load(yml.read_text())["names"]
    names = names if isinstance(names, dict) else dict(enumerate(names))

    id_map, dropped = {}, []
    for i, n in names.items():
        target = SYNONYMS.get(str(n).strip().lower(), "NONE")
        if target in (None, "NONE"):
            dropped.append(n)
            id_map[int(i)] = None
        else:
            id_map[int(i)] = OURS.index(target)
    print(f"Source classes: {len(names)}")
    for i, n in names.items():
        t = id_map[int(i)]
        print(f"  {n:<22} -> {OURS[t] if t is not None else '(dropped)'}")

    splits = find_splits(src)
    if not splits:
        raise SystemExit("No images found (expected train/images, valid/images, test/images).")
    items = []
    for split, d in splits.items():
        for img in sorted(d.iterdir()):
            if img.suffix.lower() in IMG_EXT:
                items.append([split, img, d.parent / "labels" / f"{img.stem}.txt"])
    if list(splits) == ["all"]:
        random.Random(seed).shuffle(items)
        n = len(items)
        for k, it in enumerate(items):
            it[0] = "train" if k < 0.7 * n else "val" if k < 0.9 * n else "test"

    existing = {md5(p) for p in ROOT.glob("images/*/*") if p.suffix.lower() in IMG_EXT}
    counts, added, dupes, empty = Counter(), Counter(), 0, 0
    for split, img, lbl in items:
        if md5(img) in existing:
            dupes += 1
            continue
        lines = []
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                p = line.split()
                if len(p) < 5:
                    continue
                new = id_map.get(int(float(p[0])))
                if new is None:
                    continue
                cx, cy, w, h = to_box(p[1:])
                if w <= 0 or h <= 0:
                    continue
                lines.append(f"{new} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                counts[(split, new)] += 1
        if not lines:
            empty += 1
        added[split] += 1
        if apply:
            out_img = ROOT / "images" / split / f"{short}_{img.name}"
            out_lbl = ROOT / "labels" / split / f"{short}_{img.stem}.txt"
            shutil.copy(img, out_img)
            out_lbl.write_text("\n".join(lines) + ("\n" if lines else ""))

    print(f"\nImages to add: train {added['train']}, val {added['val']}, test {added['test']}"
          f"  (skipped {dupes} duplicates; {empty} have no boxes left after mapping)")
    print(f"\n{'class':<15}{'train':>7}{'val':>6}{'test':>6}")
    for i, n in enumerate(OURS):
        print(f"{n:<15}{counts[('train', i)]:>7}{counts[('val', i)]:>6}{counts[('test', i)]:>6}")

    labelled = {OURS[t] for t in id_map.values() if t is not None}
    missing = [c for c in CORE if c not in labelled]
    if missing:
        print(f"\nWARNING: this dataset does not label {missing}. Those objects are in the photos but "
              "unlabelled, so training would learn them as background. Fill them in with pseudo-labels "
              "before training.")
    if dropped:
        print(f"Dropped classes: {', '.join(map(str, dropped))}")
    print("\nCopied into data/. Now run: python check_dataset.py" if apply
          else "\nDry run only. Add --apply to copy the images.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("short_name")
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    main(a.src, a.short_name, a.apply)
