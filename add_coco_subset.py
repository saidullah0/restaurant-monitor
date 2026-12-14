"""Add a restaurant-like subset of COCO 2017 to data/ (run in Colab or Kaggle: needs internet).

Usage:
    python add_coco_subset.py            (1,500 images)
    python add_coco_subset.py 800        (fewer images, faster training)

Picks COCO train2017 photos that show a dining table AND people, preferring
scenes with tableware (cups, glasses, bowls, cutlery, bottles). Labels come
from Ultralytics' YOLO-format COCO labels on GitHub; images are downloaded one
by one from images.cocodataset.org.

Class mapping: person -> people, dining table -> table, cup, wine glass -> glass,
bottle, bowl -> bowl of food, fork/knife/spoon -> cutlery, cell phone -> mobile,
handbag/backpack -> bag. COCO has no "plate", so plates of food are filled in
afterwards with fill_missing_labels.py (run by this script).

Split: 85% train, 10% val, 5% test, prefix coco_. COCO annotations: CC BY 4.0;
images: Flickr, various licences (see cocodataset.org/#termsofuse).
"""
import random
import subprocess
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

LABELS_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip"
IMG_URL = "http://images.cocodataset.org/train2017/{}.jpg"
ROOT = Path("data")
OURS = yaml.safe_load((ROOT / "dataset.yaml").read_text())["names"]
OURS = [OURS[i] for i in sorted(OURS)] if isinstance(OURS, dict) else list(OURS)

# COCO class id -> our class name
COCO = {0: "people", 60: "table", 41: "cup", 40: "glass", 39: "bottle", 45: "bowl of food",
        42: "cutlery", 43: "cutlery", 44: "cutlery", 67: "mobile", 26: "bag", 24: "bag"}
TABLEWARE = {39, 40, 41, 42, 43, 44, 45}


def load_labels(cache=Path("outputs/coco2017labels.zip")):
    cache.parent.mkdir(exist_ok=True)
    if not cache.exists():
        print("Downloading COCO labels (49 MB) ...")
        urllib.request.urlretrieve(LABELS_URL, cache)
    labels = {}
    with zipfile.ZipFile(cache) as z:
        for n in z.namelist():
            if n.startswith("coco/labels/train2017/") and n.endswith(".txt"):
                rows = [l.split() for l in z.read(n).decode().splitlines() if l.strip()]
                labels[Path(n).stem] = rows
    return labels


def pick(labels, n, seed=0):
    """Images with a dining table and people; score by tableware and table size."""
    scored = []
    for stem, rows in labels.items():
        cls = [int(r[0]) for r in rows]
        if 60 not in cls or 0 not in cls:
            continue
        table_area = max(float(r[3]) * float(r[4]) for r in rows if int(r[0]) == 60)
        if table_area < 0.05:          # table too small to matter
            continue
        ware = sum(c in TABLEWARE for c in cls)
        people = cls.count(0)
        if people > 25:                # crowds, not dining
            continue
        scored.append((min(ware, 10) + 3 * table_area + random.Random(stem).random(), stem))
    scored.sort(reverse=True)
    return [s for _, s in scored[:n]]


def convert(rows):
    out = []
    for r in rows:
        name = COCO.get(int(r[0]))
        if name:
            out.append(f"{OURS.index(name)} {' '.join(r[1:5])}")
    return out


def download(stem):
    for _ in range(3):
        try:
            with urllib.request.urlopen(IMG_URL.format(stem), timeout=30) as r:
                return stem, r.read()
        except Exception:
            continue
    return stem, None


def main(n=1500, seed=0):
    labels = load_labels()
    chosen = pick(labels, n, seed)
    print(f"COCO images with a dining table and people: picked {len(chosen)}")
    rng = random.Random(seed)
    rng.shuffle(chosen)
    split = {s: ("train" if k < 0.85 * len(chosen) else "val" if k < 0.95 * len(chosen) else "test")
             for k, s in enumerate(chosen)}
    todo = [s for s in chosen if not (ROOT / "images" / split[s] / f"coco_{s}.jpg").exists()]
    ok = len(chosen) - len(todo)
    with ThreadPoolExecutor(16) as ex:
        for k, (stem, data) in enumerate(ex.map(download, todo), 1):
            if data is None:
                continue
            sp = split[stem]
            (ROOT / "images" / sp / f"coco_{stem}.jpg").write_bytes(data)
            lines = convert(labels[stem])
            (ROOT / "labels" / sp / f"coco_{stem}.txt").write_text("\n".join(lines) + "\n")
            ok += 1
            if k % 200 == 0:
                print(f"  downloaded {k}/{len(todo)}")
    print(f"COCO images in data/: {ok}")
    print("Filling in plates of food (COCO has no plate class) ...")
    subprocess.run([sys.executable, "fill_missing_labels.py", "coco", "plate of food", "--relabel-waiters"], check=False)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1500)
