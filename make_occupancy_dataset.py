"""Build a clean 2-class dataset: "free table" and "occupied table".

Usage:
    python make_occupancy_dataset.py                       (default sources, writes data_occupancy/)
    python make_occupancy_dataset.py --exclude din,cctv    (choose which sources to leave out)

Made automatically from the existing labels in data/ (14 classes), with the
same rule the app uses:
- every table box is grown like a table zone (TABLE_ZONE_EXPAND, more room below);
- a customer ("people", never "waiter") counts for the table whose zone covers
  the biggest part of their box, if that is at least PERSON_MIN_OVERLAP (50%);
- a table with at least one customer is "occupied table", otherwise "free table".

"Clean" = only sources where both people AND tables were labelled by people,
not filled in by a model. Left out by default:
  din_    Dining Tables  (people were pseudo-labelled)
  ramada_ Ramada         (people and tables pseudo-labelled)
  cctv_   CCTV           (tables pseudo-labelled)
Images without any table are skipped. Roboflow augmented copies of the same
frame (same name before ".rf.", e.g. blurred versions) are reduced to the
sharpest one. Images are hard-linked (no extra disk space) when possible,
otherwise copied.

Two fixes on top of the rule (20 Dec 2026):
- Table Occupancy camera: the two tables against the right wall are labelled
  very small (only the table top), so customers sitting at them were outside
  the zone and the table became "free". Those boxes (occ_ images, centre
  x > 0.84, area < 0.3% of the image) get a minimum size of 10% of the image
  before the zone is grown. Checked by eye on a sample: all correct.
- data/occupancy_corrections.csv: tables checked by eye one by one (458 tables
  where the label, the trained model and a people detector disagreed); every
  row overrides the automatic label of one table.

Automatic labels are still not perfect: a customer standing beside a table, or
staff labelled as "people" (Table Occupancy), can make a table "occupied".
"""
import csv
import argparse
import os
import shutil
from collections import Counter
from pathlib import Path

import cv2
import yaml

import config

SRC = Path("data")
OUT = Path("data_occupancy")
NAMES = ["free table", "occupied table"]
DEFAULT_EXCLUDE = ["din_", "ramada_", "cctv_"]
KNOWN_PREFIXES = ["occ_", "din_", "coco_", "senus_", "ramada_", "cctv_"]


def source_of(name):
    return next((p.rstrip("_") for p in KNOWN_PREFIXES if name.startswith(p)), "original")


def grown(box, expand=config.TABLE_ZONE_EXPAND):
    cx, cy, w, h = box
    x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    dx, dy = w * expand, h * expand
    return max(0, x1 - dx), max(0, y1 - dy), min(1, x2 + dx), min(1, y2 + 1.5 * dy)


def inside_fraction(person, zone):
    cx, cy, w, h = person
    px1, py1, px2, py2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    zx1, zy1, zx2, zy2 = zone
    ix = max(0, min(px2, zx2) - max(px1, zx1))
    iy = max(0, min(py2, zy2) - max(py1, zy1))
    return ix * iy / max(w * h, 1e-9)


CORRECTIONS = SRC / "occupancy_corrections.csv"
SMALL_WALL_TABLE = dict(prefix="occ_", min_x=0.84, max_area=0.003, min_size=0.10)


def zone_box(t, small_fix=False):
    cx, cy, w, h = t
    f = SMALL_WALL_TABLE
    if small_fix and cx > f["min_x"] and w * h < f["max_area"]:
        w, h = max(w, f["min_size"]), max(h, f["min_size"])
    return grown((cx, cy, w, h))


def load_corrections(path=CORRECTIONS):
    """{image file name: [(cx, cy, label)]}: tables checked by eye."""
    out = {}
    if path.exists():
        for r in csv.DictReader(path.open()):
            out.setdefault(r["image"], []).append((float(r["cx"]), float(r["cy"]), int(r["label"])))
    return out


def apply_corrections(out, fixes, tol=0.01):
    done = 0
    for cx, cy, lab in fixes:
        for i, (c, x, y, w, h) in enumerate(out):
            if abs(x - cx) < tol and abs(y - cy) < tol:
                if c != lab:
                    out[i] = (lab, x, y, w, h)
                    done += 1
                break
    return done


def label_tables(rows, people_id, table_id, min_overlap=config.PERSON_MIN_OVERLAP, small_fix=False):
    """rows: [(cls, cx, cy, w, h)] -> [(0 free / 1 occupied, cx, cy, w, h)] for each table."""
    tables = [r[1:] for r in rows if r[0] == table_id]
    zones = [zone_box(t, small_fix) for t in tables]
    customers = [0] * len(tables)
    for r in rows:
        if r[0] != people_id or not tables:
            continue
        scores = [inside_fraction(r[1:], z) for z in zones]
        best = max(range(len(tables)), key=lambda k: (scores[k], -abs(tables[k][0] - r[1])))
        if scores[best] >= min_overlap:
            customers[best] += 1
    return [(1 if n else 0, *t) for n, t in zip(customers, tables)]


def frame_key(name):
    """Same original frame -> same key (Roboflow adds _jpg.rf.<hash> to every copy)."""
    for ext in ("_jpg.rf.", "_jpeg.rf.", "_png.rf."):
        if ext in name:
            return name.split(ext)[0]
    return Path(name).stem


def sharpness(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return cv2.Laplacian(img, cv2.CV_64F).var() if img is not None else 0.0


def sharpest_copies(images):
    """Keep only the sharpest image of each original frame."""
    groups = {}
    for img in images:
        groups.setdefault(frame_key(img.name), []).append(img)
    keep = set()
    for imgs in groups.values():
        keep.add(max(imgs, key=sharpness) if len(imgs) > 1 else imgs[0])
    return keep


def link(src, dst):
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy(src, dst)


def main(exclude=DEFAULT_EXCLUDE):
    cfg = yaml.safe_load((SRC / "dataset.yaml").read_text())
    names = cfg["names"]
    names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    people_id, table_id = names.index("people"), names.index("table")

    if OUT.exists():
        shutil.rmtree(OUT)
    stats = Counter()
    per_source = Counter()
    corrections = load_corrections()
    for split in ("train", "val", "test"):
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)
        all_imgs = [p for p in sorted((SRC / "images" / split).iterdir()) if p.name != ".gitkeep"]
        keep = sharpest_copies(all_imgs)
        for img in all_imgs:
            if img not in keep:
                stats["skipped (blurred/augmented copy)"] += 1
                continue
            if any(img.name.startswith(p) for p in exclude):
                stats["skipped (excluded source)"] += 1
                continue
            lbl = SRC / "labels" / split / f"{img.stem}.txt"
            rows = []
            if lbl.exists():
                for line in lbl.read_text().splitlines():
                    p = line.split()
                    if len(p) >= 5:
                        rows.append((int(p[0]), *map(float, p[1:5])))
            out = label_tables(rows, people_id, table_id,
                               small_fix=img.name.startswith(SMALL_WALL_TABLE["prefix"]))
            stats["tables changed by hand corrections"] += apply_corrections(out, corrections.get(img.name, []))
            if not out:
                stats["skipped (no table)"] += 1
                continue
            link(img, OUT / "images" / split / img.name)
            (OUT / "labels" / split / f"{img.stem}.txt").write_text(
                "\n".join(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in out) + "\n")
            stats[f"{split} images"] += 1
            for c, *_ in out:
                stats[f"{split} {NAMES[c]}"] += 1
                per_source[(source_of(img.name), NAMES[c])] += 1

    (OUT / "dataset.yaml").write_text(yaml.safe_dump(
        dict(path=str(OUT.resolve()), train="images/train", val="images/val", test="images/test",
             names=dict(enumerate(NAMES))), sort_keys=False))

    print(f"Wrote {OUT}/ (excluded sources: {', '.join(exclude) or 'none'})")
    print(f"{'split':<6}{'images':>8}{'free':>8}{'occupied':>10}")
    for s in ("train", "val", "test"):
        print(f"{s:<6}{stats[f'{s} images']:>8}{stats[f'{s} free table']:>8}{stats[f'{s} occupied table']:>10}")
    print("Per source (free / occupied tables):")
    for src in sorted({k[0] for k in per_source}):
        print(f"  {src:<10}{per_source[(src, 'free table')]:>7} / {per_source[(src, 'occupied table')]}")
    for k in ("tables changed by hand corrections", "skipped (no table)", "skipped (excluded source)", "skipped (blurred/augmented copy)"):
        print(f"{k}: {stats[k]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exclude", default=",".join(DEFAULT_EXCLUDE),
                    help="comma-separated file-name prefixes to leave out, e.g. din_,ramada_,cctv_ ('' = none)")
    a = ap.parse_args()
    main([p if p.endswith("_") else p + "_" for p in a.exclude.split(",") if p])
