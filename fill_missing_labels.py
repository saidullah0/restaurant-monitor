"""Pseudo-label classes that an added dataset did not annotate.

Usage:
    python fill_missing_labels.py short_name "table,plate of food,bowl of food"  [--conf 0.5]
    python fill_missing_labels.py short_name "plate of food" --relabel-waiters

For every image whose name starts with short_name_ in data/images/*, the trained
model (weights/best.pt) and the general COCO model (weights/yolo26s.pt) predict
the listed classes. Confident boxes that do not overlap an existing box of the
same class are added to the label file. Original labels are never changed.

Only fill classes the source dataset does NOT label: for classes it does label,
a missing box means "not there", not "forgot".

--relabel-waiters: for datasets that label staff as "Person", a "people" box
becomes "waiter" when the trained model sees a waiter there with confidence
>= 0.6 and the boxes overlap (IoU >= 0.6).
"""
import argparse
from collections import Counter
from pathlib import Path

import yaml
from ultralytics import YOLO

ROOT = Path("data")
OURS = yaml.safe_load((ROOT / "dataset.yaml").read_text())["names"]
OURS = [OURS[i] for i in sorted(OURS)] if isinstance(OURS, dict) else list(OURS)
COCO_TO_OURS = {
    "person": "people", "dining table": "table", "cup": "cup", "wine glass": "glass",
    "bottle": "bottle", "bowl": "bowl of food", "fork": "cutlery", "knife": "cutlery", "spoon": "cutlery",
    "cell phone": "mobile", "handbag": "bag", "backpack": "bag",
    "pizza": "plate of food", "sandwich": "plate of food", "cake": "plate of food",
}


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    return inter / (a[2] * a[3] + b[2] * b[3] - inter + 1e-9)


def predict(model, img, conf, mapping):
    out = []
    r = model.predict(str(img), conf=conf, verbose=False)[0]
    for b in r.boxes:
        name = mapping.get(r.names[int(b.cls[0])])
        if name:
            out.append((OURS.index(name), b.xywhn[0].tolist(), float(b.conf[0])))
    return out


DISHES = {"plate of food", "bowl of food", "cup", "glass", "bottle"}


def main(short, classes, conf=0.5, relabel_waiters=False):
    want = {OURS.index(c.strip()) for c in classes.split(",") if c.strip()}
    if not want and not relabel_waiters:
        raise SystemExit("Name at least one class to fill.")
    people, waiter = OURS.index("people"), OURS.index("waiter")
    models = [(YOLO("weights/best.pt"), {n: n for n in OURS}),
              (YOLO("weights/yolo26s.pt"), COCO_TO_OURS)]
    added, files = Counter(), 0
    for img in sorted(ROOT.glob(f"images/*/{short}_*")):
        lbl = Path(str(img.parent).replace("images", "labels", 1)) / f"{img.stem}.txt"
        lines = lbl.read_text().splitlines() if lbl.exists() else []
        boxes = [(int(l.split()[0]), [float(v) for v in l.split()[1:5]]) for l in lines if l.strip()]
        own = predict(models[0][0], img, min(conf, 0.6), models[0][1])
        changed = 0
        if relabel_waiters:
            waiters = [b for c, b, s in own if c == waiter and s >= 0.6]
            for k, (c, b) in enumerate(boxes):
                if c == people and any(iou(b, w) >= 0.6 for w in waiters):
                    boxes[k] = (waiter, b)
                    changed += 1
            added["people -> waiter"] += changed
        preds = [p for p in own if p[0] in want and p[2] >= conf]
        preds += [p for p in predict(models[1][0], img, conf, models[1][1]) if p[0] in want]
        preds.sort(key=lambda p: -p[2])
        dish_ids = {OURS.index(d) for d in DISHES}
        new = []
        for c, box, _ in preds:
            dup_same = any(c == c2 and iou(box, b2) > 0.5 for c2, b2 in boxes + new)
            # a dish already labelled as another dish class (e.g. "Food" -> plate vs bowl): skip
            dup_dish = c in dish_ids and any(c2 in dish_ids and iou(box, b2) > 0.6 for c2, b2 in boxes + new)
            if not (dup_same or dup_dish):
                new.append((c, box))
        if new or changed:
            lines = [f"{c} " + " ".join(f"{v:.6f}" for v in box) for c, box in boxes + new]
            lbl.write_text("\n".join(lines) + "\n")
            files += 1
            for c, _ in new:
                added[OURS[c]] += 1
    print(f"Added pseudo-labels to {files} files:", dict(added) or "none")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("short_name")
    ap.add_argument("classes")
    ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--relabel-waiters", action="store_true")
    a = ap.parse_args()
    main(a.short_name, a.classes, a.conf, a.relabel_waiters)
