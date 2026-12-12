"""Run detection + table states on one image.

Usage:
    python process_image.py path/to/frame.jpg            (uses zones.json if it exists)
    python process_image.py path/to/frame.jpg --auto     (zones from detected tables)
"""
import sys
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO

import config
from core import classify, count_in_zones, draw_zones, load_zones, zones_from_tables


def run_image(img, model, zones=None, conf=config.CONF):
    """img: BGR array. zones: dict or None (None = find tables automatically).

    Returns dict(annotated, states, counts, zones, objects).
    """
    res = model.predict(img, conf=conf, verbose=False)[0]
    if zones is None:
        zones = zones_from_tables(res)
    counts = count_in_zones(res, zones)
    states = {z: classify(c["people"], c["dishes"]) for z, c in counts.items()}
    objects = Counter(res.names[int(b.cls[0])] for b in res.boxes)
    annotated = draw_zones(res.plot(line_width=2), zones, states) if zones else res.plot(line_width=2)
    return dict(annotated=annotated, states=states, counts=counts, zones=zones, objects=objects)


def main(path, auto=False):
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Could not read {path}")
    zones = None if auto or not Path(config.ZONES_FILE).exists() else load_zones()
    out = run_image(img, YOLO(config.MODEL_PATH), zones)
    print("Table states:", out["states"])
    print("Objects:", dict(out["objects"]))

    Path("outputs").mkdir(exist_ok=True)
    out_path = Path("outputs") / f"{Path(path).stem}_annotated.jpg"
    cv2.imwrite(str(out_path), out["annotated"])
    print("Saved", out_path)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], auto="--auto" in sys.argv)
