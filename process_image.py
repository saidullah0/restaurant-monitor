"""Run detection + table states on one image.

Usage: python process_image.py data/images/frame1.jpg
"""
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

import config
from core import classify, count_in_zones, draw_zones, load_zones


def main(path):
    model = YOLO(config.MODEL_PATH)
    zones = load_zones()
    img = cv2.imread(path)
    if img is None:
        sys.exit(f"Could not read {path}")
    res = model.predict(img, conf=config.CONF, verbose=False)[0]

    counts = count_in_zones(res, zones)
    states = {z: classify(c["people"], c["dishes"]) for z, c in counts.items()}
    print("Table states:", states)

    out = draw_zones(res.plot(), zones, states)
    Path("outputs").mkdir(exist_ok=True)
    out_path = Path("outputs") / f"{Path(path).stem}_annotated.jpg"
    cv2.imwrite(str(out_path), out)
    print("Saved", out_path)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1])
