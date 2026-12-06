"""Click table corners once and save them to zones.json.

Usage:
    python define_zones.py data/videos/clip1.mp4      (uses first frame)
    python define_zones.py data/images/frame1.jpg

Controls:
    left click = add corner     n = finish this table, start next
    u = undo last point         s = save and quit      q = quit without saving
"""
import json
import sys

import cv2
import numpy as np

import config


def get_first_frame(path):
    if path.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        return cv2.imread(path)
    cap = cv2.VideoCapture(path)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def main(path):
    base = get_first_frame(path)
    if base is None:
        sys.exit(f"Could not read {path}")
    zones, current = {}, []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            current.append([x, y])

    cv2.namedWindow("define zones")
    cv2.setMouseCallback("define zones", on_mouse)
    while True:
        img = base.copy()
        for name, pts in zones.items():
            cv2.polylines(img, [np.array(pts)], True, (0, 255, 0), 2)
            cv2.putText(img, name, tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        for p in current:
            cv2.circle(img, tuple(p), 4, (0, 0, 255), -1)
        if len(current) > 1:
            cv2.polylines(img, [np.array(current)], False, (0, 0, 255), 2)
        cv2.putText(img, f"Drawing T{len(zones)+1}  (n=next, u=undo, s=save, q=quit)",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("define zones", img)
        k = cv2.waitKey(30) & 0xFF
        if k == ord("n") and len(current) >= 3:
            zones[f"T{len(zones)+1}"] = list(current)
            current.clear()
        elif k == ord("u") and current:
            current.pop()
        elif k == ord("s"):
            if len(current) >= 3:
                zones[f"T{len(zones)+1}"] = list(current)
            with open(config.ZONES_FILE, "w") as f:
                json.dump(zones, f, indent=2)
            print(f"Saved {len(zones)} zones to {config.ZONES_FILE}")
            break
        elif k == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1])
