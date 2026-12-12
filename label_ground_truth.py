"""Label the true table states of a video by hand, for evaluate.py.

Usage: python label_ground_truth.py data/videos/clip1.mp4 [every_seconds=5]

Shows one frame every N seconds with the table zones drawn. For each table
(highlighted in white), press:
    1 = Free   2 = Occupied   3 = Eating   4 = Needs cleaning
    b = back one step   q = save and quit
Saves data/ground_truth.csv (time_s,table,state).
"""
import sys

import cv2
import pandas as pd

from core import load_zones

KEYS = {ord("1"): "Free", ord("2"): "Occupied", ord("3"): "Eating", ord("4"): "Needs cleaning"}
OUT = "data/ground_truth.csv"


def main(src, every=5.0):
    zones = load_zones()
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    steps = [(round(k * every, 2), z) for k in range(int(duration // every) + 1) for z in zones]
    rows, i = [], 0

    while i < len(steps):
        t, table = steps[i]
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            break
        for z, poly in zones.items():
            color = (255, 255, 255) if z == table else (120, 120, 120)
            cv2.polylines(frame, [poly], True, color, 3 if z == table else 1)
            cv2.putText(frame, z, tuple(int(v) for v in poly[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(frame, f"t={t:.0f}s  {table}?  1 Free 2 Occupied 3 Eating 4 Needs cleaning  b back q quit",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.imshow("ground truth", frame)
        k = cv2.waitKey(0) & 0xFF
        if k in KEYS:
            rows.append(dict(time_s=t, table=table, state=KEYS[k]))
            i += 1
        elif k == ord("b") and rows:
            rows.pop()
            i -= 1
        elif k == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    pd.DataFrame(rows, columns=["time_s", "table", "state"]).to_csv(OUT, index=False)
    print(f"Saved {len(rows)} labels to {OUT}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 5.0)
