"""Detection + ByteTrack + table states + event log on a video.

Usage: python process_video.py data/videos/clip1.mp4

Outputs:
    outputs/<clip>_annotated.mp4
    outputs/<clip>_events.csv   (time_s, table, event, state)
"""
import sys
from pathlib import Path

import cv2
import pandas as pd
from ultralytics import YOLO

import config
from core import TableState, count_in_zones, draw_zones, load_zones


def main(src):
    model = YOLO(config.MODEL_PATH)
    zones = load_zones()

    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stem = Path(src).stem
    Path("outputs").mkdir(exist_ok=True)
    out_video = f"outputs/{stem}_annotated.mp4"
    writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    tables = {z: TableState(fps) for z in zones}
    current = {z: "Free" for z in zones}
    events = [dict(time_s=0.0, table=z, event="START", state="Free") for z in zones]

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = idx / fps
        res = model.track(frame, persist=True, tracker="bytetrack.yaml",
                          conf=config.CONF, verbose=False)[0]

        counts = count_in_zones(res, zones)
        for z, c in counts.items():
            new = tables[z].update(c["people"], c["dishes"])
            if new != current[z]:
                events.append(dict(time_s=round(t, 2), table=z,
                                   event="STATE_CHANGE", state=new))
                current[z] = new

        annotated = draw_zones(res.plot(), zones, current)   # res.plot() draws boxes + track IDs
        cv2.putText(annotated, f"t={t:.1f}s", (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(annotated)
        idx += 1

    end_t = round(idx / fps, 2)
    events += [dict(time_s=end_t, table=z, event="END", state=current[z]) for z in zones]
    cap.release()
    writer.release()

    out_csv = f"outputs/{stem}_events.csv"
    pd.DataFrame(events).to_csv(out_csv, index=False)
    print("Saved", out_video, "and", out_csv)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1])
