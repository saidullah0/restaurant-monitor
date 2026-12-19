"""Detection + ByteTrack + table states + event log on a video.

Usage:
    python process_video.py data/videos/clip1.mp4           (uses zones.json if it exists)
    python process_video.py data/videos/clip1.mp4 --auto    (zones from detected tables)

Outputs:
    outputs/<clip>_annotated.mp4   (H.264, plays in browsers when ffmpeg is available)
    outputs/<clip>_events.csv      (time_s, table, event, state)
"""
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

import config
from core import (MotionFilter, TableState, count_in_zones, draw_extra_people, draw_zones, extra_people, load_zones,
                  zones_from_tables)


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def make_web_playable(path):
    """Re-encode OpenCV's mp4v video to H.264 so browsers (and Streamlit) can play it."""
    exe = ffmpeg_exe()
    if not exe:
        return False
    tmp = str(Path(path).with_suffix(".h264.mp4"))
    r = subprocess.run([exe, "-y", "-loglevel", "error", "-i", str(path), "-c:v", "libx264",
                        "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart", tmp])
    if r.returncode == 0:
        Path(tmp).replace(path)
        return True
    return False


def auto_zones(model, cap, fps, conf, seconds=3.0):
    """Look at the first few seconds and use the frame where the most tables were found."""
    best = {}
    for i in range(0, max(1, int(seconds * fps)), max(1, int(fps // 2))):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            break
        z = zones_from_tables(model.predict(frame, conf=conf, verbose=False)[0])
        if len(z) > len(best):
            best = z
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    return best


def run_video(src, model_path=config.MODEL_PATH, zones=None, conf=config.CONF, stride=1,
              out_dir="outputs", name=None, on_progress=None, fallback=config.FALLBACK_MODEL,
              helper=None):
    """Process a video. zones: dict, None (find tables automatically) or "frame" (one table).

    stride: process every Nth frame (2-3 makes it much faster on a CPU).
    fallback: general model to switch to if the main model finds no tables (zones=None only).
    helper: path of a general model whose extra "person" boxes are counted too (slower: two models).
    on_progress(fraction, annotated_frame, states): optional callback for a UI.
    Returns dict(video, events_csv, events, zones, fps).
    """
    model = YOLO(model_path)          # fresh model = fresh tracker for every video
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError(f"Could not open {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    used = model_path
    if zones is None:
        zones = auto_zones(model, cap, fps, conf)
        if not zones and fallback and fallback != model_path:
            model, used = YOLO(fallback), fallback
            zones = auto_zones(model, cap, fps, conf)
    elif zones == "frame":
        zones = {"T1": np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.int32)}

    stem = name or Path(src).stem
    Path(out_dir).mkdir(exist_ok=True)
    out_video = Path(out_dir) / f"{stem}_annotated.mp4"
    writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps / stride, (w, h))

    helper_model = YOLO(helper) if helper and helper != used else None
    tables = {z: TableState(fps / stride) for z in zones}
    motion = MotionFilter(fps / stride)
    current = {z: "Free" for z in zones}
    events = [dict(time_s=0.0, table=z, event="START", state="Free") for z in zones]

    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % stride:
            idx += 1
            continue
        t = idx / fps
        res = model.track(frame, persist=True, tracker="bytetrack.yaml",
                          conf=conf, verbose=False)[0]

        extra = extra_people(res, helper_model.predict(frame, conf=conf, verbose=False)[0]) \
            if helper_model else []
        for z, c in count_in_zones(res, zones, extra, motion.moving_ids(res)).items():
            new = tables[z].update(c["people"], c["dishes"])
            if new != current[z]:
                events.append(dict(time_s=round(t, 2), table=z, event="STATE_CHANGE", state=new))
                current[z] = new

        annotated = draw_zones(draw_extra_people(res.plot(line_width=2), extra), zones, current)
        cv2.putText(annotated, f"t={t:.1f}s", (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(annotated)
        if on_progress:
            on_progress(min(1.0, idx / total), annotated, dict(current))
        idx += 1

    end_t = round(idx / fps, 2)
    events += [dict(time_s=end_t, table=z, event="END", state=current[z]) for z in zones]
    cap.release()
    writer.release()
    make_web_playable(out_video)

    events_df = pd.DataFrame(events, columns=["time_s", "table", "event", "state"])
    out_csv = Path(out_dir) / f"{stem}_events.csv"
    events_df.to_csv(out_csv, index=False)
    return dict(video=str(out_video), events_csv=str(out_csv), events=events_df, zones=zones, fps=fps,
                model=used)


def main(src, auto=False):
    zones = None if auto or not Path(config.ZONES_FILE).exists() else load_zones()
    out = run_video(src, zones=zones)
    print(f"Tables: {list(out['zones'])}")
    print("Saved", out["video"], "and", out["events_csv"])


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], auto="--auto" in sys.argv)
