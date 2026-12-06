"""Shared logic: zones, counting, state rules, smoothing, drawing."""
import json
from collections import Counter, deque

import cv2
import numpy as np

import config


def load_zones(path=config.ZONES_FILE):
    with open(path) as f:
        data = json.load(f)
    return {name: np.array(pts, dtype=np.int32) for name, pts in data.items()}


def inside(poly, pt):
    return cv2.pointPolygonTest(poly, (float(pt[0]), float(pt[1])), False) >= 0


def count_in_zones(result, zones):
    """Count people and dishes inside each table zone for one YOLO result."""
    counts = {z: {"people": 0, "dishes": 0} for z in zones}
    for box in result.boxes:
        name = result.names[int(box.cls[0])]
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        if name in config.PERSON_NAMES:
            pt, key = ((x1 + x2) / 2, y2), "people"        # feet point
        elif name in config.DISH_NAMES:
            pt, key = ((x1 + x2) / 2, (y1 + y2) / 2), "dishes"  # centre
        else:
            continue
        for z, poly in zones.items():
            if inside(poly, pt):
                counts[z][key] += 1
    return counts


def classify(people, dishes):
    """Rule-based table state for ONE frame."""
    if people > 0 and dishes > 0:
        return "Eating"
    if people > 0:
        return "Occupied"
    if dishes > 0:
        return "Needs cleaning"
    return "Free"


class StateSmoother:
    """Majority vote over the last N frames to stop flickering."""

    def __init__(self, window=config.SMOOTH_WINDOW):
        self.buf = deque(maxlen=window)
        self.state = "Free"

    def update(self, raw_state):
        self.buf.append(raw_state)
        self.state = Counter(self.buf).most_common(1)[0][0]
        return self.state


def draw_zones(frame, zones, states):
    overlay = frame.copy()
    for z, poly in zones.items():
        color = config.STATE_COLORS[states[z]]
        cv2.fillPoly(overlay, [poly], color)
    frame = cv2.addWeighted(overlay, 0.25, frame, 0.75, 0)
    for z, poly in zones.items():
        color = config.STATE_COLORS[states[z]]
        cv2.polylines(frame, [poly], True, color, 2)
        x, y = poly[0]
        cv2.putText(frame, f"{z}: {states[z]}", (int(x), max(20, int(y) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    return frame
