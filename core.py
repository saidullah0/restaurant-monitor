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


def zones_from_tables(result, expand=config.TABLE_ZONE_EXPAND):
    """Build table zones from the tables the detector found (left to right: T1, T2, ...)."""
    h, w = result.orig_shape
    boxes = [b.xyxy[0].tolist() for b in result.boxes
             if result.names[int(b.cls[0])] in config.TABLE_NAMES]
    boxes.sort(key=lambda b: (b[0] + b[2]) / 2)
    zones = {}
    for i, (x1, y1, x2, y2) in enumerate(boxes, 1):
        dx, dy = (x2 - x1) * expand, (y2 - y1) * expand
        X1, Y1 = max(0, x1 - dx), max(0, y1 - dy)
        X2, Y2 = min(w - 1, x2 + dx), min(h - 1, y2 + 1.5 * dy)   # more room below for feet
        zones[f"T{i}"] = np.array([[X1, Y1], [X2, Y1], [X2, Y2], [X1, Y2]], dtype=np.int32)
    return zones


def _overlap(poly, box):
    """Fraction of a box (x1, y1, x2, y2) that lies inside a zone polygon."""
    x1, y1, x2, y2 = box
    area = max(1.0, (x2 - x1) * (y2 - y1))
    rect = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    hull = cv2.convexHull(poly.astype(np.float32))
    inter, _ = cv2.intersectConvexConvex(rect, hull)
    return inter / area


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def extra_people(result, helper_result, min_conf=0.35):
    """Person boxes the helper (general COCO) model found that the main model missed.

    Returns a list of (x1, y1, x2, y2). Boxes overlapping any person or waiter of
    the main model (IoU > 0.4) are left out, so nobody is counted twice.
    """
    own = [b.xyxy[0].tolist() for b in result.boxes
           if result.names[int(b.cls[0])] in config.PERSON_NAMES | {"waiter"}]
    out = []
    for b in helper_result.boxes:
        if helper_result.names[int(b.cls[0])] != "person" or float(b.conf[0]) < min_conf:
            continue
        box = b.xyxy[0].tolist()
        if all(_iou(box, o) <= 0.4 for o in own + out):
            out.append(box)
    return out


def draw_extra_people(frame, boxes):
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 160, 0), 2)
        cv2.putText(frame, "person (helper)", (int(x1), max(12, int(y1) - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 160, 0), 1)
    return frame


class MotionFilter:
    """Finds tracked people who are walking (moving), so they are not counted at a table.

    A track is moving if its centre moved more than MOVING_RATIO x its box height
    within the last MOVING_WINDOW_SECONDS.
    """

    def __init__(self, fps, window_s=config.MOVING_WINDOW_SECONDS, ratio=config.MOVING_RATIO):
        self.n = max(2, round(window_s * fps))
        self.ratio = ratio
        self.hist = {}

    def moving_ids(self, result):
        moving, seen = set(), set()
        if result.boxes.id is None:
            return moving
        for b, tid in zip(result.boxes, result.boxes.id.int().tolist()):
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            h = deque(self.hist.get(tid, []), maxlen=self.n)
            h.append(((x1 + x2) / 2, (y1 + y2) / 2, y2 - y1))
            self.hist[tid] = h
            seen.add(tid)
            (cx0, cy0, _), (cx1, cy1, hgt) = h[0], h[-1]
            if len(h) >= 2 and np.hypot(cx1 - cx0, cy1 - cy0) > self.ratio * max(hgt, 1):
                moving.add(tid)
        for tid in list(self.hist):
            if tid not in seen:
                del self.hist[tid]
        return moving


def is_occupancy_model(names):
    """True for the 2-class free/occupied table model."""
    values = set(names.values() if isinstance(names, dict) else names)
    return bool(values & config.OCCUPIED_TABLE_NAMES)


def count_in_zones(result, zones, extra_people_boxes=(), ignore_ids=()):
    """Count people and dishes per table zone for one YOLO result.

    People: a person belongs to the table zone that covers the biggest part of
    their box (at least PERSON_MIN_OVERLAP). This works for seated people whose
    feet are hidden under or in front of the table.
    Dishes: the zone that contains the dish's centre.
    Each detection goes to ONE zone only, so overlapping zones do not double count.
    """
    counts = {z: {"people": 0, "dishes": 0} for z in zones}
    centres = {z: poly.mean(axis=0) for z, poly in zones.items()}
    ids = result.boxes.id.int().tolist() if getattr(result.boxes, "id", None) is not None \
        else [None] * len(result.boxes)
    for box, tid in zip(result.boxes, ids):
        name = result.names[int(box.cls[0])]
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        if name in config.PERSON_NAMES:
            if tid is not None and tid in ignore_ids:
                continue                      # walking past, not sitting
            scores = {z: _overlap(poly, (x1, y1, x2, y2)) for z, poly in zones.items()}
            best = max(scores, key=scores.get, default=None)
            if best is not None and scores[best] >= config.PERSON_MIN_OVERLAP:
                counts[best]["people"] += 1
        elif name in config.OCCUPIED_TABLE_NAMES:
            # free/occupied table model: an "occupied table" box marks its zone as having people
            pt = ((x1 + x2) / 2, (y1 + y2) / 2)
            hits = [z for z, poly in zones.items() if inside(poly, pt)]
            if hits:
                z = min(hits, key=lambda z: np.hypot(*(centres[z] - pt)))
                counts[z]["people"] = max(counts[z]["people"], 1)
        elif name in config.DISH_NAMES:
            pt = ((x1 + x2) / 2, (y1 + y2) / 2)
            hits = [z for z, poly in zones.items() if inside(poly, pt)]
            if hits:
                z = min(hits, key=lambda z: np.hypot(*(centres[z] - pt)))
                counts[z]["dishes"] += 1
    for box in extra_people_boxes:
        scores = {z: _overlap(poly, box) for z, poly in zones.items()}
        best = max(scores, key=scores.get, default=None)
        if best is not None and scores[best] >= config.PERSON_MIN_OVERLAP:
            counts[best]["people"] += 1
    return counts


def classify(people, dishes):
    """Rule-based table state for ONE frame (or a single image).

    A single image has no history, so "dishes but nobody there" is reported as
    Needs cleaning here. For videos, TableState below decides it properly.
    """
    if people > 0 and dishes > 0:
        return "Eating"
    if people > 0:
        return "Occupied"
    if dishes > 0:
        return "Needs cleaning"
    return "Free"


class TableState:
    """Table state over time for one table in a video.

    1. Smoothing: majority vote of the per-frame result over SMOOTH_SECONDS,
       so one missed detection does not flip the state.
    2. Rules with memory: dishes with nobody there only mean "Needs cleaning"
       if people were Eating at this table since it was last Free. A table that
       is already set with plates/cups before guests arrive stays Free.
    3. Dwell time: a new state must last MIN_STATE_SECONDS before it is
       accepted; a Free table needs OCCUPIED_MIN_SECONDS of people before it
       becomes Occupied/Eating, so someone walking or stopping briefly by a
       table does not mark it Occupied.
    """

    def __init__(self, fps, smooth_s=config.SMOOTH_SECONDS, min_s=config.MIN_STATE_SECONDS,
                 occupied_s=config.OCCUPIED_MIN_SECONDS):
        self.buf = deque(maxlen=max(1, round(smooth_s * fps)))
        self.min_frames = max(1, round(min_s * fps))
        self.occ_frames = max(self.min_frames, round(occupied_s * fps))
        self.state = "Free"
        self.has_eaten = False
        self.candidate, self.cand_frames = None, 0

    def _target(self, observed):
        if observed == "Needs cleaning" and not self.has_eaten:
            return "Free"            # table set with dishes, nobody has eaten yet
        return observed

    def update(self, people, dishes):
        self.buf.append(classify(people, dishes))
        target = self._target(Counter(self.buf).most_common(1)[0][0])

        if target == self.state:
            self.candidate, self.cand_frames = None, 0
            return self.state
        if target != self.candidate:
            self.candidate, self.cand_frames = target, 0
        self.cand_frames += 1
        needed = self.occ_frames if self.state == "Free" and target in ("Occupied", "Eating") \
            else self.min_frames
        if self.cand_frames >= needed:
            self.state = target
            self.candidate, self.cand_frames = None, 0
            if target == "Eating":
                self.has_eaten = True
            elif target == "Free":
                self.has_eaten = False   # table cleared: start a new cycle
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
