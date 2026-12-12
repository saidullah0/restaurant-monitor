"""Tests for the table-state rules.  Run: python -m pytest tests  (or: python tests/test_states.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from core import TableState, count_in_zones  # noqa: E402

FPS = 10


def run(segments):
    """segments: list of (seconds, people, dishes). Returns state after each segment."""
    t = TableState(FPS, smooth_s=1.0, min_s=3.0)
    out = []
    for secs, people, dishes in segments:
        for _ in range(int(secs * FPS)):
            t.update(people, dishes)
        out.append(t.state)
    return out


def test_full_cycle():
    assert run([(5, 0, 0), (10, 2, 0), (10, 2, 3), (10, 0, 3), (10, 0, 0)]) == \
        ["Free", "Occupied", "Eating", "Needs cleaning", "Free"]


def test_set_table_is_not_dirty():
    # plates already on the table, nobody has eaten yet
    assert run([(10, 0, 4)]) == ["Free"]


def test_walk_past_is_ignored():
    # someone near the table for 1.5 s only
    assert run([(5, 0, 0), (1.5, 1, 0), (5, 0, 0)]) == ["Free", "Free", "Free"]


def test_short_detection_gap_is_ignored():
    # detector misses people for 0.3 s while eating
    assert run([(10, 2, 2), (0.3, 0, 2), (2, 2, 2)]) == ["Eating", "Eating", "Eating"]


def test_new_guests_after_cleaning():
    assert run([(10, 2, 2), (10, 0, 2), (10, 0, 0), (10, 0, 3)]) == \
        ["Eating", "Needs cleaning", "Free", "Free"]


class _Box:
    def __init__(self, cls, xyxy):
        self.cls = [cls]
        self.xyxy = [type("T", (), {"tolist": lambda s, v=xyxy: list(v)})()]


class _Result:
    names = {0: "people", 1: "plate of food", 2: "waiter"}

    def __init__(self, boxes):
        self.boxes = [_Box(c, b) for c, b in boxes]


def test_seated_person_counts_even_if_feet_are_outside():
    zones = {"T1": np.array([[100, 100], [200, 100], [200, 200], [100, 200]], dtype=np.int32)}
    # person box mostly over the table, feet (bottom) below the zone
    res = _Result([(0, (120, 120, 170, 300)), (1, (140, 140, 160, 160))])
    assert count_in_zones(res, zones)["T1"] == {"people": 1, "dishes": 1}


def test_person_goes_to_one_table_only_and_waiter_ignored():
    zones = {"T1": np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.int32),
             "T2": np.array([[80, 0], [200, 0], [200, 100], [80, 100]], dtype=np.int32)}
    res = _Result([(0, (110, 10, 150, 90)), (2, (10, 10, 50, 90))])
    c = count_in_zones(res, zones)
    assert c["T1"]["people"] == 0 and c["T2"]["people"] == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
