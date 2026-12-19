"""Tests for the table-state rules.  Run: python -m pytest tests  (or: python tests/test_states.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from core import TableState, count_in_zones  # noqa: E402

FPS = 10


def run(segments):
    """segments: list of (seconds, people, dishes). Returns state after each segment."""
    t = TableState(FPS, smooth_s=1.0, min_s=3.0, occupied_s=6.0)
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
    res = _Result([(0, (120, 120, 170, 240)), (1, (140, 140, 160, 160))])   # 67% inside the zone
    assert count_in_zones(res, zones)["T1"] == {"people": 1, "dishes": 1}


def test_person_standing_beside_table_is_not_counted():
    zones = {"T1": np.array([[100, 100], [200, 100], [200, 200], [100, 200]], dtype=np.int32)}
    res = _Result([(0, (180, 60, 230, 260))])    # only about 20% of the box is inside the zone
    assert count_in_zones(res, zones)["T1"]["people"] == 0


def test_standing_briefly_is_not_occupied():
    # someone stops at a free table for 4 s (less than OCCUPIED_MIN_SECONDS)
    assert run([(5, 0, 0), (4, 1, 0), (5, 0, 0)]) == ["Free", "Free", "Free"]


def test_moving_person_is_ignored():
    from core import MotionFilter

    class _Boxes(list):
        def __init__(self, items, ids):
            super().__init__(items)
            self.id = type("I", (), {"int": lambda s: type("L", (), {"tolist": lambda s2: ids})()})()

    mf = MotionFilter(FPS, window_s=2.0, ratio=0.5)
    sitting = walking = None
    for k in range(20):
        r = _Result([(0, (100, 100, 140, 200)), (0, (10 + 15 * k, 100, 50 + 15 * k, 200))])
        r.boxes = _Boxes(r.boxes, [1, 2])
        moving = mf.moving_ids(r)
        sitting, walking = 1 in moving, 2 in moving
    assert not sitting and walking


def test_person_goes_to_one_table_only_and_waiter_ignored():
    zones = {"T1": np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.int32),
             "T2": np.array([[80, 0], [200, 0], [200, 100], [80, 100]], dtype=np.int32)}
    res = _Result([(0, (110, 10, 150, 90)), (2, (10, 10, 50, 90))])
    c = count_in_zones(res, zones)
    assert c["T1"]["people"] == 0 and c["T2"]["people"] == 1


def test_occupancy_model_tables():
    from core import is_occupancy_model

    class _R(_Result):
        names = {0: "free table", 1: "occupied table"}

    zones = {"T1": np.array([[0, 0], [100, 0], [100, 100], [0, 100]], dtype=np.int32),
             "T2": np.array([[200, 0], [300, 0], [300, 100], [200, 100]], dtype=np.int32)}
    r = _R([(0, (10, 10, 90, 90)), (1, (210, 10, 290, 90))])
    c = count_in_zones(r, zones)
    assert is_occupancy_model(_R.names) and c["T1"]["people"] == 0 and c["T2"]["people"] == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
