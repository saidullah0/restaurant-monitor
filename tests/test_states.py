"""Tests for the table-state rules.  Run: python -m pytest tests  (or: python tests/test_states.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core import TableState  # noqa: E402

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


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
