"""Compute KPIs from an events CSV.

Usage: python kpis.py outputs/clip1_events.csv
"""
import sys

import pandas as pd


def compute(events: pd.DataFrame):
    rows = []
    for table, g in events.sort_values("time_s").groupby("table"):
        g = g.reset_index(drop=True)
        g["duration"] = g["time_s"].shift(-1) - g["time_s"]
        g = g.iloc[:-1]                       # last row (END) has no duration
        per_state = g.groupby("state")["duration"].sum()
        total = per_state.sum() or 1
        busy = per_state.get("Occupied", 0) + per_state.get("Eating", 0)
        clean_segments = g[g["state"] == "Needs cleaning"]["duration"]
        rows.append({
            "table": table,
            "free_s": per_state.get("Free", 0),
            "occupied_s": per_state.get("Occupied", 0),
            "eating_s": per_state.get("Eating", 0),
            "needs_cleaning_s": per_state.get("Needs cleaning", 0),
            "utilisation_%": round(100 * busy / total, 1),
            "avg_cleaning_wait_s": round(clean_segments.mean(), 1) if len(clean_segments) else 0,
            "state_changes": int((events[events.table == table].event == "STATE_CHANGE").sum()),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    print(compute(pd.read_csv(sys.argv[1])).to_string(index=False))
