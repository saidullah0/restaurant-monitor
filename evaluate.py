"""Evaluation helpers.

1) Table-state accuracy against hand-labelled ground truth:
    python evaluate.py states outputs/clip1_events.csv data/ground_truth.csv
   ground_truth.csv columns: time_s,table,state

2) Detection mAP on your test split (needs data/dataset.yaml):
    python evaluate.py map weights/best.pt
"""
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def predicted_state(events, table, t):
    e = events[(events.table == table) & (events.time_s <= t)]
    return e.sort_values("time_s").iloc[-1]["state"] if len(e) else "Free"


def eval_states(events_csv, gt_csv):
    ev, gt = pd.read_csv(events_csv), pd.read_csv(gt_csv)
    y_true = gt["state"].tolist()
    y_pred = [predicted_state(ev, r.table, r.time_s) for r in gt.itertuples()]
    print("Table-state accuracy:", round(accuracy_score(y_true, y_pred), 3), "(target >= 0.90)")
    print(classification_report(y_true, y_pred, zero_division=0))
    labels = ["Free", "Occupied", "Eating", "Needs cleaning"]
    print("Confusion matrix (rows = true, cols = predicted):", labels)
    print(confusion_matrix(y_true, y_pred, labels=labels))


def eval_map(weights, data="data/dataset.yaml"):
    from ultralytics import YOLO
    m = YOLO(weights).val(data=data, split="test", plots=True, project=str(Path("runs").resolve()), name="test_eval",
                          exist_ok=True)
    print("\nmAP50:", round(m.box.map50, 3), "(target >= 0.80)")
    print("mAP50-95:", round(m.box.map, 3))

    rows = []
    for i, c in enumerate(m.box.ap_class_index):
        p, r, ap50, ap = m.box.class_result(i)
        rows.append(dict(cls=m.names[int(c)], precision=round(p, 3), recall=round(r, 3),
                         mAP50=round(ap50, 3), mAP50_95=round(ap, 3)))
    table = pd.DataFrame(rows).sort_values("mAP50", ascending=False)
    print("\nPer-class results (test split):")
    print(table.to_string(index=False))
    Path("outputs").mkdir(exist_ok=True)
    table.to_csv("outputs/test_map_per_class.csv", index=False)
    print("\nSaved outputs/test_map_per_class.csv and plots in runs/test_eval/")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    if sys.argv[1] == "states":
        eval_states(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "map":
        eval_map(sys.argv[2])
