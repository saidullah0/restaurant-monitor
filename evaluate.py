"""Evaluation helpers.

1) Table-state accuracy against hand-labelled ground truth:
    python evaluate.py states outputs/clip1_events.csv data/ground_truth.csv
   ground_truth.csv columns: time_s,table,state

2) Detection mAP on your test split (needs data/dataset.yaml):
    python evaluate.py map weights/best.pt
    python evaluate.py map weights/occupancy.pt data_occupancy/dataset.yaml
    python evaluate.py compare weights/old.pt weights/best.pt   (per test subset, old vs new)

   Test subsets (by file-name prefix): original = Restaurant Tables v4,
   occ = Table Occupancy v1, din = Dining Tables v2, coco = COCO restaurant subset.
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


SUBSETS = {"original": None, "occ": "occ_", "din": "din_", "coco": "coco_",
           "senus": "senus_", "ramada": "ramada_", "cctv": "cctv_"}
OTHER_PREFIXES = tuple(v for v in SUBSETS.values() if v)


def subset_yaml(subset, data="data/dataset.yaml"):
    """Write a temporary dataset yaml whose test split is only one subset of test images."""
    import yaml
    cfg = yaml.safe_load(Path(data).read_text())
    root = Path(cfg["path"]).resolve()
    imgs = sorted((root / cfg["test"]).iterdir())
    pre = SUBSETS[subset]
    keep = [str(p) for p in imgs if p.name != ".gitkeep" and (
        p.name.startswith(pre) if pre else not p.name.startswith(OTHER_PREFIXES))]
    Path("outputs").mkdir(exist_ok=True)
    lst = Path("outputs") / f"test_{subset}.txt"
    lst.write_text("\n".join(keep) + "\n")
    out = Path("outputs") / f"dataset_test_{subset}.yaml"
    cfg.update(path=str(root), test=str(lst.resolve()))
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return str(out), len(keep)


def compare(old, new):
    """mAP50 per test subset for two models, plus the classes the table rules use."""
    from ultralytics import YOLO
    core = ["people", "waiter", "table", "plate of food", "bowl of food"]
    rows = []
    for subset in SUBSETS:
        data, n = subset_yaml(subset)
        if n == 0:
            continue
        for label, w in (("old", old), ("new", new)):
            m = YOLO(w).val(data=data, split="test", plots=False, verbose=False)
            per = {m.names[int(c)]: m.box.class_result(i)[2] for i, c in enumerate(m.box.ap_class_index)}
            core_vals = [per[c] for c in core if c in per]
            rows.append(dict(subset=subset, images=n, model=label, mAP50=round(m.box.map50, 3),
                             core_mAP50=round(sum(core_vals) / len(core_vals), 3) if core_vals else None,
                             people=round(per.get("people", float("nan")), 3),
                             table=round(per.get("table", float("nan")), 3)))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    df.to_csv("outputs/compare_models.csv", index=False)
    print("\nSaved outputs/compare_models.csv")


def eval_map(weights, data="data/dataset.yaml"):
    from ultralytics import YOLO
    tag = "" if data == "data/dataset.yaml" else "_" + Path(data).parent.name.replace("data_", "")
    m = YOLO(weights).val(data=data, split="test", plots=True, project=str(Path("runs").resolve()),
                          name=f"test_eval{tag}",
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
    table.to_csv(f"outputs/test_map_per_class{tag}.csv", index=False)
    print(f"\nSaved outputs/test_map_per_class{tag}.csv and plots in runs/test_eval{tag}/")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    if sys.argv[1] == "states":
        eval_states(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "map":
        eval_map(sys.argv[2], *(sys.argv[3:4]))
    elif sys.argv[1] == "compare":
        compare(sys.argv[2], sys.argv[3])
