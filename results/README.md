# Results

| File | What it is | Use in the report |
|---|---|---|
| `test_map_per_class.csv` | Model v1 (YOLO26s, 640 px) on the original test split: precision, recall, mAP50 and mAP50-95 per class | Detection results table |
| `v3_test_map_per_class.csv` | Model v3 (current) on the whole test set: per-class precision, recall, mAP | Main detection results table |
| `v3_vs_v1_by_subset.csv` | v1 and v3 on each test subset (original, occ, din, coco, senus, ramada, cctv) | Domain gap fixed: before/after |
| `v3_training/` | v3 training log (`results.csv`), curves, PR/F1 curves, normalized confusion matrix, settings | Training charts |
| `baseline_v1_by_subset.csv` | Model v1 on each test subset (original café, new restaurant, home dining tables): people and table mAP50 | Domain gap: why more data was added |

New models are compared with v1 by:

```bash
python evaluate.py compare weights/v1_yolo26s_640.pt weights/best.pt
```

which writes `outputs/compare_models.csv` (one row per test subset and model).
