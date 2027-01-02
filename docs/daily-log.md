# Daily health log

One short automated entry per day: tests, dataset counts, model weights and recent changes.

## 2026-12-20
- Tests: 11 passed
- Dataset: train 2720, val 556, test 286 images; check_dataset: OK
- Model: weights/best.pt 42.0 MB
- Changes in the last 24 h:
  - Notebooks: settings cell prints what was chosen
  - README: occupancy label clean-up
  - Cleaner free/occupied labels: fix the small wall tables in Table Occupancy, add 188 tables checked by eye
  - Add trained free/occupied table model (occupancy.pt) and its results
  - Free/occupied table model: clean dataset builder from human labels, train/evaluate options, notebook TASK setting, app support, test
  - Do not count people standing beside a table: 50% zone overlap, walking filter, 6 s before Occupied; safer confidence slider and whole-picture warning; tests
  - Install model v3 (YOLO26m, 7 data sources): results, v1 vs v3 comparison, training charts; optional people helper model in app
  - fill_missing_labels: do not add a dish pseudo-label on top of an existing dish of another class
  - Kaggle notebook: skip Roboflow datasets instead of failing when the API key secret is missing

## 2026-12-21
- Tests: 11 passed
- Dataset: train 2720, val 556, test 286 images; check_dataset: OK
- Model: weights/best.pt 42.0 MB
- Changes in the last 24 h:
  - New app design: green service band, brass ticket rail with counts per state, framed photos, pill tabs; instant demo clip in the Video tab
  - Occupancy model v2 trained on cleaned labels: occupied mAP50 0.897 -> 0.941, matches v3 on the demo video; merge duplicate demo zone T5

## 2026-12-22
- Tests: 11 passed
- Dataset: train 2720, val 556, test 286 images; check_dataset: OK
- Model: weights/best.pt 42.0 MB
- Changes in the last 24 h: none

## 2026-12-23
- Tests: 11 passed
- Dataset: train 2720, val 556, test 286 images; check_dataset: OK
- Model: weights/best.pt 42.0 MB
- Changes in the last 24 h: none

## 2026-12-24
- Tests: 11 passed
- Dataset: train 2720, val 556, test 286 images; check_dataset: OK
- Model: weights/best.pt 42.0 MB
- Changes in the last 24 h: none

## 2026-12-25
- Tests: 11 passed
- Dataset: train 2720, val 556, test 286 images; check_dataset: OK
- Model: weights/best.pt 42.0 MB
- Changes in the last 24 h: none

## 2026-12-26
- Tests: 11 passed
- Dataset: train 2720, val 556, test 286 images; check_dataset: OK
- Model: weights/best.pt 42.0 MB
- Changes in the last 24 h: none

## 2026-12-27
- Tests: 11 passed
- Dataset: train 2720, val 556, test 286 images; check_dataset: OK
- Model: weights/best.pt 42.0 MB
- Changes in the last 24 h: none

## 2026-12-28
- Tests: 11 passed
- Dataset: train 2720, val 556, test 286 images; check_dataset: OK
- Model: weights/best.pt 42.0 MB
- Changes in the last 24 h: none

## 2026-12-29
- Tests: 11 passed
- Dataset: train 2720, val 556, test 286 images; check_dataset: OK
- Model: weights/best.pt 42.0 MB
- Changes in the last 24 h: none

## 2026-12-30
- Tests: 11 passed
- Dataset: train 2720, val 556, test 286 images; check_dataset: OK
- Model: weights/best.pt 42.0 MB
- Changes in the last 24 h: none

## 2026-12-31
- Tests: 11 passed
- Dataset: train 2720, val 556, test 286 images; check_dataset: OK
- Model: weights/best.pt 42.0 MB
- Changes in the last 24 h: none

## 2027-01-01
- Tests: 11 passed
- Dataset: train 2720, val 556, test 286 images; check_dataset: OK
- Model: weights/best.pt 42.0 MB
- Changes in the last 24 h: none

## 2027-01-02
- Tests: 11 passed
- Dataset: train 2720, val 556, test 286 images; check_dataset: OK
- Model: weights/best.pt 42.0 MB
- Changes in the last 24 h: none
