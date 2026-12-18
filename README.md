# Intelligent Restaurant Monitoring System

Computer Vision Lab project. Offline prototype: detects people and tableware in
images/videos, tracks people (ByteTrack), estimates table states
(Free / Occupied / Eating / Needs cleaning), logs events and shows KPIs.

Team: Wajid Ayub (B23F0090AI136), Said Ullah (B23F0525AI137)

## Setup
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Web app (for the demo)
**Windows:** double-click **`Start Table Watch.bat`**. The first start installs everything
(5 to 15 minutes, only once), then the app opens in your browser. Keep the black window open.

Or from a terminal: `python -m streamlit run app.py`

**Online link:** deploy free on [Streamlit Community Cloud](https://share.streamlit.io):
sign in with GitHub, *Create app*, choose `saidullah0/restaurant-monitor`, branch `main`,
file `app.py`, *Deploy*. (`packages.txt` and the CPU PyTorch line in `requirements.txt` are there
for this.) Photos are quick online; videos are slow on the free CPU, so use the laptop for videos.
Opens **Table Watch** in your browser at http://localhost:8501:
- **Photo:** upload a photo (or try one from the test set). Each table gets an order ticket that
  shows its state, next to the original and annotated image and a count of objects found.
- **Video:** upload a clip and press **Check this clip**. Shows a live preview while it works, then
  the annotated video, KPI cards, a colour timeline of every table and downloads.
- **Saved results:** reopen clips you already checked, with no waiting.
- **How it works:** the pipeline and the rules, for the presentation.

**Demo video:** `data/videos/demo_restaurant_cctv.mp4` is a 3-minute time-lapse (22 real minutes, 12:39 to
13:01) rebuilt from the 1,080 Table Occupancy CCTV frames, with table zones in
`data/videos/demo_restaurant_cctv_zones.json` (made from the hand-labelled tables). The app uses
those zones automatically when this video is uploaded. These frames are also training data, so use
this video for the demo only; measure accuracy on a video the model has never seen.

Tables are found automatically from the detected tables. The trained model knows CCTV-style views
like the dataset; for very different photos (for example top-down shots of wooden tables) it can find
no tables (a domain gap). Then the app switches to the general `weights/yolo26s.pt` model for that
photo or clip (sidebar switch, on by default). If none are found, choose
*Whole picture is one table* in the sidebar. Before training, pick `yolo26n.pt` (general model);
after training, pick `weights/best.pt`. The font is bundled, so the app works offline.

## Workflow
1. **Train on Colab (GPU):** open
   [`notebooks/train_colab.ipynb`](https://colab.research.google.com/github/saidullah0/restaurant-monitor/blob/main/notebooks/train_colab.ipynb),
   set Runtime → T4 GPU, Run all. Download `results.zip`, put `best.pt` in `weights/`,
   and set `MODEL_PATH = "weights/best.pt"` in `config.py`.
2. Put a restaurant clip in `data/videos/`.
3. Define table zones once: `python define_zones.py data/videos/clip1.mp4`
4. Video: `python process_video.py data/videos/clip1.mp4`
   (image: `python process_image.py path/to/frame.jpg`; add `--auto` to find tables automatically)
5. KPIs: `python kpis.py outputs/clip1_events.csv`
6. Label the true states: `python label_ground_truth.py data/videos/clip1.mp4 5`
7. Evaluate:
   - Table states: `python evaluate.py states outputs/clip1_events.csv data/ground_truth.csv`
   - Detection: `python evaluate.py map weights/best.pt` (per-class table saved to `outputs/`)
8. Web app: `streamlit run app.py`

## Dataset
Three Roboflow Universe datasets (all CC BY 4.0), merged into 14 classes:

| Source | Images | What it adds | File prefix |
|---|---:|---|---|
| [Restaurant Tables v4](https://universe.roboflow.com/insper-erh3j/restaurant-tables-ymr9k) | 1,544 | CCTV café: people, waiters, tables, food and tableware (29 classes merged into 14) | none |
| [Table Occupancy v1](https://universe.roboflow.com/abhirams-workspace-ati4y/table-occupancy-qomhy/dataset/1) | 1,836 | A second restaurant and camera angle: people and tables | `occ_` |
| [Dining Tables v2](https://universe.roboflow.com/jade-arwen/dining-tables/dataset/2) | 182 | Many table shapes and settings | `din_` |

| Split | Images | People | Waiter | Table | Plate of food | Bowl of food |
|---|---:|---:|---:|---:|---:|---:|
| train | 2,720 | 18,582 | 691 | 19,603 | 766 | 735 |
| val | 556 | 3,250 | 204 | 3,355 | 224 | 148 |
| test | 286 | 1,700 | 106 | 1,657 | 112 | 102 |

How the extra datasets were added (`merge_datasets.py`, `fill_missing_labels.py`):
- Class names mapped to ours (Person → people, Table / Dining-Tables → table); polygon labels converted to boxes.
- Classes a source does not annotate were pseudo-labelled with the trained model and the general
  YOLO26s at confidence ≥ 0.5, so they are not learned as background: Dining Tables got 14 people,
  29 bowls, 38 glasses, 16 cups, 5 bottles and 1 plate. In Table Occupancy the models found only
  4 plates of food and no waiters; its tables are mostly set with empty plates, which correctly stay
  unlabelled.
- Original labels were never removed. Remaining gap: Table Occupancy labels staff as "Person", and
  glasses/cutlery on its set tables are unlabelled.

The 29 original Restaurant Tables classes were merged into 14 with `remap_classes.py`, because ten
classes had fewer than 10 training boxes:
fork/knife/spoon/chopstick → cutlery; beer mug/wine glass → glass;
soda can/jug → bottle; basket/pan/tray of food → plate of food;
blue QR code → QR code; bag with straw → bag; salt, pepper and vase removed (24 boxes).

Check everything with `python check_dataset.py`.

## Results

### Model v1 (YOLO26s, 640 px, Restaurant Tables only) on its own test split
| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| waiter | 0.902 | 0.962 | 0.985 | 0.842 |
| table | 0.969 | 0.976 | 0.981 | 0.889 |
| people | 0.938 | 0.951 | 0.967 | 0.767 |
| QR code | 0.949 | 0.880 | 0.916 | 0.618 |
| bowl of food | 0.882 | 0.781 | 0.839 | 0.487 |
| bag | 0.836 | 0.775 | 0.814 | 0.484 |
| plate of food | 0.828 | 0.782 | 0.805 | 0.506 |
| glass | 0.778 | 0.742 | 0.769 | 0.421 |
| mobile | 0.675 | 0.622 | 0.667 | 0.311 |
| bottle | 0.711 | 0.530 | 0.597 | 0.282 |
| cup | 0.685 | 0.316 | 0.550 | 0.229 |
| menu | 0.618 | 0.600 | 0.530 | 0.473 |
| napkin | 1.000 | 0.000 | 0.119 | 0.060 |
| cutlery | 0.221 | 0.068 | 0.042 | 0.011 |

- All 14 classes: mean mAP50 0.684, mAP50-95 0.456.
- Classes the table-state rules depend on (people, waiter, table, plate of food, bowl of food):
  mean mAP50 0.915, above the 0.80 target.
- Cutlery and napkin are small and rare (29 and 5 test boxes); more data and a larger input size would help.

Trained weights: `weights/v1_yolo26s_640.pt` (also the current `weights/best.pt`).
Per-class table: `results/test_map_per_class.csv`.

### Domain gap: model v1 on the new test subsets
| Test subset | Images | People mAP50 | Table mAP50 |
|---|---:|---:|---:|
| Original café | 152 | 0.967 | 0.981 |
| New restaurant (Table Occupancy) | 108 | 0.248 | 0.007 |
| Home dining tables | 26 | 0.653 | 0.042 |

Model v1 is excellent on the camera it was trained on and nearly blind to tables elsewhere, which
is why the two extra datasets were added. Compare a retrained model with
`python evaluate.py compare weights/v1_yolo26s_640.pt weights/best.pt` (`results/baseline_v1_by_subset.csv`).

## Training recipe v3 (augmentation, balancing, tuning, more data)
Everything is switched on from the **Settings** cell of `notebooks/train_colab.ipynb` or `notebooks/train_kaggle.ipynb`.

| Part | What it does | File |
|---|---|---|
| CCTV augmentation | Brightness ±50%, small rotation/perspective/shear, scale 0.4 to 1.6, mixup 0.1, mosaic off for the last 15 epochs; camera effects with Albumentations: blur, motion blur, sensor noise, JPEG quality 35 to 90, contrast, gamma, CLAHE, greyscale | `recipes.py` |
| Rare-class oversampling | Training images with rare classes are shown up to 4 times per epoch (repeat = ceil(√(1500 / boxes)), max 4); validation and test are untouched | `recipes.py` |
| More data from COCO | About 1,000 COCO 2017 photos with a dining table and people, ranked by tableware; adds thousands of cups, glasses, bottles and cutlery; plates of food and waiters pseudo-labelled | `add_coco_subset.py` |
| Hyperparameter tuning | Optional genetic search (20 trials × 15 epochs, 30% of data, YOLO26n) starting from the CCTV recipe; best settings reused for the real training | `train.py --tune` |

```bash
python add_coco_subset.py 1000                     # needs internet (Colab/Kaggle)
python train.py 15 --tune --iterations 20          # optional, writes runs/tune/best_hyperparameters.yaml
python train.py 50 --model yolo26m.pt --recipe v3 [--hyp runs/tune/best_hyperparameters.yaml]
python evaluate.py compare weights/v1_yolo26s_640.pt weights/best.pt
```

Roboflow datasets can be downloaded by code in the notebooks (`download_roboflow.py`, needs a
Roboflow API key stored as the notebook secret `ROBOFLOW_API_KEY`). Default list
(`ROBOFLOW` in Settings), or download them by hand as YOLOv8 and use `merge_datasets.py`:
- [Ramada](https://universe.roboflow.com/akash-tt3fk/ramada-bytez): waiters and food in restaurant surveillance footage.
- [Restaurant Objects](https://universe.roboflow.com/datalytica-tech/restaurant-objects): 1,838 images of bottles, cups and plates (CC BY 4.0).
- [SENUS](https://universe.roboflow.com/b-harald/senus): customers, staff and dirty tables.
- [CCTV](https://universe.roboflow.com/workshop-nffeh/cctv-r97z7): 2,144 CCTV images of customers.

## Adding more data
```bash
python merge_datasets.py path/to/roboflow_export cafe2            # dry run: shows class mapping
python merge_datasets.py path/to/roboflow_export cafe2 --apply    # copy into data/
python fill_missing_labels.py cafe2 "table,plate of food"         # only classes it did not label
python check_dataset.py
```
Then retrain in Colab (choose `MODEL` and `IMGSZ` in the Settings cell).

## Table-state rules (`core.TableState`)
Per frame, each table zone counts **people** (the zone that covers the biggest part of the
person's box, at least 25%, so seated people whose feet are hidden still count) and
**dishes** (plate/bowl of food, cup, glass, bottle, cutlery). Waiters are not
counted, so a waiter serving an empty table does not make it Occupied.

| People | Dishes | State |
|---|---|---|
| yes | no | Occupied |
| yes | yes | Eating |
| no | yes | Needs cleaning, **only if the table was Eating before**; otherwise Free (table already set) |
| no | no | Free |

On top of that:
- **Smoothing:** majority vote over `SMOOTH_SECONDS` (1 s) so a missed detection does not flip the state.
- **Dwell time:** a new state must last `MIN_STATE_SECONDS` (3 s), so someone walking past is ignored.

Tests: `python tests/test_states.py`

## Files
| File | Purpose |
|---|---|
| config.py | Model paths, thresholds, class names, colours |
| core.py | Zones, counting, table-state rules, drawing |
| define_zones.py | Click table corners and save `zones.json` |
| process_image.py / process_video.py | Main pipelines |
| kpis.py | KPIs from the event log |
| label_ground_truth.py | Hand-label true table states for evaluation |
| evaluate.py | Table-state accuracy/F1, detection mAP per class |
| check_dataset.py | Checks images/labels before training |
| remap_classes.py | Merges the 29 Roboflow classes into 14 |
| recipes.py | Training recipe v3: CCTV augmentation and rare-class oversampling |
| add_coco_subset.py | Adds restaurant-like COCO 2017 photos (run in Colab/Kaggle) |
| download_roboflow.py | Downloads Roboflow Universe datasets by code, merges them and fills missing labels |
| merge_datasets.py | Adds another YOLO/Roboflow dataset, mapping its class names to ours |
| fill_missing_labels.py | Pseudo-labels classes an added dataset did not annotate |
| train.py | Fine-tuning (YOLO26s, falls back to YOLO11s/YOLOv8s) |
| notebooks/train_colab.ipynb | One-click training on Colab (saves to Google Drive, can resume) |
| notebooks/train_kaggle.ipynb | Training on Kaggle (GPU T4 x2 or P100, runs in the background) |
| weights/best.pt | Trained detector (YOLO26s, 14 classes) |
| weights/yolo26s.pt | General pretrained YOLO26s (COCO), backup for unfamiliar photos |
| app.py | Web app (Table Watch): photo, video, saved results |
| Start Table Watch.bat | Double-click to install (first time) and open the web app on Windows |
| packages.txt | System packages for Streamlit Community Cloud |
| assets/ | Bundled Archivo font (SIL Open Font License) |
| .streamlit/config.toml | App theme and 500 MB upload limit |

## Limitations
- The training photos come from Roboflow, not from our camera; accuracy can drop on footage with a different angle or lighting.
- Rules are hand-written; unusual cases can still be misread (e.g. a guest who only orders a drink and leaves the cup: the table is Eating, then Needs cleaning, which is correct, but a table where dishes are delivered after guests leave stays Free).
- Small, rare objects (menu, napkin, cutlery) are harder to detect than people and tables.
- Domain gap: the detector was trained on one style of CCTV image; other camera angles and table
  types need the general backup model or more training data from that setting.

## Tips
- Draw each table zone large enough to include the seats, so people's feet fall inside it.
- Keep the test split untouched until the final evaluation.
- Privacy: no face recognition, anonymous track IDs only, use permitted footage only.
