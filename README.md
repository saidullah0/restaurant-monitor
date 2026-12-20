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

### Model v3 (current, `weights/best.pt`)
YOLO26m, 640 px, 50 epochs on Kaggle (2 × T4), training recipe v3 (CCTV augmentation + rare-class
oversampling), 7,878 training images from 7 sources: Restaurant Tables, Table Occupancy, Dining Tables,
SENUS, Ramada, CCTV (Roboflow) and a COCO restaurant subset. Validation mAP50 rose steadily from 0.47 to
0.73 (best epoch 49), so the model kept learning rather than memorising.

**v1 vs v3 on each test subset** (`results/v3_vs_v1_by_subset.csv`; core = people, waiter, table, plate, bowl)

| Test subset | Images | People v1 → v3 | Table v1 → v3 | Core mAP50 v1 → v3 |
|---|---:|---|---|---|
| Original café | 152 | 0.967 → 0.977 | 0.981 → 0.983 | 0.915 → 0.923 |
| New restaurant (Table Occupancy) | 108 | 0.248 → **0.946** | 0.007 → **0.979** | 0.418 → 0.642 |
| Home dining tables | 26 | 0.653 → 0.976 | 0.042 → 0.592 | 0.337 → 0.868 |
| COCO restaurant photos | 50 | 0.232 → 0.730 | 0.068 → 0.757 | 0.285 → 0.678 |
| SENUS | 267 | 0.001 → 0.865 | 0.010 → 0.907 | 0.329 → 0.726 |
| Ramada | 20 | 0.930 → 0.965 | 0.284 → 0.903 | 0.435 → 0.922 |
| CCTV | 38 | 0.500 → 0.899 | see note | 0.833 → 0.378 |

v3 keeps v1's accuracy on the original café and fixes the domain gap everywhere else.
Note on CCTV: that dataset labels only customers; its few "table" labels were pseudo-labels made by
v1 itself, so v1 scoring 1.0 and v3 0.0 on CCTV tables (and the CCTV mAP50) says nothing about real
accuracy. Its people score (0.50 → 0.90) is the meaningful number.

**v3 per class, whole test set (all 7 sources)** (`results/v3_test_map_per_class.csv`)

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| table | 0.926 | 0.928 | 0.958 | 0.786 |
| people | 0.870 | 0.921 | 0.920 | 0.590 |
| QR code | 0.956 | 0.849 | 0.916 | 0.616 |
| waiter | 0.840 | 0.861 | 0.872 | 0.596 |
| plate of food | 0.910 | 0.770 | 0.827 | 0.600 |
| bowl of food | 0.753 | 0.762 | 0.792 | 0.607 |
| glass | 0.783 | 0.673 | 0.733 | 0.472 |
| bag | 0.796 | 0.649 | 0.702 | 0.461 |
| menu | 0.691 | 0.673 | 0.693 | 0.586 |
| bottle | 0.822 | 0.556 | 0.639 | 0.420 |
| cup | 0.646 | 0.567 | 0.596 | 0.394 |
| mobile | 0.808 | 0.480 | 0.586 | 0.287 |
| cutlery | 0.559 | 0.266 | 0.317 | 0.164 |
| napkin | 0.000 | 0.000 | 0.176 | 0.068 |

Mean over 14 classes: mAP50 0.695; core classes: 0.874. Compared with v1, the weak classes improved
(cutlery 0.04 → 0.32, menu 0.53 → 0.69) on a much harder, more varied test set. Napkin stays weak
(very few examples). Training curves and confusion matrix: `results/v3_training/`.

Known limit: people seen from straight above (no such views in training) can be missed. The app's
"Double-check people with the general model" switch adds people that the general YOLO26s finds.

### Model v1 (first model, `weights/v1_yolo26s_640.pt`)
YOLO26s, 640 px, 100 epochs on Colab, Restaurant Tables only. Own test split: mAP50 0.684 (all 14
classes), 0.915 on core classes (`results/test_map_per_class.csv`). On other restaurants it nearly fails
(tables 0.007 on Table Occupancy), which motivated the extra data (`results/baseline_v1_by_subset.csv`).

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

## Free / occupied table model (optional, 2 classes)
A simpler model that only detects **free table** and **occupied table**, trained on a clean dataset
built automatically from the human labels:

```bash
python make_occupancy_dataset.py            # writes data_occupancy/ (free / occupied tables)
python train.py 50 --model yolo26m.pt --recipe v3 --data data_occupancy/dataset.yaml \
    --name occupancy --out weights/occupancy.pt
python evaluate.py map weights/occupancy.pt data_occupancy/dataset.yaml
```
Or in the notebooks: `TASK = 'occupancy'` in Settings.

How the dataset is made (`make_occupancy_dataset.py`):
- every labelled table becomes "occupied table" if a customer ("people", not "waiter") has at least
  50% of their box inside the table's zone, otherwise "free table" (same rule as the app);
- only sources where people and tables were both labelled by humans: Restaurant Tables, Table
  Occupancy, SENUS and COCO (Dining Tables, Ramada and CCTV are left out: parts of their labels were
  made by a model);
- Roboflow's augmented copies of the same frame (blurred versions) are reduced to the sharpest one;
  images with no table are skipped.

Label clean-up (20 Dec 2026, after the first training):
- the two tables against the right wall in the Table Occupancy camera were labelled very small,
  so customers sitting there did not count and the table became "free" (about 400 tables). They
  now get a minimum size before the people check;
- 458 tables where the label, the first model and a people detector disagreed were checked by
  eye; 188 corrections are in `data/occupancy_corrections.csv` and are applied automatically.
Result: 2,155 occupied tables in train (was 1,759). Retrain with `TASK = 'occupancy'`.

Limits of automatic labels: a customer standing beside a table, or staff labelled as plain "people"
(Table Occupancy has no waiter class), can make a table "occupied". Check the test split by eye
(for example in Roboflow) before trusting its accuracy.

### Results (YOLO26m, 640 px, 50 epochs on Kaggle)
| | first training (raw labels) | after label clean-up |
|---|---|---|
| validation mAP50 | 0.937 | **0.957** (best epoch 41) |
| test: free table mAP50 | 0.964 | **0.967** |
| test: occupied table mAP50 | 0.897 | **0.941** |
| test: occupied precision / recall | 0.856 / 0.817 | **0.909 / 0.873** |

On the demo CCTV video (stride 3) the cleaned model now gives the same table states as v3 + rules:
T4, T6 and T9 become Occupied when customers sit down, and the standing man's table T7 stays Free
(the first model had called T6/T9 free). The demo zones had two overlapping zones for one table
(T4 and T5); T5 was removed.

Test labels come from the same automatic rule (plus the hand corrections), so the test score is
still a little optimistic. v3 + rules stays the default because it also shows dishes and the
Eating / Needs cleaning states; the occupancy model is a simpler, equally good choice for
free / occupied only.

Files: `results/occupancy_training/`, `results/occupancy_test_map_per_class.csv`
(first training: `results/occupancy_v1_test_map_per_class.csv`).

In the app, pick `weights/occupancy.pt` in the sidebar: each table's ticket then comes straight from
the model, and in videos the same 6-second rule keeps it steady.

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
person's box, at least 50%: seated people are 70 to 100% inside, someone standing beside a table
about 20 to 30%; in videos, tracked people who are walking are ignored) and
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
- **Dwell time:** a new state must last `MIN_STATE_SECONDS` (3 s); a Free table needs people for
  `OCCUPIED_MIN_SECONDS` (6 s) before it becomes Occupied, so stopping briefly by a table is ignored.
- **Walking filter:** a tracked person whose centre moves more than half their height within 2 s is
  walking, not sitting, and is not counted (`MotionFilter`).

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
| make_occupancy_dataset.py | Builds the clean free/occupied table dataset (data_occupancy/) |
| merge_datasets.py | Adds another YOLO/Roboflow dataset, mapping its class names to ours |
| fill_missing_labels.py | Pseudo-labels classes an added dataset did not annotate |
| train.py | Fine-tuning (YOLO26s, falls back to YOLO11s/YOLOv8s) |
| notebooks/train_colab.ipynb | One-click training on Colab (saves to Google Drive, can resume) |
| notebooks/train_kaggle.ipynb | Training on Kaggle (GPU T4 x2 or P100, runs in the background) |
| weights/best.pt | Current detector, model v3 (YOLO26m, 14 classes) |
| weights/v1_yolo26s_640.pt | First model v1, kept for comparison |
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
