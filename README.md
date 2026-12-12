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

## Workflow
1. Put a clip in `data/videos/` (or an image in `data/images/`).
2. Define table zones once: `python define_zones.py data/videos/clip1.mp4`
3. Image: `python process_image.py data/images/frame1.jpg`
4. Video: `python process_video.py data/videos/clip1.mp4`
5. KPIs: `python kpis.py outputs/clip1_events.csv`
6. Results page: `streamlit run app.py`
7. Fine-tune: label data into `data/images/{train,val,test}` and `data/labels/{train,val,test}`,
   run `python check_dataset.py`, then `python train.py`,
   copy best weights to `weights/best.pt`, set `MODEL_PATH` in `config.py`.
8. Evaluate: `python evaluate.py states outputs/clip1_events.csv data/ground_truth.csv`
   and `python evaluate.py map weights/best.pt`

## Dataset
[Restaurant Tables v4](https://universe.roboflow.com/insper-erh3j/restaurant-tables-ymr9k)
from Roboflow (CC BY 4.0): 1,544 images at 640x640, 29 classes, YOLO format.

| Split | Images |
|---|---|
| train | 1,082 |
| val | 310 |
| test | 152 |

Labels are in `data/labels/`. Images are not stored in this repo: download the
dataset (YOLOv8 format) from the link above and put each split's images in
`data/images/train`, `data/images/val` and `data/images/test`
(Roboflow's `valid` folder goes in `val`). Then run `python check_dataset.py`.

Rare classes (fewer than 10 training boxes): basket of food, blue QR code, fork,
knife, pan of food, pepper, salt, soda can, vase with flower, wine glass.
Expect low accuracy on these.

## Files
| File | Purpose |
|---|---|
| config.py | Model path, thresholds, class names, colours |
| core.py | Zones, counting, state rules, smoothing, drawing |
| define_zones.py | Click table corners and save `zones.json` |
| process_image.py / process_video.py | Main pipelines |
| kpis.py | KPIs from the event log |
| evaluate.py | Accuracy, F1, mAP |
| check_dataset.py | Checks images/labels before training |
| train.py | Fine-tuning |
| app.py | Streamlit results page |

## Tips
- Draw each table zone large enough to include the seats, so people's feet fall inside it.
- Keep the test split untouched until the final evaluation.
- Privacy: no face recognition, anonymous track IDs only, use permitted footage only.
