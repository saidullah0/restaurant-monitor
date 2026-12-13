"""Fine-tune the detector on data/dataset.yaml (use a GPU: Colab or Kaggle).

Usage:
    python train.py                                   (YOLO26s, 640 px, 100 epochs)
    python train.py 30                                (quick run, 30 epochs)
    python train.py --model yolo26m.pt --imgsz 960    (bigger model, bigger images)
    python train.py --project /content/drive/MyDrive/table_watch_runs   (save checkpoints to Drive)
    python train.py --resume /content/drive/MyDrive/table_watch_runs/restaurant/weights/last.pt
    python train.py --model yolo26m.pt --device 0,1 --batch 32       (Kaggle with 2 x T4)

When it finishes, the best weights are copied to weights/best.pt.
Then set MODEL_PATH = "weights/best.pt" in config.py.
"""
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

import config


def load_model(names=None):
    for name in names or config.TRAIN_MODELS:
        try:
            print("Trying", name)
            return YOLO(name)
        except Exception as e:  # weights not available in this Ultralytics version
            print(f"  could not load {name}: {e}")
    sys.exit("No model could be loaded. Update ultralytics: pip install -U ultralytics")


def finish(model):
    best = Path(model.trainer.best)
    Path("weights").mkdir(exist_ok=True)
    shutil.copy(best, "weights/best.pt")
    print(f"\nCopied {best} -> weights/best.pt")
    print('Now set MODEL_PATH = "weights/best.pt" in config.py')


def resume(last):
    """Continue a stopped training run from its last.pt checkpoint (same settings, same epoch)."""
    model = YOLO(last)
    model.train(resume=True)
    finish(model)


def main(epochs=100, model_name=None, imgsz=640, batch=-1, project="runs", device=None):
    model = load_model([model_name] if model_name else None)
    model.train(
        data="data/dataset.yaml",
        epochs=epochs,
        patience=25,          # stop early if val mAP stops improving
        imgsz=imgsz,          # 960 helps small objects (cups, cutlery) but is ~2x slower
        batch=batch,          # -1 = pick the largest batch that fits the GPU (one GPU only)
        device=device,        # None = automatic; "0,1" = two GPUs (Kaggle T4 x2)
        cos_lr=True,
        close_mosaic=10,
        project=str(Path(project).resolve()),  # absolute (new Ultralytics adds runs/detect/ otherwise);
                                               # last.pt is written every epoch, so a stopped run can resume
        name="restaurant",
        exist_ok=True,
        plots=True,           # training curves, confusion matrix, PR curves for the report
    )
    finish(model)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("epochs", nargs="?", type=int, default=100)
    ap.add_argument("--model", default=None, help="e.g. yolo26s.pt, yolo26m.pt (default: config.TRAIN_MODELS)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=-1)
    ap.add_argument("--project", default="runs", help="folder for the run; use Google Drive on Colab")
    ap.add_argument("--resume", default=None, help="path to last.pt of a stopped run")
    ap.add_argument("--device", default=None, help='e.g. 0, or "0,1" for two GPUs (then set --batch 32)')
    a = ap.parse_args()
    if a.resume:
        resume(a.resume)
    else:
        main(a.epochs, a.model, a.imgsz, a.batch, a.project, a.device)
