"""Fine-tune the detector on data/dataset.yaml (use a GPU: Colab or Kaggle).

Usage:
    python train.py                 (100 epochs)
    python train.py 30              (quick run, 30 epochs)

When it finishes, the best weights are copied to weights/best.pt.
Then set MODEL_PATH = "weights/best.pt" in config.py.
"""
import shutil
import sys
from pathlib import Path

from ultralytics import YOLO

import config


def load_model():
    for name in config.TRAIN_MODELS:
        try:
            print("Trying", name)
            return YOLO(name)
        except Exception as e:  # weights not available in this Ultralytics version
            print(f"  could not load {name}: {e}")
    sys.exit("No model could be loaded. Update ultralytics: pip install -U ultralytics")


def main(epochs=100):
    model = load_model()
    model.train(
        data="data/dataset.yaml",
        epochs=epochs,
        patience=25,          # stop early if val mAP stops improving
        imgsz=640,
        batch=16,
        cos_lr=True,
        close_mosaic=10,
        project=str(Path("runs").resolve()),   # absolute: new Ultralytics adds runs/detect/ otherwise
        name="restaurant",
        exist_ok=True,
        plots=True,           # training curves, confusion matrix, PR curves for the report
    )
    best = Path(model.trainer.best)
    Path("weights").mkdir(exist_ok=True)
    shutil.copy(best, "weights/best.pt")
    print(f"\nCopied {best} -> weights/best.pt")
    print('Now set MODEL_PATH = "weights/best.pt" in config.py')


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 100)
