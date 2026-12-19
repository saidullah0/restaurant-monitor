"""Fine-tune the detector on data/dataset.yaml (use a GPU: Colab or Kaggle).

Usage:
    python train.py                                   (YOLO26s, 640 px, 100 epochs)
    python train.py 30                                (quick run, 30 epochs)
    python train.py --model yolo26m.pt --imgsz 960    (bigger model, bigger images)
    python train.py --project /content/drive/MyDrive/table_watch_runs   (save checkpoints to Drive)
    python train.py --resume /content/drive/MyDrive/table_watch_runs/restaurant/weights/last.pt
    python train.py --model yolo26m.pt --device 0,1 --batch 32       (Kaggle with 2 x T4)
    python train.py 60 --model yolo26m.pt --recipe v3                  (v3: augmentation + oversampling)
    python train.py 15 --tune --iterations 20                          (search hyperparameters)
    python train.py 60 --model yolo26m.pt --recipe v3 --hyp runs/tune/best_hyperparameters.yaml
    python train.py 50 --model yolo26m.pt --recipe v3 --data data_occupancy/dataset.yaml \
        --name occupancy --out weights/occupancy.pt                  (free/occupied table model)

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


def finish(model, out="weights/best.pt"):
    best = Path(model.trainer.best)
    Path(out).parent.mkdir(exist_ok=True)
    shutil.copy(best, out)
    print(f"\nCopied {best} -> {out}")


def resume(last):
    """Continue a stopped training run from its last.pt checkpoint (same settings, same epoch)."""
    model = YOLO(last)
    model.train(resume=True)
    finish(model)


def main(epochs=100, model_name=None, imgsz=640, batch=-1, project="runs", device=None,
         recipe=None, hyp=None, name="restaurant", fraction=1.0, data="data/dataset.yaml",
         out="weights/best.pt"):
    """Train. recipe="v3" adds CCTV augmentation + rare-class oversampling (see recipes.py).
    hyp: a best_hyperparameters.yaml from tune(), used instead of the recipe's settings."""
    extra = dict(cos_lr=True, close_mosaic=10)
    if recipe == "v3":
        import recipes
        data, _ = recipes.balanced_dataset(data, out_dir=str(Path(data).parent / "_balanced"))
        extra = dict(cos_lr=True, **recipes.CCTV_HYP)
        aug = recipes.cctv_augmentations()
        if aug:
            extra["augmentations"] = aug
    if hyp:
        import recipes
        extra.update({k: v for k, v in recipes.load_hyp(hyp).items()})
    model = load_model([model_name] if model_name else None)
    model.train(
        data=data,
        epochs=epochs,
        patience=25,          # stop early if val mAP stops improving
        imgsz=imgsz,          # 960 helps small objects (cups, cutlery) but is ~2x slower
        batch=batch,          # -1 = pick the largest batch that fits the GPU (one GPU only)
        device=device,        # None = automatic; "0,1" = two GPUs (Kaggle T4 x2)
        fraction=fraction,
        project=str(Path(project).resolve()),  # absolute (new Ultralytics adds runs/detect/ otherwise);
                                               # last.pt is written every epoch, so a stopped run can resume
        name=name,
        exist_ok=True,
        plots=True,           # training curves, confusion matrix, PR curves for the report
        **extra,
    )
    finish(model, out)


def tune(model_name="yolo26n.pt", iterations=20, epochs=15, fraction=0.3, project="runs"):
    """Search augmentation and learning-rate settings (genetic evolution).

    Runs `iterations` short trainings on a fraction of the data with a small model,
    and writes <project>/tune/best_hyperparameters.yaml. Pass that file to
    train.py --hyp for the real training. Slow: about iterations x epochs x (time per epoch).
    """
    import recipes
    data, _ = recipes.balanced_dataset()
    model = YOLO(model_name)
    start = {k: v for k, v in recipes.CCTV_HYP.items() if k not in ("erasing", "close_mosaic")}
    model.tune(data=data, epochs=epochs, iterations=iterations, fraction=fraction, imgsz=640,
               optimizer="AdamW", plots=False, save=False, val=True,
               project=str(Path(project).resolve()), name="tune", exist_ok=True,
               **start)              # search starts from the CCTV recipe, not the defaults
    print(f"\nBest settings: {Path(project).resolve()}/tune/best_hyperparameters.yaml")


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
    ap.add_argument("--recipe", default=None, choices=[None, "v3"], help="v3 = CCTV augmentation + oversampling")
    ap.add_argument("--hyp", default=None, help="best_hyperparameters.yaml from --tune")
    ap.add_argument("--name", default="restaurant")
    ap.add_argument("--fraction", type=float, default=1.0, help="use part of the training data (tests)")
    ap.add_argument("--tune", action="store_true", help="search hyperparameters instead of training")
    ap.add_argument("--iterations", type=int, default=20, help="--tune: number of trials")
    ap.add_argument("--data", default="data/dataset.yaml",
                    help="dataset yaml, e.g. data_occupancy/dataset.yaml (free/occupied tables)")
    ap.add_argument("--out", default="weights/best.pt", help="where to copy the best weights")
    a = ap.parse_args()
    if a.resume:
        resume(a.resume)
    elif a.tune:
        tune(a.model or "yolo26n.pt", a.iterations, a.epochs, project=a.project)
    else:
        main(a.epochs, a.model, a.imgsz, a.batch, a.project, a.device, a.recipe, a.hyp, a.name, a.fraction,
             a.data, a.out)
