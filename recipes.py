"""Training recipe v3: CCTV-style augmentation and rare-class oversampling.

Used by train.py (--recipe v3). Kept separate so the report can point at one file.

1. Augmentation (applied on the fly, every epoch, to training images only)
   - Ultralytics geometric/colour settings tuned for fixed CCTV cameras:
     stronger brightness changes (day/evening light), small perspective and
     rotation (different camera angles, fisheye edges), wider scale range
     (people near and far), mixup, longer mosaic-free finish.
   - Albumentations for camera quality: blur, motion blur (moving people),
     sensor noise, low JPEG quality (CCTV compression), contrast, gamma, grey.
2. Oversampling: training images that contain rare classes (menu, napkin,
   bottle, cutlery, cup, ...) are listed several times, so the model sees those
   classes more often. Validation and test images are never repeated.
"""
import math
from collections import Counter
from pathlib import Path

import yaml

# Ultralytics hyperparameters (defaults in brackets)
CCTV_HYP = dict(
    hsv_h=0.015,        # [0.015] hue shift
    hsv_s=0.6,          # [0.7]   saturation
    hsv_v=0.5,          # [0.4]   brightness: day vs evening light
    degrees=3.0,        # [0.0]   small rotation: cameras are rarely level
    translate=0.1,      # [0.1]
    scale=0.6,          # [0.5]   people near and far from the camera
    shear=1.0,          # [0.0]
    perspective=0.0005, # [0.0]   different viewing angles
    fliplr=0.5,         # [0.5]
    mosaic=1.0,         # [1.0]
    mixup=0.1,          # [0.0]   blend two images: crowded scenes
    close_mosaic=15,    # [10]    last 15 epochs without mosaic, on real-looking images
    erasing=0.4,        # [0.4]   (classification only, kept for clarity)
)


def cctv_augmentations():
    """Albumentations list for CCTV image quality. Returns None if albumentations is missing."""
    try:
        import albumentations as A
    except ImportError:
        print("albumentations not installed: camera-quality augmentation skipped")
        return None
    return [
        A.Blur(blur_limit=(3, 5), p=0.05),
        A.MotionBlur(blur_limit=(3, 7), p=0.08),
        A.GaussNoise(std_range=(0.02, 0.08), p=0.08),
        A.ImageCompression(quality_range=(35, 90), p=0.25),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.2),
        A.RandomGamma(gamma_limit=(80, 120), p=0.1),
        A.CLAHE(p=0.05),
        A.ToGray(p=0.03),
    ]


def repeat_factors(counts, target=1500, max_repeat=4):
    """How many times to show an image containing each class: rarer classes are repeated more."""
    return {c: max(1, min(max_repeat, math.ceil(math.sqrt(target / n)))) if n else 1
            for c, n in counts.items()}


def balanced_dataset(data="data/dataset.yaml", out_dir="outputs", target=1500, max_repeat=4):
    """Write a dataset yaml whose train split repeats images with rare classes.

    Returns (yaml_path, summary dict).
    """
    cfg = yaml.safe_load(Path(data).read_text())
    root = Path(cfg["path"]).resolve()
    names = cfg["names"]
    names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)
    img_dir = root / cfg["train"]
    lbl_dir = Path(str(img_dir).replace("images", "labels", 1))

    per_image, counts = {}, Counter()
    for img in sorted(img_dir.iterdir()):
        if img.name == ".gitkeep":
            continue
        lbl = lbl_dir / f"{img.stem}.txt"
        cls = set()
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                if line.strip():
                    c = int(line.split()[0])
                    cls.add(c)
                    counts[c] += 1
        per_image[str(img)] = cls

    factors = repeat_factors({i: counts[i] for i in range(len(names))}, target, max_repeat)
    lines, seen = [], Counter()
    for img, cls in per_image.items():
        k = max((factors[c] for c in cls), default=1)
        lines += [img] * k
        for c in cls:
            seen[c] += k

    Path(out_dir).mkdir(exist_ok=True)
    lst = Path(out_dir) / "train_balanced.txt"
    lst.write_text("\n".join(lines) + "\n")
    new = dict(cfg, path=str(root), train=str(lst.resolve()))
    out = Path(out_dir) / "dataset_balanced.yaml"
    out.write_text(yaml.safe_dump(new, sort_keys=False))

    summary = {names[i]: dict(boxes=counts[i], repeat=factors[i]) for i in range(len(names))}
    print(f"Balanced train list: {len(per_image)} images -> {len(lines)} entries ({out})")
    for n, s in summary.items():
        print(f"  {n:<15} {s['boxes']:>6} boxes   images with it shown up to x{s['repeat']}")
    return str(out), summary


def load_hyp(path):
    """Hyperparameters found by tuning (best_hyperparameters.yaml) to use instead of CCTV_HYP."""
    return yaml.safe_load(Path(path).read_text())
