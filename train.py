"""Fine-tune the detector on your labelled data (run on Colab/Kaggle if no GPU).

Usage: python train.py
"""
from ultralytics import YOLO

import config

model = YOLO(config.MODEL_PATH)
model.train(data="data/dataset.yaml", epochs=60, imgsz=640, batch=16, project="runs", name="restaurant")
# Best weights end up in runs/restaurant/weights/best.pt -> copy to weights/best.pt
