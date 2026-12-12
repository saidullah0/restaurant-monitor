"""Central settings. Edit here, not in the scripts."""

# Use "yolo26n.pt" as in the proposal. If your Ultralytics version cannot
# download it, fall back to "yolo11n.pt" or "yolov8n.pt".
MODEL_PATH = "yolo26n.pt"      # after training on Colab: "weights/best.pt"
TRAIN_MODELS = ["yolo26s.pt", "yolo11s.pt", "yolov8s.pt"]   # train.py uses the first that loads
ZONES_FILE = "zones.json"
CONF = 0.35                    # detection confidence threshold
SMOOTH_SECONDS = 1.0           # majority vote over this many seconds of frames
MIN_STATE_SECONDS = 3.0        # a new state must last this long before it is accepted
                               # (stops people walking past from marking a table Occupied)

# Class names (matched by NAME, so it works with the pretrained COCO model
# and with the fine-tuned Restaurant Tables model, see data/dataset.yaml).
# "waiter" is left out on purpose: a waiter visiting an empty table should not
# mark it Occupied.
PERSON_NAMES = {"people", "person"}
DISH_NAMES = {
    "plate of food", "bowl of food", "cup", "glass", "bottle", "cutlery",   # our model
    "bowl", "wine glass", "fork", "knife", "spoon",                        # COCO
    "sandwich", "pizza", "cake", "donut", "banana", "apple",               # COCO food
}

# BGR colours for each table state
STATE_COLORS = {
    "Free": (0, 200, 0),
    "Occupied": (0, 220, 220),
    "Eating": (0, 140, 255),
    "Needs cleaning": (0, 0, 230),
}
