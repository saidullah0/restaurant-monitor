"""Central settings. Edit here, not in the scripts."""

# Use "yolo26n.pt" as in the proposal. If your Ultralytics version cannot
# download it, fall back to "yolo11n.pt" or "yolov8n.pt".
MODEL_PATH = "yolo26n.pt"      # later: "weights/best.pt" after fine-tuning
ZONES_FILE = "zones.json"
CONF = 0.35                    # detection confidence threshold
SMOOTH_WINDOW = 30             # frames used for majority-vote smoothing

# Class names (matched by NAME, so it works with the pretrained COCO model
# and with the fine-tuned Restaurant Tables model, see data/dataset.yaml).
# "waiter" is left out on purpose: a waiter visiting an empty table should not
# mark it Occupied.
PERSON_NAMES = {"person", "people", "customer"}
DISH_NAMES = {
    "cup", "bowl", "bottle", "wine glass", "fork", "knife", "spoon",   # COCO
    "plate", "glass", "cutlery", "food",                                # custom
    "sandwich", "pizza", "cake", "donut", "banana", "apple",            # COCO food
    "plate of food", "bowl of food", "basket of food", "pan of food",   # Restaurant Tables
    "tray of food", "beer mug", "chopstick", "jug", "soda can",
}

# BGR colours for each table state
STATE_COLORS = {
    "Free": (0, 200, 0),
    "Occupied": (0, 220, 220),
    "Eating": (0, 140, 255),
    "Needs cleaning": (0, 0, 230),
}
