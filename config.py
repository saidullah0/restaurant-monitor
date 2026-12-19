"""Central settings. Edit here, not in the scripts."""

# Use "yolo26n.pt" as in the proposal. If your Ultralytics version cannot
# download it, fall back to "yolo11n.pt" or "yolov8n.pt".
MODEL_PATH = "weights/best.pt" # YOLO26s fine-tuned on Restaurant Tables (Colab). Fallback: "yolo26n.pt"
FALLBACK_MODEL = "weights/yolo26s.pt"  # general COCO model, used when the trained one finds no tables
TRAIN_MODELS = ["yolo26s.pt", "yolo11s.pt", "yolov8s.pt"]   # train.py uses the first that loads
ZONES_FILE = "zones.json"
CONF = 0.35                    # detection confidence threshold
SMOOTH_SECONDS = 1.0           # majority vote over this many seconds of frames
MIN_STATE_SECONDS = 3.0        # a new state must last this long before it is accepted
OCCUPIED_MIN_SECONDS = 6.0     # a Free table becomes Occupied/Eating only after people stay this long
MOVING_WINDOW_SECONDS = 2.0    # a tracked person who moved more than MOVING_RATIO x their box height
MOVING_RATIO = 0.5             # within this window is walking, not sitting, and is not counted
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

# Table zones can be found automatically from detected tables (web app / --auto).
TABLE_NAMES = {"table", "dining table", "free table", "occupied table"}   # ours, COCO, occupancy model
OCCUPIED_TABLE_NAMES = {"occupied table"}        # occupancy model: the table itself says it is occupied
TABLE_ZONE_EXPAND = 0.35       # grow each table box by this fraction so the seats are inside
PERSON_MIN_OVERLAP = 0.5       # a person counts for a table if >= 50% of their box is in its zone
                               # (seated people: 0.7 to 1.0; someone standing beside a table: about 0.2 to 0.3)

# Colours for each table state: hex for the web app, BGR for OpenCV drawings
STATE_HEX = {
    "Free": "#2F8F5B",            # basil
    "Occupied": "#E3A21A",        # saffron
    "Eating": "#7A3E9D",          # plum
    "Needs cleaning": "#D33F2F",  # tomato
}
STATE_COLORS = {s: (int(h[5:7], 16), int(h[3:5], 16), int(h[1:3], 16)) for s, h in STATE_HEX.items()}
