"""Merge rare / similar classes into a smaller, stronger class list.

Usage: python remap_classes.py            (rewrites data/labels/* and data/dataset.yaml)

Why: the Roboflow export has 29 classes and ten of them have fewer than 10
training boxes, which drags mAP down. Merging them gives the model more
examples per class. Mapping is by class NAME, so running it twice is safe.
"""
from collections import Counter
from pathlib import Path

import yaml

YAML = Path("data/dataset.yaml")

NEW_NAMES = [
    "people", "waiter", "table",
    "plate of food", "bowl of food", "cup", "glass", "bottle", "cutlery",
    "menu", "QR code", "mobile", "bag", "napkin",
]

# old name -> new name (None = drop the box). Names already in NEW_NAMES map to themselves.
MERGE = {
    "basket of food": "plate of food",
    "pan of food": "plate of food",
    "tray of food": "plate of food",
    "beer mug": "glass",
    "wine glass": "glass",
    "soda can": "bottle",
    "jug": "bottle",
    "fork": "cutlery",
    "knife": "cutlery",
    "spoon": "cutlery",
    "chopstick": "cutlery",
    "blue QR code": "QR code",
    "bag with straw": "bag",
    "salt": None,
    "pepper": None,
    "vase with flower": None,
}


def main():
    cfg = yaml.safe_load(YAML.read_text())
    old = cfg["names"]
    old = old if isinstance(old, dict) else dict(enumerate(old))

    id_map = {}
    for i, name in old.items():
        target = name if name in NEW_NAMES else MERGE.get(name, "MISSING")
        if target == "MISSING":
            raise SystemExit(f"No mapping for class '{name}'. Add it to MERGE.")
        id_map[int(i)] = None if target is None else NEW_NAMES.index(target)

    root = Path(cfg["path"])
    counts, dropped, files = Counter(), 0, 0
    for split in ("train", "val", "test"):
        lbl_dir = Path(str(root / cfg[split]).replace("images", "labels", 1))
        for f in lbl_dir.glob("*.txt"):
            out = []
            for line in f.read_text().splitlines():
                parts = line.split()
                if not parts:
                    continue
                new_id = id_map[int(parts[0])]
                if new_id is None:
                    dropped += 1
                    continue
                counts[(split, new_id)] += 1
                out.append(" ".join([str(new_id)] + parts[1:]))
            f.write_text("\n".join(out) + ("\n" if out else ""))
            files += 1

    text = YAML.read_text().split("names:")[0]
    text += "names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NEW_NAMES))
    YAML.write_text(text)

    print(f"Rewrote {files} label files, dropped {dropped} boxes, {len(NEW_NAMES)} classes now.")
    print(f"{'class':<15}{'train':>7}{'val':>6}{'test':>6}")
    for i, n in enumerate(NEW_NAMES):
        print(f"{n:<15}{counts[('train', i)]:>7}{counts[('val', i)]:>6}{counts[('test', i)]:>6}")


if __name__ == "__main__":
    main()
