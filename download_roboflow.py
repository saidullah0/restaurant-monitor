"""Download Roboflow Universe datasets by code and merge them into data/ (run in Colab or Kaggle).

Usage:
    python download_roboflow.py                         (the default list below)
    python download_roboflow.py b-harald/senus:senus    (workspace/project:short_name, any number)

The Roboflow API key is read from the ROBOFLOW_API_KEY environment variable, or
asked for in a hidden prompt. Get it at https://app.roboflow.com/settings/api
(free account). Never put the key in this file, the notebook or a chat.

For each dataset: downloads the newest version in YOLOv8 format, merges it with
merge_datasets.py (class names mapped to ours), then fills in the classes that
dataset does not label (people, tables, food, drinks) with fill_missing_labels.py,
so they are not learned as background.
"""
import getpass
import os
import subprocess
import sys
from pathlib import Path

import yaml

from merge_datasets import SYNONYMS

DEFAULT = [
    "b-harald/senus:senus",            # Customer, Staff, dirty tables
    "akash-tt3fk/ramada-bytez:ramada", # waiters + food, restaurant surveillance
    "workshop-nffeh/cctv-r97z7:cctv",  # customers on CCTV (2,144 images)
]
FILLABLE = ["people", "table", "plate of food", "bowl of food", "cup", "glass", "bottle"]
DOWNLOAD_DIR = Path("/tmp/roboflow")


def api_key():
    key = os.environ.get("ROBOFLOW_API_KEY")
    if not key:
        key = getpass.getpass("Roboflow API key (hidden): ").strip()
    if not key:
        sys.exit("No API key given.")
    return key


def newest_version(project):
    nums = []
    for v in project.versions():
        try:
            nums.append(int(str(v.version).rsplit("/", 1)[-1]))
        except (AttributeError, ValueError):
            continue
    if not nums:
        raise RuntimeError("this project has no downloadable versions")
    return max(nums)


def labelled_classes(src):
    """Our class names that a downloaded dataset labels."""
    yml = next(iter(sorted(Path(src).glob("*.yaml"))))
    names = yaml.safe_load(yml.read_text())["names"]
    names = names.values() if isinstance(names, dict) else names
    out = set()
    for n in names:
        t = SYNONYMS.get(str(n).strip().lower())
        if t:
            out.add(t)
    return out


def main(specs):
    from roboflow import Roboflow
    rf = Roboflow(api_key=api_key())
    DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    done = []
    for spec in specs:
        ref, short = spec.split(":") if ":" in spec else (spec, spec.split("/")[-1][:8])
        ws, proj = ref.split("/")
        print(f"\n=== {ref} -> prefix {short}_")
        try:
            project = rf.workspace(ws).project(proj)
            n = newest_version(project)
            loc = DOWNLOAD_DIR / short
            project.version(n).download("yolov8", location=str(loc), overwrite=True)
        except Exception as e:
            print(f"  skipped: could not download ({e})")
            continue

        have = labelled_classes(loc)
        print(f"  version {n}; labels our classes: {sorted(have) or 'none'}")
        if not have:
            print("  skipped: none of its classes match ours")
            continue
        subprocess.run([sys.executable, "merge_datasets.py", str(loc), short, "--apply"], check=True)

        fill = [c for c in FILLABLE if c not in have]
        cmd = [sys.executable, "fill_missing_labels.py", short, ",".join(fill)]
        if "people" in have and "waiter" not in have:
            cmd.append("--relabel-waiters")
        if fill or "--relabel-waiters" in cmd:
            print(f"  filling in: {fill}{' + waiters' if '--relabel-waiters' in cmd else ''}")
            subprocess.run(cmd, check=False)
        done.append(short)
    print(f"\nMerged: {done or 'nothing'}. Run: python check_dataset.py")


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT)
