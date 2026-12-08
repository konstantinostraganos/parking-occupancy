# File: scripts/prepare_data.py
"""Extract fixed-size PUCPR slot patches into data/, one file per split.

Usage:
    python scripts/prepare_data.py [--frame-step 3] [--patch-size 48]
"""

import argparse

import pandas as pd
from fiftyone import ViewField as F

from parking_occupancy.data import build_slot_table, load_pklot
from parking_occupancy.patch_dataset import build_split, save_masks, save_split, select_rows
from parking_occupancy.paths import DATA_DIR, SLOTS_DIR, SPLITS_DIR
from parking_occupancy.slots import load_image_size, load_slots


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract PUCPR slot patches.")
    parser.add_argument("--frame-step", type=int, default=3, help="Keep every n-th image per day.")
    parser.add_argument("--patch-size", type=int, default=48, help="Side of the square patch in pixels.")
    args = parser.parse_args()

    dataset = load_pklot()
    slots = build_slot_table(dataset.match(F("source") == "pucpr"))
    # The committed split file is the single source of truth, so every member gets the same days.
    split = pd.read_csv(SPLITS_DIR / "pucpr_days.csv", parse_dates=["date"])
    slot_file = SLOTS_DIR / "pucpr.json"
    polygons = load_slots(slot_file)
    width, height = load_image_size(slot_file)

    rows = select_rows(slots, split, frame_step=args.frame_step)
    for name in ("train", "val", "test"):
        part = rows[rows["split"] == name].reset_index(drop=True)
        patches, labels = build_split(part, polygons, args.patch_size)
        save_split(name, patches, labels, part)
        print(f"{name}: {len(part):,} patches from {part['filepath'].nunique()} images")

    save_masks(polygons, width, height, args.patch_size, DATA_DIR)
    print("Saved to", DATA_DIR)


if __name__ == "__main__":
    main()
