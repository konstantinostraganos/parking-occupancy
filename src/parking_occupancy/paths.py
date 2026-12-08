# File: src/parking_occupancy/paths.py
"""Project paths that work from notebooks, scripts and tests alike."""

from pathlib import Path

# Resolved from this file's location, so paths do not depend on the working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SLOTS_DIR = PROJECT_ROOT / "slots"
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
SPLITS_DIR = PROJECT_ROOT / "splits"
