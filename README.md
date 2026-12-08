# Parking Occupancy Detection under Shadows and Poor Lighting

Classical machine vision pipeline that classifies each parking slot as free or busy
from a fixed overhead camera, with a focus on robustness to shadows and lighting changes.

Group project for ITC 6109 – Machine Vision, MSc Data Science, Deree – The American College of Greece.

## Data
PKLot (de Almeida et al., 2015), via the Voxel51 version on Hugging Face (`Voxel51/PKLot`),
which keeps lot, weather and timestamp fields.

## Setup
```
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
hf auth login --token <your read token>
```

## Project structure
_To be completed._
