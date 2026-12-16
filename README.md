# Parking Occupancy Detection

Classical machine vision for deciding whether each parking spot in an image
from a fixed camera is **free** or **occupied**, with a focus on shadows and
poor lighting. The output is the image with green (free) / red (occupied)
spot outlines and a free-spot counter.

![Example result](results/visualizations/pucpr_rainy_2012-10-25_17_08_46.jpg)

## Data

[PKLot](https://huggingface.co/datasets/Voxel51/PKLot) (Voxel51 version on
Hugging Face): 12,416 images (1280x720) from 3 fixed cameras (pucpr, ufpr04,
ufpr05) in sunny, cloudy and rainy weather. Each spot is a 4-corner polygon
labelled free, occupied or unknown.

The project uses a **balanced subset of 270 images**: 30 per camera x weather,
spread over different days (fixed seed). Only these images (~80 MB) and the
annotation file (~270 MB) are downloaded, instead of the full ~4 GB.

Images are split **by day, per camera** into train / validation / test
(151 / 59 / 60 images), because images of the same day are near-duplicates.
Spots labelled unknown are ignored. The list of the 270 images with camera,
weather, date and split is in
[results/subset_images.csv](results/subset_images.csv).

## Method

1. **Spot crop**: the rectangle around each spot polygon plus a mask of the
   polygon, so neighbouring spots do not count.
2. **Lighting correction**: histogram equalisation computed only on the
   pixels inside the spot mask.
3. **Empty-lot reference**: per camera (and spot layout), the per-pixel
   median of the training images where every spot is free.
4. **Features** per spot:
   - `bg_diff`: mean absolute difference from the reference (equalised).
   - `edges`: fraction of Canny edge pixels (raw crop).
   - `blob`: share of the spot covered by the largest connected region of
     change (difference > 50, erode + dilate 5x5, connected components).
5. **Decision rule**: thresholds on the features, tuned on the validation set
   only. The best rule is `bg_diff > 57.7 AND blob > 0.043`.

Design decisions, parameter choices and everything that was tried are in
[NOTES.md](NOTES.md).

## Results (test set, evaluated once)

| | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Overall** (3,166 spots) | **0.902** | 0.874 | 0.953 | 0.912 |
| Sunny | 0.965 | 0.959 | 0.937 | 0.948 |
| Cloudy | 0.903 | 0.862 | 0.961 | 0.909 |
| Rainy | 0.883 | 0.875 | 0.947 | 0.910 |
| pucpr | 0.965 | 0.996 | 0.956 | 0.976 |
| ufpr04 | 0.957 | 0.969 | 0.923 | 0.946 |
| ufpr05 | 0.744 | 0.482 | 0.967 | 0.643 |

Occupied is the positive class. Validation accuracy was 0.940.

The drop on ufpr05 comes from a small camera shift on some test days: the
spot polygons no longer line up with the painted spots, and the difference
from the reference shows every line and kerb
(see [reports/figures/ufpr05_failure.png](reports/figures/ufpr05_failure.png)).
Background subtraction assumes a perfectly fixed camera.

Limitations: 270 of 12,416 images are used, and the test set has 60 images,
so per-weather numbers are uncertain.

## Comparison with a pretrained CNN

As a comparison, a frozen ResNet18 (ImageNet weights, not trained here) turns
each spot crop into 512 features, and a logistic regression on the training
spots decides free or occupied (C chosen on validation, test used once).
Same subset, split and 3,166 test spots as the classical rule.

| | Classical (`bg_diff AND blob`) | CNN (ResNet18 + logistic regression) |
|---|---|---|
| Test accuracy | 0.902 | **0.996** |
| Errors | 309 | 12 |
| ufpr05 | 0.744 | 0.997 |

The CNN does not use an empty-lot reference, so the ufpr05 camera shift does
not affect it. It needs labelled training spots and its decisions are harder
to explain. See [reports/figures/comparison.png](reports/figures/comparison.png).

## Setup

Python 3.10+. No data needs to be downloaded by hand.

```bash
git clone https://github.com/konstantinostraganos/parking-occupancy.git
cd parking-occupancy
git checkout classical-pipeline

python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"
```

For the CNN comparison, also install PyTorch:

    pip install -e ".[cnn,dev]"

The first run of any command below downloads the subset (~350 MB) from
Hugging Face into `~/fiftyone`; this takes a few minutes and needs an
internet connection. Later runs use the local copy.

To only look at the results, nothing needs to be run: metrics are in
`results/*.json`, result images in `results/visualizations/` and report
figures in `reports/figures/`.

## How to run

Run from the repository root, in this order:

```bash
python -m parking_occupancy.main            # tune on validation -> results/validation.json, subset_images.csv
python -m parking_occupancy.main --test     # + final test evaluation -> results/test.json
python -m parking_occupancy.visualize       # result images -> results/visualizations/
python -m parking_occupancy.figures         # report figures -> reports/figures/
python -m parking_occupancy.cnn_main --test # CNN comparison -> results/cnn_test.json
python -m parking_occupancy.compare         # classical vs CNN figure -> reports/figures/comparison.png
pytest tests                                # unit tests
```

All randomness uses seed 42, so every number above is reproduced by these
commands.

## Structure

```
src/parking_occupancy/
  data.py              loading, balanced subset, spot polygons, crops, split by day
  reference.py         empty-lot reference images
  methods/
    preprocess.py      grey conversion, masked histogram equalisation
    features.py        bg_diff, edges, blob; feature extraction
    classifier.py      threshold rules and their tuning
    cnn.py             frozen ResNet18 feature extractor
  evaluate.py          accuracy, precision, recall, F1, confusion matrix
  main.py              end-to-end pipeline
  visualize.py         coloured spots + free-spot counter
  figures.py           report figures
  cnn_main.py          CNN comparison: features, logistic regression, evaluation
  compare.py           classical vs CNN figure
notebooks/01_explore_data.ipynb   dataset exploration
results/                          metrics (JSON) and result images
reports/figures/                  report figures
tests/                            unit tests
NOTES.md                          design decisions and parameter log
```
