# Design notes

Short log of design decisions and parameter choices, with the reason for each.
Used for the Methods and Results sections of the report.

## Dataset (PKLot, Voxel51 version on Hugging Face)

Facts measured on the full annotation file (`samples.json`, 12,416 images),
see `notebooks/01_explore_data.ipynb`.

- 12,416 images, all 1280x720, from 3 fixed cameras:
  pucpr 4,473 images (100 spots each, 37 days),
  ufpr04 3,791 (28 spots, 30 days), ufpr05 4,152 (40 spots, 33 days).
- Weather per image: sunny 6,912, cloudy 4,162, rainy 1,342.
  Rainy is small for ufpr04 (285) and ufpr05 (226) -> per-weather results for
  rainy have higher uncertainty.
- Each spot is a 4-vertex polygon (`parking_spaces.polylines`), relative
  coordinates (0..1), with `space_id` and `occupancy_status`.
- Labels: not occupied 357,978 (49.8%), occupied 335,777 (46.7%),
  unknown 25,773 (3.6%). The free/occupied ratio varies a lot per camera.
- Spot polygons are identical in every image for pucpr and ufpr05.
  ufpr04 has two layouts (Dec 2012 vs Jan 2013, shift ~6% of image width),
  so the camera probably moved; 274 ufpr04 images have empty polygons.
- No predefined train/val/test split (no sample tags).
- Fully empty lots exist: 584 (pucpr), 1,310 (ufpr04), 764 (ufpr05) images.

## Working subset (`load_pklot_subset`, seed 42)

- The full download (~4 GB) is too slow for the project's time, and
  `max_samples=200` returns only pucpr / sunny / 4 days (first rows).
- Instead: 30 images per (camera x weather) group, spread over up to 10
  random days per group -> 270 images (~80 MB), 24-25 days per camera.
  Only the annotation file and these 270 images are downloaded.
- Split of the subset (make_split, seed 42): train 151 / val 59 / test 60
  images; 34 / 10 / 16 fully empty lots; spots free/occupied
  train 4522/3988, val 1375/1958, test 1486/1680.
- Every weather appears in train, val and test, but two camera x weather
  cells are empty (pucpr-cloudy in val, pucpr-sunny in test). So results
  are reported per weather and per camera, not per camera x weather cell.
- Limitation for the report: 270 of 12,416 images (2.2%); test has 60
  images, so per-weather numbers have wide uncertainty.

## Decisions

- Drop spots with status `unknown` and spots with an empty polygon:
  they have no usable ground truth.
- Split by day, per camera: ~60% train / 20% validation / 20% test of the days,
  fixed seed. Images 5 minutes apart are nearly identical, so splitting by
  image would leak test information into tuning.
- Thresholds are tuned on validation only; test is used once, at the end.
- Spot crop = bounding rectangle of the polygon + polygon mask, so pixels of
  neighbouring spots do not count.
- Empty-lot reference = per-pixel median of fully empty images, per camera
  (per layout for ufpr04), from training days only. Follows the course's
  background subtraction (empty chessboard vs full chessboard).

## Pre-processing (`methods/preprocess.py`)

- Grey conversion: cv2.cvtColor (0.299 R + 0.587 G + 0.114 B) instead of the
  course's equal 0.33 weights: same idea, weights follow perceived brightness.
- Histogram equalisation written by hand (histogram, CDF, lookup table)
  so it can use the spot mask; all other steps use cv2 built-ins.
  Check: identical to cv2.equalizeHist on every pixel of 30 subset images
  (no mask) and in `tests/test_preprocess.py`.
- The manual version takes a spot mask, so M x N = pixels inside the spot;
  cv2.equalizeHist has no mask and would also count neighbouring spots.
- Alternative for lighting: mean/std normalisation inside the mask (removes
  brightness and contrast, keeps histogram shape). Which one helps more is
  decided on the validation set, not assumed.

## Empty-lot reference (`reference.py`)

- Per layout (camera + spot layout; ufpr04 has two): per-pixel median of the
  grey TRAIN images where every spot is labelled free. Median so a passer-by
  or passing shadow in a few images is ignored.
- Train images used (subset, seed 42): pucpr 14, ufpr04 (layout A) 7,
  ufpr04 (layout B) 3, ufpr05 10. Layout B rests on 3 images only.

## Feature 1: background difference (`methods/features.py`)

- Mean of cv2.absdiff(spot, reference spot) inside the mask. absdiff because
  uint8 subtraction wraps around (5 - 10 = 251).
- First look on TRAIN spots (exploratory, not a result; the reference is
  built from train images, so train is optimistic):
  raw crops: free median 15.1, occupied median 59.6, best single threshold
  accuracy 0.875; equalised crops (both spot and reference, with mask):
  free 25.8, occupied 78.5, best threshold accuracy 0.953.
  Raw crops have a second bump of free spots at 50-70 that equalisation
  removes (likely lighting differences from the reference).

## Feature 2: edge density (`methods/features.py`)

- Fraction of mask pixels that are cv2.Canny edges (thresholds 100/200 to
  start; may be tuned on validation). Needs no reference image.
- First look on TRAIN spots (exploratory, not a result):
  raw crops: free median 0.053, occupied median 0.143, best single threshold
  accuracy 0.804; 11% of free spots have no edges at all.
  Equalised crops: free 0.250 vs occupied 0.211, accuracy 0.531 (useless):
  equalisation stretches the small asphalt variations of empty spots into
  strong false edges. Decision: edge density on raw (not equalised) crops.

## Decision rule (`methods/classifier.py`), first validation run

- Rules: bg_diff only, edges only, AND (both above threshold), OR (either).
  Thresholds: grid over the 1st..99th percentiles of each feature, chosen by
  accuracy on VALIDATION (3,333 spots: 1,375 free / 1,958 occupied).
- Validation accuracy: bg_diff 0.932 (t=57.7), edges 0.805 (t=0.093),
  AND 0.933, OR 0.922. Combining adds almost nothing (AND edge threshold
  0.013 barely filters anything).
- Best (AND): 161 false alarms (free -> occupied), 62 missed cars.
  By weather: cloudy 0.878, rainy 0.930, sunny 0.950.
  By camera: pucpr 0.963, ufpr04 0.887, ufpr05 0.890.
- Error look (validation galleries): false alarms = wet/dark asphalt in rain,
  dappled tree shadows (ufpr04), and parts of neighbouring cars inside the
  spot polygon; missed cars = dark cars on dark asphalt and cars just below
  the threshold (bg_diff 51-58).
- These numbers come from an exploratory script; main.py will reproduce them.

## Feature 3: blob (`methods/features.py`)

- Equalised spot vs equalised reference: absdiff -> pixels with diff > 50
  -> erode then dilate (5x5) -> connected components (8-connectivity) ->
  area of the largest region / spot area.
- Settings tried on validation (AND with bg_diff): t30/k3 0.932, t50/k3 0.934,
  t70/k3 0.933, Otsu/k3 0.935, t50/k5 0.940 (chosen). Alone, Otsu is worst
  (0.856): it always finds a split, even in an empty spot with only noise.
- bg_diff AND blob vs bg_diff alone (validation): errors 229 -> 200
  (41 fixed, 12 newly wrong; McNemar p < 0.001, but the fixes come from 9 of
  59 images, so spots are not independent). Gains: cloudy 0.878 -> 0.903,
  rainy 0.929 -> 0.941, ufpr05 0.889 -> 0.922; sunny unchanged.
  Slightly optimistic: the setting was chosen on validation.
- Validation accuracy per rule: bg_diff 0.932, edges 0.805,
  bg_and_edges 0.933, bg_or_edges 0.922, bg_and_blob 0.940
  (bg_diff > 57.7 and blob > 0.043).

## Running the pipeline (`main.py`, `evaluate.py`)

- `python -m parking_occupancy.main`: references (train) -> tune every rule
  on validation -> keep the best -> results/validation.json. Test untouched.
- `python -m parking_occupancy.main --test`: additionally evaluates the chosen
  rule and thresholds ONCE on test -> results/test.json. Nothing is re-tuned.
- Metrics via scikit-learn, occupied = positive class.
- Validation (chosen rule bg_and_blob): acc 0.940, precision 0.936,
  recall 0.963, F1 0.950; TN 1247, FP 128, FN 72, TP 1886.

## Tried and rejected: eroding the spot mask

- Idea: shrink the mask (3x3 erosion) so parts of neighbouring cars at the
  polygon edges do not count. Validation accuracy of the best rule
  (bg_and_blob in all cases): 0 px 0.940, 1 px 0.938, 2 px 0.938, 3 px 0.943.
- No consistent trend (worse, worse, slightly better) and the best value is
  picked out of 4 on validation, so the +0.003 is likely noise. Not adopted.

## FINAL TEST RESULT (method locked before running; run once)

`python -m parking_occupancy.main --test` -> results/test.json.
Rule bg_and_blob (bg_diff > 57.7 AND blob > 0.043), thresholds from validation.

- Overall (3,166 spots): acc 0.902, precision 0.874, recall 0.953, F1 0.912;
  TN 1256, FP 230, FN 79, TP 1601. (Validation was 0.940.)
- By weather: sunny 0.965 (370 spots), cloudy 0.903 (1,584), rainy 0.883 (1,212).
- By camera: pucpr 0.965, ufpr04 0.957, ufpr05 0.744 (precision 0.482:
  218 of the 230 false alarms).
- ufpr05 failure analysis (after the test, no change to the method):
  the false alarms come from 13-14 April 2013 (mostly empty lot, early
  morning, rain/cloud). The absolute difference with the reference shows
  the outlines of all painted lines and trees, i.e. a small camera
  misalignment between the reference days and these days. Background
  subtraction assumes a perfectly fixed camera; equalisation does not fix
  geometric shifts. Main limitation for the Discussion.
- Without ufpr05, the method is at 0.96 on both other cameras.

## Visualisation (`visualize.py`)

- `python -m parking_occupancy.visualize`: first test image of each camera x
  weather (8; pucpr-sunny has no test image) -> results/visualizations/.
  Green = predicted free, red = predicted occupied, extra yellow outline =
  wrong prediction, "Free: X / N" counter top-left.
- Errors per image: pucpr cloudy 2/100, pucpr rainy 3/100, ufpr04 sunny 1/28,
  ufpr04 cloudy 3/28, ufpr04 rainy 4/28, ufpr05 sunny 2/40,
  ufpr05 cloudy (2013-04-14) 15/40, ufpr05 rainy (2013-04-13) 23/40.
- The ufpr05 2013-04-13 image confirms the camera shift: the annotated
  polygons no longer line up with the painted spot lines, so each "spot"
  includes lines and kerbs that are not at the same place in the reference.

## Report figures (`figures.py` -> reports/figures/)

`python -m parking_occupancy.figures` (after `main --test`; reads thresholds
and results from results/, re-tunes nothing):
dataset_example, crops_and_masks, references, lighting_equalisation,
feature_distributions (validation, with thresholds), blob_steps,
error_examples (validation), ufpr05_failure, results (test confusion matrix
+ accuracy by weather/camera, validation vs test).
