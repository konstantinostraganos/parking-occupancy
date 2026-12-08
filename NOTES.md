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
