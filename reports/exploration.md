# Phase 3 - Dataset exploration (CoralscapesV2, binary coral task)

All numbers below are computed from the real files (`scripts/explore_data.py`).
Binary target (DEC-001): coral = alive, bleached (44 fine classes); unlabeled pixels ignored.

## Counts and dimensions

| Split | Images | Sites | Image size (HxW) | Mask size (HxW) |
|---|---|---|---|---|
| train | 1790 | 34 | {'1024x2048': 1790} | {'1024x2048': 1790} |
| validation | 170 | 3 | {'1024x2048': 170} | {'1024x2048': 170} |
| test | 473 | 5 | {'1024x2048': 473} | {'1024x2048': 473} |

## Coral vs background pixels

Share of **labelled** pixels (unlabeled excluded, as in training/evaluation) and of all pixels.

| Split | Coral % (labelled) | Background % (labelled) | Unlabeled % (all) | Images with no coral |
|---|---|---|---|---|
| train | 24.68 | 75.32 | 12.67 | 138 |
| validation | 13.73 | 86.27 | 13.24 | 9 |
| test | 14.19 | 85.81 | 15.00 | 49 |

## Per-image coral coverage (% of labelled pixels)

| Split | Mean | Median | P10 | P90 | Max |
|---|---|---|---|---|---|
| train | 24.5 | 19.9 | 0.6 | 55.1 | 100.0 |
| validation | 13.8 | 11.8 | 1.4 | 30.5 | 72.0 |
| test | 14.2 | 9.3 | 0.0 | 37.0 | 68.3 |

## Figures

- `figures/explore_pixel_balance.png`: pooled coral/background/unlabeled share per split
- `figures/explore_coverage_hist.png`: per-image coverage distribution
- `figures/explore_class_frequency.png`: most frequent fine classes (train)
- `figures/explore_samples.png`: example images with binary masks

## Takeaways

- Coral is the minority class, so pixel accuracy is a misleading headline metric. IoU and Dice are reported instead, and the loss comparison includes a Dice term.
- Per-image coverage is highly variable and right-skewed: many frames have little coral and a few are coral-dominated. Per-image metric averages are therefore reported together with their distributions.
- Train has noticeably more coral than validation and test, a distribution shift between sites. A model tuned on train will tend to over-predict coral on new sites, which shows up as precision lower than recall.
- About 13-15% of pixels are unlabeled. They are excluded from loss and metrics (DEC-001), not counted as background.
