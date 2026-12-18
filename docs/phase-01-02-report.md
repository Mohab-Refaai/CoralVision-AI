# CoralVision AI - Phase 1 (environment) and Phase 2 (dataset investigation) report

Date: 2026-12-18. Status: **VERIFIED; DEC-001, DEC-002, DEC-004 APPROVED (see docs/DECISIONS.md); no open blockers for Phase 3** (no phase approval is claimed).
Labels used: **[VERIFIED]** checked from real files or commands in this session; **[SOURCE]** stated by the dataset authors and not independently checked; **[PROPOSAL]** needs owner approval; **[ESTIMATE]** a planning number, not a measurement.

## 1. Machine environment [VERIFIED]

| Item | Value |
|---|---|
| OS | Windows 11 Pro 10.0.26200 |
| CPU | Intel Core i5-12450H, 8 cores / 12 threads |
| RAM | 15.7 GB total (about 4 GB free while other apps ran) |
| GPU | NVIDIA GeForce RTX 2050 Laptop, **4 GB VRAM**, compute capability 8.6 (Ampere, bf16 capable), driver 560.94, CUDA runtime support 12.6 |
| Disk | D: 62 GB free before the download (the dataset uses about 6.8 GB); C: 15 GB free |
| Python | 3.11.8 (`C:\Program Files\Python311`); 3.13 and 3.14 are also installed |
| Key packages | torch 2.11.0**+cpu**, torchvision 0.26.0+cpu, numpy 2.3.5, opencv 4.13, albumentations 2.0.8, gradio 6.12.0, scikit-image 0.26, matplotlib 3.10.8, pandas 2.3.3, pyarrow 22, huggingface_hub 1.11 |
| Project venv | `.venv` (Python 3.11, `--system-site-packages`, adds pytest) |

**Blocker for GPU training:** the installed PyTorch is a CPU-only build, so `torch.cuda.is_available()` is False. Training on the GPU needs a CUDA wheel (for example the cu126 build) inside `.venv`. That is roughly a 2.5 GB download, and it needs the owner's go-ahead.

## 2. Verified dataset structure

- Hub repository `josauder/coralscapesV2`, revision `7adf51d7a4e9e62c0f8913977f17d5fc3a0e38a4`, last modified 2026-12-10. Not gated, not private. [VERIFIED]
- Three configs: `default` (image + semantic label, about 6.75 GB), `instances` (adds fish instance ids, about 6.9 GB) and `sequences` (31-frame video clips, about 206 GB). **Only `default` is needed.** [VERIFIED]
- Storage: parquet shards. Each row has `image` and `label` structs `{bytes, path}`. [VERIFIED]
- Image: RGB PNG, 2048×1024 (W×H), file name `siteNN_SSSSSS_FFFFFF_leftImg8bit.png`. [VERIFIED]
- Label: **single-channel 8-bit PNG (mode `L`), same size, Cityscapes-style `..._gtFine_labelIds.png`**. Each pixel value is a class id from 1 to 95 (`id2label.json`), and **0 = unlabeled**. The value 0 is absent from `id2label.json`. The project page says labels take "values 0-95" and that average label density is 86.8%, minimum 60%. [VERIFIED encoding / SOURCE density]
- Total: 2433 images, all with unique stems, at 41 unique dive sites (`site1` to `site41`). [VERIFIED]

Full statistics come from `scripts/validate_dataset.py`. See `reports/dataset_validation.md` / `.json` and section 7.

## 3. Official class mapping

There are 95 fine-grained classes with ids 1 to 95. The names are in `data/raw/coralscapesV2/id2label.json` and the colours in `label2color.json`. The dataset card also maps each class to one of the 39 legacy Coralscapes classes. The full table is in the dataset README (`data/raw/coralscapesV2/README.md`). [VERIFIED]

## 4. Binary task: coral = 1 [APPROVED, DEC-001]

> **Decision DEC-001 (2026-12-18).** The owner approved the recommended default in chat ("Approve proposal"):
> **coral = alive + bleached (44 ids); every other id = 0; unlabeled (id 0) = ignore (255).**
> It is recorded in `configs/config.yaml` (`binary_task`). This approves the software label definition only. Expert scientific validation of the borderline taxa (millepora, cirrhipathes, soft corals) is still a separate, open item.

The code (`src/data/class_mapping.py`) splits every coral-related id into four state groups. The groups are disjoint and, together with the non-coral set, cover all 95 ids. Unit tests check this against the real `id2label.json`.

| Group | Ids | Count |
|---|---|---|
| alive | 2, 15, 18, 21, 26, 29, 33, 35, 41, 42, 45, 48, 51, 54, 56, 59, 62, 65, 73, 76, 79, 82, 85, 91, 95 | 25 |
| bleached | 3, 16, 19, 27, 30, 36, 43, 46, 49, 52, 57, 60, 63, 66, 74, 77, 80, 83, 86 | 19 |
| dead | 4, 17, 20, 28, 31, 34, 37, 44, 47, 50, 53, 58, 61, 64, 67, 75, 81, 84, 87, 92 | 20 |
| algae_covered (coral) | 5, 6, 7, 8, 9, 10, 12 | 7 |
| non-coral (always 0) | 1, 11, 13, 14, 22, 23, 24, 25, 32, 38, 39, 40, 55, 68, 69, 70, 71, 72, 78, 88, 89, 90, 93, 94 | 24 |

**Recommended default: coral = alive + bleached (44 ids).** Everything else is 0, and unlabeled pixels (id 0) are **ignored** in loss and metrics.

Justification:
1. The app is meant to report "visible coral coverage". Bleached coral is still living tissue, and benthic surveys count it in live coral cover, so excluding it would undercount stressed reefs.
2. Dead skeletons (`* dead`) and algae-overgrown skeletons (`algae covered *`) are substrate, not living coral cover. The dataset's own legacy mapping already sends all `algae covered *` classes to "algae covered substrate".
3. Including dead coral blurs a visual boundary that is genuinely ambiguous (dead coral versus rubble versus hard substrate), which would make the binary label noisier.
4. Borderline cases included as "alive": `millepora` (fire coral, a hydrozoan, not a scleractinian), `cirrhipathes` (black coral), and soft corals (`leather coral`, `nephtheidae`, `xeniidae`, `soft coral (malacalcyonacea)`). They are standard parts of "coral cover" in most reef surveys, but a domain expert should confirm.
5. Unlabeled pixels (about 13% of pixels on average, per the authors) are not "known background". Mapping them to 0 would teach the model to call unannotated coral background. Ignoring them is the standard Cityscapes practice.

Alternatives, each one config switch (`binary_task.coral_states`, `binary_task.unlabeled_policy`):
- (B) alive only: "healthy live coral".
- (C) alive + bleached + dead: "any coral structure".
- (D) unlabeled → 0: matches the brief's wording "everything else = 0", but injects label noise.

The pixel share of each group per split is in section 7, so the class-imbalance cost of each option is visible.

## 5. Official splits [VERIFIED]

| Split | Images | Dive sites |
|---|---|---|
| train | 1790 | 34 |
| validation | 170 | 3 (site6: 32, site29: 4, **site30: 134**) |
| test | 473 | 5 (site1, site22, site23, site26, site34) |

- No duplicate stems across splits. A byte-identical image check runs in the validation script.
- **Test is site-disjoint** from train and validation.
- **Train and validation share `site30`** (55 train images and 134 validation images, 79% of validation). The validation score will therefore be optimistic, because the model has seen that site. Model selection (early stopping, checkpoint, loss choice) is still legitimate, but the validation set is not an unbiased estimate of performance. All final claims should rest on the test set, which is clean.

## 6. Training plan for this hardware [PROPOSAL / ESTIMATE]

- **Environment:** install a CUDA build of PyTorch in `.venv` (owner go-ahead needed). Use bf16 autocast, which Ampere supports, and cuDNN benchmark.
- **Model:** U-Net with 4 down/up levels, double conv + BN + ReLU, base 32. **7.76 M parameters**, counted programmatically for this layout. Output is 1 logit channel.
- **Input:** 256×512 (H×W), which keeps the dataset's 1:2 aspect ratio, so the default needs no distortion.
- **Preprocessing cache (big speed-up):** decoding a 2048×1024 PNG per sample per epoch is CPU-bound. Pre-resize once to 512×1024 (images bilinear, label ids nearest-neighbour) and store under `data/processed/`. That is about 2.8 GB uint8, which still leaves room for random scale/crop augmentations before the final 256×512.
- **Batch:** 8 at 256×512 with bf16 [ESTIMATE: fits in 4 GB with margin; confirmed in a smoke run]. Fall back to 4 plus gradient accumulation if out of memory.
- **DataLoader:** 4 workers, pinned memory, persistent workers. RAM is the limit (16 GB, about 4 GB free), so the cache is read from disk, not held in RAM.
- **Optimiser:** Adam at lr 1e-3 with ReduceLROnPlateau on val IoU (factor 0.5, patience 3). Early stopping with patience 8, max 60 epochs, best checkpoint on val IoU.
- **Loss comparison:** BCEWithLogits against BCEWithLogits + soft Dice, both with ignore-mask weighting. Same seed and config, one change per run.
- **Workflow:** smoke run (2% of data, 2 epochs, save/load checkpoint), then overfit one batch, then two full runs. Thermal guardrail: watch GPU temperature with `nvidia-smi` and back off near 85 °C.
- **Time** [ESTIMATE, to be measured]: roughly 1-3 min per epoch on the RTX 2050 with the cache, so a few hours for both runs. No claim before the smoke run measures it.

## 7. Validation results

Run on 2026-12-18 over all 2433 rows (about 80 s on CPU): `.venv\Scripts\python scripts\validate_dataset.py`. Result: **status PASS, 0 errors, 1 warning, exit code 0.** A smoke run (`--max-per-split 5`) also exited 0, and a missing dataset root exits 2 with a pointer to `docs/DATASET_SETUP.md`. Unit tests: `pytest tests`, **6 passed**. All of this is [VERIFIED].

- All 2433 images are RGB PNG 2048×1024, and every label is an `L`-mode PNG of the same size with values in 0..95.
- File names pair correctly, there are no duplicate stems, and nothing is byte-identical across splits.
- Classes present: train 95/95, validation 80/95, test 84/95.

Pixel shares, aggregated over all pixels of each split:

| Split | Unlabeled | Alive coral | Bleached | Dead | Algae-covered coral | **Coral (alive+bleached)** |
|---|---|---|---|---|---|---|
| train | 12.67% | 20.78% | 0.77% | 3.78% | 0.76% | **21.55%** |
| validation | 13.24% | 10.79% | 1.12% | 7.67% | 0.11% | **11.91%** |
| test | 15.00% | 11.05% | 1.01% | 2.95% | 0.33% | **12.06%** |

Observations:
- **Coral is the minority class**: about 12-22% of all pixels, and about 14-25% of the labelled ones. Pixel accuracy will look good even for a weak model, which is the reason for IoU/Dice and a Dice term in the loss.
- Train has about twice the coral share of validation and test, a **distribution shift** between sites that should be expected to cost some performance on test.
- The largest classes are background/water, hard substrate, sand and `porites alive`.
- Each image has between 0% and 40% unlabeled pixels (mean 12.7-15.0%), consistent with the authors' "minimum 60% density".

**Warning, duplicate test frame:** `site23_000152_017682` and `site23_000097_017682` are byte-identical images with **different label files**. The fine-label agreement between them is 80.2%, but **binary agreement (alive+bleached) is 99.8%** on pixels labelled in both. Coral share is 3.9% against 4.0%. This is a free inter-annotation consistency check: the binary task is much less ambiguous than the 95-class one. Proposal: keep both rows, since the official split is unchanged, and note that one image counts twice in the test mean.

Leakage checks beyond the file level:
- No stem index spans two splits.
- For the 55 train and 134 validation images of site30, the minimum perceptual-hash (aHash 32×16) distance is 70/512, about the same as the closest pair *within* validation (73/512). So there are **no near-duplicate frames** across train and validation, only the same site.

## 8. Dataset and licensing issues

1. **License: Apache-2.0** (dataset card and Hub tag). The original Coralscapes (v1) is also Apache-2.0. This is permissive and allows commercial use, but requires keeping the license text and attribution, and stating modifications. [VERIFIED card / SOURCE]
   - Apache-2.0 is a software license applied to data. It is unusual but clear enough. The repo has no NOTICE file.
   - The authors request citation of both papers (CoralscapesV2, ECCV 2026 Workshop; Coralscapes, arXiv 2503.20000).
2. **Paper and project website are CC BY-SA 4.0**, a different license from the dataset. Figures copied from the paper or website into the presentation need attribution, and derived figures inherit share-alike. Figures the project makes from the data itself fall under Apache-2.0 attribution only. [SOURCE]
3. **Site-count inconsistency:** the card says 41 sites (34+3+5 = 42, because site30 is counted twice), the project page says 55 sites, and the files contain **41 unique site ids**. The project uses the file evidence. [VERIFIED files]
4. **Split leakage:** train and validation share site30 (section 5). The official split is kept as the brief requires, and the limitation is documented.
5. **Location:** the card says "Red Sea region". Countries are **not stated** in the data. The project page lists affiliations in Djibouti, Jordan, Eritrea and Sudan, so do not claim "Egyptian Red Sea" for this dataset. [SOURCE]
6. **People in images:** class 39 "human" (divers) exists. Faces are probably not identifiable at survey distance, but the sample images chosen for the app should avoid close-up people.
7. **Duplicate test frame with two different annotations** (section 7). It is minor, but it should be reported upstream to the authors. Opening an issue on the Hub is an external post and needs the owner's OK.
8. **Label semantics:** health states are annotated "where visually distinguishable". The binary mask measures visible coral area, not health, which is consistent with the planned app disclaimer.

## 9. Governance conflict (for the owner)

`D:\Downloads\CLAUDE.md` (the project constitution) applies to every folder under `D:\Downloads`, including `D:\Downloads\CoralVision-AI`.
- It requires Phase 00 (bootstrap) to be approved before any product discovery or implementation. **No `management/` state exists, so Phase 00 has not started.**
- It also requires owner approval for scope, technology choices, external data use and scientific criteria.
- The CoralVision brief, on the other hand, asks to proceed autonomously after Phase 2.

This session did only what the owner explicitly approved: read-only investigation, downloading the public dataset, and a validation script plus tests. The owner must choose:
- (a) CoralVision is a **separate academic project**: move it outside `D:\Downloads` (for example `D:\Projects\CoralVision-AI`) with its own short `CLAUDE.md`, so the constitution's gates don't apply.
- (b) CoralVision is the **segmentation module** of the graduation project (PROJECT_CONTEXT lists "coral segmentation" in the pipeline): then it falls under the constitution and Phase 00 must come first.
- (c) Keep it here and record a written exemption or amendment in the constitution.

> **Decision DEC-002 (2026-12-18).** The owner chose option (a), "Separate project", in chat. The project was moved from `D:\Downloads\CoralVision-AI` to `D:\Projects\CoralVision-AI`. It now has its own `CLAUDE.md` and is no longer under the `D:\Downloads` graduation-project constitution, which was left unchanged.
