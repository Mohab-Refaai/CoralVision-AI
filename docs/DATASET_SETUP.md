# Dataset setup: CoralscapesV2

Source: <https://huggingface.co/datasets/josauder/coralscapesV2> (project page <https://josauder.github.io/coralscapesv2/>).
License: Apache-2.0 (dataset card). Pinned revision: `7adf51d7a4e9e62c0f8913977f17d5fc3a0e38a4` (validated 2026-12-18).

Only the **default** configuration is needed (image + semantic label): 13 parquet shards, about 6.75 GB.
Do **not** download the `instances` config (about 6.9 GB, not needed) or the `sequences` config (about 206 GB).

## Automatic download (recommended)

```powershell
cd D:\Projects\CoralVision-AI
.venv\Scripts\python -c "from huggingface_hub import snapshot_download; snapshot_download('josauder/coralscapesV2', repo_type='dataset', revision='7adf51d7a4e9e62c0f8913977f17d5fc3a0e38a4', allow_patterns=['data/*.parquet','README.md','id2label.json','label2color.json','extended_metadata.json'], local_dir='data/raw/coralscapesV2')"
```

No Hugging Face token is required (the dataset is not gated). A token only raises rate limits.

## Manual download (if the automatic one fails)

1. Open <https://huggingface.co/datasets/josauder/coralscapesV2/tree/main>.
2. Download `id2label.json`, `label2color.json`, `extended_metadata.json`, `README.md` into `<ROOT>/`.
3. Download every file in `data/` (`train-0000{0..8}-of-00009.parquet`, `validation-00000-of-00001.parquet`,
   `test-0000{0..2}-of-00003.parquet`) into `<ROOT>/data/`.
4. Point the project at `<ROOT>` with one of:
   - `configs/config.yaml` → `dataset.root`
   - the environment variable `CORALVISION_DATA_ROOT`
   - `python scripts/validate_dataset.py --root <ROOT>`

## Verify

```powershell
.venv\Scripts\python scripts\validate_dataset.py
```

The script exits with code 0 and writes `reports/dataset_validation.{json,md}` with status PASS when the snapshot is complete and well formed.

## On-disk format (verified)

- Each parquet row has `image` and `label` structs `{bytes, path}`.
- `image`: RGB PNG, 2048×1024 (W×H), named `siteNN_SSSSSS_FFFFFF_leftImg8bit.png`.
- `label`: single-channel 8-bit PNG (PIL mode `L`), same size, named `..._gtFine_labelIds.png`.
  Each pixel value is a class id from 1 to 95 (`id2label.json`), and 0 means unlabeled.
- The dive site is the filename prefix (`siteNN`).
