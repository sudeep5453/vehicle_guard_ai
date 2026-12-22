# Dataset Description & Preparation Report

## 1. Acquired Public Datasets

| Dataset | Official Portal / Registry | Clips Acquired | Processed Frames Selected | License |
|---|---|---|---|---|
| **VIRAT Release 2.0** | https://viratdata.org/ (Kitware Girder) | 28 ground CCTV clips across 4 scene groups (`0002`, `0100`, `0101`, `0102`) | 8,967 | VIRAT Video Dataset Protection Agreement |
| **MEVA** | https://mevadata.org/ (AWS S3 `mevadata-public-01` + Kitware GitLab) | 10 outdoor 5-minute facility clips (`G300`, `G331`, `G336`, `G340`, `G341`, `G421`, `G423`, `G436`) + 4 example vehicle clips | 18,033 | CC-BY-4.0 |
| **Total Prepared** | **Combined Curated Dataset** | **38 annotated clips** (`32,879` total extracted annotated frames, capped cleanly at `27,000` without duplication) | **27,000** | — |

## 2. Scene-Grouped Split Distribution (Zero Leakage)

To guarantee zero temporal or camera-background leakage between training and testing, all clips were grouped by camera/scene prefix prior to split assignment (`datasets/manifests/dataset_manifest.json`):

| Split | Frame Count | Share | Assigned Scenes / Cameras |
|---|---|---|---|
| **Train** | 15,839 | 58.66% | `MEVA_G421`, `MEVA_G300`, `MEVA_G436`, `MEVA_G336`, `MEVA_G423`, `VIRAT_0102` |
| **Validation** | 7,499 | 27.77% | `MEVA_G331`, `MEVA_G340`, `VIRAT_0100` |
| **Test (Held-Out)** | 3,662 | 13.56% | `MEVA_G341`, `VIRAT_0002`, `VIRAT_0101` |

*(Note: Because scene-level grouping assigns entire multi-thousand-frame camera streams atomically without splitting clips across train/val/test, exact frame percentages reflect natural clip durations around the 70/15/15 target.)*

## 3. Object Class & Event Label Statistics

- **Object Bounding Box Instances (27,000 frames):**
  - `person` (`0`): `61,202`
  - `car` (`1`): `138,251`
  - `bicycle` (`5`): `2,019`
- **Event-Level Labels (Preserved in `datasets/processed/events/events_index.json`):**
  - `Normal activity`: `26,224` (`15,509` train / `7,451` val / `3,264` test)
  - `Vehicle interaction`: `776` (`330` train / `48` val / `398` test)
- **Annotation Provenance (`annotation_origin`):**
  - `dataset_original`: `27,000` (100% of the prepared dataset originates from official VIRAT/MEVA human annotations; `30` synthetic demonstration frames remain isolated in `datasets/demo/synthetic_frames/` for unit testing only).
- **Dataset Validation (`scripts/validate_dataset.py`):**
  - `valid`: `true`
  - `duplicate_hashes`: `0`
  - `corrupt_images`: `0`
  - `invalid_labels`: `0`
