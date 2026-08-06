# NET-MIL: Dual-Branch Multi-Task Multiple Instance Learning for Neuroendocrine Tumor Whole-Slide Image Analysis

NET-MIL is a dual-branch multi-task multiple instance learning framework for slide-level prediction of neuroendocrine tumor grade and Chromogranin A (CgA) status from routine H&E-stained whole-slide images (WSIs).

The framework uses task-specific tile-level representations and attention-based MIL aggregation. The Grade branch uses ConvNeXt-Small features, and the CgA branch uses EfficientNet-B3 features. The two branches are jointly optimized to infer complementary pathological phenotypes from the same H&E WSI.

## Overview

The repository contains code for:

- WSI tissue segmentation, tiling, quality control, and feature extraction.
- Feature-based dual-branch multi-task MIL training.
- Three-fold cross-validation for model and threshold selection.
- Final test-set evaluation using fixed task-specific decision thresholds.
- Case-level evaluation with AUC, accuracy, sensitivity, specificity, confusion matrices, and ROC curves.

## Repository Structure

```text
.
├── data/
│   ├── README.md
│   ├── demo/
│   │   ├── README.md
│   │   └── manifest_train_demo.csv
│   └── manifests/
│       └── manifest_features_template.csv
├── extract_features_alltiles.py   # WSI segmentation, tiling, QC, and feature extraction
├── model.py                       # Attention MIL and dual-branch multi-task MIL models
├── train.py                       # Dual-branch multi-task MIL training
├── eval_multitask_best.py         # Cross-validation and fixed-threshold evaluation
├── environment.yml                # Conda environment specification
├── requirements.txt               # Python dependency list
├── .gitignore                     # Excludes private data and large generated files
└── README.md
```

## Environment

The software environment can be created from the provided Conda environment file:

```bash
conda env create -f environment.yml
conda activate wsi_mil
```

The main dependencies include PyTorch, torchvision, OpenSlide, OpenCV, h5py, NumPy, pandas, scikit-learn, matplotlib, TensorBoard, Pillow, and Shapely.

## Data Availability

A de-identified public subset of 39 H&E-stained whole-slide images and
accompanying slide-level labels has been deposited as an unpublished Zenodo
draft.

Link: [https://zenodo.org/records/21815070?preview=1&token=eyJhbGciOiJIUzUxMiIsImlhdCI6MTc4NTk3OTg0NywiZXhwIjoxNzkzNzUwMzk5fQ.eyJpZCI6IjcwMzEwZmU2LTNhYTktNDEzNy1hYzJjLWVjODI4ODY2NzQxOSIsImRhdGEiOnt9LCJyYW5kb20iOiJmODA5MTEyOTY3MGNlYTc1YTgyNTkxM2RkNGU2MTIwMSJ9.i0Vz6XUr4JM0U4Df9zIKPX7LNowPHr1IG2Mv6Uxud-VLda6SmJGePSd2GLdo0xsYuVgGIavElBB8hWUycwhtRw](https://zenodo.org/records/21815070?preview=1&token=eyJhbGciOiJIUzUxMiIsImlhdCI6MTc4NTk4MDEyNywiZXhwIjoxNzkzNzUwMzk5fQ.eyJpZCI6IjQxNDAwOWFiLThiYzYtNDdiNC04NTgxLTM3YzYxMjkyZTljNyIsImRhdGEiOnt9LCJyYW5kb20iOiIzODZlNGYwZDg0NTZjMTRiYmJmNWIzMTZiOTMwZGFkYiJ9.Am0GHI6NhJ17Vby0sc2LCJv_Vcz_KsgdIGx1hdoCNlaAuRhUR7R4wGRCtqBHDpwuBgAvryADCxJRvZLLJHSBzA)

## Input Manifest

### Feature Extraction Manifest

`extract_features_alltiles.py` expects a CSV file with at least the following columns:

```csv
slide_id,label,path
CASE_001,0,/path/to/CASE_001.svs
CASE_002,1,/path/to/CASE_002.svs
```

Accepted WSI path column names include:

```text
path, svs_path, address, filepath, file
```

Rows are grouped by `slide_id`, allowing multiple WSI paths to be associated with the same case when needed.

### Training and Evaluation Manifest

`train.py` and `eval_multitask_best.py` expect a manifest with Grade labels, CgA labels, and three-fold cross-validation assignments:

```csv
slide_id,label,label_cga,fold-0,fold-1,fold-2,split
CASE_001,0,1,training,validation,training,trainval
CASE_002,1,0,validation,training,training,test
```

Required columns:

- `slide_id`: case or slide identifier.
- `label`: binary Grade label for the Grade branch.
- `label_cga`: binary CgA label for the CgA branch.
- `fold-0`, `fold-1`, `fold-2`: three-fold cross-validation assignments.

Optional column:

- `split`: samples marked as `test` are used as the independent internal test set.

## Feature Bags

NET-MIL uses task-specific feature bags:

```text
Grade branch: ConvNeXt-Small features, 768 dimensions
CgA branch:   EfficientNet-B3 features, 1536 dimensions
```

The training and evaluation scripts operate on pre-extracted H5 feature bags. Each feature file is expected to contain at least:

```text
features
coords
```

Expected feature directory layout:

```text
features_g/
└── CASE_001/
    └── CASE_001_features.h5

features_cga/
└── CASE_001/
    └── CASE_001_features.h5
```

The released feature extraction script provides WSI tiling, tissue filtering, QC generation, and H5 feature export. The final reported NET-MIL configuration uses ConvNeXt-Small feature bags for the Grade branch and EfficientNet-B3 feature bags for the CgA branch.

Example feature extraction command for EfficientNet-B3 CgA features:

```bash
python extract_features_alltiles.py   --csv data/manifest_features.csv   --out_dir features_cga   --backbone efficientnet_b3   --imagenet   --tile_um 1024   --out_size 224   --batch_size 64   --workers 4   --default_mpp 0.5
```

## Model

The main model is `MultiTaskTwoBranchMIL` in `model.py`.

```text
Grade feature bag  -> Grade MIL branch -> Grade logits and probabilities
CgA feature bag    -> CgA MIL branch   -> CgA logits and probabilities
```

Each branch projects tile-level features into a task-specific embedding space, aggregates them with gated-attention MIL, and applies an independent prediction head for slide-level classification.

## Training and Model Selection

Three-fold cross-validation is used on the development cohort to select the hyperparameter setting and task-specific decision thresholds. In this implementation, the predefined hyperparameter settings are indexed internally. The final configuration reported in the manuscript corresponds to `hp1`.

Train one cross-validation fold:

```bash
python train.py \
  --manifest data/manifest_train.csv \
  --fold 0 \
  --data_dir_g features_g \
  --data_dir_cga features_cga \
  --input_feature_size_g 768 \
  --input_feature_size_cga 1536 \
  --workers 4 \
  --max_epochs 100
```

Run all three folds:

```bash
for f in 0 1 2; do
  python train.py \
    --manifest data/manifest_train.csv \
    --fold $f \
    --data_dir_g features_g \
    --data_dir_cga features_cga \
    --input_feature_size_g 768 \
    --input_feature_size_cga 1536 \
    --workers 4 \
    --max_epochs 100
done
```

After hyperparameter selection, train the final model on the full trainval set using the selected configuration:

```bash
python train.py \
  --manifest data/manifest_train.csv \
  --full_training 1 \
  --data_dir_g features_g \
  --data_dir_cga features_cga \
  --input_feature_size_g 768 \
  --input_feature_size_cga 1536 \
  --workers 4 \
  --max_epochs 100
```

The independent test set is not used for hyperparameter tuning or threshold selection.


## Evaluation

Final evaluation is performed using fixed task-specific thresholds selected from cross-validation validation predictions.

```bash
python eval_multitask_best.py   --manifest data/manifest_train.csv   --data_dir_g features_g   --data_dir_cga features_cga   --input_feature_size_g 768   --input_feature_size_cga 1536   --fold_ckpt "runs/fold_{fold}*/best_checkpoint.pt"   --full_ckpt "runs/full_dataset*/best_checkpoint.pt"   --out_dir eval_outputs   --out_prefix eval_twotask   --threshold_strategy youden   --fixed_from cv_overall
```

With `--fixed_from cv_overall`, validation predictions from the three cross-validation folds are aggregated to determine fixed Grade and CgA thresholds. These fixed thresholds are then applied to the independent internal test set.

The test set and external validation cohorts are used only for final evaluation.

## Reproducibility

The training script fixes random seeds for Python, NumPy, and PyTorch, and uses deterministic CuDNN settings where applicable.

The reported configuration follows a fixed evaluation protocol:

```text
three-fold cross-validation -> hyperparameter and threshold selection
full trainval training      -> final model fitting
independent test set        -> fixed-threshold evaluation
external cohorts            -> fixed-threshold external validation
```

## Data Availability

Raw whole-slide images and patient-level clinical data are not included in this repository due to institutional data-sharing policies and privacy restrictions. De-identified summary data and additional materials may be made available upon reasonable request and subject to institutional approval.

Large files such as WSIs, extracted feature bags, trained model weights, TensorBoard logs, and evaluation outputs are not tracked in this repository.

Ignored large-file patterns include:

```text
*.svs
*.tif
*.tiff
*.h5
*.pt
*.pth
runs/
checkpoints/
features_g/
features_cga/
eval_outputs/
```
## Citation

This repository accompanies an ongoing manuscript on NET-MIL. Citation information will be updated after publication.

For now, please refer to the repository as:

```text
NET-MIL: A Multi-Task Multiple Instance Learning Approach for Whole Slide Image-Based Prognostic Stratification of Neuroendocrine Tumors
```

