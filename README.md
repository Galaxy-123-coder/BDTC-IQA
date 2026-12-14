# Image Quality Assessment: Investigating Layered Perceptual Discrepancies Using Stage-Specific Bhattacharyya Distance and Tanimoto Coefficient

This project runs on one selected dataset at a time, using a reference-disjoint **training/validation/test = 7:1:2** split.

The supported datasets are LIVE, CSIQ, TID2013, and KADID-10K. Support for multiple datasets means that one can be selected for each run; their samples are not mixed.

## Fixed Model

- A shared ImageNet-pretrained ResNet50; backbone parameters and BatchNorm statistics are frozen.
- Top-k=5, number of attention heads=4, and reduction ratio=16; Top-k positions are selected independently for the reference and distorted images.
- Original learnable fusion weights; crop scores are averaged.

## Core Files

```text
train.py                       # Training, validation-based selection, final testing, and result saving
options.py                     # Runtime arguments
models/BDTC.py                 # Network and its basic components
models/__init__.py
iqa_data.py                    # Original labels for the four datasets and reference-based 7:1:2 splitting
iqa_metrics.py                 # PLCC/SRCC/KRCC/RMSE and summaries across multiple seeds
iqa_logistic5.py               # Retains the existing five-parameter mapping implementation
dataloaders/paired_dataset.py   # Paired cropping, augmentation, and data loading
```

## Environment and Data

Install the dependencies in an environment with compatible PyTorch / torchvision versions:

```bash
pip install -r requirements.txt
```

The first model construction requires torchvision's ImageNet-pretrained ResNet50 weights, which must be cached in advance or available for download. Dataset images must be prepared separately.

The following subdirectory names are recognized under the data root by default:

| Dataset argument | Common subdirectory name | Original labels | Number of training/validation/test reference images |
|---|---|---|---|
| `live` | `LIVE` | Original DMOS MAT or LIVE.csv | 20/3/6 |
| `csiq` | `CSIQ` | Official DMOS workbook| 21/3/6 |
| `tid2013` | `TID_2013` | mos_with_names.txt or mos.txt | 17/3/5 |
| `kadid10k` | `Kadid10k` | dmos.csv | 57/8/16 |

The 7:1:2 split is performed at the reference-image level. All distorted images associated with the same reference image are assigned to the same subset; the numbers of distorted images do not necessarily follow an exact 7:1:2 ratio.
