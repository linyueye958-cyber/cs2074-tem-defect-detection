# TEM irradiation defect detection

Code for the CS 2074 Computer Vision semester project by Yueye Lin and Yanzhong Jiang.

## Final experiment

The final system detects **dislocation loops, black dots, and dislocation line segments**. The base Faster R-CNN uses 512 px tiles. The final system fuses black-dot detections from the base model and two additional detectors trained on the expanded annotation pool. Loop and line outputs come from the base detector.

| Reviewed test target | Labeled boxes | AP50 |
| --- | ---: | ---: |
| Dislocation loop | 252 | 0.827 |
| Black dot | 120 | 0.775 |
| Dislocation line segment | 177 | 0.343 |
| Three-class mean | | 0.648 |

On the same reviewed test labels, the base model scored 0.693 for black dots and 0.621 for the three-class mean. The test line annotations were visually reviewed in one pass. Some candidate locations originated from model suggestions, and faint or overlapping traces remain ambiguous. AP50 measures box localization for local segments. See [final metrics](results/final_test_reviewed.json) and the [final workflow](status_update/line_loop_reframe/README.md).

## October status update experiment

The rest of this page documents the earlier exploratory detector and its open-loop, closed-loop, and black-dot categories.

## Task and data

The project's labels describe **visible morphology**:

| Label | Working visual definition |
| --- | --- |
| `open_loop` | Hollow round or elliptical feature with a visible boundary. |
| `closed_loop` | Filled, elongated elliptical feature; an extreme case resembles a short thick dark bar. |
| `black_dot` | Compact dark spot. |

Dislocation lines are outside the current detection scope. These morphology labels are **not interchangeable** with the public dataset's crystallographic `<111>` and `<100>` loop labels. The images come from the [FeCrAl dataset](https://doi.org/10.6084/m9.figshare.8266484), associated with [Shen et al., *Computational Materials Science* 199, 110576 (2021)](https://doi.org/10.1016/j.commatsci.2021.110576).

The images, reviewed CVAT annotations, and trained weights are not included in this code repository. Place your authorized copies in `data/` as described in [data/README.md](data/README.md). The current annotation version has 165 images and 12,192 boxes after excluding 427 regions judged to be outside the three target classes. The remaining annotations are still under review; do not treat them as fully expert-adjudicated ground truth.

## Setup

Tested on Python 3.11, PyTorch 2.5.1, torchvision 0.20.1, and Pillow 13.0.0. A CUDA GPU is useful but not required. Install PyTorch and torchvision using the [official PyTorch selector](https://pytorch.org/get-started/locally/) for your machine, then install Pillow:

```bash
python -m pip install "Pillow>=10,<14"
```

CPU and CUDA wheels differ; `requirements.txt` records the tested package versions but cannot select the right CUDA build for every machine.

## Validate and train

After adding the data files:

```bash
python validate_data.py
python train.py --steps 800 --tile-size 512 --stride 512 --anchor-profile small \
  --eval-split val --eval-tiles 32 --output runs/baseline
```

On PowerShell, enter the `train.py` command on one line or use PowerShell's own line continuation. The first run downloads torchvision's COCO pretrained Faster R-CNN weights. The script replaces the classifier with background plus the three morphology classes. It trains with SGD (learning rate 0.002, momentum 0.9, weight decay 0.0005) and saves a checkpoint and validation predictions under `runs/`.

`splits/filename_grouped_candidate.csv` keeps images from the same **filename-inferred** series in one split: 145 train, 8 validation, and 12 reserved test images. The series are not verified acquisition IDs. Model selection should use validation images only; keep the test split untouched until the method is settled. The code evaluates 512×512 tiles and reports a custom 101-point interpolated AP50, precision, recall, and F1. It is not the full COCO AP@[.50:.95] metric.

To resume an interrupted run, pass `--resume runs/baseline/checkpoint.pt --steps N` with the same data, split, and model options. `--steps N` means **N additional steps**.

## First exploratory baseline

The initial run used 800 steps on an RTX 3050 Laptop GPU and evaluated the 8-image validation series (32 tiles):

| Class | GT boxes | AP50 | Precision at score 0.25 | Recall at score 0.25 |
| --- | ---: | ---: | ---: | ---: |
| Open loop | 433 | 0.662 | 0.534 | 0.751 |
| Closed loop | 47 | 0.044 | 0.057 | 0.043 |
| Black dot | 168 | 0.537 | 0.245 | 0.810 |

Mean AP50 was **0.414**. Closed loops are the main failure: only 2 of 47 validation ground-truth boxes matched correctly at score 0.25 and IoU 0.5. This result is exploratory because the validation set is small, the grouping is heuristic, and annotation consistency is still being checked. The original paper's physical-label task is different, so its scores are not a direct comparison. Machine-readable run metadata is in [results/baseline_2026-10-29.json](results/baseline_2026-10-29.json).

## Reproduction notes

- The public archive is expected to contain `DataSetFinal/images/*.jpg`.
- The CVAT export must be `CVAT for images 1.1` XML and use the exact labels `open_loop`, `closed_loop`, and `black_dot` for active boxes.
- The script converts CVAT `xtl, ytl, xbr, ybr` coordinates directly into torchvision `x_min, y_min, x_max, y_max` boxes.
- Source series groups are candidates inferred from filenames. Verify them against acquisition metadata before reporting generalization.
- Two tiny boxes in the train split are excluded from tiling because they are under two pixels wide or high after clipping; `validate_data.py` still counts them in the XML.
