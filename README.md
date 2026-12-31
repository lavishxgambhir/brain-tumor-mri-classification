# Brain tumour MRI classification

[![tests](https://github.com/lavishxgambhir/brain-tumor-mri-classification/actions/workflows/tests.yml/badge.svg)](https://github.com/lavishxgambhir/brain-tumor-mri-classification/actions/workflows/tests.yml) ![Python 3.13](https://img.shields.io/badge/python-3.13-blue) ![PyTorch 2.11](https://img.shields.io/badge/PyTorch-2.11-ee4c2c) [![License: MIT](https://img.shields.io/badge/code%20license-MIT-green)](LICENSE) [![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)

Given one 2D brain MRI image, this project predicts one of four classes: **glioma**, **meningioma**, **pituitary tumour** or **no tumour**.

We train two models on the same data and compare them:

- a **small CNN built from scratch**, as a baseline;
- **EfficientNet-B0**, already trained on ImageNet and then fine-tuned on MRI images.

We then use **Grad-CAM** heatmaps to see which part of the image each model relied on.

> **Not a medical device.** This is an educational project on public images. It has not been clinically validated and must not be used for diagnosis.

**Contents:** [Results](#results) · [How it works](#how-it-works) · [What the models look at](#what-the-models-look-at) · [Known weakness](#known-weakness-small-images) · [Setup](#setup) · [Run it](#run-it) · [Project structure](#project-structure) · [Limitations](#limitations) · [Authors](#authors) · [Licence](#licence-and-attribution)

## Results

Measured on 612 test images that were not used for training or for choosing the models.

| | Baseline CNN | EfficientNet-B0 |
|---|---|---|
| **Macro recall** (95% interval) | 0.803 (0.769–0.832) | **0.916** (0.893–0.940) |
| Accuracy | 0.799 | **0.922** |
| Macro AUC | 0.929 | **0.990** |
| Tumours wrongly called "no tumour" | 41 of 509 | **10 of 509** |
| Parameters | 389,924 | 4,012,672 |

**Why recall comes first.** Recall asks: of all the real gliomas, how many did the model find? A missed tumour is the most serious mistake here, so this matters more than plain accuracy. *Macro* recall is the average over the four classes, so a large class cannot hide a weak one.

| Recall per class | Baseline CNN | EfficientNet-B0 |
|---|---|---|
| Glioma | 0.761 | **0.947** |
| Meningioma | 0.654 | **0.862** |
| No tumour | 0.854 | **0.922** |
| Pituitary | **0.941** | 0.935 |

In the confusion matrices below, rows and columns are the true and predicted classes, and the diagonal holds the correct predictions.

![Confusion matrices of both models on the test set](reports/results/confusion_matrices_test.png)

## How it works

```mermaid
flowchart LR
    A[7,200 images<br/>from Kaggle] --> B[Remove copies and<br/>conflicting labels]
    B --> C[4,087 images<br/>split 70/15/15]
    C --> D[Crop, pad,<br/>resize to 224×224]
    D --> E[Train both<br/>models]
    E --> F[Evaluate on<br/>the test set]
    E --> G[Grad-CAM<br/>heatmaps]
```

### 1. Clean the data

We use the [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) from Kaggle. It comes with its own training and test folders, but **989 of its 1,600 test images have a near-exact copy in the training folder**. A model can score well on those by remembering them, so results on the original split look better than they should.

Many copies are flipped, rotated or saved again, so comparing files byte by byte does not find them. We compare *perceptual hashes*, which are short fingerprints of how an image looks, in all 8 flips and rotations. We then confirm matches by comparing the pixels.

After removing copies and images filed under two labels, **4,087 of 7,200 images remain**.

### 2. Split it fairly

Images that look related, such as neighbouring slices, are put in one group, and a group is never divided between splits. The build stops with an error if a related pair ends up in two different splits.

| | Glioma | Meningioma | No tumour | Pituitary | Total |
|---|---|---|---|---|---|
| Train | 1,056 | 608 | 482 | 715 | **2,861** |
| Validation | 227 | 130 | 104 | 153 | **614** |
| Test | 226 | 130 | 103 | 153 | **612** |

### 3. Prepare each image

1. Convert to greyscale.
2. Crop to the head, dropping empty background and small burned-in text.
3. Pad to a square, so that resizing does not stretch the anatomy.
4. Resize to 224×224 and normalise with the ImageNet mean and standard deviation.

Training images also get small random changes: horizontal flip, rotation up to 10°, brightness and contrast up to 10%, and lower resolution. Validation and test images do not.

### 4. Train two models

**Baseline CNN.** Four blocks of convolution, batch normalisation, ReLU and max pooling, followed by average pooling and one linear layer.

**EfficientNet-B0.** Trained in two stages:

1. For 5 epochs only the new final layer learns, while the pretrained layers stay frozen. This keeps the untrained layer from damaging useful features.
2. Then the whole network is fine-tuned, with a learning rate 10 times lower for the pretrained layers.

Both use AdamW and a class-weighted loss, so that rarer classes count as much as common ones. For each model we keep the epoch with the best **validation** macro recall. Training never loads the test set.

## What the models look at

Grad-CAM colours the areas that pushed the model towards its answer. These are correct EfficientNet-B0 predictions:

![Grad-CAM heatmaps for correct EfficientNet-B0 predictions](reports/gradcam/efficientnet_b0_correct.png)

- **EfficientNet-B0:** in the glioma and meningioma examples we inspected, the heatmap usually sits on the visible tumour.
- **Baseline CNN:** the heatmap is often scattered over the skull and the image edge, which suggests that it relies on the wrong cues.

A heatmap shows where the evidence is, not why the model decided. The dataset has no tumour outlines, so we could only judge the overlap by eye.

## Known weakness: small images

In this dataset, most "no tumour" images are small, while most tumour images are large. A model can therefore learn "small image means no tumour", which has nothing to do with medicine. This is called a *shortcut*.

We lowered the resolution of random training images to discourage it, but the problem remains:

| Tumours called "no tumour" | Small originals (under 400 px) | Large originals |
|---|---|---|
| Baseline CNN | 28 of 42 (67%) | 13 of 467 (2.8%) |
| EfficientNet-B0 | 6 of 42 (14%) | 4 of 467 (0.9%) |

EfficientNet-B0 is roughly 17 times more likely to miss a tumour in a small image. The headline scores do not show this. The [technical report](docs/technical_report.md#12-resolutionsource-shortcut-and-failure-modes) looks at the six missed cases one by one.

## Setup

You need Python 3.13. To train you also need an NVIDIA GPU; the published results used an RTX 4070 Laptop with 8 GB. The tests run without a GPU.

```powershell
git clone https://github.com/lavishxgambhir/brain-tumor-mri-classification.git
cd brain-tumor-mri-classification
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

- **Linux or macOS:** activate with `source .venv/bin/activate`.
- **No GPU:** replace `cu128` with `cpu` in the PyTorch line.

Check the installation:

```powershell
python -m pytest
```

The tests use made-up images, so they do not need the dataset. Two tests need the trained models and skip themselves without them, so expect `102 passed, 2 skipped`. The first run downloads the pretrained EfficientNet-B0 weights.

## Run it

### Train everything yourself

First create a Kaggle API key (kaggle.com, Settings, API) and save it as `.kaggle/kaggle.json` in your home folder. Never commit this file. Then run these from the project folder, in this order:

```powershell
python scripts/download_data.py          # download the dataset
python scripts/scan_raw.py               # check that every image opens
python scripts/duplicate_study.py        # find copies and related images
python scripts/build_manifest.py         # remove copies, then split
python scripts/preprocessing_check.py    # crop, resize and cache the images
python scripts/train.py configs/baseline.json
python scripts/train.py configs/efficientnet_b0.json
python scripts/evaluate.py outputs/baseline outputs/efficientnet_b0
python scripts/gradcam_report.py outputs/baseline outputs/efficientnet_b0
```

Training took about 11 minutes for the baseline and 7 minutes for EfficientNet-B0. Add `--resume` to a training command to continue after an interruption. The last two commands overwrite the files in `reports/`.

### Classify one image with the trained models

The trained models are attached to the [v1.0.0 release](https://github.com/MehardeepS30/brain-tumor-mri-classification/releases/tag/v1.0.0) in Mehardeep's repository. Save `efficientnet_b0_best.pt` as `outputs/efficientnet_b0/best.pt`, then:

```python
import torch
from PIL import Image

from brain_tumor.classes import CLASS_NAMES
from brain_tumor.evaluate import load_selected_model
from brain_tumor.transforms import build_transforms

model, _ = load_selected_model("outputs/efficientnet_b0", "cpu")
image = build_transforms(train=False)(Image.open("my_image.jpg"))

with torch.no_grad():
    probabilities = torch.softmax(model(image[None]), dim=1)[0]

for name, p in zip(CLASS_NAMES, probabilities):
    print(f"{name}: {p:.1%}")
```

Loading a checkpoint can run code, so only use files from that release. Its `SHA256SUMS` file lets you check them.

## Project structure

```
src/brain_tumor/   the package: data cleaning, splits, transforms, models, training, evaluation, Grad-CAM
scripts/           one script per step, in the order shown above
configs/           training settings for each model
tests/             automated tests, also run by GitHub Actions
reports/           published metrics, plots and Grad-CAM figures
docs/              detailed write-ups
```

The dataset, trained models and logs are not stored in Git.

| Read more | What it covers |
|---|---|
| [Technical report](docs/technical_report.md) | Every method, formula and result in detail |
| [Data validation report](docs/data_validation_report.md) | How copies were found and the rules for removing them |
| [Training results](docs/training_results.md) | Learning curves and test analysis |
| [Model card](docs/model_card.md) | Intended use, performance and risks |

## Limitations

- **No patient IDs.** The dataset does not say which images belong to the same person, so one patient could still appear in both training and test data.
- **Image source is tied to the label.** See [small images](#known-weakness-small-images).
- **One training run and one split.** The intervals cover chance in the test set, not differences between training runs.
- **No outside test data.** Results on images from another hospital may be worse.
- **The test set has now been studied.** We examined its errors, so it should not be used to choose future models.

**Next steps:** test on data from another source, balance image sizes between classes, repeat training with several seeds, and measure heatmaps against real tumour outlines.

## Authors

- [@lavishxgambhir](https://github.com/lavishxgambhir)
- Mehardeep Singh, [@MehardeepS30](https://github.com/MehardeepS30)

The project was first published in [Mehardeep's repository](https://github.com/MehardeepS30/brain-tumor-mri-classification), which also holds the original commit history and the trained models.

## Licence and attribution

- **Code and documentation:** [MIT](LICENSE).
- **Dataset:** [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It combines the [figshare](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427), [SARTAJ](https://www.kaggle.com/sartajbhuvaji/brain-tumor-classification-mri) and [Br35H](https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection) collections. The figures in `reports/` contain cropped, resized and coloured versions of its images.
- **Pretrained weights:** EfficientNet-B0 starts from torchvision's ImageNet weights, which may have their own terms.
