# Few-Shot Prompt Learning for Open-Vocabulary Object Detection

[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.5+-ee4c2c.svg)](https://pytorch.org/)
[![WandB](https://img.shields.io/badge/Weights%20%26%20Biases-FFBE00?logo=WeightsAndBiases&logoColor=white)](https://wandb.ai/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Thesis Project**: Investigating the adaptability of foundational Vision-Language Models (VLMs) for object detection using prompt learning techniques in low-data regimes.

## 📌 Overview
This repository contains the implementation of my Master's Thesis. The goal is to enhance **GroundingDINO** (a state-of-the-art open-vocabulary detector) by integrating **Prompt Learning** (CoOp, LoCoOp) to specialize the model on novel domains with minimal supervision (Few-Shot).

### Key Features
* **Prompt-based Adaptation**: Extension of VLM baselines with learnable text prompts to avoid full fine-tuning.
* **Constraint-based Dataset Subsampling**: Developed an automated selection strategy using **Linear Programming (PuLP)** that selects the **minimal set of images**, satisfies the $n$-shot requirement, avoiding label redundancy and keeping the set compact.
* **Multi-Domain Evaluation**: Support for Roboflow datasets and COCO format.
* **MLOps Integration**: Full experiment tracking via **Weights & Biases**.

## 🛠️ Tech Stack
* **Core**: PyTorch, GroundingDINO (Baseline).
* **Prompt Learning**: CoOp (Context Optimization), LoCoOp.
* **Optimization**: PuLP (for n-shot annotation selection).
* **Data**: Roboflow API integration, COCO annotations.

## 📂 Repository Structure

```
├── src/ovd_prompt/          # Source code
│   ├── models/              # CoOp and LoCoOp versions of GroundingDINO
│   ├── data/                # Dataset download and n-shot image selection
│   ├── evaluation/          # COCO metrics, per dataset and per class
│   └── third_party/         # Training utilities from Open-GroundingDino
├── configs/                 # One file per experiment, listed in configs/README.md
├── scripts/                 # Training, evaluation and visualization
├── docs/results.md          # Results of all runs, and on each dataset
├── prompts/locoop_8shots/   # Trained prompts, selected images and scores
├── notebooks/               # Qualitative results, training and evaluation on Kaggle
└── baselines/yoloe/         # Evaluation of YOLOE, the alternative starting point
```

Good places to start reading:

* **CoOp**: `PromptLearner` and `GroundingDINOCoOp` in [`groundingdino_coop.py`](src/ovd_prompt/models/groundingdino_coop.py)
* **LoCoOp**: `loss_locoop` in [`groundingdino_locoop.py`](src/ovd_prompt/models/groundingdino_locoop.py), which uses the image-text similarities from [`locoop_transformer.py`](src/ovd_prompt/models/locoop_transformer.py)
* **n-shot selection**: [`nshot.py`](src/ovd_prompt/data/nshot.py)

GroundingDINO itself is not copied here. It is installed from a fixed commit of the [official repository](https://github.com/IDEA-Research/GroundingDINO).

## 🚀 Getting Started

Run all commands from the root of the repository.

### 1. Installation
Use Python 3.10 to 3.12. Install [PyTorch 2.7.0](https://pytorch.org/get-started/previous-versions/) for your CUDA version first, because GroundingDINO needs it to build. For example, for CUDA 12.6:

```bash
pip install torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu126
```

Then:

```bash
git clone https://github.com/boysack/Adapting-Vision-Language-Models-for-Open-Vocabulary-Object-Detection-through-Prompt-Learning.git
cd Adapting-Vision-Language-Models-for-Open-Vocabulary-Object-Detection-through-Prompt-Learning

pip install -c constraints.txt setuptools wheel
pip install -c constraints.txt --no-build-isolation git+https://github.com/IDEA-Research/GroundingDINO.git@856dde20aee659246248e20734ef9ba5214f5e44
pip install -c constraints.txt -e .
```

[`constraints.txt`](constraints.txt) lists the exact versions the code was tested with. Newer major versions of some packages, such as `transformers` 5, do not work.

GroundingDINO compiles one operation for the GPU, which needs a CUDA compiler of the same major version as PyTorch. If the build fails, or no compiler is available, skip this step by hiding the GPU during the installation. The code then uses the PyTorch version of the operation:

```bash
CUDA_VISIBLE_DEVICES="" pip install -c constraints.txt --no-build-isolation git+https://github.com/IDEA-Research/GroundingDINO.git@856dde20aee659246248e20734ef9ba5214f5e44
```

### 2. Weights and datasets
```bash
mkdir -p weights
wget -P weights https://github.com/IDEA-Research/GroundingDINO/releases/download/v0.1.0-alpha2/groundingdino_swinb_cogcoor.pth
cp roboflow_datasets_info_template.json roboflow_datasets_info.json
```

Add your Roboflow API key to `roboflow_datasets_info.json` (see [Guides](#guides)). The [Roboflow 20VL-FSOD](https://universe.roboflow.com/rf20-vl-fsod) datasets are downloaded to `datasets/` on the first run.

### 3. Training
```bash
python scripts/train.py \
  --config_file configs/coop/after_text.py \
  --make_runs_comparable \
  --save_results \
  --save_log \
  --wandb_log
```

`--make_runs_comparable` sets the random seed (`--seed`, 42 by default); without it every run is different. `--wandb_log` needs a Weights & Biases account and can be left out.

Results are saved in `results/<dataset>/<experiment name>/`. The experiment name is printed when training starts. The available experiments are listed in [`configs/README.md`](configs/README.md).

### 4. Evaluation
A trained prompt:
```bash
python scripts/evaluate.py \
  -c configs/coop/after_text.py \
  -p weights/groundingdino_swinb_cogcoor.pth \
  -e <experiment name> \
  --prompt_checkpoint_name prompt_checkpoint_best.pth
```

The zero-shot baseline, where the experiment name must end in a run number:
```bash
python scripts/evaluate.py \
  -c configs/baseline/groundingdino_swinb.py \
  -p weights/groundingdino_swinb_cogcoor.pth \
  -e groundingdino-swin_B-0
```

The metrics of each dataset, and their average, are saved in `results/valid/_mtr-<experiment name>.csv`.

### 5. Retraining the best configuration
```bash
export ROBOFLOW_API_KEY=<your key>
python scripts/reproduce.py
```

This trains the best LoCoOp configuration on each dataset, and saves the prompts, the selected images and the scores in `prompts/locoop_8shots/`. The original training took about 20 hours in total, so the script can be stopped and started again, or limited to some datasets with `--datasets`. With `--gpus 0 1`, two datasets are trained at the same time. [`reproduce_on_kaggle.ipynb`](notebooks/reproduce_on_kaggle.ipynb) runs it on Kaggle.

The prompts obtained in this way are already included, so the best configuration can be evaluated without training:
```bash
python scripts/evaluate.py \
  -c configs/locoop/after_text_csc_8shots.py \
  -p weights/groundingdino_swinb_cogcoor.pth \
  -e locoop_8shots-0 \
  --prompts_folder prompts/locoop_8shots
```

Add `--split test` to use the test images, which were not used to select the prompts. [`evaluate_on_kaggle.ipynb`](notebooks/evaluate_on_kaggle.ipynb) runs both evaluations on Kaggle.

## 📊 Results

With 8 shots, prompt learning about doubles the average precision of the zero-shot baseline. On the test images of the 20 datasets, which were not used to train or select the prompts:

| Method               | Shots | Test mAP (avg) | Datasets improved |
| -                    | -     | -              | -                 |
| Baseline (Zero-Shot) | 0     | 18.58          | -                 |
| LoCoOp               | 8     | __36.71__      | 18 of 20          |

These are the results of the prompts in [`prompts/locoop_8shots`](prompts/locoop_8shots).

### Validation results

The experiments of the thesis were evaluated on the validation images, which were also used to select the checkpoints:

| Method               | Shots | Validation mAP (avg) | Config |
| -                    | -     | -         | -      |
| Baseline (Zero-Shot) | 0     | 17.63     | [`baseline/groundingdino_swinb.py`](configs/baseline/groundingdino_swinb.py) |
| CoOp                 | 8     | 37.77     | [`coop/after_text_csc.py`](configs/coop/after_text_csc.py) with `shots = 8`, `epochs = 100` and `eval_log_step = 1` |
| LoCoOp               | 8     | __38.11__ | [`locoop/after_text_csc_8shots.py`](configs/locoop/after_text_csc_8shots.py) |

> **Correction:** the thesis reports 39.75 mAP for the best LoCoOp run. That average left out two of the 20 datasets by mistake; the average over all 20 is 38.11. The other LoCoOp averages are affected in the same way. The results of the individual datasets are unchanged.

The prompts of the thesis were not kept, so the best LoCoOp configuration was trained again with the same settings. The new prompts reach 37.26 mAP on the validation images.

All runs, and the results on each dataset, are in [`docs/results.md`](docs/results.md).

<!-- <div style="text-align: center;">
  <img
    src="imgs/grid_results.png"
    style="max-width: 800px; width: 100%; height: auto;"
  />
</div> -->
![](imgs/grid_results.png)
*Left: baseline qualitative result; right: Prompt Learning qualitative results*
<!-- <div style="display: flex; flex-wrap: wrap; gap: 12px; justify-content: center;">

  <div style="width: 45%;">
    <img
      src="imgs/gwhd2021-fsod-atsv_base.png"
      style="max-width: 100%; height: auto;"
    />
  </div>

  <div style="width: 45%;">
    <img
      src="imgs/gwhd2021-fsod-atsv_pl.png"
      style="max-width: 100%; height: auto;"
    />
  </div>

  <div style="width: 45%;">
    <img
      src="imgs/orionproducts-vtl2z-fsod-puhv_base.png"
      style="max-width: 100%; height: auto;"
    />
  </div>

  <div style="width: 45%;">
    <img
      src="imgs/orionproducts-vtl2z-fsod-puhv_pl.png"
      style="max-width: 100%; height: auto;"
    />
  </div>

</div> -->

# Guides
## Creating a `roboflow_datasets_info.json` File

The `roboflow_datasets_info.json` file is used to specify the datasets you want to download from Roboflow, along with your API key or access key. This file is typically required by scripts that automate dataset downloading and management.

## Step-by-Step Instructions

### 1. Gather Required Information

- **Roboflow API Key**: You can find this in your [Roboflow account settings](https://app.roboflow.com/settings/api).
- **Dataset Information**: For each dataset, you need:
  - The dataset's workspace name (organization or user)
  - The dataset's name
  - The version number you want to use

### 2. Create the JSON Structure

The file should be a JSON object with at least the following fields:

- `key`: Your Roboflow API key (as a string)
- `datasets`: A list of dataset objects, each with:
  - `workspace`: The workspace name
  - `project`: The dataset name
  - `version`: The version number (as a string)
  - `format`: The export format, always `coco`


---

### Example JSON Structure


A template file is provided at `roboflow_datasets_info_template.json`. Simply copy this file, insert your API key into the `key` field, and save it as `roboflow_datasets_info.json`.

# License and Acknowledgements

The original code in this repository is released under the MIT License (see [`LICENSE`](LICENSE)). It builds on:

* [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO) (Apache-2.0): the files in `src/ovd_prompt/models/` are adapted from it and keep its [license](src/ovd_prompt/models/LICENSE)
* [Open-GroundingDino](https://github.com/longzw1997/Open-GroundingDino) (MIT): [training utilities](src/ovd_prompt/third_party/open_groundingdino)
* [CoOp](https://github.com/KaiyangZhou/CoOp) and [LoCoOp](https://github.com/AtsuMiyai/LoCoOp): the prompt learning methods
* [YOLOE](https://github.com/THU-MIG/yoloe) (AGPL-3.0): used by the baseline in `baselines/yoloe/`
