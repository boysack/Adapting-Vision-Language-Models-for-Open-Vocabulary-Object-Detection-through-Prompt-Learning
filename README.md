# Few-Shot Prompt Learning for Open-Vocabulary Object Detection

[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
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

`GroundingDINO/groundingdino/`: Model architecture and specialized configurations for CoOp/LoCoOp.

`GroundingDINO/train_roboflow_nshots_GroundingDINOCoOp.py`: Main training pipeline with integrated sub-sampling logic.

## 🚀 Getting Started

### 1. Installation
```bash
git clone https://github.com/boysack/master_thesis.git
cd master_thesis
pip install -r requirements.txt
```
While for GroundingDINO, follow the instruction in the [official repository](https://github.com/IDEA-Research/GroundingDINO) to install all the needed packages in order to make it work.

### 2. Training
To run the few-shot training with prompt learning, 
- create a `roboflow_datasets_info.json` file (see [Guides](#guides) section) in order to download the used datasets ([Roboflow 20VL-FSOD](https://universe.roboflow.com/rf20-vl-fsod)).
- create your own configuration in `GroundingDINO/groundingdino/config` from `GroungingDINO_SwinB_cfg_coop_after_text.py`.

Finally, run the training script:

```bash
cd GroundingDINO
python train_roboflow_nshots_GroundingDINOCoOp.py \
  --config_file path_to_your_config.py \
  --datasets_json path_to_your_datasets_info.json \
  --datasets_path path_to_your_datasets \
  --save_results \
  --save_log \
  --wandb_log
```

## 📊 Results

Our prompt-based approaches consistently outperform the standard zero-shot baseline in few-shot scenarios.

| Method                  | Shots | mAP (avg) |
| -                       | -     | -         |
| Baseline (Zero-Shot)    | 0     | 17.63     |
| Prompt Learning (Ours)  | 8     | __39.75__     |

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
  - `dataset`: The dataset name
  - `version`: The version number (integer)


---

### Example JSON Structure


A template file is provided at `roboflow_datasets_info_template.json`. Simply copy this file, insert your API key into the `key` field, and save it as `roboflow_datasets_info.json`.
