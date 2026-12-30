# Results

Average precision (AP, IoU 0.50 to 0.95, in %) on the 20 datasets of Roboflow 20VL-FSOD. *mAP* is the average over the 20 datasets.

## Correction to the thesis

The LoCoOp averages reported in the thesis left out the last two datasets (`dentalai` and `all-elements`) by mistake. The averages below cover all 20 datasets, so they are lower than in the thesis: the best run has 38.11 mAP instead of 39.75. The results of the individual datasets and the averages of the other methods are unchanged.

## All runs

### GroundingDINO (Swin-B)

Prompts are added after the text encoder. *Shared* context means that all classes use the same learned tokens.

| Method | Shots | Context | LoCoOp top-k | Epochs | mAP | mAP in the thesis |
|---|---|---|---|---|---|---|
| Zero-shot | 0 | - | - | - | 17.63 | 17.63 |
| CoOp (first version) | 4 | 4 tokens, shared | - | 100 | 27.83 | 27.83 |
| CoOp (first version) | 4 | 8 tokens, shared | - | 100 | 30.41 | 30.41 |
| CoOp | 4 | 4 tokens, shared | - | 100 | 26.61 | 26.61 |
| CoOp | 4 | 8 tokens, shared | - | 100 | 27.23 | 27.23 |
| CoOp | 8 | 4 tokens, shared | - | 100 | 30.09 | 30.09 |
| CoOp | 8 | 8 tokens, shared | - | 100 | 30.59 | 30.59 |
| CoOp | 4 | 4 tokens, per class | - | 100 | 32.95 | 32.95 |
| CoOp | 4 | 8 tokens, per class | - | 200 | 33.93 | 33.93 |
| CoOp | 8 | 4 tokens, per class | - | 100 | 37.64 | 37.64 |
| CoOp | 8 | 8 tokens, per class | - | 100 | 37.77 | 37.77 |
| LoCoOp | 4 | 8 tokens, shared | 0.4 | 100 | 27.95 | 29.80 |
| LoCoOp | 4 | 8 tokens, shared | 0.2 | 100 | 27.70 | 29.80 |
| LoCoOp | 4 | 8 tokens, shared | 1 | 100 | 27.76 | 29.64 |
| LoCoOp | 4 | 8 tokens, per class | 0.4 | 100 | 32.42 | 33.98 |
| LoCoOp | 4 | 8 tokens, per class | 0.2 | 100 | 32.30 | 33.84 |
| LoCoOp | 4 | 8 tokens, per class | 1 | 100 | 33.61 | 35.47 |
| LoCoOp | 8 | 8 tokens, per class | 0.4 | 100 | 37.57 | 39.16 |
| LoCoOp | 8 | 8 tokens, per class | 0.2 | 100 | 37.67 | 39.23 |
| LoCoOp | 8 | 8 tokens, per class | 1 | 100 | **38.11** | 39.75 |
| LoCoOp | 10 | 8 tokens, per class | 1 | 100 | 37.61 | 39.24 |

The two *first version* runs selected one annotation per image and used an earlier classification loss (`cls_loss_wrong` in the configs). With the smaller Swin-T backbone, the zero-shot mAP is 13.62.

The settings of the best CoOp and LoCoOp runs were checked against the original Weights & Biases logs. All trained runs except the *first version* ones used 10 warm-up epochs and seed 42. The checkpoint was chosen among all epochs, or among every fifth epoch for the 10-shot run and the 4-shot runs with 8 tokens per class.

Each setting has a single value in the original results, so small differences, such as LoCoOp and CoOp at 8 shots, may be random variation.

### YOLOE

YOLOE was not trained. Visual prompt results are averages over repeated runs.

| Model | Prompt | Confidence threshold | mAP |
|---|---|---|---|
| 11l-seg | Text | 0.25 | 4.50 |
| 11l-seg | Text | 0.1 | 5.99 |
| 11l-seg | Visual | 0.25 | 6.45 |
| 11l-seg | Visual | 0.1 | 7.67 |
| v8l-seg | Text | 0.25 | 4.09 |
| v8l-seg | Text | 0.1 | 5.68 |
| v8l-seg | Visual | 0.25 | 6.54 |
| v8l-seg | Visual | 0.1 | 8.09 |

## AP on each dataset

The best run of each method, both with 8 shots and 8 context tokens per class. LoCoOp uses top-k 1.

| Dataset | Zero-shot | CoOp | LoCoOp |
|---|---|---|---|
| `x-ray-id-zfisb-fsod-dyjv-1` | 0.01 | 11.52 | **11.65** |
| `aquarium-combined-fsod-gjvb-2` | 51.42 | 61.56 | **62.38** |
| `flir-camera-objects-fsod-tdqp-1` | **31.00** | 27.03 | 27.33 |
| `gwhd2021-fsod-atsv-2` | 1.85 | 29.65 | **31.73** |
| `new-defects-in-wood-uewd1-fsod-tffp-1` | 15.14 | 34.33 | **35.71** |
| `the-dreidel-project-anzyr-fsod-zejm-2` | 14.45 | **52.80** | 51.44 |
| `actions-zzid2-zb1hq-fsod-amih-1` | 2.80 | 21.72 | **22.46** |
| `wildfire-smoke-fsod-myxt-1` | 52.61 | 61.38 | **61.56** |
| `soda-bottles-fsod-haga-1` | 27.13 | 39.19 | **42.71** |
| `lacrosse-object-detection-fsod-uxkt-1` | 10.40 | **30.76** | 25.59 |
| `recode-waste-czvmg-fsod-yxsw-1` | 7.46 | **27.02** | 26.19 |
| `trail-camera-fsod-egos-1` | 62.49 | 77.24 | **77.87** |
| `defect-detection-yjplx-fxobh-fsod-amdi-1` | 6.87 | **39.87** | 38.94 |
| `wb-prova-stqnm-fsod-rbvg-2` | 24.53 | 67.11 | **70.45** |
| `orionproducts-vtl2z-fsod-puhv-2` | 0.50 | 35.03 | **36.04** |
| `water-meter-jbktv-7vz5k-fsod-ftoz-1` | 2.19 | 16.54 | **18.20** |
| `paper-parts-fsod-rmrg-1` | 2.70 | **32.44** | 31.50 |
| `aerial-airport-7ap9o-fsod-ddgc-1` | 36.42 | 43.21 | **43.81** |
| `dentalai-i4clz-fsod-fsuo-1` | 0.41 | **21.44** | 21.37 |
| `all-elements-fsod-mebv-1` | 2.29 | **25.48** | 25.20 |
| **Average** | 17.63 | 37.77 | 38.11 |
