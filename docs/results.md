# Results

Average precision (AP, IoU 0.50 to 0.95, in %) on the 20 datasets of Roboflow 20VL-FSOD. *mAP* is the average over the 20 datasets.

## Test results

All other results on this page use the validation images, which were also used to select the checkpoints. Here the zero-shot baseline and the prompts in [`prompts/locoop_8shots`](../prompts/locoop_8shots) are evaluated on the **test** images, which were not used for training or selection. The prompts were chosen before this evaluation, and were evaluated on the test images only once.

| Dataset | Validation images | Test images | Zero-shot, validation | LoCoOp, validation | Zero-shot, test | LoCoOp, test |
|---|---|---|---|---|---|---|
| `x-ray-id-zfisb-fsod-dyjv-1` | 35 | 385 | 0.01 | 9.80 | 0.04 | **32.43** |
| `aquarium-combined-fsod-gjvb-2` | 38 | 65 | 51.46 | 63.09 | 48.38 | **52.19** |
| `flir-camera-objects-fsod-tdqp-1` | 30 | 500 | 30.64 | 29.20 | **32.58** | 23.13 |
| `gwhd2021-fsod-atsv-2` | 4 | 500 | 1.89 | 26.07 | 13.52 | **18.22** |
| `new-defects-in-wood-uewd1-fsod-tffp-1` | 38 | 128 | 14.99 | 35.74 | 11.15 | **25.49** |
| `the-dreidel-project-anzyr-fsod-zejm-2` | 48 | 54 | 14.45 | 51.57 | 18.23 | **48.09** |
| `actions-zzid2-zb1hq-fsod-amih-1` | 56 | 409 | 2.86 | 25.78 | 3.30 | **25.04** |
| `wildfire-smoke-fsod-myxt-1` | 10 | 75 | 52.61 | 62.70 | **44.76** | 44.68 |
| `soda-bottles-fsod-haga-1` | 8 | 226 | 27.01 | 45.69 | 11.07 | **32.05** |
| `lacrosse-object-detection-fsod-uxkt-1` | 29 | 50 | 10.40 | 26.75 | 11.25 | **33.57** |
| `recode-waste-czvmg-fsod-yxsw-1` | 26 | 251 | 7.45 | 28.38 | 26.42 | **41.51** |
| `trail-camera-fsod-egos-1` | 17 | 132 | 62.74 | 76.91 | 60.25 | **69.42** |
| `defect-detection-yjplx-fxobh-fsod-amdi-1` | 31 | 188 | 6.89 | 37.68 | 6.50 | **49.34** |
| `wb-prova-stqnm-fsod-rbvg-2` | 26 | 146 | 24.53 | 61.69 | 27.48 | **53.14** |
| `orionproducts-vtl2z-fsod-puhv-2` | 32 | 59 | 0.49 | 31.14 | 0.37 | **31.55** |
| `water-meter-jbktv-7vz5k-fsod-ftoz-1` | 61 | 70 | 2.20 | 15.40 | 7.26 | **36.25** |
| `paper-parts-fsod-rmrg-1` | 175 | 500 | 2.71 | 30.49 | 2.82 | **37.14** |
| `aerial-airport-7ap9o-fsod-ddgc-1` | 3 | 34 | 36.40 | 42.47 | 35.12 | **40.21** |
| `dentalai-i4clz-fsod-fsuo-1` | 21 | 128 | 0.40 | 21.21 | 0.25 | **11.24** |
| `all-elements-fsod-mebv-1` | 51 | 70 | 2.25 | 23.35 | 10.77 | **29.50** |
| **Average** | | | 17.62 | 37.26 | 18.58 | **36.71** |

- On the test images the prompts about double the average of the baseline, and improve it on 18 of the 20 datasets. They are worse on `flir-camera-objects`, and equivalent on `wildfire-smoke`.
- The results of single datasets can differ a lot between the two splits. Some validation splits are very small: 3 images for `aerial-airport` and 4 for `gwhd2021`.
- CoOp could not be evaluated on the test images, because its prompts were not kept.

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

## Retraining with the published prompts

The prompts trained for the thesis were not kept. In December 2026 the best LoCoOp configuration was trained again on all 20 datasets, with the same settings and seed, and the new prompts are in [`prompts/locoop_8shots`](../prompts/locoop_8shots) with the images selected for training. **They are not the prompts used in the thesis.**

*Best* is the checkpoint with the highest AP among all epochs, as in the thesis. *Last* is the checkpoint of the last epoch.

| Dataset | Zero-shot, thesis | Zero-shot, new | Best, thesis | Best, new | Last, thesis | Last, new |
|---|---|---|---|---|---|---|
| `x-ray-id-zfisb-fsod-dyjv-1` | 0.01 | 0.01 | 11.65 | 9.80 | 9.83 | 8.59 |
| `aquarium-combined-fsod-gjvb-2` | 51.42 | 51.46 | 62.38 | 63.09 | 55.33 | 55.21 |
| `flir-camera-objects-fsod-tdqp-1` | 31.00 | 30.64 | 27.33 | 29.20 | 24.90 | 25.60 |
| `gwhd2021-fsod-atsv-2` | 1.85 | 1.89 | 31.73 | 26.07 | 25.17 | 18.69 |
| `new-defects-in-wood-uewd1-fsod-tffp-1` | 15.14 | 14.99 | 35.71 | 35.74 | 32.49 | 32.88 |
| `the-dreidel-project-anzyr-fsod-zejm-2` | 14.45 | 14.45 | 51.44 | 51.57 | 44.64 | 48.15 |
| `actions-zzid2-zb1hq-fsod-amih-1` | 2.80 | 2.86 | 22.46 | 25.78 | 19.91 | 23.94 |
| `wildfire-smoke-fsod-myxt-1` | 52.61 | 52.61 | 61.56 | 62.70 | 58.94 | 59.03 |
| `soda-bottles-fsod-haga-1` | 27.13 | 27.01 | 42.71 | 45.69 | 39.79 | 39.60 |
| `lacrosse-object-detection-fsod-uxkt-1` | 10.40 | 10.40 | 25.59 | 26.75 | 24.65 | 24.38 |
| `recode-waste-czvmg-fsod-yxsw-1` | 7.46 | 7.45 | 26.19 | 28.38 | 23.66 | 26.37 |
| `trail-camera-fsod-egos-1` | 62.49 | 62.74 | 77.87 | 76.91 | 77.62 | 75.52 |
| `defect-detection-yjplx-fxobh-fsod-amdi-1` | 6.87 | 6.89 | 38.94 | 37.68 | 37.61 | 31.86 |
| `wb-prova-stqnm-fsod-rbvg-2` | 24.53 | 24.53 | 70.45 | 61.69 | 66.49 | 55.78 |
| `orionproducts-vtl2z-fsod-puhv-2` | 0.50 | 0.49 | 36.04 | 31.14 | 36.17 | 29.20 |
| `water-meter-jbktv-7vz5k-fsod-ftoz-1` | 2.19 | 2.20 | 18.20 | 15.40 | 14.23 | 12.28 |
| `paper-parts-fsod-rmrg-1` | 2.70 | 2.71 | 31.50 | 30.49 | 31.09 | 30.16 |
| `aerial-airport-7ap9o-fsod-ddgc-1` | 36.42 | 36.40 | 43.81 | 42.47 | 42.22 | 40.88 |
| `dentalai-i4clz-fsod-fsuo-1` | 0.41 | 0.40 | 21.37 | 21.21 | 17.30 | 20.13 |
| `all-elements-fsod-mebv-1` | 2.29 | 2.25 | 25.20 | 23.35 | 20.69 | 18.28 |
| **Average** | **17.63** | **17.62** | **38.11** | **37.26** | **35.14** | **33.83** |

- The best checkpoint is selected on the same validation images used to report the AP, which favours it: the last epoch is about 3 points lower.
- On average, the new prompts are 0.85 points below the thesis at the best epoch (standard error over the datasets: 0.67) and 1.31 points below at the last one (0.84). Some datasets differ much more, up to 8.8 points at the best epoch for `wb-prova`.
- The original run trained all datasets one after the other in the same process, on a different GPU and with the compiled GroundingDINO operation. Here each dataset starts from the seed, on a Tesla T4 and with the PyTorch version of that operation. The differences come from a single run, so they have not been attributed to a cause.
