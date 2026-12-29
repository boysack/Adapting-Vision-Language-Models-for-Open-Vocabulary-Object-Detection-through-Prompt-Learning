# YOLOE baseline

[YOLOE](https://github.com/THU-MIG/yoloe) was evaluated on the same datasets to decide which model to build the thesis on. GroundingDINO was chosen. Only the evaluation code written for this comparison is kept here.

| File | Purpose |
|---|---|
| `val_roboflow.py` | Entry point: runs YOLOE on every dataset and saves the metrics |
| `val_roboflow_args.py` | Command-line options |
| `val_roboflow_utils.py` | Data download, text and visual prompts, conversion to COCO format, metrics |
| `customcocoeval.py` | COCO evaluation with per-class AP |

## Running it

Use a separate environment, because YOLOE installs its own version of `ultralytics`:

```bash
git clone https://github.com/THU-MIG/yoloe.git
cd yoloe && git checkout 6e916ab2 && pip install -r requirements.txt && cd ..
pip install roboflow pandas tabulate
```

Download a checkpoint as described in the YOLOE README, then run this from the root of this repository:

```bash
python baselines/yoloe/val_roboflow.py \
  --datasets_json roboflow_datasets_info.json \
  --datasets_path datasets \
  --yolo_checkpoint path/to/yoloe-v8l-seg.pt
```

Text prompts are used by default; add `--vp` to use visual prompts.

YOLOE is licensed under AGPL-3.0.
