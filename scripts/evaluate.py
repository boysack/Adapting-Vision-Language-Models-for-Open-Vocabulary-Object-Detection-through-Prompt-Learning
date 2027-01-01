# [ADDED]

import os
import argparse
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from ovd_prompt.checkpoints import load_checkpoint
from ovd_prompt.models import build_model
import ovd_prompt.third_party.open_groundingdino.datasets.transforms as T
from ovd_prompt.third_party.open_groundingdino.datasets.coco import build as build_coco
from groundingdino.util.misc import clean_state_dict, collate_fn
from groundingdino.util.slconfig import SLConfig

#from groundingdino.datasets.cocogrounding_eval import CocoGroundingEvaluator
from ovd_prompt.evaluation.grounding_evaluator import CustomCocoGroundingEvaluator as CocoGroundingEvaluator
from ovd_prompt.evaluation.oracle import build_outputs_from_targets
from ovd_prompt.data.roboflow import download_many, get_dataset_key
from ovd_prompt.evaluation.metrics import evaluate_many, save_metrics_csv_many

def get_args_parser():
    parser = argparse.ArgumentParser("Grounding DINO eval on COCO", add_help=True)
    
    # load model
    parser.add_argument("--config_file", "-c", type=str, required=True, help="path to config file")
    parser.add_argument("--checkpoint_path", "-p", type=str, required=True, help="path to checkpoint file")
    parser.add_argument("--experiment_name", "-e", type=str, required=True, help="experiment name, used to retrieve path")
    parser.add_argument("--prompt_checkpoint_name", type=str, default="")
    parser.add_argument("--prompts_folder", type=str, default="", help="folder with one trained prompt per dataset, named <dataset>.pth")
    parser.add_argument("--split", choices=["valid", "test"], default="valid", help="images used for the evaluation")
    

    parser.add_argument("--device", type=str, default="cuda", help="running device (default: cuda)")
    parser.add_argument("--num_workers", type=int, default=4,help="number of workers for dataloader")
    
    # data processing
    parser.add_argument("--num_select", type=int, default=300,help="number of topk to select")    

    parser.add_argument('--datasets_json', type=str, default="roboflow_datasets_info.json", help="json describing the datasets characteristics")
    parser.add_argument('--datasets_path', type=str, default="datasets", help="base folder in which are contained datasets")
    parser.add_argument('--output_base_folder', type=str, default="./results", help="base folder in which are contained the results")
    
    return parser.parse_args()

# refactored version to be used with both version of groundingdino
def load_model(args, checkpoint_paths = [], checkpoint_names = [], device: str = "cuda"):
    args.device = device
    model, _, postprocessors = build_model(args)
    for chk_path, chk_name in zip(checkpoint_paths, checkpoint_names):
        chk = load_checkpoint(chk_path)
        print(chk.keys())
        if chk_name == "model":
            model.load_state_dict(clean_state_dict(chk[chk_name]), strict=False)
        else:
            model.to_load.load_state_dict(chk[chk_name], strict=False)
    model.eval()
    model.to(device)
    return model, postprocessors

@torch.no_grad()
def evaluation_loop(args, datasets_base_folder, dataset_folder_name, output_base_folder, split="valid"):
    # GET CONFIG
    cfg = SLConfig.fromfile(args.config_file)

    # DATASET
    dataset_info = {
        "root": os.path.join(args.dataset_path, split), 
        "anno": os.path.join(args.dataset_path, split, f"_annotations.coco.json")
    }
    # internally manage category 0 removal
    dataset = build_coco(image_set="val", args=args, datasetinfo=dataset_info)
    data_loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)
    # build evaluator
    evaluator = CocoGroundingEvaluator(dataset.coco, iou_types=("bbox",), useCats=True)
    # save class number
    cfg.n_cls = len(dataset.coco.dataset["categories"])

    # build captions
    category_dict = dataset.coco.dataset['categories']
    cat_list = [item['name'] for item in category_dict]
    caption = " . ".join(cat_list) + ' .'
    print("Input text prompt:", caption)

    # BUILD MODEL
    checkpoint_paths = [args.checkpoint_path]
    checkpoint_names = ["model"]

    if getattr(cfg, "text_enc_tuning", False):
        checkpoint_names.append("learnable_parameter_wrapper")
        checkpoint_paths.append(os.path.join(output_base_folder, dataset_folder_name, args.experiment_name, "learnable_checkpoint_best.pth"))
    elif args.prompts_folder:
        checkpoint_paths.append(os.path.join(args.prompts_folder, f"{dataset_folder_name}.pth"))
        checkpoint_names.append("prompt_learner")
    elif args.prompt_checkpoint_name:
        checkpoint_paths.append(os.path.join(output_base_folder, dataset_folder_name, args.experiment_name, args.prompt_checkpoint_name))
        checkpoint_names.append("prompt_learner")

    cfg.anno_path = os.path.join(datasets_base_folder, dataset_folder_name, split, "_annotations.coco.json")
    model, postprocessor = load_model(cfg, checkpoint_paths, checkpoint_names, device=args.device)
    postprocessor = postprocessor["bbox"]
    
    # freeze the model
    for param in model.parameters():
        param.requires_grad = False

    # RUN INFERENCE
    predictions = {}
    start = time.time()
    for i, (images, targets) in enumerate(data_loader):
        # get images and captions
        images = images.tensors.to(args.device)
        bs = images.shape[0]
        input_captions = [caption] * bs

        # feed to the model
        outputs = model(images, captions=input_captions)
        #outputs = build_outputs_from_targets(targets, postprocessor, args.device, images.device)
        # get original sizes
        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0).to(images.device)
        # postprocess
        results = postprocessor(outputs, orig_target_sizes)
        cocogrounding_res = {target["image_id"].item(): output for target, output in zip(targets, results)} # result are saved in tensor, but must be converted to integer to work
        evaluator.update(cocogrounding_res)

        if (i+1) % 30 == 0:
            used_time = time.time() - start
            eta = len(data_loader) / (i+1e-5) * used_time - used_time
            print(
                f"processed {i}/{len(data_loader)} images. time: {used_time:.2f}s, ETA: {eta:.2f}s")

        predictions.update(cocogrounding_res)

    evaluator.synchronize_between_processes()
    evaluator.accumulate()
    evaluator.summarize()

    print("Final results:", evaluator.coco_eval["bbox"].stats.tolist())

    # save results in COCO format
    results = evaluator.prepare_for_coco_detection(predictions)
    results = {"annotations": results}
    for id, ann in enumerate(results["annotations"]):
        ann["id"] = id
        ann["area"] = ann["bbox"][2] * ann["bbox"][3]
    
    # Create output directory if it doesn't exist
    output_dir = os.path.join(output_base_folder, dataset_folder_name, args.experiment_name, split)
    os.makedirs(output_dir, exist_ok=True)
    
    with open(os.path.join(output_dir, "_results.json"), "w") as f:
        json.dump(results, f)

    return cat_list

def main(args):
    # load config file
    #print(f"Loading config file {args.config_file}")
    #cfg = SLConfig.fromfile(args.config_file)

    with open(args.datasets_json, "r") as f:
        d = json.load(f)
        datasets = d["datasets"]
        key = d["key"]

    # download datasets, if not already downloaded
    download_many(datasets, key, args.datasets_path)

    classes = {}
    for dataset in datasets:
        args.dataset_path = os.path.join(args.datasets_path, get_dataset_key(dataset))
        classes[get_dataset_key(dataset)] = evaluation_loop(args, args.datasets_path, get_dataset_key(dataset), args.output_base_folder, args.split)
    
    coco_evals = evaluate_many(
        datasets_info=datasets, 
        datasets_base_folder=args.datasets_path, 
        output_base_folder=args.output_base_folder,
        experiment_name=args.experiment_name,
        classes=classes,
        split=args.split
    )

    save_metrics_csv_many(
        datasets_info=datasets, 
        base_folder=args.output_base_folder, 
        coco_evals=coco_evals, 
        args=args, 
        split=args.split,
        vp=False,
        mtr_name="-".join(args.experiment_name.split("-")[:-1]),
        run_number=int(args.experiment_name.split("-")[-1]),
        overwrite=True
    )

if __name__ == "__main__":
    args = get_args_parser()
    # hardcoded args to use build of coco.py
    args.fix_size = True
    args.masks = False
    main(args)

# RUN GROUNDINGDINOCOOP (WITH ALL LOSSES) EVALUATION
"""
python scripts/evaluate.py \
    -c configs/coop/after_text.py \
    -p weights/groundingdino_swinb_cogcoor.pth \
    -e groundingdinocoop-swin_B_384_22k-bert-base-uncased-lr_002-shots_4-uctx_8-after_text-seed_42-0 \
    --prompt_checkpoint_name prompt_checkpoint_best.pth \
    --datasets_json roboflow_datasets_info_first_only.json
"""

# RUN GROUNDINGDINO EVALUATION
"""
python scripts/evaluate.py \
    -c configs/baseline/groundingdino_swinb.py \
    -p weights/groundingdino_swinb_cogcoor.pth \
    -e groundingdino-swin_B_384_22k-bert-base-uncased
"""