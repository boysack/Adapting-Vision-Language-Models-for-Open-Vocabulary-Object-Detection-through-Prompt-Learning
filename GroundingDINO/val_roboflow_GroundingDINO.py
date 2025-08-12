# [ADDED]

import os
import argparse
import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, DistributedSampler

from groundingdino.models import build_model
import datasets.transforms as T
from groundingdino.util import box_ops, get_tokenlizer
from groundingdino.util.misc import clean_state_dict, collate_fn
from groundingdino.util.slconfig import SLConfig

# from torchvision.datasets import CocoDetection
import torchvision

from groundingdino.util.vl_utils import build_captions_and_token_span, create_positive_map_from_span
#from groundingdino.datasets.cocogrounding_eval import CocoGroundingEvaluator
from datasets.custom_coco_eval import CustomCocoGroundingEvaluator as CocoGroundingEvaluator
from modules.misc import build_outputs_from_targets
from modules.val_roboflow_utils import evaluate_many, get_dataset_key, save_metrics_csv_many, download_many


def load_model(model_config_path: str, model_checkpoint_path: str, device: str = "cuda"):
    args = SLConfig.fromfile(model_config_path)
    args.device = device
    model = build_model(args)
    checkpoint = torch.load(model_checkpoint_path, map_location="cpu")
    model.load_state_dict(clean_state_dict(checkpoint["model"]), strict=False)
    model.eval()
    return model

def load_model_prompt(args, model_config_path: str, model_checkpoint_path: str, prompt_learner_checkpoint_path: str, device: str = "cuda"):
    args.device = device
    model, criterion, postprocessors = build_model(args)
    checkpoint = torch.load(model_checkpoint_path, map_location="cpu")
    model.load_state_dict(clean_state_dict(checkpoint["model"]), strict=False)
    prompt_learner_checkpoint = torch.load(prompt_learner_checkpoint_path, map_location="cpu")
    model.prompt_learner.load_state_dict(prompt_learner_checkpoint["prompt_learner"], strict=False)
    model.eval()
    return model, criterion, postprocessors


class CocoDetection(torchvision.datasets.CocoDetection):
    def __init__(self, img_folder, ann_file, transforms):
        super().__init__(img_folder, ann_file)
        self._transforms = transforms

    def __getitem__(self, idx):
        img, target = super().__getitem__(idx)  # target: list

        # import ipdb; ipdb.set_trace()

        w, h = img.size
        boxes = [obj["bbox"] for obj in target]
        boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        boxes[:, 2:] += boxes[:, :2]  # xywh -> xyxy
        boxes[:, 0::2].clamp_(min=0, max=w)
        boxes[:, 1::2].clamp_(min=0, max=h)
        # filt invalid boxes/masks/keypoints
        keep = (boxes[:, 3] > boxes[:, 1]) & (boxes[:, 2] > boxes[:, 0])
        boxes = boxes[keep]

        target_new = {}
        image_id = self.ids[idx]
        target_new["image_id"] = image_id
        target_new["boxes"] = boxes
        target_new["orig_size"] = torch.as_tensor([int(h), int(w)])

        # XXX: added labels to target to check if evaluation is correct
        target_new["labels"] = torch.as_tensor([obj["category_id"] for obj in target])

        if self._transforms is not None:
            img, target = self._transforms(img, target_new)

        return img, target


class PostProcessCocoGrounding(nn.Module):
    """ This module converts the model's output into the format expected by the coco api"""

    def __init__(self, num_select=300, coco_api=None, tokenlizer=None) -> None:
        super().__init__()
        self.num_select = num_select

        assert coco_api is not None
        category_dict = coco_api.dataset['categories']
        cat_list = [item['name'] for item in category_dict]
        captions, cat2tokenspan = build_captions_and_token_span(cat_list, True)
        #tokenspanlist = [cat2tokenspan[cat] for cat in cat_list]
        tokenspanlist = [cat2tokenspan[cat.lower()] for cat in cat_list]
        positive_map = create_positive_map_from_span(
            tokenlizer(captions), tokenspanlist) # n_class, 256. normed?
        # XXX: remove fill to 80 (used to test)
        #positive_map = torch.vstack((positive_map, torch.zeros(80-positive_map.shape[0], 256))) # 80, 256. normed

        # used for COCO class mapping
        """ 
        id_map = {0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7, 7: 8, 8: 9, 9: 10, 10: 11, 11: 13, 12: 14, 13: 15, 14: 16, 15: 17, 16: 18, 17: 19, 18: 20, 19: 21, 20: 22, 21: 23, 22: 24, 23: 25, 24: 27, 25: 28, 26: 31, 27: 32, 28: 33, 29: 34, 30: 35, 31: 36, 32: 37, 33: 38, 34: 39, 35: 40, 36: 41, 37: 42, 38: 43, 39: 44, 40: 46,
                  41: 47, 42: 48, 43: 49, 44: 50, 45: 51, 46: 52, 47: 53, 48: 54, 49: 55, 50: 56, 51: 57, 52: 58, 53: 59, 54: 60, 55: 61, 56: 62, 57: 63, 58: 64, 59: 65, 60: 67, 61: 70, 62: 72, 63: 73, 64: 74, 65: 75, 66: 76, 67: 77, 68: 78, 69: 79, 70: 80, 71: 81, 72: 82, 73: 84, 74: 85, 75: 86, 76: 87, 77: 88, 78: 89, 79: 90}
        # build a mapping from label_id to pos_map
        new_pos_map = torch.zeros((91, 256))
        for k, v in id_map.items():
            new_pos_map[v] = positive_map[k]
         """
        
        # used for roboflow class mapping (ignore 0)
        new_pos_map = torch.zeros((positive_map.shape[0]+1, 256))
        for i in range(positive_map.shape[0]):
            new_pos_map[i+1] = positive_map[i] # XXX: leave 0 to 0 class, ignoring it (?)
        
        
        self.positive_map = new_pos_map

    @torch.no_grad()
    def forward(self, outputs, target_sizes, not_to_xyxy=False):
        """ Perform the computation
        Parameters:
            outputs: raw outputs of the model
            target_sizes: tensor of dimension [batch_size x 2] containing the size of each images of the batch
                          For evaluation, this must be the original image size (before any data augmentation)
                          For visualization, this should be the image size after data augment, but before padding
        """
        num_select = self.num_select
        out_logits, out_bbox = outputs['pred_logits'], outputs['pred_boxes']

        # pos map to logit
        prob_to_token = out_logits.sigmoid()  # bs, 100, 256
        pos_maps = self.positive_map.to(prob_to_token.device)
        # (bs, 100, 256) @ (91, 256).T -> (bs, 100, 91)
        prob_to_label = prob_to_token @ pos_maps.T

        # if os.environ.get('IPDB_SHILONG_DEBUG', None) == 'INFO':
        #     import ipdb; ipdb.set_trace()

        assert len(out_logits) == len(target_sizes)
        assert target_sizes.shape[1] == 2

        prob = prob_to_label
        topk_values, topk_indexes = torch.topk(
            prob.view(out_logits.shape[0], -1), min(num_select, prob.shape[1]), dim=1)
        scores = topk_values
        topk_boxes = topk_indexes // prob.shape[2]
        labels = topk_indexes % prob.shape[2]

        if not_to_xyxy:
            boxes = out_bbox
        else:
            boxes = box_ops.box_cxcywh_to_xyxy(out_bbox)

        boxes = torch.gather(
            boxes, 1, topk_boxes.unsqueeze(-1).repeat(1, 1, 4))

        # and from relative [0, 1] to absolute [0, height] coordinates
        img_h, img_w = target_sizes.unbind(1)
        scale_fct = torch.stack([img_w, img_h, img_w, img_h], dim=1)
        boxes = boxes * scale_fct[:, None, :]

        results = [{'scores': s, 'labels': l, 'boxes': b}
                   for s, l, b in zip(scores, labels, boxes)]

        return results

@torch.no_grad()
def evaluation_loop(args, datasets_base_folder, dataset_folder_name, output_base_folder, split="valid"):
    # config
    cfg = SLConfig.fromfile(args.config_file)

    # build dataloader
    # NOTE: T.RandomResize just resize everything to the same size, since the list have one dimension
    transform = T.Compose(
        [
            T.RandomResize([800], max_size=1333),
            T.ToTensor(),
            T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    dataset = CocoDetection(
        os.path.join(datasets_base_folder, dataset_folder_name, split), 
        os.path.join(datasets_base_folder, dataset_folder_name, split, "_annotations.coco.json"), 
        transforms=transform)
    # remove the first category (meaningless)
    dataset.coco.dataset["categories"].pop(0)
    data_loader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)
    cfg.n_cls = len(dataset.coco.dataset["categories"])

    # build captions
    category_dict = dataset.coco.dataset['categories']
    cat_list = [item['name'] for item in category_dict]
    caption = " . ".join(cat_list) + ' .'
    print("Input text prompt:", caption)

    cfg.captions = caption

    # build model
    if args.prompt_checkpoint_name:
        cfg.anno_path = os.path.join(datasets_base_folder, dataset_folder_name, split, "_annotations.coco.json")
        prompt_learner_checkpoint_path = os.path.join(output_base_folder, dataset_folder_name, args.experiment_name, args.prompt_checkpoint_name)
        model, criterion, postprocessor = load_model_prompt(cfg, args.config_file, args.checkpoint_path, prompt_learner_checkpoint_path)
    else:
        model = load_model(args.config_file, args.checkpoint_path)
    model = model.to(args.device)
    model = model.eval()
    for param in model.parameters():
        param.requires_grad = False

    # build post processor
    tokenlizer = get_tokenlizer.get_tokenlizer(cfg.text_encoder_type)
    
    if not args.prompt_checkpoint_name:
        postprocessor = PostProcessCocoGrounding(
            coco_api=dataset.coco, tokenlizer=tokenlizer)
    else:
        postprocessor = postprocessor["bbox"]

    # build evaluator
    evaluator = CocoGroundingEvaluator(
        dataset.coco, iou_types=("bbox",), useCats=True)

    # run inference
    predictions = {}
    start = time.time()
    for i, (images, targets) in enumerate(data_loader):
        # get images and captions
        images = images.tensors.to(args.device)
        bs = images.shape[0]
        input_captions = [caption] * bs

        # feed to the model
        outputs = model(images, captions=input_captions)

        orig_target_sizes = torch.stack(
            [t["orig_size"] for t in targets], dim=0).to(images.device)
        results = postprocessor(outputs, orig_target_sizes)
        cocogrounding_res = {
            target["image_id"]: output for target, output in zip(targets, results)}
        # TODO: check if correct
        for output in cocogrounding_res.values():
            if 'labels' in output:
                output['labels'] = output['labels'] + 1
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
    cfg = SLConfig.fromfile(args.config_file)

    with open(args.datasets, "r") as f:
        d = json.load(f)
        datasets = d["datasets"]
        key = d["key"]

    download_many(datasets, key, args.datasets_path)

    classes = {}
    for dataset in datasets:
        classes[get_dataset_key(dataset)] = evaluation_loop(args, args.datasets_path, get_dataset_key(dataset), args.output_base_folder)
    
    coco_evals = evaluate_many(
        datasets_info=datasets, 
        datasets_base_folder=args.datasets_path, 
        output_base_folder=args.output_base_folder,
        experiment_name=args.experiment_name,
        classes=classes
    )

    save_metrics_csv_many(
        datasets_info=datasets, 
        base_folder=args.output_base_folder, 
        coco_evals=coco_evals, 
        args=args, 
        vp=False,
        mtr_name="-".join(args.experiment_name.split("-")[:-1]),
        run_number=int(args.experiment_name.split("-")[-1]),
        overwrite=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        "Grounding DINO eval on COCO", add_help=True)
    # load model
    parser.add_argument(
        "--config_file", "-c", type=str, required=True, help="path to config file")
    parser.add_argument(
        "--checkpoint_path", "-p", type=str, required=True, help="path to checkpoint file"
    )
    parser.add_argument(
        "--experiment_name", "-e", type=str, required=True, help="experiment name, used to retrieve path"
    )
    parser.add_argument(
        "--prompt_checkpoint_name", type=str, default=""
    )
    
    parser.add_argument("--device", type=str, default="cuda",
                        help="running device (default: cuda)")
    # post processing
    parser.add_argument("--num_select", type=int, default=300,
                        help="number of topk to select")
    # coco info
    parser.add_argument("--anno_path", type=str, help="coco root") # unused
    parser.add_argument("--image_dir", type=str, help="coco image dir") # unused
    
    
    parser.add_argument("--num_workers", type=int, default=4,
                        help="number of workers for dataloader")

    parser.add_argument('--datasets_json', type=str, default="../roboflow_datasets_info.json", 
                        help="json describing the datasets characteristics", dest="datasets")
    parser.add_argument('--datasets_path', type=str, default="../datasets",
                        help="base folder in which are contained datasets", dest="datasets_path")
    
    parser.add_argument('--output_base_folder', type=str, default="./results",
                        help="base folder in which are contained the results", dest="output_base_folder")
    args = parser.parse_args()

    main(args)

# RUN GROUNDINGDINOCOOP (WITH ALL LOSSES) EVALUATION
"""
python val_roboflow_GroundingDINO.py \
    -c groundingdino/config/GroungingDINO_SwinB_cfg_coop_after_text.py \
    -p weights/groundingdino_swinb_cogcoor.pth \
    -e groundingdinocoop-swin_B_384_22k-bert-base-uncased-lr_002-shots_4-uctx_8-after_text-seed_42-0 \
    --prompt_checkpoint_name prompt_checkpoint_best.pth \
    --datasets_json ../roboflow_datasets_info_first_only.json
"""

# RUN GROUNDINGDINO EVALUATION
"""
python val_roboflow_GroundingDINO.py \
    -c groundingdino/config/GroungingDINO_SwinB_cfg.py \
    -p weights/groundingdino_swinb_cogcoor.pth \
    -e groundingdino-swin_B_384_22k-bert-base-uncased
"""