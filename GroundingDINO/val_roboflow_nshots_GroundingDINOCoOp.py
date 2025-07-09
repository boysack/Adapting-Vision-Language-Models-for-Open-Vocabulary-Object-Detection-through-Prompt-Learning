# [ADDED]

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.backends
import torch.backends.cuda
import torch.nn as nn
from torch.utils.data import DataLoader, DistributedSampler
from torch.optim import Adam


from engine import train_one_epoch
from groundingdino.models import build_model
import groundingdino.datasets.transforms as T
from groundingdino.util import box_ops, get_tokenlizer
from groundingdino.util.logger import setup_logger
from groundingdino.util.misc import clean_state_dict, collate_fn
from groundingdino.util.slconfig import SLConfig
import groundingdino.util.misc as utils

# from torchvision.datasets import CocoDetection
import torchvision

from groundingdino.util.vl_utils import build_captions_and_token_span, create_positive_map_from_span
#from groundingdino.datasets.cocogrounding_eval import CocoGroundingEvaluator
from custom_coco_eval import CustomCocoGroundingEvaluator as CocoGroundingEvaluator
from modules.val_roboflow_utils import evaluate_many, get_classes, get_dataset_key, save_metrics_csv_many

def load_model(model_config_path: str, model_checkpoint_path: str, device: str = "cuda"):
    args = SLConfig.fromfile(model_config_path)
    args.device = device
    #model, criterion = build_model(args)
    model, criterion, _ = build_model(args)
    checkpoint = torch.load(model_checkpoint_path, map_location="cpu")
    model.load_state_dict(clean_state_dict(checkpoint["model"]), strict=False)
    model.eval()
    return model, criterion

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
            prob.view(out_logits.shape[0], -1), num_select, dim=1)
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


def evaluation_loop_prompt_tuning(model, args, base_folder, dataset_path, split="valid"):
    # config
    cfg = SLConfig.fromfile(args.config_file)

    for _, param in model.named_parameters():
        param.requires_grad = False
    model.eval()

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
        os.path.join(base_folder, dataset_path, split), 
        os.path.join(base_folder, dataset_path, split, "_annotations.coco.json"), 
        transforms=transform)
    # XXX: remove the first category (dataset_name category, not used)
    dataset.coco.dataset["categories"].pop(0)
    data_loader = DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)

    # build post processor
    tokenlizer = get_tokenlizer.get_tokenlizer(cfg.text_encoder_type)
    postprocessor = PostProcessCocoGrounding(
        coco_api=dataset.coco, tokenlizer=tokenlizer)

    # build evaluator
    evaluator = CocoGroundingEvaluator(
        dataset.coco, iou_types=("bbox",), useCats=True)

    # build captions
    category_dict = dataset.coco.dataset['categories']
    cat_list = [item['name'] for item in category_dict]
    caption = " . ".join(cat_list) + ' .'
    print("Input text prompt:", caption)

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
    with open(os.path.join(base_folder, dataset_path, split, "_results.json"), "w") as f:
        json.dump(results, f)

    return cat_list

def nshotscoop_loop(args, base_folder, dataset_path, split="train", shots=5, seed=42):
    cfg = SLConfig.fromfile(args.config_file)

    # Set random seed for reproducibility
    random.seed(seed)
    torch.manual_seed(seed)

    # Build model
    model, criterion = load_model(args.config_file, args.checkpoint_path, device=args.device)
    model = model.to(args.device)
    model.train() #?

    # Freeze all parameters except prompt/context
    for name, param in model.named_parameters():
        # TODO: maybe prompt_learner is useless here
        if "prompt_learner" in name or "ctx" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    # Build dataloader
    transform = T.Compose([
        T.RandomResize([800], max_size=1333),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    dataset = CocoDetection(
        os.path.join(base_folder, dataset_path, split),
        os.path.join(base_folder, dataset_path, split, "_annotations.coco.json"),
        transforms=transform
    )
    # remove first category
    dataset.coco.dataset["categories"].pop(0)
    tokenlizer = get_tokenlizer.get_tokenlizer(cfg.text_encoder_type)
    # TODO: ???
    postprocessor = PostProcessCocoGrounding(
        coco_api=dataset.coco, tokenlizer=tokenlizer)

    # Sample shots images
    indices = list(range(len(dataset)))
    random.shuffle(indices)
    selected_indices = indices[:shots]
    subset = torch.utils.data.Subset(dataset, selected_indices)

    data_loader = DataLoader(subset, batch_size=cfg.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)

    # Optimizer for prompt/context parameters only
    prompt_params = [p for n, p in model.named_parameters() if p.requires_grad]
    optimizer = Adam(prompt_params, lr=cfg.lr)
    
    # TODO: is it useful? => not very recommended for few shots experiments
    if cfg.onecyclelr:
        lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg.lr, steps_per_epoch=len(data_loader), epochs=cfg.epochs, pct_start=0.2)
    elif cfg.multi_step_lr:
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=cfg.lr_drop_list)
    else:
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, cfg.lr_drop)

    #scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp)
    scaler = torch.cuda.amp.GradScaler(enabled=False)

    # data_loader contains n_images = n_shots
    # TODO: epochs??
    for images, targets in data_loader:
        images = images.tensors.to(args.device)
        # Prepare captions as in your eval loop
        category_dict = dataset.coco.dataset['categories']
        cat_list = [item['name'] for item in category_dict]
        caption = " . ".join(cat_list) + ' .'
        input_captions = [caption] * images.shape[0]

        #outputs = model(images, captions=input_captions)
        
        ## insert here
        captions = [t["caption"] for t in targets]
        input_captions = captions
        cap_list = [t["cap_list"] for t in targets]
        targets = [{k: v.to(args.device) for k, v in t.items() if torch.is_tensor(v)} for t in targets]
        #####

        #with torch.cuda.amp.autocast(enabled=cfg.amp):
        with torch.cuda.amp.autocast(enabled=False):
            outputs = model(images, captions=input_captions)
            
            loss_dict = criterion(outputs, targets, cap_list, input_captions)

            weight_dict = criterion.weight_dict

            losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)
        # TODO: use this? is it multiple-GPU capable
        # reduce losses over all GPUs for logging purposes
        """ 
        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v
                                      for k, v in loss_dict_reduced.items()}
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}
        losses_reduced_scaled = sum(loss_dict_reduced_scaled.values())

        loss_value = losses_reduced_scaled.item()
         """
        loss_dict_unscaled = {f'{k}_unscaled': v
                                      for k, v in loss_dict.items()}
        loss_dict_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict.items() if k in weight_dict}
        losses_scaled = sum(loss_dict_scaled.values())

        loss_value = losses_scaled.item()
        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict)
            sys.exit(1)

        # amp backward function
        #if args.amp:
        if False:
            optimizer.zero_grad()
            scaler.scale(losses).backward()
            if args.clip_max_norms > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_max_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            # original backward function
            optimizer.zero_grad()
            losses.backward()
            if args.clip_max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_max_norm)
            optimizer.step()

        if args.onecyclelr:
            lr_scheduler.step()

        """ metric_logger.update(loss=loss_value, **loss_dict_reduced_scaled, **loss_dict_reduced_unscaled)
        if 'class_error' in loss_dict_reduced:
            metric_logger.update(class_error=loss_dict_reduced['class_error'])
        metric_logger.update(lr=optimizer.param_groups[0]["lr"]) """

        """ _cnt += 1
        if args.debug:
            if _cnt % 15 == 0:
                print("BREAK!"*5)
                break """
    
    # freeze all the layers
    for name, param in model.named_parameters():
        param.requires_grad = False
    
    # Save the tuned prompt/context parameters if needed
    # torch.save(model.ctx, "prompt_tuned_ctx.pth")

    return model

def prepare_prompt_tuning(args, base_folder, dataset_path, split="train", cap_list=None, run_descr=None):
    cfg = SLConfig.fromfile(args.config_file)

    model, criterion = load_model(args.config_file, args.checkpoint_path, device=args.device)
    model.to(args.device)
    criterion.to(args.device)

    for name, param in model.named_parameters():
        # TODO: maybe prompt_learner is useless here
        if "prompt_learner" in name or "ctx" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    # in dataset retrieved from build, the transformation are harder
    # - random horizontal flip present
    # - random resize present (here is actually not used)
    # if args.strog_aug == True
    # - T.RandomSizeCrop
    # - SLT.LightingNoise
    # - SLT.AdjustBrightness
    # - SLT.AdjustContrast
    """ transform = T.Compose([
        T.RandomResize([800], max_size=1333),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]) """
    from data.coco import build
    datasetinfo = {"root": os.path.join(base_folder, dataset_path, split), "anno": os.path.join(base_folder, dataset_path, split, "_annotations.coco.json")}
    # use train_reg to disable augmentation
    #dataset = build(image_set="train", args=cfg, datasetinfo=datasetinfo)
    dataset = build(image_set="train_reg", args=cfg, datasetinfo=datasetinfo)
    """ dataset = CocoDetection(
        os.path.join(base_folder, dataset_path, split),
        os.path.join(base_folder, dataset_path, split, "_annotations.coco.json"),
        transforms=transform
    ) """
    # remove first category
    dataset.coco.dataset["categories"].pop(0)
    # TODO: if postprocessor not used, it's useless
    tokenlizer = get_tokenlizer.get_tokenlizer(cfg.text_encoder_type)
    # TODO: ???
    postprocessor = PostProcessCocoGrounding(
        coco_api=dataset.coco, tokenlizer=tokenlizer)

    # Sample shots images
    indices = list(range(len(dataset)))
    random.shuffle(indices)
    selected_indices = indices[:cfg.shots]
    subset = torch.utils.data.Subset(dataset, selected_indices)

    # log selected indices
    run_descr = "_selind-" + run_descr
    with open(os.path.join(base_folder, dataset_path, split, run_descr), "w") as f:
        f.write(", ".join([str(si) for si in selected_indices]))

    data_loader = DataLoader(subset, batch_size=cfg.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)

    prompt_params = [p for _, p in model.named_parameters() if p.requires_grad]
    optimizer = Adam(prompt_params, lr=cfg.lr)

    captions = " . ".join(cap_list)+" ."
    
    return model, criterion, data_loader, optimizer, args.device, 0, cfg.clip_max_norm, False, None, cfg, None, [captions]*cfg.batch_size, [cap_list]*cfg.batch_size
    # model, criterion, data_loader, optimizer, device, epoch, max_norm, wo_class_error, lr_scheduler, args, logger  

def main(args):
    with open(args.datasets, "r") as f:
        datasets = json.load(f)["datasets"]
    cfg = SLConfig.fromfile(args.config_file)

    classes = {}
    """ 
    for dataset in datasets:
        # TODO: perform shotse here
        # TODO: choose if:
        #                   - save checkpoint (no probably)
        #                   - just use them (few shots didn't kill anybody)
        model = nshotscoop_loop(args, args.datasets_path, get_dataset_key(dataset))

        model.eval()

        classes[get_dataset_key(dataset)] = evaluation_loop_prompt_tuning(args, args.datasets_path, get_dataset_key(dataset)) """
    seed = None
    for experiment in range(args.experiments):
        if args.make_runs_comparable:
            seed = experiment + 42 + 6
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)

            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.use_deterministic_algorithms(True, warn_only=True)

            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            # warning for non-deterministic operations enabled
            os.environ["TORCH_DETERMINISTIC"] = "1"

            print(f"DETERMINISTIC RUN -> seed set to {seed}")

        for dataset in datasets:
            classes[get_dataset_key(dataset)] = get_classes(dataset, args.datasets_path, split="train")

            # TODO: insert epoch logic
            _, model = train_one_epoch(*prepare_prompt_tuning(args, args.datasets_path, get_dataset_key(dataset), split="train", cap_list=classes[get_dataset_key(dataset)], run_descr=f"{cfg.model_desc}-seed_{seed}"))
            evaluation_loop_prompt_tuning(model, args, args.datasets_path, get_dataset_key(dataset), split="valid")
             
        coco_evals = evaluate_many(
            datasets_info=datasets, 
            base_folder=args.datasets_path, 
            classes=classes
        )

        save_metrics_csv_many(
            datasets_info=datasets, 
            base_folder=args.datasets_path, 
            coco_evals=coco_evals, 
            args=args, 
            vp=False,
            mtr_name=f"{cfg.model_desc}-seed_{seed}"
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser("Grounding DINO eval on COCO", add_help=True)

    # load model
    parser.add_argument("--config_file", "-c", type=str,
                        required=True, help="path to config file")
    parser.add_argument("--checkpoint_path", "-p", type=str,
                        required=True, help="path to checkpoint file")

    # post processing
    parser.add_argument("--num_select", type=int, default=300,
                        help="number of topk to select")

    # execution
    parser.add_argument("--num_workers", type=int, default=0, #default=4,
                        help="number of workers for dataloader")
    parser.add_argument("--device", type=str, default="cuda",
                        help="running device (default: cuda)")

    # datasets    
    parser.add_argument('--datasets_json', type=str, default="roboflow_datasets_info.json", 
                        help="json describing the datasets characteristics", dest="datasets")
    parser.add_argument('--datasets_path', type=str, default="./datasets",
                        help="base folder in which are contained datasets", dest="datasets_path")
    
    # experiments
    parser.add_argument('--experiments', type=int, default=1,
        help='Number of experiments to execute', dest='experiments')
    parser.add_argument(
        '--make_runs_comparable', action='store_true', 
        help='Make seed deterministic for each experiment (extract the same images)', dest='make_runs_comparable')

    args = parser.parse_args()

    main(args)


"""
USAGE EXAMPLE
cd /home/ubuntu/claudio/GroundingDINO/demo; 
python /home/ubuntu/claudio/GroundingDINO/demo/val_roboflow_nshots_GroundingDINOCoOp.py \
    -c /home/ubuntu/claudio/GroundingDINO/groundingdino/config/GroungingDINO_SwinB_cfg_coop.py \
    -p /home/ubuntu/claudio/GroundingDINO/weights/groundingdino_swinb_cogcoor.pth \
    --datasets_json /home/ubuntu/claudio/GroundingDINO/roboflow_datasets_info.json \
    --datasets_path /home/ubuntu/claudio/GroundingDINO/datasets \
    --experiments 1 \
    --make_runs_comparable
"""