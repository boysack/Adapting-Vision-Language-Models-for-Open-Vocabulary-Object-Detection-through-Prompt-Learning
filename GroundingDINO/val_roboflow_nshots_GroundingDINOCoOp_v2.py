# Copyright (c) 2022 IDEA. All Rights Reserved.
# ------------------------------------------------------------------------

# [ADDED]
import argparse
import datetime
import json
import math
import random
import time
from pathlib import Path
import os, sys
from typing import Iterable
import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler

from misc.val_roboflow_utils import download_many
from modules.val_roboflow_utils import get_dataset_key
from util.get_param_dicts import get_param_dict
from util.logger import setup_logger
from util.slconfig import DictAction, SLConfig
from util.utils import  BestMetricHolder
import util.misc as utils

import data
from data import build_dataset, get_coco_api_from_dataset
from engine import evaluate#, train_one_epoch

from groundingdino.util.utils import clean_state_dict


def get_args_parser():
    parser = argparse.ArgumentParser('Set transformer detector', add_help=False)
    parser.add_argument('--config_file', '-c', type=str, required=True)
    parser.add_argument('--options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file.')

    # dataset parameters
    parser.add_argument("--datasets_json", type=str, required=True, help='path to datasets json')
    parser.add_argument("--datasets_path", type=str, required=True, help='path to datasets')
    parser.add_argument('--remove_difficult', action='store_true')
    parser.add_argument('--fix_size', action='store_true')

    # training parameters
    parser.add_argument('--output_base_folder', default='./results',
                        help='path where to save, empty for no saving') # unused
    parser.add_argument('--note', default='',
                        help='add some notes to the experiment')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=42, type=int)

    parser.add_argument('--resume', action='store_true', help='resume from checkpoint')  
    parser.add_argument('--run_number', default=0, type=int, help='resume run number')
    parser.add_argument('--resume_name', default='', help='resume checkpoint name')  


    parser.add_argument('--pretrain_model_path', help='load from other checkpoint')
    parser.add_argument('--finetune_ignore', type=str, nargs='+')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--find_unused_params', action='store_true')
    parser.add_argument('--save_results', action='store_true')
    parser.add_argument('--save_log', action='store_true')

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
    parser.add_argument('--rank', default=0, type=int,
                        help='number of distributed processes')
    parser.add_argument("--local_rank", type=int, help='local rank for DistributedDataParallel')
    parser.add_argument("--local-rank", type=int, help='local rank for DistributedDataParallel')
    parser.add_argument('--amp', action='store_true',
                        help="Train with mixed precision")
    
    # experiments
    parser.add_argument('--experiments', type=int, default=1, help='Number of experiments to execute', dest='experiments')
    parser.add_argument('--make_runs_comparable', action='store_true', help='Make seed deterministic for each experiment (extract the same images)', dest='make_runs_comparable')
    
    return parser


def build_model_main(args):
    # we use register to maintain models from catdet6 on.
    #from models.registry import MODULE_BUILD_FUNCS
    from groundingdino.models.registry import MODULE_BUILD_FUNCS
    assert args.modelname in MODULE_BUILD_FUNCS._module_dict

    build_func = MODULE_BUILD_FUNCS.get(args.modelname)
    model, criterion, postprocessors = build_func(args)
    return model, criterion, postprocessors

def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0, 
                    wo_class_error=False, lr_scheduler=None, args=None, logger=None,
                    captions=None, cap_list=None):
    if captions is None or cap_list is None:
        raise Exception("Empty captions or cap_list")
    
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)


    model.train()
    criterion.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    if not wo_class_error:
        metric_logger.add_meter('class_error', utils.SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = args.shots

    _cnt = 0


    for samples, targets in metric_logger.log_every(data_loader, print_freq, header, logger=logger):

        samples = samples.to(device)
        """ captions = [t["caption"] for t in targets]
        cap_list = [t["cap_list"] for t in targets] """
        targets = [{k: v.to(device) for k, v in t.items() if torch.is_tensor(v)} for t in targets]
        with torch.cuda.amp.autocast(enabled=args.amp):
            outputs = model(samples, captions=captions)
            loss_dict = criterion(outputs, targets, cap_list, captions)

            weight_dict = criterion.weight_dict

            losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)
        # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v
                                      for k, v in loss_dict_reduced.items()}
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}
        losses_reduced_scaled = sum(loss_dict_reduced_scaled.values())

        loss_value = losses_reduced_scaled.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        # amp backward function
        if args.amp:
            optimizer.zero_grad()
            scaler.scale(losses).backward()
            if max_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            # original backward function
            optimizer.zero_grad()
            losses.backward()
            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()

        if args.onecyclelr:
            lr_scheduler.step()


        metric_logger.update(loss=loss_value, **loss_dict_reduced_scaled, **loss_dict_reduced_unscaled)
        if 'class_error' in loss_dict_reduced:
            metric_logger.update(class_error=loss_dict_reduced['class_error'])
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        _cnt += 1
        if args.debug:
            if _cnt % 15 == 0:
                print("BREAK!"*5)
                break

    if getattr(criterion, 'loss_weight_decay', False):
        criterion.loss_weight_decay(epoch=epoch)
    if getattr(criterion, 'tuning_matching', False):
        criterion.tuning_matching(epoch)


    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    resstat = {k: meter.global_avg for k, meter in metric_logger.meters.items() if meter.count > 0}
    if getattr(criterion, 'loss_weight_decay', False):
        resstat.update({f'weight_{k}': v for k,v in criterion.weight_dict.items()})
    return resstat

def train(args):
    #utils.setup_distributed(args) # dist
    # load cfg file and update the args
    print("Loading config file from {}".format(args.config_file))
    #time.sleep(args.rank * 0.02) # dist
    cfg = SLConfig.fromfile(args.config_file)
    if args.options is not None:
        cfg.merge_from_dict(args.options)
    #if args.rank == 0: # dist
    if True:
        # save configuration of the model
        save_cfg_path = os.path.join(args.output_dir, "config_cfg.py")
        cfg.dump(save_cfg_path)
        save_json_path = os.path.join(args.output_dir, "config_args_raw.json")
        with open(save_json_path, 'w') as f:
            json.dump(vars(args), f, indent=2)
    cfg_dict = cfg._cfg_dict.to_dict()
    args_vars = vars(args)
    for k,v in cfg_dict.items():
        if k not in args_vars:
            setattr(args, k, v)
        """ else:
            raise ValueError("Key {} can used by args only".format(k)) """

    # update some new args temporally
    if not getattr(args, 'debug', None):
        args.debug = False

    # setup logger
    os.makedirs(args.output_dir, exist_ok=True)
    logger = setup_logger(output=os.path.join(args.output_dir, 'info.txt'), distributed_rank=args.rank, color=False, name="detr")

    logger.info("git:\n  {}\n".format(utils.get_sha()))
    logger.info("Command: "+' '.join(sys.argv))
    #if args.rank == 0: # dist
    if True:
        save_json_path = os.path.join(args.output_dir, "config_args_all.json")
        with open(save_json_path, 'w') as f:
            json.dump(vars(args), f, indent=2)
        logger.info("Full config saved to {}".format(save_json_path))

    # adapted => annotation path loaded before the execution of the function
    """
    with open(args.datasets_json) as f:
        dataset_meta = json.load(f)
    if args.use_coco_eval:
        args.coco_val_path = dataset_meta["val"][0]["anno"]
     """

    #logger.info('world size: {}'.format(args.world_size)) # dist
    #logger.info('rank: {}'.format(args.rank)) # dist
    #logger.info('local_rank: {}'.format(args.local_rank)) # dist

    logger.info("args: " + str(args) + '\n')

    device = torch.device(args.device)
    # fix the seed for reproducibility
    seed = args.seed #+ utils.get_rank() # dist
    if args.make_runs_comparable:
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)


    logger.debug("build model ... ...")
    model, criterion, postprocessors = build_model_main(args)
    wo_class_error = False
    model.to(device)
    logger.debug("build model, done.")


    model_without_ddp = model
    #if args.distributed: # dist
    if False:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=args.find_unused_params)
        model._set_static_graph()
        model_without_ddp = model.module
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info('number of params:'+str(n_parameters))
    logger.info("params before freezing:\n"+json.dumps({n: p.numel() for n, p in model.named_parameters() if p.requires_grad}, indent=2))

    param_dicts = get_param_dict(args, model_without_ddp)
    
    # freeze some layers
    """ if args.freeze_keywords is not None:
        for name, parameter in model.named_parameters():
            for keyword in args.freeze_keywords:
                if keyword in name:
                    parameter.requires_grad_(False)
                    break """
    # unfreeze prompt learner parameters
    for name, param in model.named_parameters():
        for keyword in ["prompr_learner", "ctx"]:
            if keyword in name:
                param.requires_grad_(True)
            else:
                param.requires_grad_(False)

    logger.info("params after freezing:\n"+json.dumps({n: p.numel() for n, p in model.named_parameters() if p.requires_grad}, indent=2))
    
    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr, weight_decay=args.weight_decay)

    logger.debug("build dataset ... ...")
    # adapted => use directly build for coco datasets and slice the training, using #shots images
    #if not args.eval: # always
    """ if True:
        num_of_dataset_train = len(dataset_meta["train"])
        if num_of_dataset_train == 1:
            dataset_train = build_dataset(image_set='train', args=args, datasetinfo=dataset_meta["train"][0])
        else:
            from torch.utils.data import ConcatDataset
            dataset_train_list = []
            for idx in range(len(dataset_meta["train"])):
                dataset_train_list.append(build_dataset(image_set='train', args=args, datasetinfo=dataset_meta["train"][idx]))
            dataset_train = ConcatDataset(dataset_train_list)
        logger.debug("build dataset, done.")
        logger.debug(f'number of training dataset: {num_of_dataset_train}, samples: {len(dataset_train)}')

    dataset_val = build_dataset(image_set='val', args=args, datasetinfo=dataset_meta["val"][0]) """

    # create nshots ready ann file
    selected_ann_ids = create_nshots_ann_file(args, cfg.shots)

    # build train and validation dataset
    # use train_reg instead of train to disable augmentation
    from data.coco import build
    datasetinfo_train = {
        "root": os.path.join(args.dataset_path, "train"), 
        "anno": os.path.join(args.dataset_path, "train", "_annotations.coco.nshots.json")
        #"anno": os.path.join(args.dataset_path, "train", "_annotations.coco.json")
    }
    dataset_train = build(image_set="train", args=args, datasetinfo=datasetinfo_train)
    #dataset_train = build(image_set="train_reg", args=args, datasetinfo=datasetinfo_train)

    datasetinfo_valid = {
        "root": os.path.join(args.dataset_path, "valid"), 
        "anno": os.path.join(args.dataset_path, "valid", "_annotations.coco.json")
    }
    dataset_val = build(image_set="val", args=args, datasetinfo=datasetinfo_valid)
    
    # old wrong code for nshots
    """ 
    indices = list(range(len(dataset_train)))
    random.shuffle(indices)
    selected_indices = indices[:cfg.shots]
    dataset_train = torch.utils.data.Subset(dataset_train, selected_indices) 
    """

    # Save selected indices for reproducibility
    split_path = os.path.join(args.output_dir, f"selected_ann_ids.json")
    with open(split_path, "w") as f:
        json.dump(selected_ann_ids, f)
    logger.info(f"Saved selected annotations ids to {split_path}")

    #if args.distributed: # dist
    if False:
        sampler_val = DistributedSampler(dataset_val, shuffle=False)
        if not args.eval:
            sampler_train = DistributedSampler(dataset_train)
    else:
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)
        if not args.eval: # always
        #if True:
            sampler_train = torch.utils.data.RandomSampler(dataset_train)

    if not args.eval: # always
    #if True:
        batch_sampler_train = torch.utils.data.BatchSampler(
            sampler_train, args.batch_size, drop_last=True)
        data_loader_train = DataLoader(dataset_train, batch_sampler=batch_sampler_train,
                                    collate_fn=utils.collate_fn, num_workers=args.num_workers)

    data_loader_val = DataLoader(dataset_val, 4, sampler=sampler_val,
                                 drop_last=False, collate_fn=utils.collate_fn, num_workers=args.num_workers)

    if args.onecyclelr:
        lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, steps_per_epoch=len(data_loader_train), epochs=args.epochs, pct_start=0.2)
    elif args.multi_step_lr:
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.lr_drop_list)
    
    # used in CoOp
    elif args.cosine_annealing:
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.0, last_epoch=-1)
    else:
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_drop)


    base_ds = get_coco_api_from_dataset(dataset_val)

    if args.frozen_weights is not None:
        checkpoint = torch.load(args.frozen_weights, map_location='cpu')
        # model_without_ddp.detr.load_state_dict(clean_state_dict(checkpoint['model']), strict=False)
        model_without_ddp.load_state_dict(clean_state_dict(checkpoint['model']), strict=False)

    output_dir = Path(args.output_dir)
    args.resume_path = os.path.join(args.output_dir, args.resume_name)
    if args.resume and os.path.exists(os.path.join(args.resume_path)):
        if args.resume_path.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(
                args.resume_path, map_location='cpu', check_hash=True)
        else:
            checkpoint = torch.load(args.resume_path, map_location='cpu')
        # TODO: prompt_learner loading, actually can be done by a better checking
        model_without_ddp.prompt_learner.load_state_dict(clean_state_dict(checkpoint['prompt_learner']), strict=False)
        #model_without_ddp.load_state_dict(clean_state_dict(checkpoint['model']),strict=False)

        if not args.eval and 'optimizer' in checkpoint and 'lr_scheduler' in checkpoint and 'epoch' in checkpoint: # always
        #if not False and 'optimizer' in checkpoint and 'lr_scheduler' in checkpoint and 'epoch' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            args.start_epoch = checkpoint['epoch'] + 1

    if (not args.resume) and args.pretrain_model_path:
        checkpoint = torch.load(args.pretrain_model_path, map_location='cpu')['model']
        from collections import OrderedDict
        _ignorekeywordlist = args.finetune_ignore if args.finetune_ignore else []
        ignorelist = []

        def check_keep(keyname, ignorekeywordlist):
            for keyword in ignorekeywordlist:
                if keyword in keyname:
                    ignorelist.append(keyname)
                    return False
            return True

        logger.info("Ignore keys: {}".format(json.dumps(ignorelist, indent=2)))
        _tmp_st = OrderedDict({k:v for k, v in utils.clean_state_dict(checkpoint).items() if check_keep(k, _ignorekeywordlist)})

        _load_output = model_without_ddp.load_state_dict(_tmp_st, strict=False)
        logger.info(str(_load_output))


    
    if args.eval: # always
    #if False:
        os.environ['EVAL_FLAG'] = 'TRUE'
        for name, param in model.named_parameters():
            param.requires_grad_(False)

        test_stats, coco_evaluator = evaluate(model, criterion, postprocessors,
                                              data_loader_val, base_ds, device, args.output_dir, wo_class_error=wo_class_error, args=args)
        if args.output_dir:
            utils.save_on_master(coco_evaluator.coco_eval["bbox"].eval, output_dir / "eval.pth")

        log_stats = {**{f'test_{k}': v for k, v in test_stats.items()} }
        if args.output_dir and utils.is_main_process():
            with (output_dir / "log.txt").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")

        return
    
    # used in train_one_epoch
    from pycocotools.coco import COCO
    coco = COCO(datasetinfo_train["anno"])
    coco.dataset["categories"].pop(0) # remove first category (not meaningful)
    category_dict = coco.loadCats(coco.getCatIds())
    cap_list = [item['name'] for item in category_dict]
    captions = [" . ".join(cap_list) + ' .']*args.batch_size
    cap_list = [cap_list] * args.batch_size
    
    print("Start training")
    start_time = time.time()
    best_map_holder = BestMetricHolder(use_ema=False)

    for epoch in range(args.start_epoch, args.epochs):
        epoch_start_time = time.time()
        #if args.distributed: # dist
        if False:
            sampler_train.set_epoch(epoch)

        train_stats = train_one_epoch(
            model, criterion, data_loader_train, optimizer, device, epoch,
            args.clip_max_norm, wo_class_error=wo_class_error, lr_scheduler=lr_scheduler, args=args, logger=(logger if args.save_log else None),
            captions=captions, cap_list=cap_list)
        if args.output_dir:
            checkpoint_paths = [output_dir / 'prompt_checkpoint.pth']
            # extra checkpoint before LR drop and every 100 epochs
            if (epoch + 1) % args.lr_drop == 0 or (epoch + 1) % args.save_checkpoint_interval == 0:
                checkpoint_paths.append(output_dir / f'prompt_checkpoint{epoch:04}.pth')
            for checkpoint_path in checkpoint_paths:
                prompt_ckpt = {
                    'prompt_learner': model_without_ddp.prompt_learner.state_dict(),
                    'epoch': epoch,
                    'optimizer': optimizer.state_dict(),
                    'args': args,
                }
                torch.save(prompt_ckpt, checkpoint_path)
                
        if not args.onecyclelr:
            lr_scheduler.step()
        if args.output_dir:
            checkpoint_paths = [output_dir / 'prompt_checkpoint.pth']
            # extra checkpoint before LR drop and every 100 epochs
            if (epoch + 1) % args.lr_drop == 0 or (epoch + 1) % args.save_checkpoint_interval == 0:
                checkpoint_paths.append(output_dir / f'prompt_checkpoint{epoch:04}.pth')
            for checkpoint_path in checkpoint_paths:
                prompt_ckpt = {
                    'prompt_learner': model_without_ddp.prompt_learner.state_dict(),
                    'epoch': epoch,
                    'optimizer': optimizer.state_dict(),
                    'args': args,
                }
                torch.save(prompt_ckpt, checkpoint_path)
                
        # eval
        test_stats, coco_evaluator = evaluate(
            model, criterion, postprocessors, data_loader_val, base_ds, device, args.output_dir,
            wo_class_error=wo_class_error, args=args, logger=(logger if args.save_log else None)
        )
        map_regular = test_stats['coco_eval_bbox'][0]
        _isbest = best_map_holder.update(map_regular, epoch, is_ema=False)
        if _isbest:
            checkpoint_path = output_dir / 'prompt_checkpoint_best.pth'
            prompt_ckpt = {
                'prompt_learner': model_without_ddp.prompt_learner.state_dict(),
                'epoch': epoch,
                'optimizer': optimizer.state_dict(),
                'args': args,
            }
            torch.save(prompt_ckpt, checkpoint_path)
        log_stats = {
            **{f'train_{k}': v for k, v in train_stats.items()},
            **{f'test_{k}': v for k, v in test_stats.items()},
        }


        try:
            log_stats.update({'now_time': str(datetime.datetime.now())})
        except:
            pass
        
        epoch_time = time.time() - epoch_start_time
        epoch_time_str = str(datetime.timedelta(seconds=int(epoch_time)))
        log_stats['epoch_time'] = epoch_time_str

        if args.output_dir and utils.is_main_process():
            with (output_dir / "log.txt").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")

            # for evaluation logs
            if coco_evaluator is not None:
                (output_dir / 'eval').mkdir(exist_ok=True)
                if "bbox" in coco_evaluator.coco_eval:
                    filenames = ['latest.pth']
                    if epoch % 50 == 0:
                        filenames.append(f'{epoch:03}.pth')
                    for name in filenames:
                        torch.save(coco_evaluator.coco_eval["bbox"].eval,
                                   output_dir / "eval" / name)
    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    print('Training time {}'.format(total_time_str))

    # remove the copied files.
    copyfilelist = vars(args).get('copyfilelist')
    if copyfilelist and args.local_rank == 0:
        from data.data_util import remove
        for filename in copyfilelist:
            print("Removing: {}".format(filename))
            remove(filename)

def create_nshots_ann_file(args, nshots):
    #import json
    #import os

    # Path to the original annotation file
    orig_ann_path = os.path.join(args.dataset_path, "train", "_annotations.coco.json")
    nshots_ann_path = os.path.join(args.dataset_path, "train", "_annotations.coco.nshots.json")

    # Load the original annotation file
    with open(orig_ann_path, "r") as f:
        coco_data = json.load(f)

    # Build a mapping from image_id to image dict
    image_id_to_image = {img["id"]: img for img in coco_data["images"]}

    # Build a mapping from category_id to list of annotation indices
    from collections import defaultdict
    catid_to_anns = defaultdict(list)
    for idx, ann in enumerate(coco_data["annotations"]):
        catid_to_anns[ann["category_id"]].append(ann)

    selected_annotations = []
    selected_image_ids = set()
    for cat in coco_data["categories"][1:]: # skip first category (not meaningful)
        cat_id = cat["id"]
        anns = catid_to_anns[cat_id]
        assert len(anns) >= nshots, f"Not enough annotations for class '{cat['name']}' (category_id={cat_id}): found {len(anns)}, required {nshots}"
        
        #import random
        random.shuffle(anns)
        selected = anns[:nshots]
        selected_ann_ids = []
        selected_ann_ids.extend([ann["id"] for ann in selected])

        selected_annotations.extend(selected)
        for ann in selected:
            selected_image_ids.add(ann["image_id"])

    # For each annotation, create a unique image (duplicate if needed)
    selected_images = []
    new_annotations = []
    for idx, ann in enumerate(selected_annotations):
        old_img = image_id_to_image[ann["image_id"]]
        new_img = old_img.copy()
        new_img_id = idx  # unique image id for each annotation
        new_img["id"] = new_img_id
        selected_images.append(new_img)

        new_ann = ann.copy()
        new_ann["image_id"] = new_img_id
        new_ann["id"] = idx
        new_annotations.append(new_ann)

    coco_nshots = {
        "info": coco_data.get("info", {}),
        "licenses": coco_data.get("licenses", []),
        "categories": coco_data.get("categories", []),
        "images": selected_images,
        "annotations": new_annotations,
    }

    with open(nshots_ann_path, "w") as f:
        json.dump(coco_nshots, f)
    
    return selected_ann_ids

if __name__ == '__main__':
    parser = argparse.ArgumentParser('GroundingDINOCoOp training and evaluation script', parents=[get_args_parser()])
    args = parser.parse_args()
    with open(args.datasets_json, "r") as f:
        d = json.load(f)
        datasets = d["datasets"]
        key = d["key"]
        
    download_many(datasets, key, args.datasets_path)
    
    cfg = SLConfig.fromfile(args.config_file)
    for experiment in range(args.experiments):
        args.seed = 42 + experiment
        """ if args.make_runs_comparable:
            seed = experiment + 42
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

            print(f"DETERMINISTIC RUN -> seed set to {seed}") """
        
        for dataset in datasets:
            # remove initial _mtr, TODO: change in cfg if this way it works

            # Create a unique output_dir if it already exists
            suffix = 1
            base_output_dir = os.path.join(args.output_base_folder, get_dataset_key(dataset), f"{'-'.join(cfg.model_desc.split('-')[1:])}-seed_{args.seed}_{suffix}")
            output_dir = base_output_dir
            while os.path.exists(output_dir):
                output_dir = f"{base_output_dir}_{suffix}"
                suffix += 1
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            args.output_dir = output_dir

            args.dataset_path = os.path.join(args.datasets_path, get_dataset_key(dataset))
            args.anno_path = os.path.join(args.datasets_path, get_dataset_key(dataset), "train", "_annotations.coco.json")
            
            if args.resume and args.resume_name and args.run_number:
                # scan for correct run number
                import re
                parent_dir = os.path.join(args.output_base_folder, get_dataset_key(dataset))
                pattern = re.compile(rf"{'-'.join(cfg.model_desc.split('-')[1:])}-seed_{args.seed}_(\d+)")
                max_run_number = 0
                if os.path.exists(parent_dir):
                    for entry in os.listdir(parent_dir):
                        match = pattern.match(entry)
                        if match:
                            run_num = int(match.group(1))
                            if run_num > max_run_number:
                                max_run_number = run_num
                args.run_number = max_run_number if max_run_number > 0 else 1
                args.resume_path = os.path.join(args.parent_dir, f"{'-'.join(cfg.model_desc.split('-')[1:])}-seed_{args.seed}_{args.run_number}", args.resume_name)
            
            import cProfile
            import pstats

            with cProfile.Profile() as pr:
                train(args)
            stats = pstats.Stats(pr)
            stats.sort_stats(pstats.SortKey.CUMULATIVE).print_stats(30) 
            """ 
            stats.dump_stats(os.path.join(output_dir, "profile_stats.prof")) """


"""
python val_roboflow_nshots_GroundingDINOCoOp_v2.py \
  --c groundingdino/config/GroungingDINO_SwinB_cfg_coop.py \
  --device cuda \
  --experiments 1 \
  --make_runs_comparable \
"""