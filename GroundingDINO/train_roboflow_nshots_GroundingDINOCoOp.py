# Copyright (c) 2022 IDEA. All Rights Reserved.
# ------------------------------------------------------------------------
import os
import argparse
from collections import defaultdict
import datetime
import json
import math
import random
import time
from pathlib import Path
import sys
from typing import Iterable
from xxlimited import new
from groundingdino.models.GroundingDINO.groundingdino_coop import get_caption_mode
import numpy as np
import torch
from torch.optim.lr_scheduler import SequentialLR
from torch.utils.data import DataLoader, DistributedSampler

from modules.val_roboflow_utils import download_many, get_dataset_key
from util.get_param_dicts import get_param_dict
from util.logger import setup_logger
from util.slconfig import DictAction, SLConfig
from util.utils import  BestMetricHolder
import util.misc as utils

import datasets
from datasets import build_dataset, get_coco_api_from_dataset
from datasets.coco import build
from engine import evaluate#, train_one_epoch

from groundingdino.util.utils import clean_state_dict

from pycocotools.coco import COCO

import wandb

def get_args_parser():
    parser = argparse.ArgumentParser('Set transformer detector', add_help=False)
    # configuration
    parser.add_argument('--config_file', '-c', type=str, required=True)
    parser.add_argument('--options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file.')

    # datasets
    parser.add_argument('--datasets_json', '-dj',  type=str, default='../roboflow_datasets_info.json', help='path to datasets json')
    parser.add_argument('--datasets_path', '-dp', type=str, default='../datasets', help='path to datasets')
    parser.add_argument('--remove_difficult', action='store_true') #unused
    parser.add_argument('--fix_size', action='store_true') # used inside coco.py/make_coco_transforms

    # training
    # TODO: this is probably retrieved dinamically
    parser.add_argument('--outputs_path', '-o', type=str, default='results', help='path where to save')

    # TODO: cast this to one argument (this is actually prompt learner checkpoint, rename it)
    parser.add_argument('--resume', action='store_true', help='resume from checkpoint')  
    parser.add_argument('--resume_name', '-r', default='prompt_checkpoint_best.pth', help='resume checkpoint name')  
    parser.add_argument('--resume_number', '-n', default=0, type=int, help='run number')
    parser.add_argument('--resume_path', '-rp', default='', help='resume checkpoint path')
    #parser.add_argument('--pretrain_model_path', '-p', help='load pretrained model checkpoint')

    #parser.add_argument('--finetune_ignore', type=str, nargs='+') #??
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N', help='start epoch') #??

    parser.add_argument('--device', default='cuda', help='device to use for training / testing')
    parser.add_argument('--num_workers', default=8, type=int, help='number of workers for dataloader')
    parser.add_argument('--amp', action='store_true', help="train with mixed precision")
    parser.add_argument('--seed', default=42, type=int, help='random seed')

    parser.add_argument('--eval', action='store_true')
    parser.add_argument('--test', action='store_true')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--find_unused_params', action='store_true')
    parser.add_argument('--save_results', action='store_true')
    parser.add_argument('--save_log', action='store_true')
    parser.add_argument('--wandb_log', action='store_true')

    # distributed training
    parser.add_argument('--world_size', default=1, type=int, help='number of distributed processes')
    parser.add_argument('--dist_url', default='env://', help='url used to set up distributed training')
    parser.add_argument('--rank', default=0, type=int, help='number of distributed processes')
    parser.add_argument("--local_rank", type=int, help='local rank for DistributedDataParallel')
    parser.add_argument("--local-rank", type=int, help='local rank for DistributedDataParallel')
    
    # experiments
    parser.add_argument('--experiments', '-e', type=int, default=1, help='number of experiments to execute')
    # TODO: is it now really needed?
    parser.add_argument('--make_runs_comparable', action='store_true', help='make seed deterministic for each experiment', dest='make_runs_comparable')
    parser.add_argument('--note', default='', help='add some notes to the experiment')
    
    return parser

def build_model_main(args):
    # we use register to maintain models from catdet6 on.
    from groundingdino.models.registry import MODULE_BUILD_FUNCS
    assert args.modelname in MODULE_BUILD_FUNCS._module_dict

    build_func = MODULE_BUILD_FUNCS.get(args.modelname)
    # TODO: this is not valid for normal groundingdino, since it returns just model, BUT groundingdino doens't need to train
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
    print_freq = 10

    _cnt = 0

    for samples, targets in metric_logger.log_every(data_loader, print_freq, header, logger=logger):

        samples = samples.to(device)
        """ captions = [t["caption"] for t in targets]
        cap_list = [t["cap_list"] for t in targets] """
        # TODO: maybe remove 1 to labels here
        targets = [{k: v.to(device) for k, v in t.items() if torch.is_tensor(v)} for t in targets]
        with torch.cuda.amp.autocast(enabled=args.amp):
            outputs = model(samples, captions=captions[:samples.tensors.shape[0]]) # reshape to manage drop_last=False
            tokenized, _, new_cap_list, new_captions = get_caption_mode(model, args, cap_list, captions)
            
            outputs['token'] = tokenized
            """ # cls loss just considering the original class textual description
            if model.prompt_learner and args.cls_loss_without_ctx:
                new_captions = model.add_ctx_tokens_to_captions(captions[:samples.tensors.shape[0]])
                loss_dict = criterion(outputs, targets, cap_list[:samples.tensors.shape[0]], new_captions)

            # cls loss just considering the context tokens
            elif model.prompt_learner and args.cls_loss_just_ctx:
                new_captions, new_cap_list = model.add_ctx_tokens_to_both(captions[:samples.tensors.shape[0]], cap_list[:samples.tensors.shape[0]])
                # TODO: make this a function
                just_ctx_cap_list = []
                for orig_b, new_b in zip(cap_list[:samples.tensors.shape[0]], new_cap_list):
                    just_ctx_cap_list_b = []
                    for orig, new in zip (orig_b, new_b):
                        # remove the first occurrence of orig in new
                        if orig and orig in new:
                            just_ctx = new.replace(orig, '', 1).strip()
                        else:
                            just_ctx = new
                        just_ctx_cap_list_b.append(just_ctx)
                    just_ctx_cap_list.append(just_ctx_cap_list_b)
                loss_dict = criterion(outputs, targets, just_ctx_cap_list, new_captions)

            # wrong cls loss
            elif model.prompt_learner and args.cls_loss_wrong:
                loss_dict = criterion(outputs, targets, cap_list[:samples.tensors.shape[0]], captions[:samples.tensors.shape[0]])

            # cls loss considering both context and original class textual description (default)
            elif model.prompt_learner:
                new_captions, new_cap_list = model.add_ctx_tokens_to_both(captions[:samples.tensors.shape[0]], cap_list[:samples.tensors.shape[0]])
                loss_dict = criterion(outputs, targets, new_cap_list, new_captions)
            else:
                raise Exception("Unrecognized configuration for the loss.") """

            loss_dict = criterion(outputs, targets, new_cap_list[:samples.tensors.shape[0]], new_captions[:samples.tensors.shape[0]])
        
            weight_dict = criterion.weight_dict

            losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)
        # reduce losses over all GPUs for logging purposes
        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v for k, v in loss_dict_reduced.items()}
        loss_dict_reduced_scaled = {k: v * weight_dict[k] for k, v in loss_dict_reduced.items() if k in weight_dict}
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

def train(args, cfg=None):
    #utils.setup_distributed(args) # XXX: dist
    # load cfg file and update the args
    if cfg is None:
        cfg = SLConfig.fromfile(args.config_file)
        print("Loading config file from {}".format(args.config_file))
    #time.sleep(args.rank * 0.02) # XXX: dist
    if args.options is not None:
        cfg.merge_from_dict(args.options)

    #if args.rank == 0: # XXX: dist
    if True:
        # save configuration of the model
        save_cfg_path = os.path.join(args.output_dir, "config_cfg.py")
        cfg.dump(save_cfg_path)
        save_json_path = os.path.join(args.output_dir, "config_args_raw.json")
        with open(save_json_path, 'w') as f:
            json.dump(vars(args), f, indent=2)

    # update args with cfg
    cfg_dict = cfg._cfg_dict.to_dict()
    args_vars = vars(args)
    for k, v in cfg_dict.items():
        if k not in args_vars:
            setattr(args, k, v)
        """ else:
            # TODO: useful?
            raise ValueError("Key {} can used by args only".format(k)) """

    # update some new args temporally
    if not getattr(args, 'debug', None):
        args.debug = False

    # setup logger
    os.makedirs(args.output_dir, exist_ok=True)
    logger = setup_logger(output=os.path.join(args.output_dir, 'info.txt'), distributed_rank=args.rank, color=False, name="detr")

    logger.info("git:\n  {}\n".format(utils.get_sha()))
    logger.info("Command: "+' '.join(sys.argv))
    #if args.rank == 0: # XXX: dist
    if True:
        save_json_path = os.path.join(args.output_dir, "config_args_all.json")
        with open(save_json_path, 'w') as f:
            json.dump(vars(args), f, indent=2)
        logger.info("Full config saved to {}".format(save_json_path))

    #logger.info('world size: {}'.format(args.world_size)) # XXX: dist
    #logger.info('rank: {}'.format(args.rank)) # XXX: dist
    #logger.info('local_rank: {}'.format(args.local_rank)) # XXX: dist

    logger.info("args: " + str(args) + '\n')

    device = torch.device(args.device)

    logger.debug("build model ... ...")
    model, criterion, postprocessors = build_model_main(args)
    wo_class_error = False
    model.to(device)
    logger.debug("build model, done.")


    model_without_ddp = model
    #if args.distributed: # XXX: dist
    if False:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=args.find_unused_params)
        model._set_static_graph()
        model_without_ddp = model.module
    n_parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info('number of params:'+str(n_parameters))
    logger.info("params before freezing:\n"+json.dumps({n: p.numel() for n, p in model.named_parameters() if p.requires_grad}, indent=2))

    param_dicts = get_param_dict(args, model_without_ddp)

    # unfreeze some layers
    for name, param in model.named_parameters():
        # TODO: for now hardcoded
        for keyword in ['prompt_learner', 'ctx']: # cfg.unfreeze_keywords
            if keyword in name:
                param.requires_grad_(True)
            else:
                param.requires_grad_(False)

    logger.info("params after freezing:\n"+json.dumps({n: p.numel() for n, p in model.named_parameters() if p.requires_grad}, indent=2))
    
    optimizer = torch.optim.AdamW(param_dicts, lr=args.lr, weight_decay=args.weight_decay)

    logger.debug("build dataset ... ...")
    logger.debug("creating nshots annotations ... ...")

    # create nshots ready ann file and save selected_imgs for reproducibility
    selected_imgs_cls_cnt = create_nshots_coco_anns(os.path.join(args.dataset_path, "train"), cfg.shots)
    selected_imgs_cls_cnt_path = os.path.join(args.output_dir, "selected_imgs_cls_cnt.json")
    with open(selected_imgs_cls_cnt_path, "w") as f:
        json.dump(selected_imgs_cls_cnt, f)
    logger.info(f"selected nshots image ids saved at {selected_imgs_cls_cnt_path}")

    # build train and validation dataset
    datasetinfo_train = {
        "root": os.path.join(args.dataset_path, "train"), 
        "anno": os.path.join(args.dataset_path, "train", f"_annotations.coco.{cfg.shots}shots.json")
    }
    
    image_set = "train" # use train_reg instead of train to disable augmentation (fix resize + normalization)
    logger.info(f"image_set used (it influences the augmentation): {image_set}")
    dataset_train = build(image_set=image_set, args=args, datasetinfo=datasetinfo_train)
    #dataset_train = build(image_set=image_set, args=args, datasetinfo=datasetinfo_train)

    datasetinfo_valid = {
        "root": os.path.join(args.dataset_path, "valid"), 
        "anno": os.path.join(args.dataset_path, "valid", "_annotations.coco.json")
    }
    dataset_val = build(image_set="val", args=args, datasetinfo=datasetinfo_valid)

    #if args.distributed: # XXX: dist
    if False:
        sampler_val = DistributedSampler(dataset_val, shuffle=False)
        if not args.eval:
            sampler_train = DistributedSampler(dataset_train)
    else:
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)
        if not args.eval:
            sampler_train = torch.utils.data.RandomSampler(dataset_train)

    if not args.eval:
        #batch_sampler_train = torch.utils.data.BatchSampler(sampler_train, args.batch_size, drop_last=True)
        batch_sampler_train = torch.utils.data.BatchSampler(sampler_train, args.batch_size, drop_last=False) # TODO: drop_last=True?
        data_loader_train = DataLoader(dataset_train, batch_sampler=batch_sampler_train, collate_fn=utils.collate_fn, num_workers=args.num_workers) # shuffle=False

    data_loader_val = DataLoader(dataset_val, 4, sampler=sampler_val, drop_last=False, collate_fn=utils.collate_fn, num_workers=args.num_workers)
    logger.info(f"datasets created")

    # TODO: in CoOp paper warmup is set to 1e-5 for one epoch
    start_factor = 1e-5 / args.lr if args.lr <= 1e-5 else 0.1
    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=start_factor, end_factor=1.0, total_iters=cfg.warmup_epochs)
    if args.onecyclelr:
        lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, steps_per_epoch=len(data_loader_train), epochs=args.epochs, pct_start=0.2)
    elif args.multi_step_lr:
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.lr_drop_list)
    elif args.cosine_annealing:
        # used in CoOp
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=0.0, last_epoch=-1)
    else:
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_drop)

    lr_scheduler = SequentialLR(
        optimizer, 
        schedulers=[warmup_scheduler, lr_scheduler],
        milestones=[cfg.warmup_epochs]
    )
    logger.info(f"lr_scheduler created")

    # load pretrained model
    if args.frozen_weights is not None:
        checkpoint = torch.load(args.frozen_weights, map_location='cpu')
        model_without_ddp.load_state_dict(clean_state_dict(checkpoint['model']), strict=False)

    # resume prompt learner
    output_dir = Path(args.output_dir)
    if args.resume and os.path.exists(args.resume_path):
        if args.resume_path.startswith('https'):
            checkpoint = torch.hub.load_state_dict_from_url(
                args.resume_path, map_location='cpu', check_hash=True)
        else:
            checkpoint = torch.load(args.resume_path, map_location='cpu')
        # TODO: maybe save with "model" as key? for now hardcoded
        model_without_ddp.prompt_learner.load_state_dict(clean_state_dict(checkpoint['prompt_learner']), strict=False)
        #model_without_ddp.load_state_dict(clean_state_dict(checkpoint['model']),strict=False)

        if not args.eval and 'optimizer' in checkpoint and 'lr_scheduler' in checkpoint and 'epoch' in checkpoint: # always
        #if not False and 'optimizer' in checkpoint and 'lr_scheduler' in checkpoint and 'epoch' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            lr_scheduler.load_state_dict(checkpoint['lr_scheduler'])
            args.start_epoch = checkpoint['epoch'] + 1

    base_ds = get_coco_api_from_dataset(dataset_val)
    base_ds.dataset["categories"].pop(0) # remove first category (not meaningful)

    if args.eval: # always
    #if False:
        os.environ['EVAL_FLAG'] = 'TRUE'
        for name, param in model.named_parameters():
            param.requires_grad_(False)

        test_stats, coco_evaluator = evaluate(model, criterion, postprocessors,
                                              data_loader_val, base_ds, device, 
                                              args.output_dir, wo_class_error=wo_class_error, args=args)
        if args.output_dir:
            utils.save_on_master(coco_evaluator.coco_eval["bbox"].eval, output_dir / "eval.pth")

        log_stats = {**{f'test_{k}': v for k, v in test_stats.items()} }
        if args.output_dir and utils.is_main_process():
            with (output_dir / "log.txt").open("a") as f:
                f.write(json.dumps(log_stats) + "\n")

        return
    
    # used in train_one_epoch
    coco = COCO(datasetinfo_train["anno"])
    coco.dataset["categories"].pop(0) # remove first category (not meaningful)
    category_dict = coco.loadCats(coco.getCatIds())
    cap_list = [item['name'] for item in category_dict]

    captions = [" . ".join(cap_list) + ' .'] * args.batch_size
    cap_list = [cap_list] * args.batch_size
    
    logger.info("Start training")
    start_time = time.time()
    best_map_holder = BestMetricHolder(use_ema=False)

    for epoch in range(args.start_epoch, args.epochs):
        epoch_start_time = time.time()
        #if args.distributed: # XXX: dist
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
                    'lr_scheduler': lr_scheduler.state_dict(),
                    'args': args,
                }
                torch.save(prompt_ckpt, checkpoint_path)
                
        if not args.onecyclelr:
            lr_scheduler.step()

        # eval
        test_stats, coco_evaluator = evaluate(
            model, criterion, postprocessors, data_loader_val, base_ds, device, args.output_dir,
            wo_class_error=wo_class_error, args=args, logger=(logger if args.save_log else None), epoch=epoch
        )
        map_regular = test_stats['coco_eval_bbox'][0] # AP?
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

        if args.wandb_log:
            test_stats_names = ["AP", "AP50", "AP75", "APs", "APm", "APl"]
            test_stats_values = test_stats['coco_eval_bbox'][:6] # just AP
            train_stats_wandb = {
                                (
                                    f'interm_loss/{k}' if k.split("_")[-1] == "interm"
                                    else f'unscaled_loss/{k}' if k.split("_")[-1] == "unscaled"
                                    else f'aux_loss/{k}' if k.split("_")[-1].isdigit()
                                    else f'loss/{k}'
                                ): v
                                    for k, v in train_stats.items()
                                }
            log_wdb = {
                **{k:v for k,v in train_stats_wandb.items()},
                **{f'test/{k}': v for k, v in zip(test_stats_names, test_stats_values)}
            }
            wandb.log(log_wdb, step=epoch)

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
        from datasets.data_util import remove
        for filename in copyfilelist:
            print("Removing: {}".format(filename))
            remove(filename)

def create_nshots_coco_anns(annotation_folder, nshots, overwrite=False):
    orig_ann_path = os.path.join(annotation_folder, "_annotations.coco.json")
    nshots_ann_path = os.path.join(annotation_folder, f"_annotations.coco.{nshots}shots.json")
    if not overwrite and os.path.exists(nshots_ann_path):
        with open(nshots_ann_path, "r") as f:
            new_ann = json.load(f)

        cnt = defaultdict(int)
        for ann in new_ann["annotations"]:
            if ann["category_id"] == 0:
                # just to check
                raise ValueError("Category 0 is not allowed in the annotations, something is off with the file.")
            cnt[int(ann["category_id"])] += 1
        cnt = dict(sorted(cnt.items(), key=lambda x: x[0]))
        ret = {
            "images": [img["id"] for img in new_ann["images"]],
            "class_count": cnt
        }
        return ret

    with open(orig_ann_path, "r") as f:
        orig_ann = json.load(f)

    cat_0 = orig_ann["categories"].pop(0) # remove first category (not meaningful)

    num_images = len(orig_ann["images"])
    num_classes = len(orig_ann["categories"])
    img_cls = torch.zeros(num_images, num_classes)

    img_to_idx = {img["id"]: i for i, img in enumerate(orig_ann["images"])}
    idx_to_img = {i: img["id"] for i, img in enumerate(orig_ann["images"])}
    cls_to_idx = {cat["id"]: i for i, cat in enumerate(orig_ann["categories"])}
    idx_to_cls = {i: cat["id"] for i, cat in enumerate(orig_ann["categories"])}

    for ann in orig_ann["annotations"]:
        img_cls[img_to_idx[ann["image_id"]], cls_to_idx[ann["category_id"]]] += 1
    
    from pulp import LpProblem, LpVariable, LpMinimize, lpSum, LpBinary, PULP_CBC_CMD
    # Create the LP problem
    prob = LpProblem("AnnotationSelection", LpMinimize)

    # Binary variables for whether to select each image
    x = [LpVariable(f"x_{i}", cat=LpBinary) for i in range(num_images)]

    # Objective: minimize number of selected images
    prob += lpSum(x)

    # Constraints: for each class, select enough images to get at least n annotations
    for j in range(num_classes):
        prob += lpSum(img_cls[i][j] * x[i] for i in range(num_images)) >= nshots, f"class_{j}_coverage"

    prob.solve(PULP_CBC_CMD(msg=False))

    # prepare selected indices and images and return them
    selected_idxs = [i for i in range(num_images) if x[i].value() == 1]
    selected_imgs = [idx_to_img[i] for i in selected_idxs]

    # create the new annotation file
    new_ann = {
        "info": orig_ann.get("info", {}),
        "licenses": orig_ann.get("licenses", []),
        "categories": [cat_0] + orig_ann.get("categories", []), # add back the first category
        "images": [img for img in orig_ann["images"] if img["id"] in selected_imgs],
        "annotations": [ann for ann in orig_ann["annotations"] if ann["image_id"] in selected_imgs],
    }

    with open(nshots_ann_path, "w") as f:
        json.dump(new_ann, f)

    # return the selected image ids
    ret = {
        "images": selected_imgs,
        "class_count": dict(sorted({idx_to_cls[i]: int(img_cls[selected_idxs, i].sum().item()) for i in range(num_classes)}.items(), key=lambda x: x[0]))
    }
    return ret

if __name__ == '__main__':
    parser = argparse.ArgumentParser('GroundingDINOCoOp training and evaluation script', parents=[get_args_parser()])
    args = parser.parse_args()
    with open(args.datasets_json, "r") as f:
        d = json.load(f)    
        datasets = d["datasets"]
        key = d["key"]
    # download datasets, if not already downloaded
    download_many(datasets, key, args.datasets_path)
    # load config file
    print(f"Loading config file {args.config_file}")
    cfg = SLConfig.fromfile(args.config_file)
    # TODO: merge_from_dict(args.options)??

    for experiment in range(args.experiments):
        if args.make_runs_comparable:
            args.seed = args.seed + experiment
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(args.seed)
                torch.cuda.manual_seed_all(args.seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        
        for dataset in datasets:
            # create a unique output_dir for this run
            base_output_dir = os.path.join(args.outputs_path, get_dataset_key(dataset), f"{cfg.model_desc}-seed_{args.seed}")
            output_dir = f"{base_output_dir}-0"
            suffix = 0
            while os.path.exists(output_dir):
                suffix += 1
                output_dir = f"{base_output_dir}-{suffix}"
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            args.output_dir = output_dir

            args.dataset_path = os.path.join(args.datasets_path, get_dataset_key(dataset))
            args.anno_path = os.path.join(args.datasets_path, get_dataset_key(dataset), "train", "_annotations.coco.json")

            # TODO: set even output_dir to resume_path?
            # TODO: how to set manually resume_path?
            if not args.resume_path and args.resume and args.resume_name and args.run_number:
                args.resume_path = os.path.join(args.outputs_path, get_dataset_key(dataset), f"{cfg.model_desc}-seed_{args.seed}-{args.run_number}", args.resume_name)
                if not os.path.exists(args.resume_path):
                    raise FileNotFoundError(f"Resume path {args.resume_path} does not exist")

            import cProfile
            import pstats

            if args.wandb_log:
                wandb.init(
                    project="groundingdinocoop",
                    name=args.output_dir,
                    config={**vars(args), **cfg._cfg_dict.to_dict()}
                )

            with cProfile.Profile() as pr:
                train(args, cfg)
            stats = pstats.Stats(pr)
            stats.sort_stats(pstats.SortKey.CUMULATIVE).print_stats(50)

            if args.wandb_log:
                wandb.finish()
            """ 
            stats.dump_stats(os.path.join(output_dir, "profile_stats.prof")) 
            """

"""
python train_roboflow_nshots_GroundingDINOCoOp.py \
--config_file groundingdino/config/GroungingDINO_SwinB_cfg_coop_after_text.py \
--experiments 1 \
--make_runs_comparable \
--save_results \
--save_log
"""