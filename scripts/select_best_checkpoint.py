import argparse
from groundingdino.util.slconfig import SLConfig
import ovd_prompt.third_party.open_groundingdino.util.misc as utils
import torch
from ovd_prompt.third_party.open_groundingdino.datasets import get_coco_api_from_dataset
from ovd_prompt.third_party.open_groundingdino.datasets.coco import build, remove_first_category
from torch.utils.data import DataLoader
import json
from ovd_prompt.third_party.open_groundingdino.util.utils import  BestMetricHolder
import os
from ovd_prompt.data.roboflow import download_many, get_dataset_key
from ovd_prompt.checkpoints import load_checkpoint
from ovd_prompt.models import build_model
from groundingdino.util.utils import clean_state_dict
from ovd_prompt.third_party.open_groundingdino.engine import evaluate

def create_arg_parser():
    parser = argparse.ArgumentParser(description='Command line argument parser')
    parser.add_argument('--experiment', '-e', type=str, default='groundingdinocoop-swin_B_384_22k-bert-base-uncased-lr_002-shots_4-uctx_4-after_text-seed_42-0', help='experiment name')
    parser.add_argument('--out_base_dir', '-d', type=str, default='./results', help='base directory')
    parser.add_argument('--datasets_json', type=str, default='roboflow_datasets_info.json', help='')
    parser.add_argument('--data_base_dir', type=str, default='datasets', help='path to dataset')
    parser.add_argument('--config_file', '-c', type=str, default='configs/coop/after_text.py', help='path to config file')

    parser.add_argument('--checkpoint_path', type=str, default='./weights/groundingdino_swinb_cogcoor.pth', help='path to checkpoint')
    parser.add_argument('--masks', action='store_true', help='train segmentation head if the flag is provided')
    parser.add_argument('--remove_difficult', action='store_true', help='remove difficult examples')
    parser.add_argument('--fix_size', action='store_true', help='fix image size')
    parser.add_argument('--save_log', action='store_true', help='save log files')
    parser.add_argument('--amp', action='store_true', help='save log files')
    parser.add_argument('--save_results', action='store_true', default=True, help='save log files')
    parser.add_argument('--debug', action='store_true', help='save log files')
    
    return parser

def load_model(args, checkpoint_paths = [], checkpoint_names = [], device: str = "cuda"):
    args.device = device
    model, criterion, postprocessors = build_model(args)
    for chk_path, chk_name in zip(checkpoint_paths, checkpoint_names):
        chk = load_checkpoint(chk_path)
        print(chk.keys())
        if chk_name == "model":
            model.load_state_dict(clean_state_dict(chk[chk_name]), strict=False)
        else:
            model.to_load.load_state_dict(chk[chk_name], strict=False)
    model.eval()
    model.to(device)
    return model, criterion, postprocessors

def main():
    parser = create_arg_parser()
    args = parser.parse_args()

    # load config file
    cfg = SLConfig.fromfile(args.config_file)
    cfg_dict = cfg._cfg_dict.to_dict()
    args_vars = vars(args)
    for k, v in cfg_dict.items():
        if k not in args_vars:
            setattr(args, k, v)
    device = "cuda"


    with open(args.datasets_json, "r") as f:
        d = json.load(f)
        datasets = d["datasets"]
        key = d["key"]    

    # BUILD MODEL
    
    for dataset in datasets:
        best_map_holder = BestMetricHolder(use_ema=False)
        args.output_dir = output_dir = os.path.join(args.out_base_dir, get_dataset_key(dataset), args.experiment)
        if os.path.exists(output_dir):
            files = sorted([f for f in os.listdir(output_dir) if f.endswith('.pth') and not f.endswith('best.pth')])
        else:
            raise FileNotFoundError(f"Folder path {folder_path} does not exist")
        
        dataset_path = os.path.join(args.data_base_dir, get_dataset_key(dataset))
        datasetinfo_valid = {
            "root": os.path.join(dataset_path, "valid"), 
            "anno": os.path.join(dataset_path, "valid", "_annotations.coco.json")
        }
        dataset_val = build(image_set="val", args=args, datasetinfo=datasetinfo_valid)
        sampler_val = torch.utils.data.SequentialSampler(dataset_val)
        data_loader_val = DataLoader(dataset_val, 4, sampler=sampler_val, drop_last=False, collate_fn=utils.collate_fn, num_workers=4)
        base_ds = get_coco_api_from_dataset(dataset_val)
        cfg.n_cls = len(dataset_val.coco.dataset["categories"])
        cfg.anno_path = args.anno_path = datasetinfo_valid["anno"]

        best_epoch = -1
        for checkpoint_path in files:
            print()
            print(f"{checkpoint_path}")
            print()

            checkpoint_paths = [args.checkpoint_path, os.path.join(output_dir, checkpoint_path)]
            checkpoint_names = ["model", "prompt_learner"]
            model, criterion, postprocessors = load_model(cfg, checkpoint_paths, checkpoint_names)

            checkpoint = load_checkpoint(os.path.join(output_dir, checkpoint_path))
            
            epoch = int(checkpoint_path.split(".")[-2][-4:])
            
            test_stats, coco_evaluator = evaluate(
                model, criterion, postprocessors, data_loader_val, base_ds, device, output_dir,
                wo_class_error=False, args=args, logger=(logger if getattr(args, "save_log", False) else None), epoch=epoch
            )
            map_regular = test_stats['coco_eval_bbox'][0] # AP?
            _isbest = best_map_holder.update(map_regular, epoch, is_ema=False)
            if _isbest:
                best_epoch = epoch
                print(f"BEST: prompt_checkpoint{best_epoch:04d}.pth")

        print(f"BEST OVERALL: prompt_checkpoint{best_epoch:04d}.pth")
        checkpoint_paths = [args.checkpoint_path, os.path.join(output_dir, f"prompt_checkpoint{best_epoch:04d}.pth")]
        checkpoint_names = ["model", "prompt_learner"]
        model, criterion, postprocessors = load_model(cfg, checkpoint_paths, checkpoint_names)
        checkpoint = load_checkpoint(checkpoint_paths[1])
        model.save(output_dir, best_epoch, None, None, args, name="prompt_learner", suffix="best")


if __name__ == '__main__':
    main()
