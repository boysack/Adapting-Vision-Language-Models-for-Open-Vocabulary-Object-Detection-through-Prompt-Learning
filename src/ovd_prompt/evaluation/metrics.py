"""Compute COCO metrics for each dataset and save them as CSV files."""
import glob
import json
import os

import numpy as np
import pandas as pd
from pycocotools.coco import COCO

from ovd_prompt.data.roboflow import get_dataset_key
from ovd_prompt.evaluation.per_class_cocoeval import CustomCOCOeval as COCOeval


def evaluate(dataset_info, datasets_base_folder, output_base_folder, experiment_name, classes, split="valid"):
    if split not in ["train", "valid", "test"]:
        raise Exception("The split must be train, valid or test.")

    dataset_folder_name = get_dataset_key(dataset_info)

    # COCO internally checks if folder exists
    cocoGt = COCO(os.path.join(datasets_base_folder, dataset_folder_name, split, "_annotations.coco.json"))
    cocoDt = COCO(os.path.join(output_base_folder, dataset_folder_name, experiment_name, split, "_results.json"))

    print(f"{get_dataset_key(dataset_info)} evaluation..")
    cocoeval = COCOeval(cocoGt=cocoGt, cocoDt=cocoDt, iouType="bbox") # alias for custom one -> look at imports
    cocoeval.evaluate()
    cocoeval.accumulate()
    cocoeval.summarize()
    return cocoeval._derive_coco_results(classes) #, cocoeval


def evaluate_many(datasets_info, datasets_base_folder, output_base_folder, experiment_name, classes, split="valid"):
    if split not in ["train", "valid", "test"]:
        raise Exception("The split must be train, valid or test.")
    # TODO: check if path exists

    coco_evals = {}
    for dataset_info in datasets_info:
        # TODO: try-except -> in this way, a non existing dataset won't block the others
        coco_evals[get_dataset_key(dataset_info)] = evaluate(
            dataset_info=dataset_info,
            datasets_base_folder=datasets_base_folder,
            output_base_folder=output_base_folder,
            experiment_name=experiment_name,
            classes=classes[get_dataset_key(dataset_info)],
            split=split
        )
    return coco_evals


def save_metrics_csv(dataset_info, base_folder, coco_eval, args, split="valid", save_per_class_only=False, return_df=False, vp=False, mtr_name=None, run_number=None, overwrite=False):
    if not save_per_class_only:
        # TODO: implement the saving of the generic metrics
        pass
    
    if mtr_name is None:
        # TODO: name the naming multimodel
        # TODO: args managing??
        #model_name = args.yolo_checkpoint.split(os.sep)[-1].split(".")[0]
        model_name = args.checkpoint_path.split(os.sep)[-1].split(".")[0]
        #conf = str(args.conf).split(".")[-1]
        #iou = str(args.iou).split(".")[-1]
        #mtr_name = f"_cls_mtr-{model_name}-{'vp' if vp else 'tp'}-conf_{conf}-iou_{iou}-"
        mtr_name = f"_mtr-{model_name}-{'vp' if vp else 'tp'}"
    
    mtr_name = "_cls" + mtr_name
    if run_number is not None:
        mtr_name += f"-{run_number}"
    dir_path = os.path.join(base_folder, get_dataset_key(dataset_info), split)
    os.makedirs(dir_path, exist_ok=True)
    files = [f.split(".")[0] for f in os.listdir(dir_path) if (f.startswith(mtr_name) and f.endswith(".csv"))]
    if run_number is not None:
        if mtr_name in files and not overwrite:
            raise Exception(f"The metrics file {mtr_name} already exists. Set overwrite to True to overwrite it.")
    else:
        next_run = 0
        for file in files:
            curr_id = int(file.split("-")[-1])
            next_run = curr_id+1 if curr_id>=next_run else next_run
        mtr_name+=f"-{next_run}"
    
    mtr_name+=".csv"

    # TODO: see if saving transposed is better (as in base_folder/valid)
    with open(os.path.join(base_folder, get_dataset_key(dataset_info),  split, mtr_name),"w") as f:
        metrics = list(coco_eval.keys())[6:] # ["per_class_metrics"]
        f.write(","+",".join(metrics)+"\n")

    with open(os.path.join(base_folder, get_dataset_key(dataset_info), split,  mtr_name), "a") as f:
        metrics = list(coco_eval.values())[6:] # ["per_class_metrics"]
        f.write(f"{get_dataset_key(dataset_info)},"+",".join(f"{x:.2f}" for x in metrics)+"\n")

    # return a dataframe with the per class AP as column, to further aggregate
    # TODO: remove the numerical column (not used)
    if return_df:
        metrics = list(coco_eval.keys())[6:] # metrics name
        values = list(coco_eval.values())[6:] # metrics values
        return pd.DataFrame(values, index=metrics, columns=["AP"])


def save_metrics_csv_many(datasets_info, base_folder, coco_evals, args, split="valid", vp=False, mtr_name=None, run_number=None, overwrite=False):
    if split not in ["train", "valid", "test"]:
        raise Exception("The split must be train, valid or test.")
    # TODO: check if path exists

    # write first row -> will erase previous result (if named the same) !!
    # TODO: numerate results??
    os.makedirs(os.path.join(base_folder, split), exist_ok=True)

    # TODO: name the naming multimodel
    # TODO: args managing??
    if mtr_name is None:
        #model_name = args.yolo_checkpoint.split(os.sep)[-1].split(".")[0]
        model_name = args.checkpoint_path.split(os.sep)[-1].split(".")[0]
        #conf = str(args.conf).split(".")[-1]
        #iou = str(args.iou).split(".")[-1]
        mtr_name = f"{model_name}-{'vp' if vp else 'tp'}" #??
    
    mtr_name = "_mtr-"+mtr_name
    if run_number is not None:
        mtr_name += f"-{run_number}"
    files = [f.split(".")[0] for f in os.listdir(os.path.join(base_folder, split)) if (f.startswith(mtr_name) and f.endswith(".csv"))]
    if run_number is not None:
        if mtr_name in files and not overwrite:
            raise Exception(f"The metrics file {mtr_name} already exists. Set overwrite to True to overwrite it.")
    else:
        next_run = 0
        for file in files:
            curr_id = int(file.split("-")[-1])
            next_run = curr_id+1 if curr_id>=next_run else next_run
        mtr_name+=f"-{next_run}"
    
    mtr_name+=".csv"

    with open(os.path.join(base_folder, split,  mtr_name), "w") as f:
        metrics = list(list(coco_evals.values())[0].keys())[:6] # ["AP", "AP50", "AP75", "APs", "APm", "APl"]
        f.write(","+",".join(metrics)+"\n")

    # accumulate each dataset per class result and merge them, considering even eventual duplicates (average the reuslts in case)
    dfs = []
    for dataset_info in datasets_info:
        with open(os.path.join(base_folder, split, mtr_name), "a") as f:
            metrics = list(coco_evals[get_dataset_key(dataset_info)].values())[:6] # ["AP", "AP50", "AP75", "APs", "APm", "APl"]
            f.write(f"{get_dataset_key(dataset_info)},"+",".join(f"{x:.2f}" for x in metrics)+"\n")
        #save_metrics_csv(dataset_info, base_folder, coco_evals[get_dataset_key(dataset_info)], split, save_per_class_only=True)
        dfs.append(
            save_metrics_csv(
                dataset_info, 
                base_folder, 
                coco_evals[get_dataset_key(dataset_info)], 
                args, split, 
                save_per_class_only=True, 
                return_df=True,
                vp=vp,
                #mtr_name="".join(mtr_name.split('.')[:-1])
                mtr_name="-".join(mtr_name.split('-')[:-1]),
                run_number=run_number,
                overwrite=overwrite
            )
        )
    
    # average over the datasets, skipping the undefined (nan) values
    avg = pd.DataFrame([list(coco_eval.values())[:6] for coco_eval in coco_evals.values()], dtype=float).mean()
    with open(os.path.join(base_folder, split, mtr_name), "a") as f:
        f.write("average,"+",".join(f"{x:.2f}" for x in avg)+"\n")
    print(f"Average AP over {len(coco_evals)} dataset(s): {avg[0]:.2f}")

    per_class_df = pd.concat(dfs)
    per_class_df = per_class_df.groupby(per_class_df.index, sort=False).mean()
    # TODO: is not synced with _mtr (for now ok) => will get the same number of mtr_name, regardless the fact that maybe another "_cls"+mtr_name with that number is already saved in the folder
    per_class_df.to_csv(os.path.join(base_folder, split, "_cls"+mtr_name))


def get_avg_std(base_folder, experiment, split="valid", range=None):
    folder = os.path.join(base_folder, split)
    pattern = os.path.join(folder, f"{experiment}*.csv")
    csv_files = glob.glob(pattern)

    if not csv_files:
        return None

    dfs = [pd.read_csv(f, header=0, index_col=0) for f in csv_files]

    stacked = np.stack([df.values for df in dfs])
    # TODO: is using nanmean ok? nanmean: skip nan values, so they do not contribute to the average and std
    avg = np.nanmean(stacked, axis=0)
    std = np.nanstd(stacked, axis=0)

    # TODO: could happend that, for some dfs, not all indexes are present
    avg_df = pd.DataFrame(avg.squeeze(), columns=dfs[0].columns, index=dfs[0].index)
    std_df = pd.DataFrame(std.squeeze(), columns=dfs[0].columns, index=dfs[0].index)

    # Combine into a single DataFrame with MultiIndex
    result = pd.concat([avg_df, std_df], keys=["avg", "std"])
    return result
