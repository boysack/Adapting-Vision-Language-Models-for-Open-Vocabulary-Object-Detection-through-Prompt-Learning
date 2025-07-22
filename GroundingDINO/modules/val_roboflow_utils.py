
from collections import defaultdict
import gc
import json
import random
import pandas as pd
import numpy as np
from roboflow import Roboflow
import os

import torch
#from ultralytics.engine.results import Results
#from ultralytics.models.yolo.model import YOLOE
#from ultralytics.models.yolo.yoloe.predict_vp import YOLOEVPSegPredictor

from pycocotools.coco import COCO
#from pycocotools.cocoeval import COCOeval
#from customcocoeval import CustomCOCOeval as COCOeval
from modules.customcocoeval import CustomCOCOeval as COCOeval
import glob

# TODO: get parse_args out of val_tp_roboflow
# VISUAL PROMTING
def get_visual_cues_from_coco_annotations(dataset_info, base_folder, split="train", shuffle=True, seed=None):
    """
    Extracts visual cues (bounding boxes and class labels) from COCO-style annotation files.
    Args:
        dataset_info (dict): Information about the dataset, used to determine dataset key.
        base_folder (str): Base directory containing the dataset.
        split (str, optional): Dataset split to use ('train', 'val', etc.). Defaults to "train".
        shuffle (bool, optional): Whether to shuffle the annotations before processing. Defaults to True.
    Returns:
        tuple:
            file_names (list of str): List of image file paths corresponding to the extracted cues.
            visuals (dict): Dictionary containing:
                - "bboxes": List of numpy arrays, each with shape (num_bboxes, 4) for each image.
                - "cls": List of numpy arrays, each with shape (num_bboxes,) containing class indices for each image.
    Notes:
        - Only one annotation per category per image is included.
        - Bounding boxes are converted from [x, y, width, height] to [x_min, y_min, x_max, y_max].
        - Class IDs are adjusted from COCO's 1-based indexing to 0-based indexing (as used in YOLO).
    """

    with open(os.path.join(base_folder, get_dataset_key(dataset_info), split, "_annotations.coco.json"), "r") as f:
        train_anns = json.load(f)

    if shuffle:
        if seed:
            random.seed(seed)
        random.shuffle(train_anns["annotations"])
        
    cues = []
    for ann in train_anns["annotations"]:
        a = {
            "image_id": ann["image_id"],
            "category_id": ann["category_id"],
            "bbox": [ann["bbox"][0], ann["bbox"][1], ann["bbox"][0]+ann["bbox"][2], ann["bbox"][1]+ann["bbox"][3]],
        }
        if len(cues) == 0:
            cues.append(a)
        elif (a["category_id"] not in [c["category_id"] for c in cues]):# and (a["image_id"] not in [c["image_id"] for c in cues]):
            cues.append(a)

    d = defaultdict(list)
    for cue in cues:
        d[cue["image_id"]].append((cue["category_id"], cue["bbox"]))
    file_names = [os.path.join(base_folder, get_dataset_key(dataset_info), split, img["file_name"]) for k, _ in d.items() for img in train_anns["images"] if img["id"]==k]

    visuals = dict(
        # an element for each image
        bboxes=[
            # np array with shape: bboxes_per_image, 4
        ]
        ,
        # an element for each image
        cls=[
            # np array with shape: bboxes_per_image
        ]
    )

    for idx, img_id in enumerate(d.keys()):
        # create a new empy array for the image cues
        visuals["bboxes"].append(np.empty((0,4)))
        visuals["cls"].append(np.empty(0).astype(int))
        for cat_id, bbox in d[img_id]:
            visuals["bboxes"][idx] = np.vstack([visuals["bboxes"][idx], np.array(bbox)])
            visuals["cls"][idx] = np.hstack([visuals["cls"][idx], np.array(cat_id-1, dtype=int)]) # NB: in COCO, cat_id starts at 1, in yolo at 0

    return file_names, visuals

def get_yolo_visual_pe(dataset_info, base_folder, model, split="train", shuffle=True, seed=None):
    model.eval()

    file_names, visuals = get_visual_cues_from_coco_annotations(dataset_info=dataset_info, base_folder=base_folder, split=split, shuffle=shuffle, seed=seed)

    # TODO: save visual cues in a folder
    model.predict(file_names, prompts=visuals, predictor=YOLOEVPSegPredictor, return_vpe=True, verbose=False)
    vpe_tensor = torch.stack([model.predictor.vpe[idx, cl, :] for idx, cls in enumerate(visuals["cls"]) for cl in cls])
    vpe_tensor = vpe_tensor.unsqueeze(0)[:,[idx for idx, _ in sorted(enumerate([cl for cls in visuals["cls"] for cl in cls]), key=lambda x: x[1])],:]

    model.predictor = None

    return vpe_tensor

# TEXT(+VISUAL) PROMTING
def download(dataset_info, output_folder, key=None, rf=None):
    if key is None and rf is None:
        raise Exception("One between key or rf must be passed as argument.")
    
    # name of where the dataset will be stored
    dataset_folder_name = get_dataset_key(dataset_info)

    # if the dataset already exists, warning
    if os.path.exists(os.path.join(output_folder, dataset_folder_name)):
        print(f"{dataset_folder_name} is already in {output_folder}. To download again, please delete/move/rename the folder first.")
    
    # else, download
    else:
        # for multiple download, instantiate just once the Roboflow object
        if rf is None:
            rf = Roboflow(api_key=key)
        project = rf.workspace(dataset_info["workspace"]).project(dataset_info["project"])
        version = project.version(dataset_info["version"])
        #dataset = version.download(dataset_info["format"], location=output_folder)
        version.download(dataset_info["format"], location=os.path.join(output_folder, dataset_folder_name))
        print(f"{get_dataset_key(dataset_info)} has been downloaded in folder {output_folder}!")

# TODO: pass json and open inside?
def download_many(datasets_info, key, output_folder):
    rf = Roboflow(api_key=key)
    for dataset_info in datasets_info:
        download(dataset_info, output_folder=output_folder, rf=rf)

def get_classes(dataset_info, base_folder, split="valid"):
    if split not in ["train", "valid", "test"]:
        raise Exception("The split must be train, valid or test.")
    
    dataset_folder_name = get_dataset_key(dataset_info)
    with open(os.path.join(base_folder, dataset_folder_name, split, "_annotations.coco.json"), "r") as f:
        ann = json.load(f)
    # [1:] -> ignore first one (not relevant)
    return [c["name"] for c in ann["categories"]][1:]

def get_classes_many(datasets_info, base_folder, split="valid"):
    if split not in ["train", "valid", "test"]:
        raise Exception("The split must be train, valid or test.")
    
    classes = {}
    for dataset_info in datasets_info:
        # TODO: is a dictionary ok for a key?
        #classes[dataset_info] = (get_classes(dataset_info, base_folder, split))
        classes[get_dataset_key(dataset_info)] = get_classes(dataset_info, base_folder, split)
    return classes

# TODO:
@torch.no_grad()
def validate(dataset_info, base_folder, classes, yolo_checkpoint=None, model=None, device="cuda", split="valid", conf=0.25, iou=0.7, save=False, batch=16, vp=False, delete_model=True, verbose=True, seed=None):
    if yolo_checkpoint is None and model is None:
        raise Exception("One between yolo_checkpoint or model must be passed as argument.")
    if split not in ["train", "valid", "test"]:
        raise Exception("The split must be train, valid or test.")
    if device == "mps":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    elif device == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = "cpu"

    dataset_folder_name = get_dataset_key(dataset_info)

    if model is None:
        # TODO: check if yolo_checkpoint exists
        model = YOLOE(yolo_checkpoint)

    model = model.eval().to(device)

    if vp:
        pe = get_yolo_visual_pe(dataset_info=dataset_info, base_folder=base_folder, model=model, seed=seed)
    else:
        pe = model.get_text_pe(classes)

    model.set_classes(classes, pe)

    with open(os.path.join(base_folder, dataset_folder_name, split, "_annotations.coco.json"), "r") as f:
        annotations = json.load(f)

    # used to implement a simple for loop
    #file_names = []
    #file_names = [img["file_name"] for img in annotations["images"]]

    files = [os.path.join(base_folder, dataset_folder_name, split, img["file_name"]) for img in annotations["images"]]
    # predict for the images in  base_folder/dataset_folder_name/split
    if verbose:
        if torch.cuda.is_available():
            print(f"Before predict: Allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB, Reserved: {torch.cuda.memory_reserved() / 1024**2:.2f} MB")
    # TODO: figured out that predict DO NOT manage batches size properly (!!), so implement a loop since memory finishes quickly
    results = []
    for b in range(int(np.ceil(len(files)/batch))):
        if b == (len(files)//batch):
            # last batch of non divisible => take all
            f = files[b*batch :]
        else:
            f = files[b*batch : (b+1)*batch]
        # TODO: to("cpu") ??
        # Killed
        #results+=[r.to("cpu") for r in model.predict(f, verbose=verbose, conf=conf, iou=iou, save=save, batch=batch, save_dir=os.path.join(base_folder, "runs", get_dataset_key(dataset_info=dataset_info)))]
        # GPU memory full
        #results+=model.predict(f, verbose=verbose, conf=conf, iou=iou, save=save, batch=batch, save_dir=os.path.join(base_folder, "runs", get_dataset_key(dataset_info=dataset_info)))

        results_loc=model.predict(f, verbose=verbose, conf=conf, iou=iou, save=save, batch=batch, save_dir=os.path.join(base_folder, "runs", get_dataset_key(dataset_info=dataset_info)))
        results+=[{"width":r.orig_img.shape[1], "height":r.orig_img.shape[1], "file_name":r.path.split("/")[-1], "detections":r.summary()} for r in results_loc]

    if verbose:
        if torch.cuda.is_available():
            print(f"After predict: Allocated: {torch.cuda.memory_allocated() / 1024**2:.2f} MB, Reserved: {torch.cuda.memory_reserved() / 1024**2:.2f} MB")

    if delete_model:
        del model
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    return results

# TODO:
@torch.no_grad()
def validate_many(datasets_info, base_folder, yolo_checkpoint, classes, device="cuda", split="valid", conf=0.25, iou=0.7, save=False, batch=16, vp=False):
    if split not in ["train", "valid", "test"]:
        raise Exception("The split must be train, valid or test.")
    if device == "mps":
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    elif device == "cuda":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = "cpu"
    # TODO: check if yolo_checkpoint exists

    #model = YOLOE(yolo_checkpoint).eval().to(device)
    results = {}
    for dataset_info in datasets_info:
        # TODO: is a dictionary ok for a key?
        #classes[dataset_info] = (get_classes(dataset_info, base_folder, split))
        results[get_dataset_key(dataset_info)] = validate(
            dataset_info,
            base_folder,
            classes=classes[get_dataset_key(dataset_info)], 
            #model=model, # TODO: can't call set_classes for the same model multiple times (boh)
            yolo_checkpoint=yolo_checkpoint,
            device=device,
            split=split,
            conf=conf,
            iou=iou,
            save=save,
            batch=batch,
            vp=vp
        )
    return results

def convert_yolo_to_coco(results, result_class):#=Results):
    id_counter = 0
    res = {
        "annotations": [],
        "images": []
    }
    # TODO: if results[0] is Result, else
    if isinstance(results[0], Results):
        results = [{"width":r.orig_img.shape[1], "height":r.orig_img.shape[1], "file_name":r.path.split("/")[-1], "detections":r.summary()} for r in results]

    """ for i, r in enumerate(results):
        # image loop
        for j, rr in enumerate(r.summary()): """
    for i, r in enumerate(results):
        # image loop
        for j, rr in enumerate(r["detections"]):
            # detection loop
            d = {
                "id": id_counter, # TODO: temporary exploit to create a unique id for each detection, maybe use something better
                "image_id": i,
                "category_id": rr["class"] + 1, # TODO: the category_id in COCO datasets starts at 0
                "bbox": [rr["box"]["x1"], rr["box"]["y1"], rr["box"]["x2"]-rr["box"]["x1"], rr["box"]["y2"]-rr["box"]["y1"]],
                "score": rr["confidence"], 
                "area": (rr["box"]["x2"]-rr["box"]["x1"]) * (rr["box"]["y2"]-rr["box"]["y1"]) # TODO: is x2 always bigger than xw1? y2 always bigger than y1?
            }
            # TODO: for now incremental assuming that coco annotations are saved with incremental ids
            # if not, follow the list comprehension above to get the id of the image using as "key" to search the image the path,that should be unique
            res["annotations"].append(d) 

            id_counter+=1

        im = {
            "id": i,
            #"width": r.orig_img.shape[1],
            "width": r["width"],
            "height": r["height"],
            "file_name": r["file_name"],
        }

        res["images"].append(im)

    return res

def convert_yolo_to_coco_many(results, datasets_info):
    converted = {}
    for dataset_info in datasets_info:
        converted[get_dataset_key(dataset_info)] = convert_yolo_to_coco(
            results[get_dataset_key(dataset_info)]
        )
    return converted

def save_coco_results(dataset_info, base_folder, converted, split="valid", result_name="_result.json"):
    if split not in ["train", "valid", "test"]:
        raise Exception("The split must be train, valid or test.")
    # TODO: check if folder exists?

    dataset_folder_name = get_dataset_key(dataset_info)
    with open(os.path.join(base_folder, dataset_folder_name, split, result_name), "w") as f:
        json.dump(converted, f, indent=4)

def save_coco_resulst_many(datasets_info, base_folder, converted, split="valid", result_name_dict=None):
    if split not in ["train", "valid", "test"]:
        raise Exception("The split must be train, valid or test.")
    
    for dataset_info in datasets_info:
        if result_name_dict:
            save_coco_results(dataset_info, base_folder, converted[get_dataset_key(dataset_info)], result_name=result_name_dict[get_dataset_key(dataset_info)])
        else:
            save_coco_results(dataset_info, base_folder, converted[get_dataset_key(dataset_info)])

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
    
    per_class_df = pd.concat(dfs)
    per_class_df = per_class_df.groupby(per_class_df.index, sort=False).mean()
    # TODO: is not synced with _mtr (for now ok) => will get the same number of mtr_name, regardless the fact that maybe another "_cls"+mtr_name with that number is already saved in the folder
    per_class_df.to_csv(os.path.join(base_folder, split, "_cls"+mtr_name))

def get_dataset_key(dataset_info):
    return dataset_info["project"]+"-"+dataset_info["version"]

# TODO: make it even possible to find the experiment with parameters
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

if __name__=="__main__":
    get_avg_std("datasets", "_cls_mtr-groundingdinocoop-swin_B_384_22k-bert-base-uncased-lr_02-shots_4-uctx_8").to_csv("./datasets/valid/avg_std_cls_mtr-groundingdinocoop-swin_B_384_22k-bert-base-uncased-lr_02-shots_4-uctx_8-0_9.csv")
    get_avg_std("datasets", "_mtr-groundingdinocoop-swin_B_384_22k-bert-base-uncased-lr_02-shots_4-uctx_8").to_csv("./datasets/valid/avg_std_mtr-groundingdinocoop-swin_B_384_22k-bert-base-uncased-lr_02-shots_4-uctx_8-0_9.csv")