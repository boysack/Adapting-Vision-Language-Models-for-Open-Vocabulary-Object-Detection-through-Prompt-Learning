"""Download and inspect Roboflow datasets exported in COCO format."""
import json
import os

from roboflow import Roboflow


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


def get_dataset_key(dataset_info):
    return dataset_info["project"]+"-"+dataset_info["version"]
