"""Select the smallest set of images that covers every class with at least n annotations."""
import json
import os
from collections import defaultdict

import torch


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
    
    from pulp import LpProblem, LpVariable, LpMinimize, lpSum, LpBinary, LpStatus, PULP_CBC_CMD
    # Create the LP problem
    prob = LpProblem("AnnotationSelection", LpMinimize)

    # Binary variables for whether to select each image
    x = [LpVariable(f"x_{i}", cat=LpBinary) for i in range(num_images)]

    # Objective: minimize number of selected images
    prob += lpSum(x)

    # Constraints: for each class, select enough images to get at least n annotations
    for j in range(num_classes):
        prob += lpSum(img_cls[i][j] * x[i] for i in range(num_images)) >= nshots, f"class_{j}_coverage"

    # without enough annotations the problem has no solution, and no image would be selected
    totals = img_cls.sum(dim=0)
    too_few = {cat["name"]: int(totals[i]) for i, cat in enumerate(orig_ann["categories"]) if totals[i] < nshots}
    if too_few:
        raise ValueError(f"Cannot select {nshots} shots from {orig_ann_path}: these classes have fewer annotations: {too_few}")

    prob.solve(PULP_CBC_CMD(msg=False))
    if LpStatus[prob.status] != "Optimal":
        raise RuntimeError(f"Image selection failed for {orig_ann_path}: solver status {LpStatus[prob.status]}")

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
