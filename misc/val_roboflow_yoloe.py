import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import json
from val_roboflow_args import parse_args
from val_roboflow_utils import convert_yolo_to_coco_many, download_many, evaluate_many, get_classes_many, save_coco_resulst_many, save_metrics_csv_many, validate_many

from val_roboflow_utils import convert_yolo_to_coco, get_dataset_key, validate, save_coco_results
def main(args):
    # open datasets json
    with open(args.datasets, "r") as f:
        datasets = json.load(f)
        key = datasets["key"]
        datasets = datasets["datasets"]

    # TODO: print useful information
    print(f"Visual prompt: {args.vp}")

    # check if datasets folder exists, if not create it
    os.makedirs(args.datasets_path, exist_ok=True)

    # begin download loop
    # TODO: for now, key is written in the json, but probably is better to use an argument to not hard write anything
    download_many(
        datasets_info=datasets, 
        key=key, 
        output_folder=args.datasets_path
    )

    # get classs from the annotation file
    # TODO: is this really good?
    # classes[datasets[idx]["project"]+"-"+datasets[idx]["version"]]
    classes = get_classes_many(
        datasets_info=datasets, 
        base_folder=args.datasets_path
    )

    # many path => too much memory
    """ 
    results = validate_many(
        datasets_info=datasets, 
        base_folder=args.datasets_path, 
        yolo_checkpoint=args.yolo_checkpoint, 
        classes=classes, device=args.device, 
        conf=args.conf, 
        iou=args.iou, 
        save=args.save, 
        batch=args.batch,
        vp=args.vp
        )

    converted = convert_yolo_to_coco_many(datasets_info=datasets, results=results)
    save_coco_resulst_many(datasets_info=datasets, base_folder=args.datasets_path, converted=converted)
    """

    seed = None
    for experiment in range(args.experiments):
        if args.make_runs_comparable:
            seed = experiment + 42
        # one path => memory efficient
        for dataset_info in datasets:
            results = validate(
                dataset_info=dataset_info,
                base_folder=args.datasets_path,
                classes=classes[get_dataset_key(dataset_info)], 
                #model=model, # TODO: can't call set_classes for the same model multiple times (boh)
                yolo_checkpoint=args.yolo_checkpoint,
                device=args.device,
                split="valid", # default
                conf=args.conf,
                iou=args.iou,
                save=args.save,
                batch=args.batch,
                vp=args.vp,
                seed=seed
            )
            converted = convert_yolo_to_coco(
                results
            )
            save_coco_results(
                dataset_info=dataset_info,
                base_folder=args.datasets_path,
                converted=converted,
                split="valid"
                # TODO: append option
            )

        # key: (class_metrics, coco_eval object)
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
            vp=args.vp
        )
        #print(type(coco_evals["flir-camera-objects-fsod-tdqp-1"]))

    # TODO: save aggregates

if __name__=="__main__":
    args = parse_args()
    main(args)