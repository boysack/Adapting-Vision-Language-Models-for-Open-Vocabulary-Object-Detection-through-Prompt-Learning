import argparse

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--datasets_json',
        default="roboflow_datasets_info.json",
        type=str,
        dest="datasets"
    )
    parser.add_argument(
        '--datasets_path',
        #default="./datasets",
        default="./datasets",
        type=str,
        dest="datasets_path"
    )
    parser.add_argument(
        '--yolo_checkpoint',
        default="./checkpoints/yoloe-v8l-seg.pt",
        type=str,
        dest="yolo_checkpoint"
    )
    parser.add_argument(
        '--device',
        default="cuda",
        #default="mps",
        type=str,
        dest="device"
    )
    parser.add_argument(
        '--batch',
        default=4,
        type=int,
        dest="batch"
    )
    parser.add_argument(
        '--conf',
        #default=0.25, # default for predict method
        default=0.1,
        type=float,
        dest="conf"
    )
    parser.add_argument(
        '--iou',
        default=0.7, # default for predict method
        type=float,
        dest="iou"
    )
    parser.add_argument(
        '--save_img_results',
        dest='save',
        action='store_true',
        #default=True,
        #type=float,
    )
    parser.add_argument(
        '--vp',
        dest='vp',
        action='store_true',
        #default=True,
        #type=float,
        #help='Enable vp if this flag is set'
    )
    parser.add_argument(
        '--experiments',
        default=1,
        type=int,
        dest='experiments',
        #help='Number of experiments to perform'
    )
    parser.add_argument(
        '--make_runs_comparable',
        dest='make_runs_comparable',
        action='store_true'
    )
    # TODO: clip_checkpoint??
    return parser.parse_args()