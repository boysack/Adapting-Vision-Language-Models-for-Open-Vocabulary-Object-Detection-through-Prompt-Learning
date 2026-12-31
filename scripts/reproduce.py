"""Retrain the best LoCoOp configuration and collect what is needed to share it.

Each dataset is trained on its own, starting from the same seed. With more than one GPU,
each GPU trains a different dataset. Finished datasets are skipped, so the script can be
stopped and started again. It writes to --prompts_folder:

  <dataset>.pth          the trained prompt
  selected_images.json   the images selected for training
  scores.csv             the AP of each dataset
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import torch
from groundingdino.util.slconfig import SLConfig

from ovd_prompt.checkpoints import load_checkpoint
from ovd_prompt.data.roboflow import get_dataset_key

SCRIPTS = Path(__file__).resolve().parent
COLUMNS = ["dataset", "zero_shot_AP", "best_AP", "best_epoch", "last_epoch_AP", "training_minutes"]


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=[], help="parts of the dataset names to run, in this order (default: all)")
    parser.add_argument("--config_file", default="configs/locoop/after_text_csc_8shots.py")
    parser.add_argument("--baseline_config", default="configs/baseline/groundingdino_swinb.py")
    parser.add_argument("--weights", default="weights/groundingdino_swinb_cogcoor.pth")
    parser.add_argument("--datasets_json", default="roboflow_datasets_info_template.json", help="list of the datasets")
    parser.add_argument("--datasets_path", default="datasets")
    parser.add_argument("--prompts_folder", default="prompts/locoop_8shots", help="where to save what will be shared")
    parser.add_argument("--runs_folder", default="results/reproduce", help="where to save logs and all checkpoints")
    parser.add_argument("--skip_zero_shot", action="store_true", help="do not evaluate the zero-shot baseline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpus", nargs="+", default=[], help="GPU numbers to use, for example 0 1 (default: only the first)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num_workers", type=int, default=4)
    return parser.parse_args()


def run(command, log_path, gpu):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # reduces memory fragmentation, which makes some datasets run out of memory on 16 GB GPUs
    env = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", **os.environ}
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    with open(log_path, "w") as log:
        code = subprocess.run([sys.executable, *map(str, command)], stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    if code != 0:
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-15:])
        raise RuntimeError(f"{command[0]} failed, see {log_path}:\n{tail}")


def read_log(run_folder):
    """Return the AP of each evaluated epoch."""
    log = run_folder / "log.txt"
    if not log.exists():
        return []
    return [100 * json.loads(line)["test_coco_eval_bbox"][0] for line in log.read_text().splitlines()]


def find_finished_run(folder, n_evaluations, seed):
    for run_folder in sorted(folder.glob(f"*-seed_{seed}-*")):
        if len(read_log(run_folder)) == n_evaluations and (run_folder / "prompt_checkpoint_best.pth").exists():
            return run_folder
    return None


def evaluate(args, key, info_path, gpu, config, name, extra=()):
    output = Path(args.runs_folder) / "evaluation" / key
    run([SCRIPTS / "evaluate.py", "-c", config, "-p", args.weights, "-e", f"{name}-0", "--device", args.device,
         "--num_workers", args.num_workers, "--datasets_json", info_path, "--datasets_path", args.datasets_path,
         "--output_base_folder", output, *extra], Path(args.runs_folder) / "logs" / f"{key}-{name}.txt", gpu)
    with open(output / "valid" / f"_mtr-{name}-0.csv") as f:
        return next(row["AP"] for row in csv.DictReader(f) if row[""] == key)


def save_prompt(run_folder, path):
    # leave out the optimizer and the arguments, which are not needed and contain local paths
    checkpoint = load_checkpoint(run_folder / "prompt_checkpoint_best.pth")
    torch.save({"prompt_learner": checkpoint["prompt_learner"], "epoch": checkpoint["epoch"]}, path)
    return checkpoint["epoch"]


def selected_images(args, key, shots):
    with open(Path(args.datasets_path) / key / "train" / f"_annotations.coco.{shots}shots.json") as f:
        return [{"id": image["id"], "file_name": image["file_name"]} for image in json.load(f)["images"]]


def write_json(path, content):
    path.write_text(json.dumps(content, indent=1) + "\n")


def reproduce(args, cfg, dataset, info_path, gpu, prompts, lock):
    key = get_dataset_key(dataset)
    runs = Path(args.runs_folder) / "training"
    n_evaluations = len(range(0, cfg.epochs, cfg.eval_log_step))

    start = time.time()
    run_folder = find_finished_run(runs / key, n_evaluations, args.seed)
    minutes = ""
    if run_folder is None:
        run([SCRIPTS / "train.py", "--config_file", args.config_file, "--make_runs_comparable",
             "--seed", args.seed, "--save_log",
             "--datasets_json", info_path, "--datasets_path", args.datasets_path, "-o", runs,
             "--device", args.device, "--num_workers", args.num_workers],
            Path(args.runs_folder) / "logs" / f"{key}-training.txt", gpu)
        minutes = f"{(time.time() - start) / 60:.0f}"
        run_folder = find_finished_run(runs / key, n_evaluations, args.seed)
        if run_folder is None:
            raise RuntimeError(f"no complete run found in {runs / key}")

    epoch = save_prompt(run_folder, prompts / f"{key}.pth")
    images_path = prompts / "selected_images.json"
    with lock:
        images = json.loads(images_path.read_text()) if images_path.exists() else {}
        images[key] = selected_images(args, key, cfg.shots)
        write_json(images_path, dict(sorted(images.items())))

    # evaluate the saved prompt, so that the score is the one of the file that is shared
    best = evaluate(args, key, info_path, gpu, args.config_file, "prompt", ["--prompts_folder", prompts])
    zero_shot = "" if args.skip_zero_shot else evaluate(args, key, info_path, gpu, args.baseline_config, "zero_shot")
    return dict(zip(COLUMNS, [key, zero_shot, best, epoch, f"{read_log(run_folder)[-1]:.2f}", minutes]))


def main():
    args = get_args()
    cfg = SLConfig.fromfile(args.config_file)
    info = json.loads(Path(args.datasets_json).read_text())
    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        sys.exit("Set the ROBOFLOW_API_KEY environment variable to your Roboflow API key.")
    unknown = [part for part in args.datasets if not any(part in get_dataset_key(d) for d in info["datasets"])]
    if unknown:
        sys.exit(f"No dataset matches {unknown}")
    datasets = info["datasets"]
    if args.datasets:
        order = [d for part in args.datasets for d in info["datasets"] if part in get_dataset_key(d)]
        datasets = [d for i, d in enumerate(order) if d not in order[:i]]

    if not Path(args.weights).exists():
        sys.exit(f"{args.weights} not found, see the README to download it.")
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        sys.exit("No GPU found.")

    prompts = Path(args.prompts_folder)
    prompts.mkdir(parents=True, exist_ok=True)
    scores_path = prompts / "scores.csv"
    scores = {}
    if scores_path.exists():
        with open(scores_path) as f:
            scores = {row["dataset"]: row for row in csv.DictReader(f)}

    failed = []
    waiting = []
    for dataset in datasets:
        if get_dataset_key(dataset) in scores:
            print(f"{get_dataset_key(dataset)}: already done", flush=True)
        else:
            waiting.append(dataset)
    lock = threading.Lock()

    def work(gpu):
        while True:
            with lock:
                if not waiting:
                    return
                dataset = waiting.pop(0)
            key = get_dataset_key(dataset)
            print(f"{key}: started at {time.strftime('%H:%M')}" + (f" on GPU {gpu}" if gpu else ""), flush=True)
            # the API key is only written to a temporary file, never next to the results
            with tempfile.TemporaryDirectory() as tmp:
                info_path = Path(tmp) / "dataset.json"
                info_path.write_text(json.dumps({"key": api_key, "datasets": [dataset]}))
                try:
                    score = reproduce(args, cfg, dataset, info_path, gpu, prompts, lock)
                except Exception as error:
                    print(f"{key}: FAILED: {error}", flush=True)
                    failed.append(key)
                    continue
            with lock:
                scores[key] = score
                with open(scores_path, "w", newline="") as f:
                    writer = csv.DictWriter(f, COLUMNS, lineterminator="\n")
                    writer.writeheader()
                    writer.writerows(scores[k] for k in sorted(scores))
            print(f"{key}: " + ", ".join(f"{k} {v}" for k, v in score.items() if k != "dataset" and v != ""), flush=True)

    workers = [threading.Thread(target=work, args=(gpu,)) for gpu in args.gpus or [None]]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()

    done = [scores[k] for k in map(get_dataset_key, datasets) if k in scores]
    if done:
        print(f"\nAverage over {len(done)} dataset(s): best AP {sum(float(s['best_AP']) for s in done) / len(done):.2f}, "
              f"last epoch AP {sum(float(s['last_epoch_AP']) for s in done) / len(done):.2f}")
    if failed:
        sys.exit(f"Failed: {', '.join(failed)}. Run the same command again to retry them.")


if __name__ == "__main__":
    main()
