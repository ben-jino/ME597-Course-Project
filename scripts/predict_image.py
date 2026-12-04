"""Classify photos with a trained run, from the terminal.

    python scripts/predict_image.py path/to/photo.jpg               # best run so far
    python scripts/predict_image.py a.jpg b.png --run runs/<run_name>
    python scripts/predict_image.py photo.jpg --cam                 # also save a Grad-CAM heatmap
    python scripts/predict_image.py --random 5                      # 5 random validation photos, true answer shown
    python scripts/predict_image.py photo.jpg --device cpu          # leave the GPU free while a run trains

Prints the top-5 pest classes with their crop and probability, and flags photos whose top
probability is below the run's "unknown insect" threshold. Grad-CAM images go to reports/predictions/.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src  # noqa: E402,F401  (sets the Apple GPU fallback before torch loads)
from PIL import Image  # noqa: E402

from src.config import PROJECT_ROOT  # noqa: E402
from src.dataset_index import (BAD_FILES_LIST, CROP_NAMES, class_to_crop,  # noqa: E402
                               load_split_index, read_exclude_list)
from src.predict import explain, load_run, predict  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Classify insect photos with a trained run")
    ap.add_argument("images", nargs="*", help="image files to classify")
    ap.add_argument("--run", default=None, help="run folder; default = best in runs/experiments.csv")
    ap.add_argument("--random", type=int, default=0, help="also classify N random dataset photos")
    ap.add_argument("--split", default="val", choices=["val", "test"], help="split for --random")
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--cam", action="store_true", help="save a Grad-CAM heatmap for each photo")
    ap.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    args = ap.parse_args()
    if not args.images and not args.random:
        ap.error("give one or more image paths, or --random N")

    run = load_run(args.run, device=args.device)
    crops = class_to_crop()
    print(f"Model {run.cfg.model} from {run.run_dir.name} | device {run.device} | "
          f"unknown threshold {run.unknown_threshold:.2f}")

    jobs = [(Path(p), None) for p in args.images]
    if args.random:
        idx = load_split_index(run.cfg.data_root, exclude=read_exclude_list(BAD_FILES_LIST))
        pool = idx.samples[args.split]
        jobs += random.sample(pool, min(args.random, len(pool)))

    out_dir = PROJECT_ROOT / "reports" / "predictions"
    labelled = correct = 0
    for path, true in jobs:
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:  # noqa: BLE001
            print(f"\n{path}: cannot open ({e})")
            continue
        top, _ = predict(run, img, topk=args.topk)
        print(f"\n{path.name}")
        if true is not None:
            print(f"  true answer: {run.class_names[true]} ({CROP_NAMES[crops[true]]})")
        for rank, (i, name, p) in enumerate(top, 1):
            mark = "   <- true answer" if true is not None and i == true else ""
            print(f"  {rank}. {p:6.1%}  {name} ({CROP_NAMES[crops[i]]}){mark}")
        if top[0][2] < run.unknown_threshold:
            print(f"  low confidence (below {run.unknown_threshold:.2f}): possible unknown insect")
        if true is not None:
            labelled += 1
            correct += int(top[0][0] == true)
        if args.cam:
            cam = explain(run, img)
            if cam is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
                dest = out_dir / f"{path.stem}_gradcam.png"
                cam.save(dest)
                print(f"  Grad-CAM saved to {dest}")
    if labelled:
        print(f"\nTop-1 correct on {correct} of {labelled} dataset photos")


if __name__ == "__main__":
    main()
