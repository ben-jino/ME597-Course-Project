"""Train and test the YOLO insect detector, stage 1 of the detect-then-classify cascade.

Needs:  pip install ultralytics      and the converted data:  python scripts/voc_to_yolo.py

    python scripts/train_yolo.py --fraction 0.1 --epochs 1        # speed check: 1 epoch on 10% of the photos
    python scripts/train_yolo.py                                  # full run: yolo11n, 30 epochs, 640 px
    python scripts/train_yolo.py --resume runs/detect/<run_name>  # continue a stopped run
    python scripts/train_yolo.py --test_only runs/detect/<run_name>   # score a finished run on the test split

Each run writes runs/detect/<run_name>/: Ultralytics' results.csv (validation mAP per epoch),
plots, weights/best.pt, and test_metrics.json (mAP on the 3,798 test photos), and adds a row
to runs/detect/experiments.csv. Uses the Apple GPU, an NVIDIA GPU or the CPU automatically.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src  # noqa: E402,F401  (sets the Apple GPU fallback before torch loads)
from src.config import PROJECT_ROOT  # noqa: E402

RUNS = PROJECT_ROOT / "runs" / "detect"


def default_data() -> Path:
    for base in ("Data", "data"):
        p = PROJECT_ROOT / base / "ip102_yolo" / "ip102_yolo.yaml"
        if p.exists():
            return p
    return PROJECT_ROOT / "Data" / "ip102_yolo" / "ip102_yolo.yaml"


def pick_device(pref: str) -> str:
    """Ultralytics device string: '0' = first NVIDIA GPU, 'mps' = Apple GPU, 'cpu'."""
    if pref != "auto":
        return pref
    import torch
    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def local_yaml(data_yaml: Path, run_dir: Path) -> Path:
    """Copy of the dataset file whose `path:` points at the data on THIS computer."""
    if not data_yaml.exists():
        sys.exit(f"No dataset file at {data_yaml}. Run: python scripts/voc_to_yolo.py")
    here = data_yaml.parent.resolve().as_posix()
    lines = [f"path: {here}" if ln.startswith("path:") else ln for ln in data_yaml.read_text().splitlines()]
    if not any(ln.startswith("path:") for ln in lines):
        lines.insert(0, f"path: {here}")
    dest = run_dir / "data_local.yaml"
    dest.write_text("\n".join(lines) + "\n")
    return dest


def run_test(weights: Path, data: Path, imgsz: int, device: str, run_dir: Path) -> dict:
    from ultralytics import YOLO
    m = YOLO(str(weights)).val(data=str(data), split="test", imgsz=imgsz, device=device,
                               project=str(run_dir), name="test", exist_ok=True, plots=True)
    return {"test_mAP50": float(m.box.map50), "test_mAP50_95": float(m.box.map),
            "test_precision": float(m.box.mp), "test_recall": float(m.box.mr),
            "ms_per_image": float(m.speed.get("inference", float("nan")))}


def best_val(run_dir: Path) -> dict:
    """Best validation mAP over the epochs, from Ultralytics' results.csv."""
    import pandas as pd
    csv = run_dir / "results.csv"
    if not csv.exists():
        return {}
    df = pd.read_csv(csv)
    df.columns = [c.strip() for c in df.columns]
    col = "metrics/mAP50(B)"
    if col not in df.columns or df.empty:
        return {}
    i = df[col].idxmax()
    return {"epochs_run": int(len(df)), "best_epoch": int(df.loc[i, "epoch"]) if "epoch" in df else int(i) + 1,
            "val_mAP50": float(df.loc[i, col]),
            "val_mAP50_95": float(df.loc[i, "metrics/mAP50-95(B)"]) if "metrics/mAP50-95(B)" in df else None}


def run_args(run_dir: Path) -> dict:
    """Settings Ultralytics saved for an existing run (args.yaml), e.g. its image size."""
    path = run_dir / "args.yaml"
    if not path.exists():
        return {}
    import yaml  # installed with ultralytics
    return yaml.safe_load(path.read_text()) or {}


def print_estimate(timing: dict, data: Path, batch: int) -> None:
    """Full-data time from a speed check: steady batch speed (start-up batches left out) plus
    one validation pass, which does not shrink with --fraction."""
    bt = timing["batches"]
    if len(bt) < 15 or not timing["train_end"] or not timing["val_end"]:
        print("Too few batches to estimate; use a larger --fraction.")
        return
    rate = (len(bt) - 11) / (bt[-1] - bt[10])  # batches per second after warm-up
    val_s = timing["val_end"][0] - timing["train_end"][0]
    train_dir = Path(local_root(data)) / "images" / "train"
    n_full = sum(1 for _ in train_dir.iterdir()) if train_dir.exists() else 13660
    epoch_min = (-(-n_full // batch) / rate + val_s) / 60
    print(f"Speed: {rate:.2f} batches/s ({rate * batch:.0f} photos/s), validation pass {val_s:.0f} s.")
    print(f"Full data ({n_full:,} photos): about {epoch_min:.1f} min per epoch, "
          f"{epoch_min * 30 / 60:.1f} h for 30 epochs, {epoch_min * 20 / 60:.1f} h for 20.")


def local_root(data: Path) -> str:
    for ln in data.read_text().splitlines():
        if ln.startswith("path:"):
            return ln.split(":", 1)[1].strip()
    return str(data.parent)


def log_row(row: dict) -> None:
    import pandas as pd
    path = RUNS / "experiments.csv"
    df = pd.DataFrame([row])
    if path.exists():
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df.to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser(description="Train the one-class YOLO insect detector")
    ap.add_argument("--data", default=str(default_data()), help="dataset .yaml from voc_to_yolo.py")
    ap.add_argument("--model", default="yolo11n.pt", help="pretrained YOLO weights (n = nano, the smallest)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--fraction", type=float, default=1.0, help="share of training photos, e.g. 0.1 to time an epoch")
    ap.add_argument("--patience", type=int, default=10, help="early stop after this many epochs without val gain")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="auto", help="auto, mps, cpu or 0 (first NVIDIA GPU)")
    ap.add_argument("--name", default="", help="run folder name (default: date + model + settings)")
    ap.add_argument("--notes", default="")
    ap.add_argument("--resume", default="", help="runs/detect/<run_name> to continue")
    ap.add_argument("--test_only", default="", help="runs/detect/<run_name> to score on the test split")
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("Ultralytics is not installed. Run: pip install ultralytics")

    device = pick_device(args.device)
    RUNS.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if args.test_only:
        run_dir = Path(args.test_only).resolve()  # absolute, or Ultralytics nests the output folder
        data = local_yaml(Path(args.data), run_dir)
        train_minutes = None
    elif args.resume:
        run_dir = Path(args.resume).resolve()
        last = run_dir / "weights" / "last.pt"
        if not last.exists():
            sys.exit(f"Cannot resume: no {last}")
        print(f"Resuming {run_dir.name} on {device}")
        YOLO(str(last)).train(resume=True)
        data = run_dir / "data_local.yaml"
        train_minutes = (time.perf_counter() - t0) / 60
    else:
        name = args.name or "_".join(
            [datetime.now().strftime("%m%d-%H%M"), Path(args.model).stem, f"{args.imgsz}px"]
            + ([f"{round(args.fraction * 100)}pct"] if args.fraction < 1 else []))
        run_dir = RUNS / name
        run_dir.mkdir(parents=True, exist_ok=True)
        data = local_yaml(Path(args.data), run_dir)
        print(f"Training {args.model} on {device}: {args.epochs} epochs, {args.imgsz} px, "
              f"{args.fraction:.0%} of the training photos -> {run_dir}")
        model = YOLO(args.model)
        timing = {"batches": [], "train_end": [], "val_end": []}  # for the speed estimate
        model.add_callback("on_train_batch_end", lambda tr: timing["batches"].append(time.perf_counter()))
        model.add_callback("on_train_epoch_end", lambda tr: timing["train_end"].append(time.perf_counter()))
        model.add_callback("on_fit_epoch_end", lambda tr: timing["val_end"].append(time.perf_counter()))
        model.train(data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
                    device=device, fraction=args.fraction, patience=args.patience,
                    workers=args.workers, project=str(RUNS), name=name, exist_ok=True,
                    seed=0, plots=True)
        train_minutes = (time.perf_counter() - t0) / 60
        epochs_done = best_val(run_dir).get("epochs_run", args.epochs)
        per_epoch = train_minutes / max(epochs_done, 1)
        print(f"\nTraining took {train_minutes:.1f} min ({per_epoch:.1f} min per epoch).")
        if args.fraction < 1:
            print_estimate(timing, data, args.batch)
            print("Speed check only: skipping the test split.")
            return

    saved = run_args(run_dir)  # an existing run keeps its own settings
    for key in ("model", "imgsz", "epochs", "fraction"):
        if key == "model" and str(saved.get(key, "")).endswith("last.pt"):
            continue  # a resumed run's args.yaml points at its own checkpoint, not the starting model
        if key in saved and (args.resume or args.test_only):
            setattr(args, key, saved[key])
    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        sys.exit(f"No {best}: did training finish?")
    print(f"\nScoring {best} on the test split...")
    metrics = {"run_name": run_dir.name, **best_val(run_dir),
               **run_test(best, data, args.imgsz, device, run_dir)}
    (run_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    log_row({"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"), **metrics,
             "model": args.model, "imgsz": args.imgsz, "epochs": args.epochs, "fraction": args.fraction,
             "device": device, "train_minutes": round(train_minutes, 1) if train_minutes else None,
             "notes": args.notes})
    print(f"Test mAP@0.5 {metrics['test_mAP50']:.3f}, mAP@0.5:0.95 {metrics['test_mAP50_95']:.3f}, "
          f"precision {metrics['test_precision']:.3f}, recall {metrics['test_recall']:.3f}. "
          f"Saved {run_dir / 'test_metrics.json'}")


if __name__ == "__main__":
    main()
