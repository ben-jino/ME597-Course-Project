"""Training and validation loop.

Command line (Mac or Windows, from the project folder):
    python -m src.train --model efficientnet_b0 --epochs 15
    python -m src.train --subset_fraction 0.05 --epochs 2     # 5-minute smoke test
    python -m src.train --resume runs/<run_name>              # continue a stopped run

Each run writes to runs/<run_name>/:
    config.json          every setting used
    history.csv          loss / accuracy / macro F1 per epoch
    best.pth             weights from the epoch with the best validation macro F1
                         (best_fp16.pth: optional half-size copy, scripts/shrink_weights.py)
    last.pth             full checkpoint of the latest epoch, for --resume (deleted when the run ends)
    val_predictions.npz  labels and class probabilities on the validation set
    metrics.json         final validation metrics, baseline, timing, unknown threshold
and adds one row to runs/experiments.csv.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .config import Config, config_from_cli
from .data import DataBundle, build_data
from .metrics import compute_metrics, majority_baseline, unknown_threshold
from .models import (build_model, count_params, freeze_batchnorm_stats, param_groups,
                     set_backbone_trainable)

try:
    from tqdm.auto import tqdm
except ImportError:  # tqdm is optional
    def tqdm(x, **_):
        return x


# ------------------------------------------------------------------ helpers
def get_device(preference: str = "auto") -> torch.device:
    """NVIDIA GPU (Windows/Linux) -> Apple GPU (Mac) -> CPU."""
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def best_weights_path(run_dir: str | Path) -> Path:
    """best.pth, or else best_fp16.pth: the half-size copy from scripts/shrink_weights.py that fits
    on GitHub (ConvNeXt's full best.pth is over the 100 MiB limit)."""
    run_dir = Path(run_dir)
    for name in ("best.pth", "best_fp16.pth"):
        if (run_dir / name).exists():
            return run_dir / name
    raise FileNotFoundError(f"No best.pth or best_fp16.pth in {run_dir}")


def load_best(run_dir: str | Path, device) -> dict:
    """Checkpoint dict of a finished run, with the weights as 32-bit floats whichever file held them."""
    ckpt = torch.load(best_weights_path(run_dir), map_location=device, weights_only=False)
    ckpt["model"] = {k: v.float() if v.is_floating_point() else v for k, v in ckpt["model"].items()}
    return ckpt


def describe_device(device: torch.device) -> str:
    if device.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(0)})"
    if device.type == "mps":
        return "mps (Apple GPU)"
    return "cpu (no GPU found: fine for smoke tests, slow for full training)"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # older PyTorch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _autocast(enabled: bool):
    if enabled:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def _cosine_with_warmup(optimizer, warmup_steps: int, total_steps: int, floor: float = 0.01,
                        start_step: int = 0):
    """Linear warm-up, then cosine decay. start_step > 0 starts part-way (used when resuming)."""
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    if start_step > 0:
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
        return torch.optim.lr_scheduler.LambdaLR(optimizer, factor, last_epoch=start_step - 1)
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def make_run_name(cfg: Config) -> str:
    """e.g. 1203-1530_convnext_tiny_full_weighted_loss. Settings that differ from the defaults
    are appended (strong, scratch, 288px, 30pct) so run folders are easy to tell apart."""
    if cfg.run_name:
        return cfg.run_name
    parts = [datetime.now().strftime("%m%d-%H%M"), cfg.model, cfg.finetune, cfg.imbalance]
    if cfg.augment != "standard":
        parts.append(cfg.augment)
    if not cfg.pretrained and cfg.model != "small_cnn":
        parts.append("scratch")
    if cfg.img_size != 224:
        parts.append(f"{cfg.img_size}px")
    if cfg.subset_fraction < 1:
        parts.append(f"{round(cfg.subset_fraction * 100)}pct")
    return "_".join(parts)


# ------------------------------------------------------------------ one pass over data
@torch.no_grad()
def evaluate(model, loader, device, criterion=None, use_amp=False, desc="eval"):
    """Returns dict with loss, labels (N,), probs (N, 102) and seconds taken."""
    model.eval()
    all_probs, all_labels, total_loss, n = [], [], 0.0, 0
    t0 = time.perf_counter()
    for x, y in tqdm(loader, desc=desc, leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with _autocast(use_amp):
            logits = model(x)
        logits = logits.float()
        if criterion is not None:
            total_loss += criterion(logits, y).item() * len(y)
        all_probs.append(torch.softmax(logits, 1).cpu())
        all_labels.append(y.cpu())
        n += len(y)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return {"loss": total_loss / max(n, 1),
            "labels": torch.cat(all_labels).numpy(),
            "probs": torch.cat(all_probs).numpy(),
            "seconds": time.perf_counter() - t0}


def train_one_epoch(model, loader, device, criterion, optimizer, scheduler, scaler, use_amp,
                    backbone_frozen: bool, desc="train"):
    model.train()
    if backbone_frozen:
        freeze_batchnorm_stats(model)
    total_loss, correct, n = 0.0, 0, 0
    for x, y in tqdm(loader, desc=desc, leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(use_amp):
            logits = model(x)
            loss = criterion(logits.float(), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        total_loss += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return total_loss / max(n, 1), correct / max(n, 1)


# ------------------------------------------------------------------ full training run
def fit(cfg: Config, data: DataBundle | None = None, log=print) -> Path:
    """Train with the settings in cfg. Returns the run folder.

    With cfg.resume = "runs/<run_name>", continues that run instead of starting a new one.
    """
    cfg = Config(**cfg.to_dict())  # copy, so the caller's cfg (and its run_name) is not changed
    resume_dir = Path(cfg.resume).expanduser() if cfg.resume else None
    if resume_dir is not None:
        if not (resume_dir / "config.json").exists():
            raise FileNotFoundError(f"Cannot resume: no config.json in {resume_dir}")
        cfg = Config.load(resume_dir / "config.json")  # the run's own settings
        cfg.resume = str(resume_dir)
        cfg.run_dir, cfg.run_name = str(resume_dir.parent), resume_dir.name
    cfg.validate()
    set_seed(cfg.seed)
    device = get_device(cfg.device)
    use_amp = cfg.amp and device.type == "cuda"
    log(f"Device: {describe_device(device)} | half precision: {use_amp}")

    model, data_config = build_model(cfg)
    if data is None:
        data = build_data(cfg, device.type, data_config["mean"], data_config["std"])
    model.to(device)
    n_params = count_params(model)
    log(f"Model: {cfg.model} ({n_params / 1e6:.2f} M parameters) | "
        f"train {len(data.train_samples):,} images, val {len(data.val_samples):,} images")

    run_name = make_run_name(cfg)
    run = Path(cfg.run_dir) / run_name
    run.mkdir(parents=True, exist_ok=True)
    cfg.run_name = run_name
    cfg.save(run / "config.json")

    weight = None
    if cfg.imbalance == "weighted_loss":
        from .data import class_weights
        weight = class_weights(data.train_counts).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.label_smoothing)
    eval_criterion = nn.CrossEntropyLoss()  # plain loss for validation, comparable across runs

    # Phases: (number of epochs, backbone frozen?)
    if cfg.finetune == "full":
        phases = [(cfg.epochs, False)]
    elif cfg.finetune == "head":
        phases = [(cfg.epochs, True)]
    else:  # staged
        phases = [(cfg.head_epochs, True), (cfg.epochs - cfg.head_epochs, False)]

    scaler = _grad_scaler(use_amp)
    history, best_f1, best_epoch, start_epoch, stale = [], -1.0, 0, 0, 0
    prev_seconds = 0.0
    resume_state = None  # full checkpoint (weights + optimizer + schedule) if one exists

    if resume_dir is not None:
        if (run / "last.pth").exists():
            resume_state = torch.load(run / "last.pth", map_location=device, weights_only=False)
            src = resume_state
            log(f"Resuming exactly from the end of epoch {src['epoch']} (last.pth)")
        elif (run / "best.pth").exists():
            src = torch.load(run / "best.pth", map_location=device, weights_only=False)
            log(f"No last.pth (run started before resume support): continuing from best.pth "
                f"(epoch {src['epoch']}). The learning-rate schedule continues where it was; "
                "the optimizer's running averages restart.")
        else:
            raise FileNotFoundError(f"Cannot resume: no last.pth or best.pth in {run}")
        model.load_state_dict(src["model"])
        start_epoch = int(src["epoch"])
        best_f1 = float(src.get("best_f1", src.get("val_macro_f1", -1.0)))
        best_epoch = int(src.get("best_epoch", src["epoch"]))
        stale = int(src.get("stale", 0))
        if (run / "history.csv").exists():
            history = pd.read_csv(run / "history.csv").to_dict("records")[:start_epoch]
            prev_seconds = float(sum(r.get("seconds", 0) for r in history))
        if start_epoch >= cfg.epochs:
            log(f"Run already has {start_epoch} of {cfg.epochs} epochs; only the final evaluation runs.")

    t_start = time.perf_counter()
    stopped_early = False
    steps_per_epoch = len(data.loaders["train"])
    epoch = start_epoch
    phase_start = 0

    for phase_epochs, frozen in phases:
        phase_end = phase_start + phase_epochs
        if start_epoch >= phase_end:  # phase already finished before the resume
            phase_start = phase_end
            continue
        set_backbone_trainable(model, not frozen)
        optimizer = torch.optim.AdamW(param_groups(model, cfg.lr, cfg.head_lr_mult, cfg.weight_decay))
        steps = phase_epochs * steps_per_epoch
        warm = min(cfg.warmup_epochs * steps_per_epoch, steps // 2)
        done_steps = max(0, start_epoch - phase_start) * steps_per_epoch
        if done_steps and resume_state is not None and resume_state.get("phase_start") == phase_start:
            scheduler = _cosine_with_warmup(optimizer, warm, steps)
            optimizer.load_state_dict(resume_state["optimizer"])
            scheduler.load_state_dict(resume_state["scheduler"])
            if resume_state.get("scaler"):
                scaler.load_state_dict(resume_state["scaler"])
        else:
            scheduler = _cosine_with_warmup(optimizer, warm, steps, start_step=done_steps)
        if done_steps == 0:
            stale = 0  # early stopping restarts when a new phase begins
        log(f"Phase: epochs {max(phase_start, start_epoch) + 1} to {phase_end}, backbone "
            f"{'frozen' if frozen else 'trainable'} "
            f"({count_params(model, trainable_only=True) / 1e6:.2f} M trainable)")

        for epoch in range(max(phase_start, start_epoch) + 1, phase_end + 1):
            t0 = time.perf_counter()
            tr_loss, tr_acc = train_one_epoch(model, data.loaders["train"], device, criterion,
                                              optimizer, scheduler, scaler, use_amp, frozen,
                                              desc=f"epoch {epoch} train")
            ev = evaluate(model, data.loaders["val"], device, eval_criterion, use_amp,
                          desc=f"epoch {epoch} val")
            m = compute_metrics(ev["labels"], ev["probs"])
            row = {"epoch": epoch, "train_loss": tr_loss, "train_top1": tr_acc,
                   "val_loss": ev["loss"], "val_top1": m["top1"], "val_top5": m["top5"],
                   "val_macro_f1": m["macro_f1"], "lr": optimizer.param_groups[0]["lr"],
                   "backbone_frozen": frozen, "seconds": time.perf_counter() - t0}
            history.append(row)
            pd.DataFrame(history).to_csv(run / "history.csv", index=False)

            improved = m["macro_f1"] > best_f1
            if improved:
                best_f1, best_epoch, stale = m["macro_f1"], epoch, 0
                torch.save({"model": model.state_dict(), "config": cfg.to_dict(),
                            "class_names": data.class_names, "data_config": data_config,
                            "epoch": epoch, "val_macro_f1": best_f1}, run / "best.pth")
            else:
                stale += 1
            # Full checkpoint every epoch, so a stopped run can continue exactly (--resume)
            tmp = run / "last.pth.tmp"
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                        "epoch": epoch, "phase_start": phase_start, "best_f1": best_f1,
                        "best_epoch": best_epoch, "stale": stale}, tmp)
            os.replace(tmp, run / "last.pth")
            log(f"epoch {epoch:2d} | train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
                f"val loss {ev['loss']:.3f} top-1 {m['top1']:.3f} top-5 {m['top5']:.3f} "
                f"macro F1 {m['macro_f1']:.3f}{'  * best' if improved else ''} | "
                f"{row['seconds']:.0f} s")
            in_staged_head_phase = cfg.finetune == "staged" and frozen
            if not in_staged_head_phase and stale >= cfg.patience:
                log(f"Early stop: no macro F1 gain for {cfg.patience} epochs")
                stopped_early = True
                break
        if stopped_early:
            break
        phase_start = phase_end

    train_minutes = (prev_seconds + time.perf_counter() - t_start) / 60

    # Final validation with the best weights
    ckpt = torch.load(run / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    ev = evaluate(model, data.loaders["val"], device, eval_criterion, use_amp, desc="final val")
    np.savez_compressed(run / "val_predictions.npz", labels=ev["labels"], probs=ev["probs"],
                        paths=np.array([str(p) for p, _ in data.val_samples]))
    m = compute_metrics(ev["labels"], ev["probs"])
    train_labels = np.array([y for _, y in data.train_samples])
    results = {
        "run_name": run_name,
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "val": m,
        "majority_baseline_val": majority_baseline(train_labels, ev["labels"]),
        "unknown_threshold": unknown_threshold(ev["labels"], ev["probs"], keep=0.95),
        "params": n_params,
        "train_minutes": train_minutes,
        "ms_per_image_eval": 1000 * ev["seconds"] / max(len(ev["labels"]), 1),
        "device": describe_device(device),
    }
    (run / "metrics.json").write_text(json.dumps(results, indent=2))
    append_experiment_row(cfg, results)
    (run / "last.pth").unlink(missing_ok=True)  # finished: the resume checkpoint is no longer needed
    log(f"Done in {train_minutes:.1f} min. Best epoch {best_epoch}: val top-1 {m['top1']:.3f}, "
        f"top-5 {m['top5']:.3f}, macro F1 {m['macro_f1']:.3f}. Saved to {run}")
    return run


def append_experiment_row(cfg: Config, results: dict) -> None:
    path = Path(cfg.run_dir) / "experiments.csv"
    row = {"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"), **cfg.to_dict(),
           "best_epoch": results["best_epoch"], "epochs_run": results["epochs_run"],
           "params_M": round(results["params"] / 1e6, 2),
           "val_top1": round(results["val"]["top1"], 4),
           "val_top5": round(results["val"]["top5"], 4),
           "val_macro_f1": round(results["val"]["macro_f1"], 4),
           "train_minutes": round(results["train_minutes"], 1),
           "ms_per_image": round(results["ms_per_image_eval"], 2),
           "device": results["device"]}
    row.pop("data_root", None)
    row.pop("run_dir", None)
    df = pd.DataFrame([row])
    if path.exists():
        df = pd.concat([pd.read_csv(path), df], ignore_index=True)
    df.to_csv(path, index=False)


# ------------------------------------------------------------------ test set (run once per final model)
def evaluate_split(run_dir: str | Path, split: str = "test", device: str = "auto") -> dict:
    """Evaluate a finished run's best weights on 'val' or 'test'.

    Use the test split only for final models, after all choices are made on validation.
    """
    from .metrics import bootstrap_ci
    run_dir = Path(run_dir)
    cfg = Config.load(run_dir / "config.json")
    dev = get_device(device)
    model, data_config = build_model(cfg, pretrained=False)
    ckpt = load_best(run_dir, dev)
    model.load_state_dict(ckpt["model"])
    model.to(dev)
    cfg_eval = Config(**{**cfg.to_dict(), "subset_fraction": 1.0})
    data = build_data(cfg_eval, dev.type, data_config["mean"], data_config["std"],
                      include_test=(split == "test"))
    ev = evaluate(model, data.loaders[split], dev, nn.CrossEntropyLoss(),
                  cfg.amp and dev.type == "cuda", desc=split)
    m = compute_metrics(ev["labels"], ev["probs"])
    pred = ev["probs"].argmax(1)
    m["top1_ci95"] = bootstrap_ci(ev["labels"], pred, "top1")
    m["macro_f1_ci95"] = bootstrap_ci(ev["labels"], pred, "macro_f1", n_boot=300)
    samples = data.test_samples if split == "test" else data.val_samples
    np.savez_compressed(run_dir / f"{split}_predictions.npz", labels=ev["labels"], probs=ev["probs"],
                        paths=np.array([str(p) for p, _ in samples]))
    (run_dir / f"{split}_metrics.json").write_text(json.dumps(m, indent=2))
    return m


def main(argv=None):
    cfg = config_from_cli(argv)
    fit(cfg)


if __name__ == "__main__":  # required on Windows and macOS for multi-process data loading
    main()
