"""Small hyperparameter sweep: one change at a time around our EfficientNet-B0 settings.

    python scripts/tune_sweep.py --list          # show the plan and a time estimate, train nothing
    python scripts/tune_sweep.py                 # run all 9 settings (about 2.3 h on the Mac)
    python scripts/tune_sweep.py --only lr_low lr_high
    python scripts/tune_sweep.py --summary       # rebuild the table and figure from finished runs

Why a reduced setup: a full EfficientNet-B0 run takes about 2.8 h (15 epochs x 11 min), and
ConvNeXt-Tiny about 9 h, so a proper search on the full data would take days. Training time
grows with the number of photos and epochs, so every run here uses the same stratified 20% of
the training photos for 6 epochs (about 15 min a run), then its best epoch is scored on all
7,508 validation photos (about 1 min) so the comparison is not lost in noise. The absolute scores are
lower than full runs; what we compare is the difference to the baseline run, which uses the
same reduced setup. A setting that clearly wins here is worth one full run to confirm.

Each run changes one thing from the baseline, the settings we used for the final models:
  lr 3e-4, label smoothing 0.1, weight decay 0.05, class-weighted loss, full fine-tuning,
  standard augmentation, 224 px.

Answers three questions from the presentation:
  tuning         learning rate, weight decay, fine-tuning strategy
  loss function  plain cross-entropy vs class weights vs balanced sampling, label smoothing on/off
  overfitting    train minus validation accuracy at the best epoch, for every setting

Runs go to runs/sweep/<name>/ with their own runs/sweep/experiments.csv, so the main log stays
clean. The summary is runs/sweep/summary.csv, and the figure runs/sweep/sweep.png is copied to
reports/figures/sweep.png. Only validation photos are used; the test set is not touched.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SWEEP = PROJECT_ROOT / "runs" / "sweep"
FIGS = PROJECT_ROOT / "reports" / "figures"

BASE = {"model": "efficientnet_b0", "subset_fraction": 0.2, "epochs": 6, "patience": 6, "seed": 0}
# name: (flags that differ from the baseline, plain-language label, question group)
RUNS = {
    "baseline":        ({}, "Baseline (our final settings)", "baseline"),
    "lr_low":          ({"lr": 1e-4}, "Learning rate 1e-4 (3x lower)", "tuning"),
    "lr_high":         ({"lr": 1e-3}, "Learning rate 1e-3 (3x higher)", "tuning"),
    "no_weight_decay": ({"weight_decay": 0.0}, "No weight decay", "tuning"),
    "head_only":       ({"finetune": "head"}, "Train only the last layer", "tuning"),
    "staged":          ({"finetune": "staged", "head_epochs": 2}, "Last layer first, then all", "tuning"),
    "no_class_weights": ({"imbalance": "none"}, "Plain cross-entropy (no class weights)", "loss"),
    "balanced_sampler": ({"imbalance": "balanced_sampler"}, "Balanced sampler instead of weights", "loss"),
    "no_label_smoothing": ({"label_smoothing": 0.0}, "No label smoothing", "loss"),
}
MINUTES = {"head_only": 10}  # rough minutes per run on the Mac, incl. full-validation scoring; others about 16

INK, BODY, MUTED = "#14261C", "#4A5A50", "#6B7A70"
GREEN, AMBER, GREY = "#2E5B45", "#E3A23B", "#A9B5AC"


def flags_for(name: str) -> list[str]:
    cfg = {**BASE, **RUNS[name][0], "run_dir": str(SWEEP), "run_name": name,
           "notes": f"sweep: {RUNS[name][1]}"}
    out = []
    for k, v in cfg.items():
        out += [f"--{k}", str(v)]
    return out


def done(name: str) -> bool:
    return (SWEEP / name / "metrics.json").exists()


def scored(name: str) -> bool:
    return (SWEEP / name / "val_metrics.json").exists()


def score_full_val(name: str) -> bool:
    """Score the best epoch on ALL 7,508 validation photos (about 1 to 2 min), so small
    differences are not lost in the noise of the 20% validation subset used during training."""
    code = ("import src; from src.train import evaluate_split; "
            f"evaluate_split(r'{SWEEP / name}', 'val')")
    print(f"=== {name}: scoring on the full validation split", flush=True)
    return subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT).returncode == 0


def train(name: str) -> bool:
    run = SWEEP / name
    if run.exists() and not done(name) and (run / "last.pth").exists():
        cmd = [sys.executable, "-m", "src.train", "--resume", str(run)]  # finish a stopped run
    else:
        cmd = [sys.executable, "-m", "src.train", *flags_for(name)]
    print(f"\n=== {name}: {RUNS[name][1]}\n{' '.join(cmd[1:])}", flush=True)
    t0 = time.perf_counter()
    ok = subprocess.run(cmd, cwd=PROJECT_ROOT).returncode == 0 and score_full_val(name)
    print(f"=== {name}: {'done' if ok else 'FAILED'} in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    return ok


def read_run(name: str) -> dict | None:
    run = SWEEP / name
    if not done(name):
        return None
    m = json.loads((run / "metrics.json").read_text())
    full = run / "val_metrics.json"
    val = json.loads(full.read_text()) if full.exists() else m.get("val", {})
    best = int(m.get("best_epoch", 0))
    gap = None
    hist = run / "history.csv"
    if hist.exists():
        rows = list(csv.DictReader(open(hist)))
        row = next((r for r in rows if int(r["epoch"]) == best), rows[-1] if rows else None)
        if row:
            gap = float(row["train_top1"]) - float(row["val_top1"])
    return {"name": name, "label": RUNS[name][1], "group": RUNS[name][2],
            "val_top1": val.get("top1"), "val_macro_f1": val.get("macro_f1"), "val_top5": val.get("top5"),
            "f1_lo": (val.get("macro_f1_ci95") or [None, None])[0], "f1_hi": (val.get("macro_f1_ci95") or [None, None])[1],
            "full_val": full.exists(),
            "train_minus_val": gap, "best_epoch": best, "minutes": m.get("train_minutes")}


def summarize() -> list[dict]:
    rows = [r for r in (read_run(n) for n in RUNS) if r]
    if not rows:
        print("No finished sweep runs yet.")
        return rows
    base = next((r for r in rows if r["name"] == "baseline"), None)
    for r in rows:
        r["delta_macro_f1"] = (r["val_macro_f1"] - base["val_macro_f1"]) if base else None
        r["delta_top1"] = (r["val_top1"] - base["val_top1"]) if base else None
    SWEEP.mkdir(parents=True, exist_ok=True)
    with open(SWEEP / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{'setting':42s} {'val top-1':>9s} {'macro F1':>9s} {'vs base':>8s} {'train-val':>9s}")
    for r in rows:
        d = f"{r['delta_macro_f1']:+.3f}" if r["delta_macro_f1"] is not None else ""
        g = f"{100 * r['train_minus_val']:.1f} pts" if r["train_minus_val"] is not None else ""
        print(f"{r['label']:42s} {100 * r['val_top1']:8.1f}% {r['val_macro_f1']:9.3f} {d:>8s} {g:>9s}")
    plot(rows)
    return rows


def plot(rows: list[dict]) -> None:
    import matplotlib
    import numpy as np
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    have = {f.name for f in fm.fontManager.ttflist}
    font = next((f for f in ("Inter", "Arial", "Liberation Sans", "Helvetica") if f in have), "DejaVu Sans")
    plt.rcParams.update({"font.family": font, "font.size": 12, "text.color": INK,
                         "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.05})
    order = [n for n in RUNS if any(r["name"] == n for r in rows)]
    rs = [next(r for r in rows if r["name"] == n) for n in order]
    base = next((r for r in rs if r["name"] == "baseline"), None)
    fig, ax = plt.subplots(figsize=(9.5, 0.48 * len(rs) + 0.9))
    y = np.arange(len(rs))[::-1]
    vals = [100 * r["val_macro_f1"] for r in rs]
    colours = [AMBER if r["name"] == "baseline" else (GREEN if r["group"] == "tuning" else "#5E8C74") for r in rs]
    ax.barh(y, vals, color=colours, height=0.62)
    for yi, r in zip(y, rs):
        if r.get("f1_lo") is not None:
            ax.plot([100 * r["f1_lo"], 100 * r["f1_hi"]], [yi, yi], color=INK, lw=1.2, alpha=0.55)
    if base:
        ax.axvline(100 * base["val_macro_f1"], color=INK, lw=1, ls="--", alpha=0.6)
    for yi, r, v in zip(y, rs, vals):
        d = r.get("delta_macro_f1")
        txt = f"{v:.1f}" + (f"  ({100 * d:+.1f})" if d is not None and r["name"] != "baseline" else "")
        right = 100 * r["f1_hi"] if r.get("f1_hi") is not None else v
        ax.text(max(v, right) + 0.4, yi, txt, va="center", fontsize=11, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in rs], fontsize=11.5, color=INK)
    full = all(r.get("full_val") for r in rs)
    ax.set_xlabel("Macro F1 (x100) on " + ("all 7,508 validation photos" if full else "the 20% validation subset")
                  + ". EfficientNet-B0 trained on 20% of photos for 6 epochs. Lines: 95% intervals.",
                  fontsize=10.5, color=MUTED)
    ax.set_xlim(0, max(vals) * 1.18)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=INK)
    ax.grid(axis="x", color=INK, alpha=0.08)
    fig.tight_layout()
    path = SWEEP / "sweep.png"
    fig.savefig(path, transparent=True)
    plt.close(fig)
    FIGS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, FIGS / "sweep.png")
    print(f"Figure: {FIGS / 'sweep.png'}")


def main():
    ap = argparse.ArgumentParser(description="One-change-at-a-time sweep around the EfficientNet-B0 settings")
    ap.add_argument("--only", nargs="*", default=None, help=f"settings to run: {' '.join(RUNS)}")
    ap.add_argument("--list", action="store_true", help="show the plan and time estimate only")
    ap.add_argument("--summary", action="store_true", help="only rebuild the summary from finished runs")
    ap.add_argument("--fraction", type=float, default=None, help="override the 20%% subset")
    ap.add_argument("--epochs", type=int, default=None, help="override the 6 epochs")
    args = ap.parse_args()
    if args.fraction:
        BASE["subset_fraction"] = args.fraction
    if args.epochs:
        BASE["epochs"] = BASE["patience"] = args.epochs
    names = args.only or list(RUNS)
    bad = [n for n in names if n not in RUNS]
    if bad:
        sys.exit(f"Unknown setting(s): {', '.join(bad)}. Choose from {', '.join(RUNS)}")
    if "baseline" not in names and not done("baseline"):
        names = ["baseline"] + names  # every comparison needs the baseline

    for n in names:  # trained earlier but not scored on the full validation split yet
        if done(n) and not scored(n) and not args.list:
            score_full_val(n)
    todo = [n for n in names if not done(n)]
    est = sum(MINUTES.get(n, 16) for n in todo)
    print(f"Sweep: EfficientNet-B0, {100 * BASE['subset_fraction']:.0f}% of photos, {BASE['epochs']} epochs, one change per run")
    for n in names:
        print(f"  {'done ' if done(n) else 'to do'}  {n:20s} {RUNS[n][1]}")
    print(f"About {est / 60:.1f} h for the {len(todo)} runs still to do.")
    if args.list:
        return
    if not args.summary:
        failed = [n for n in todo if not train(n)]
        if failed:
            print(f"\nFailed: {', '.join(failed)} (run the same command again to retry them)")
    summarize()


if __name__ == "__main__":
    main()
