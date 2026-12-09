"""Figures for the slides and report that need no PyTorch: they read the saved results.

    python scripts/report_figures.py          # a few seconds
    python scripts/report_figures.py --only overfit_curves size_vs_accuracy

Writes to reports/figures/:
  results_test.png      test top-1 and macro F1 for every model (the IP102 paper's 49.4% is quoted in the slide title)
  curves_val.png        validation top-1 by epoch, pretrained vs from scratch (transparent background)
  class_imbalance.png   training photos per class, sorted, spotted lanternfly highlighted
  cascade_funnel.png    detector + classifier on test photos neither model has seen
  overfit_curves.png    train vs validation top-1 by epoch, standard vs strong augmentation
  size_vs_accuracy.png  test top-1 against network size (log scale), pretrained vs from scratch
  robustness_slide.png  top-1 and "unknown" share under blur, noise, lower resolution, JPEG
                        (needs scripts/robustness_test.py to have run)
  sweep_slide.png       tuning sweep as a zoomed dot plot with 95% intervals (needs scripts/tune_sweep.py)
The figures that need the trained models (Grad-CAM, demo images) come from scripts/make_figures.py.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INK, BODY, MUTED = "#14261C", "#4A5A50", "#6B7A70"
GREEN, AMBER, GREY, PALE = "#2E5B45", "#E3A23B", "#A9B5AC", "#D9D5C7"
RUNS = {
    "convnext": "1203-2201_convnext_tiny_full_weighted_loss",
    "effnet": "1203-0249_efficientnet_b0_full_weighted_loss",
    "strong": "1203-1237_efficientnet_b0_full_weighted_loss_strong",
    "small": "1203-1644_small_cnn_full_weighted_loss",
    "scratch": "1203-1730_efficientnet_b0_full_weighted_loss_scratch",
}
LANTERNFLY = 67  # class index of Lycorma delicatula (spotted lanternfly)


def setup():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    have = {f.name for f in fm.fontManager.ttflist}
    font = next((f for f in ("Inter", "Arial", "Liberation Sans", "Helvetica") if f in have), "DejaVu Sans")
    plt.rcParams.update({"font.family": font, "font.size": 13, "text.color": INK,
                         "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.05})
    return plt


def results_test(plt, root: Path, out: Path):
    rows = {r["model"]: r for r in csv.DictReader((root / "runs" / "final_test.csv").open())}
    ens = next(r for k, r in rows.items() if k.startswith("ensemble"))

    def ci(r, k):
        lo, hi = (float(v) for v in r[k].strip("()[]").split(","))
        return lo, hi

    items = [  # label, top-1, macro F1, CI, style
        ("Ensemble: ConvNeXt + both EfficientNets", ens, "best"),
        ("ConvNeXt-Tiny, pretrained", rows[RUNS["convnext"]], "ours"),
        ("EfficientNet-B0, pretrained", rows[RUNS["effnet"]], "ours"),
        ("EfficientNet-B0, strong augment.", rows[RUNS["strong"]], "ours"),
        ("Small CNN (ours), from scratch", rows[RUNS["small"]], "scratch"),
        ("EfficientNet-B0, no pretraining", rows[RUNS["scratch"]], "scratch"),
        ("Always guess most common pest", None, "floor"),
    ]
    fig, ax = plt.subplots(figsize=(13, 4.2))
    x0, xmax = 0.0, 1.0
    n = len(items)
    for i, (label, r, style) in enumerate(items):
        y = n - 1 - i
        weight = "bold" if style == "best" else "normal"
        lcol = MUTED if style in ("paper", "floor") else INK
        ax.text(-0.02, y, label, ha="right", va="center", fontsize=13.5, color=lcol, weight=weight,
                style="italic" if style == "paper" else "normal", transform=ax.get_yaxis_transform())
        if style == "paper":
            v, f1 = 0.494, None
            ax.barh(y, v, height=0.52, fill=False, edgecolor=MUTED, linestyle=(0, (4, 3)), linewidth=1.2)
        elif style == "floor":
            v, f1 = 0.0762, 0.0014
            ax.barh(y, v, height=0.52, color=PALE)
        else:
            v, f1 = float(r["top1"]), float(r["macro_f1"])
            colour = {"best": AMBER, "ours": GREEN, "scratch": GREY}[style]
            ax.barh(y, v, height=0.52, color=colour)
            lo, hi = ci(r, "top1_ci95")
            ax.plot([lo, hi], [y, y], color=INK, lw=1.2, alpha=0.55)
            v_text = max(v, hi)
        ax.text((v_text if style not in ("paper", "floor") else v) + 0.012, y, f"{v:.1%}", va="center", fontsize=13.5, color=lcol, weight=weight,
                style="italic" if style == "paper" else "normal")
        ax.text(1.0, y, "not reported" if f1 is None else f"{f1:.3f}", ha="right", va="center",
                fontsize=13.5, color=MUTED if f1 is None or style == "floor" else INK, weight=weight,
                transform=ax.get_yaxis_transform())
    ax.text(x0, n - 0.35, "TEST TOP-1 ACCURACY", fontsize=11, color=MUTED, weight="bold")
    ax.text(1.0, n - 0.35, "MACRO F1", fontsize=11, color=MUTED, weight="bold", ha="right",
            transform=ax.get_yaxis_transform())
    ax.set_xlim(x0, xmax * 1.13), ax.set_ylim(-0.6, n - 0.1)
    ax.axis("off")
    fig.savefig(out / "results_test.png", transparent=True)
    plt.close(fig)


def curves_val(plt, root: Path, out: Path):
    def hist(key):
        rows = list(csv.DictReader((root / "runs" / RUNS[key] / "history.csv").open()))
        return [int(r["epoch"]) for r in rows], [100 * float(r["val_top1"]) for r in rows]

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    series = [("convnext", "ConvNeXt-Tiny", INK, "-"), ("effnet", "EfficientNet-B0", INK, "-"),
              ("small", "Small CNN, from scratch", GREEN, "--"), ("scratch", "EfficientNet-B0, from scratch", GREEN, "--")]
    ends = {}
    for key, label, colour, ls in series:
        e, v = hist(key)
        ax.plot(e, v, ls, color=colour, lw=2.4 if ls == "-" else 2.0, alpha=1 if ls == "-" else 0.85)
        ends[key] = (e[-1], v[-1], label, colour)
    # labels at the line ends, nudged apart where they meet
    offs = {"convnext": 2.2, "effnet": -2.6, "small": 1.8, "scratch": -6.5}
    for key, (e, v, label, colour) in ends.items():
        x, y = (6.5, 46) if key == "scratch" else (e + 0.4, v + offs[key])  # above its own line
        ax.text(x, y, label, color=colour, fontsize=11.5, va="center",
                weight="bold" if key in ("convnext", "effnet") else "normal")
    ax.set_xlim(0.5, 39), ax.set_ylim(0, 85)
    ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_yticklabels([f"{t}%" for t in (0, 20, 40, 60, 80)])
    ax.set_xlabel("Epoch", color=INK, fontsize=12)
    ax.set_ylabel("Validation top-1", color=INK, fontsize=12)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK)
    ax.tick_params(colors=INK, labelsize=11)
    ax.grid(axis="y", color=INK, alpha=0.12)
    fig.savefig(out / "curves_val.png", transparent=True)
    plt.close(fig)


def class_imbalance(plt, root: Path, out: Path):
    train = next(p for p in (root / "Data" / "ip102_v1.1" / "train.txt", root / "data" / "ip102_v1.1" / "train.txt")
                 if p.exists())
    counts = Counter(int(line.split()[-1]) for line in train.read_text().splitlines() if line.strip())
    order = sorted(counts, key=counts.get, reverse=True)
    vals = [counts[c] for c in order]
    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    colours = [AMBER if c == LANTERNFLY else GREEN for c in order]
    ax.bar(range(len(vals)), vals, color=colours, width=0.85)
    li = order.index(LANTERNFLY)
    ax.annotate(f"Spotted lanternfly: {counts[LANTERNFLY]:,}", xy=(li, counts[LANTERNFLY]),
                xytext=(li + 10, counts[LANTERNFLY] * 0.92), fontsize=11, color=INK,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    ax.text(len(vals) - 1, max(vals) * 0.12, f"smallest: {min(vals)}", ha="right", fontsize=11, color=BODY)
    ax.set_xlim(-1, len(vals)), ax.set_xticks([])
    ax.set_ylabel("Training photos", fontsize=11, color=INK)
    ax.set_xlabel("102 classes, largest to smallest", fontsize=11, color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=BODY, labelsize=10)
    ax.grid(axis="y", color=INK, alpha=0.1)
    ax.set_axisbelow(True)
    fig.savefig(out / "class_imbalance.png", transparent=True)
    plt.close(fig)


def cascade_funnel(plt, root: Path, out: Path):
    runs = sorted((root / "runs" / "cascade").glob("*ensemble*/metrics.json"))
    m = json.loads(runs[-1].read_text())["metrics"]["unseen"]
    n = m["insects"]
    found = round(m["found_recall"] * n)
    right = round(m["e2e_recall"] * n)
    stages = [("True insects in the photos", n, PALE), ("Boxed by YOLO11n (IoU at least 0.5)", found, GREY),
              ("Boxed and named correctly", right, AMBER)]
    fig, ax = plt.subplots(figsize=(8.0, 2.4))
    for i, (label, v, colour) in enumerate(stages):
        y = len(stages) - 1 - i
        ax.barh(y, v, height=0.62, color=colour)
        ax.text(12, y, label, va="center", fontsize=12.5, color=INK, weight="bold" if i == 2 else "normal")
        ax.text(v + 12, y, f"{v:,}  ({v / n:.0%})", va="center", fontsize=12.5, color=INK,
                weight="bold" if i == 2 else "normal")
    ax.set_xlim(0, n * 1.22), ax.set_ylim(-0.5, len(stages) - 0.5)
    ax.axis("off")
    fig.savefig(out / "cascade_funnel.png", transparent=True)
    plt.close(fig)


def _style(ax, plt):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK)
    ax.tick_params(colors=INK, labelsize=11)
    ax.grid(axis="y", color=INK, alpha=0.1)


def _history(root: Path, key: str):
    rows = list(csv.DictReader((root / "runs" / RUNS[key] / "history.csv").open()))
    ep = [int(r["epoch"]) for r in rows]
    return ep, [100 * float(r["train_top1"]) for r in rows], [100 * float(r["val_top1"]) for r in rows]


def overfit_curves(plt, root: Path, out: Path):
    """Train vs validation top-1 by epoch. Train accuracy is measured on augmented training crops."""
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=True)
    for ax, (key, title) in zip(axes, [("effnet", "Standard augmentation"), ("strong", "Strong augmentation")]):
        ep, tr, va = _history(root, key)
        ax.plot(ep, tr, "--", color=GREY, lw=2.2, label="Training photos")
        ax.plot(ep, va, "-", color=GREEN, lw=2.6, label="Validation photos")
        gap = tr[-1] - va[-1]
        ax.annotate("", xy=(ep[-1] + 0.35, va[-1]), xytext=(ep[-1] + 0.35, tr[-1]),
                    arrowprops=dict(arrowstyle="<->", color=AMBER, lw=1.8))
        ax.text(ep[-1] + 0.6, (tr[-1] + va[-1]) / 2, f"gap\n{gap:.0f} pts", color=INK, fontsize=12,
                va="center", weight="bold")
        ax.set_title(title, loc="left", fontsize=13, color=INK, weight="bold")
        ax.set_xlabel("Epoch", fontsize=11.5, color=INK)
        ax.set_xlim(0.5, ep[-1] + 2.6)
        ax.set_xticks([1, 4, 7, 10, 13])
        ax.set_ylim(30, 100)
        _style(ax, plt)
    axes[0].set_ylabel("Top-1 accuracy (%)", fontsize=11.5, color=INK)
    axes[0].legend(loc="lower right", fontsize=10.5, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "overfit_curves.png", transparent=True)
    plt.close(fig)


def size_vs_accuracy(plt, root: Path, out: Path):
    """Test top-1 against parameter count: bigger helps far less than pretraining does."""
    rows = {r["model"]: r for r in csv.DictReader((root / "runs" / "final_test.csv").open())}
    params = {k: json.loads((root / "runs" / RUNS[k] / "metrics.json").read_text())["params"] / 1e6 for k in RUNS}
    ens = next(r for k, r in rows.items() if k.startswith("ensemble"))
    pts = [("Small CNN (ours)", params["small"], rows[RUNS["small"]], "scratch"),
           ("EfficientNet-B0, no pretraining", params["scratch"], rows[RUNS["scratch"]], "scratch"),
           ("EfficientNet-B0", params["effnet"], rows[RUNS["effnet"]], "ours"),
           ("ConvNeXt-Tiny", params["convnext"], rows[RUNS["convnext"]], "ours"),
           ("Ensemble of 3", params["convnext"] + params["effnet"] + params["strong"], ens, "best")]
    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    place = {"Small CNN (ours)": ((10, 0), "left"), "EfficientNet-B0, no pretraining": ((10, 0), "left"),
             "EfficientNet-B0": ((-10, 9), "right"), "ConvNeXt-Tiny": ((10, -13), "left"),
             "Ensemble of 3": ((10, 9), "left")}
    for label, x, r, style in pts:
        y = 100 * float(r["top1"])
        c = {"scratch": GREY, "ours": GREEN, "best": AMBER}[style]
        ax.scatter([x], [y], s=110, color=c, zorder=3, edgecolor=INK if style == "best" else "none")
        off, ha = place[label]
        ax.annotate(f"{label}  {y:.1f}%", (x, y), xytext=off, textcoords="offset points", fontsize=10.5,
                    color=INK, va="center", ha=ha)
    e0 = 100 * float(rows[RUNS["scratch"]]["top1"])
    e1 = 100 * float(rows[RUNS["effnet"]]["top1"])
    ax.annotate("", xy=(params["effnet"] * 1.22, e1 - 2), xytext=(params["effnet"] * 1.22, e0 + 6.5),
                arrowprops=dict(arrowstyle="->", color=AMBER, lw=2))
    ax.text(params["effnet"] * 1.4, (e0 + e1) / 2, f"+{e1 - e0:.1f} pts from\nImageNet pretraining",
            ha="left", va="center", fontsize=10.5, color=INK, weight="bold")
    ax.set_xscale("log")
    ax.set_xlim(0.2, 400)
    ax.set_ylim(30, 82)
    ax.set_xticks([0.5, 1, 4, 10, 30, 100])
    ax.set_xticklabels(["0.5 M", "1 M", "4 M", "10 M", "30 M", "100 M"])
    ax.set_xlabel("Parameters (log scale)", fontsize=11.5, color=INK)
    ax.set_ylabel("Test top-1 (%)", fontsize=11.5, color=INK)
    _style(ax, plt)
    fig.tight_layout()
    fig.savefig(out / "size_vs_accuracy.png", transparent=True)
    plt.close(fig)


def robustness_slide(plt, root: Path, out: Path):
    """Four small panels from the largest robustness run, sized for a slide."""
    runs = sorted((root / "runs" / "robustness").glob("*/results.csv"))
    if not runs:
        print("    (no robustness results yet: run scripts/robustness_test.py)")
        return
    path = max(runs, key=lambda p: int(next(csv.DictReader(p.open()))["n"]))
    rows = list(csv.DictReader(path.open()))
    clean = rows[0]
    kinds = [("blur", "Blur", "sigma (px)"), ("noise", "Sensor noise", "noise std"),
             ("downscale", "Lower resolution", "shrink factor"), ("jpeg", "JPEG compression", "quality")]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3), sharey=True)
    for ax, (k, title, xl) in zip(axes, kinds):
        rs = [clean] + [r for r in rows if r["damage"] == k]
        x = np.arange(len(rs))
        top1 = [100 * float(r["top1"]) for r in rs]
        flag = [100 * float(r["flagged"]) for r in rs]
        ax.plot(x, top1, "-o", color=GREEN, lw=2.6, ms=6, label="Top-1 accuracy")
        ax.plot(x, flag, "--s", color=AMBER, lw=2, ms=5, label="Flagged \"unknown\"")
        for xi, v in zip(x, top1):
            ax.text(xi, v + 5, f"{v:.0f}", ha="center", fontsize=11, color=INK)
        ax.set_xticks(x)
        lv = ["clean"] + [r["level"].rstrip("0").rstrip(".") if "." in r["level"] else r["level"] for r in rs[1:]]
        if k == "downscale":
            lv = ["clean"] + [f"1/{v}" for v in lv[1:]]
        ax.set_xticklabels(lv, fontsize=11)
        ax.set_title(title, loc="left", fontsize=13.5, color=INK, weight="bold")
        ax.set_xlabel(xl, fontsize=11, color=MUTED)
        ax.set_ylim(0, 105)
        _style(ax, plt)
    axes[0].set_ylabel("% of test photos", fontsize=11.5, color=INK)
    axes[3].legend(loc="upper right", fontsize=10, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "robustness_slide.png", transparent=True)
    plt.close(fig)


def sweep_slide(plt, root: Path, out: Path):
    """Tuning sweep as a dot plot zoomed on the results, sized for a slide (reads runs/sweep/summary.csv)."""
    path = root / "runs" / "sweep" / "summary.csv"
    if not path.exists():
        print("    (no sweep results yet: run scripts/tune_sweep.py)")
        return
    rows = list(csv.DictReader(path.open()))
    base = next(r for r in rows if r["name"] == "baseline")
    b, blo, bhi = (100 * float(base[k]) for k in ("val_macro_f1", "f1_lo", "f1_hi"))
    heads = {"tuning": "TRAINING SETTINGS", "loss": "LOSS FUNCTION"}
    ys, y, last = [], 0.0, None  # top to bottom, with a header gap before each group
    for r in rows:
        if r["group"] != last and r["group"] in heads:
            y -= 1.0
        ys.append(y)
        y -= 1.0
        last = r["group"]
    lo_all = min(100 * float(r["f1_lo"]) for r in rows)
    hi_all = max(100 * float(r["f1_hi"]) for r in rows)
    x0, xcol = np.floor(lo_all) - 0.5, np.ceil(hi_all) + 0.8
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    ax.axvspan(blo, bhi, color=AMBER, alpha=0.18, lw=0)
    ax.axvline(b, color=AMBER, lw=1.4)
    last = None
    for r, yy in zip(rows, ys):
        v, lo, hi = (100 * float(r[k]) for k in ("val_macro_f1", "f1_lo", "f1_hi"))
        worse = hi < blo
        colour = AMBER if r["name"] == "baseline" else ("#B5452E" if worse else GREEN)
        if r["group"] != last and r["group"] in heads:
            ax.text(-0.01, yy + 1.0, heads[r["group"]], ha="right", va="center", fontsize=9.5, color=MUTED,
                    weight="bold", transform=ax.get_yaxis_transform())
        last = r["group"]
        ax.plot([lo, hi], [yy, yy], color=colour, lw=2.2, alpha=0.55, solid_capstyle="round")
        ax.plot(v, yy, "o", ms=9, color=colour, zorder=3)
        ax.text(-0.01, yy, r["label"], ha="right", va="center", fontsize=12.5, color=INK,
                weight="bold" if r["name"] == "baseline" else "normal", transform=ax.get_yaxis_transform())
        d = v - b
        label = f"{v:.1f}" if r["name"] == "baseline" else f"{v:.1f}  ({'0.0' if abs(d) < 0.05 else f'{d:+.1f}'})"
        ax.text(xcol, yy, label, va="center", fontsize=12, color=colour if worse else INK,
                weight="bold" if r["name"] == "baseline" else "normal")
    ax.set_xlim(x0, xcol + 3.2)
    ax.set_ylim(ys[-1] - 0.7, 0.6)
    ax.set_xticks([t for t in range(int(np.ceil(x0)), int(xcol) + 1) if t % 2 == 0])
    ax.set_yticks([])
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.spines["bottom"].set_bounds(x0, xcol - 0.3)
    ax.tick_params(axis="x", colors=MUTED, labelsize=11)
    ax.set_xlabel("Validation macro F1 (x100), all 7,508 photos · lines: 95% intervals · band: baseline interval",
                  fontsize=10.5, color=MUTED, loc="left")
    fig.tight_layout()
    fig.savefig(out / "sweep_slide.png", transparent=True)
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser(description="Slide and report figures from saved results (no PyTorch)")
    ap.add_argument("--root", default=str(ROOT), help="project folder (default: this repo)")
    ap.add_argument("--out", default=None, help="output folder (default: <root>/reports/figures)")
    ap.add_argument("--only", nargs="*", default=None, help="make only these figures")
    args = ap.parse_args()
    root = Path(args.root)
    out = Path(args.out) if args.out else root / "reports" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plt = setup()
    makers = (results_test, curves_val, class_imbalance, cascade_funnel, overfit_curves, size_vs_accuracy,
              robustness_slide, sweep_slide)
    for make in makers:
        if args.only and make.__name__ not in args.only:
            continue
        make(plt, root, out)
        print(f"  {make.__name__}")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
