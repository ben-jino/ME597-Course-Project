"""Robustness test: how the final classifier holds up when photos look more like drone footage.

    python scripts/robustness_test.py                     # 3-model ensemble, 20% of the test split (about 30 min)
    python scripts/robustness_test.py --fraction 0.03     # quick check that it runs (about 5 min)
    python scripts/robustness_test.py --runs runs/<A>     # one model instead of the ensemble
    python scripts/robustness_test.py --only blur downscale

IP102 photos are close-ups. A drone sees insects from further away, often blurred by motion or
focus, with sensor noise and video compression. This script damages each test photo in one way
at a time and scores the classifier again, so we can say how fast accuracy falls.

Every photo is first resized so its short side is 256 px (the same resize the models use), then
damaged, then centre-cropped to 224 px as usual. So a damage level means the same thing on every
photo, whatever its original size.

  clean       no change: the reference score on the same photos
  blur        Gaussian blur, sigma 1, 2 and 4 px: out of focus or motion blur
  noise       Gaussian noise, std 0.05, 0.10 and 0.20 of the full brightness range: sensor noise
  downscale   shrink to 1/2, 1/4 and 1/8 size, then back up: the insect seen from further away
  jpeg        JPEG quality 30, 15 and 5: video compression on the radio link

It also reports how many photos the "unknown insect" flag catches at each level. Only test photos
are used and nothing is tuned on these scores, so the test set stays honest.

Writes runs/robustness/<MMDD-HHMM>_<model>_<pct>pct/ (results.csv, metrics.json, robustness.png,
robustness_examples.png) and copies both figures to reports/figures/.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

ImageFile.LOAD_TRUNCATED_IMAGES = True  # a few IP102 JPEGs are cut short; load what is there

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RUNS = PROJECT_ROOT / "runs"
OUT_ROOT = RUNS / "robustness"
FIGS = PROJECT_ROOT / "reports" / "figures"
ENSEMBLE = ["1203-2201_convnext_tiny_full_weighted_loss",
            "1203-0249_efficientnet_b0_full_weighted_loss",
            "1203-1237_efficientnet_b0_full_weighted_loss_strong"]
ENSEMBLE_THRESHOLD = 0.31  # the ensemble's unknown threshold, set on validation (keeps 95% of correct answers)
LANTERNFLY = 67            # class index of Lycorma delicatula, used for the example figure

SHORT_SIDE, CROP = 256, 224
LEVELS = {
    "blur": [1, 2, 4],
    "noise": [0.05, 0.10, 0.20],
    "downscale": [2, 4, 8],
    "jpeg": [30, 15, 5],
}
LEVEL_TEXT = {"blur": "sigma {} px", "noise": "std {}", "downscale": "1/{} size", "jpeg": "quality {}"}
TITLE = {"blur": "Blur", "noise": "Sensor noise", "downscale": "Lower resolution", "jpeg": "JPEG compression"}

INK, BODY, MUTED = "#14261C", "#4A5A50", "#6B7A70"
GREEN, AMBER, GREY = "#2E5B45", "#E3A23B", "#A9B5AC"


# ------------------------------------------------------------------ damage (no torch needed)
def resize_short(img: Image.Image, short: int = SHORT_SIDE) -> Image.Image:
    """Same as torchvision's Resize(short) on a PIL image: short side to `short`, keep the shape."""
    w, h = img.size
    if w <= h:
        size = (short, int(short * h / w))
    else:
        size = (int(short * w / h), short)
    return img.resize(size, Image.BILINEAR)


def centre_crop(img: Image.Image, size: int = CROP) -> Image.Image:
    w, h = img.size
    left, top = int(round((w - size) / 2.0)), int(round((h - size) / 2.0))
    return img.crop((left, top, left + size, top + size))


def damage(img: Image.Image, kind: str, level, rng: np.random.Generator) -> Image.Image:
    """Apply one kind of damage to an RGB image that is already at the 256 px working size."""
    if kind == "clean":
        return img
    if kind == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=level))  # radius = standard deviation
    if kind == "noise":
        a = np.asarray(img, dtype=np.float32) / 255.0
        a = np.clip(a + rng.normal(0.0, level, a.shape).astype(np.float32), 0.0, 1.0)
        return Image.fromarray((a * 255.0 + 0.5).astype(np.uint8))
    if kind == "downscale":
        w, h = img.size
        small = img.resize((max(1, w // level), max(1, h // level)), Image.BILINEAR)
        return small.resize((w, h), Image.BILINEAR)
    if kind == "jpeg":
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=int(level))
        buf.seek(0)
        with Image.open(buf) as im:
            return im.convert("RGB")
    raise ValueError(f"Unknown damage type: {kind}")


def conditions(only: list[str] | None) -> list[tuple[str, object]]:
    kinds = only or list(LEVELS)
    bad = [k for k in kinds if k not in LEVELS]
    if bad:
        sys.exit(f"Unknown damage type(s): {', '.join(bad)}. Choose from {', '.join(LEVELS)}")
    return [("clean", 0)] + [(k, lv) for k in kinds for lv in LEVELS[k]]


def level_text(kind: str, level) -> str:
    return "none" if kind == "clean" else LEVEL_TEXT[kind].format(level)


class DamagedPhotos:
    """Test photos with one damage applied. Returns one tensor per distinct model transform.

    A plain class (not a torch Dataset subclass) so this file imports without torch; the
    DataLoader only needs __len__ and __getitem__.
    """

    def __init__(self, samples, kind, level, transforms, seed: int):
        self.samples, self.kind, self.level = list(samples), kind, level
        self.transforms, self.seed = transforms, seed

    def __len__(self):
        return len(self.samples)

    def load(self, i: int) -> Image.Image:
        path = self.samples[i][0]
        try:
            with Image.open(path) as im:
                return im.convert("RGB")
        except Exception:  # unreadable file: grey, so one bad photo cannot stop the run
            return Image.new("RGB", (SHORT_SIDE, SHORT_SIDE), (128, 128, 128))

    def __getitem__(self, i):
        rng = np.random.default_rng(self.seed * 1_000_003 + i)  # same noise for a photo on every run
        img = damage(resize_short(self.load(i)), self.kind, self.level, rng)
        return tuple(t(img) for t in self.transforms), self.samples[i][1]


# ------------------------------------------------------------------ figures (no torch needed)
def setup_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    have = {f.name for f in fm.fontManager.ttflist}
    font = next((f for f in ("Inter", "Arial", "Liberation Sans", "Helvetica") if f in have), "DejaVu Sans")
    plt.rcParams.update({"font.family": font, "font.size": 12, "text.color": INK,
                         "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.pad_inches": 0.05})
    return plt


def plot_results(rows: list[dict], label: str, out: Path) -> Path:
    """One small panel per damage type: top-1 accuracy and the share flagged unknown, by level."""
    plt = setup_plt()
    clean = next(r for r in rows if r["damage"] == "clean")
    kinds = [k for k in LEVELS if any(r["damage"] == k for r in rows)]
    fig, axes = plt.subplots(1, len(kinds), figsize=(3.3 * len(kinds), 3.4), sharey=True, squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        rs = [clean] + [r for r in rows if r["damage"] == kind]
        x = np.arange(len(rs))
        top1 = [100 * r["top1"] for r in rs]
        lo = [100 * r["top1_lo"] for r in rs]
        hi = [100 * r["top1_hi"] for r in rs]
        flag = [100 * r["flagged"] for r in rs]
        ax.fill_between(x, lo, hi, color=GREEN, alpha=0.15, lw=0)
        ax.plot(x, top1, "-o", color=GREEN, lw=2.2, ms=5, label="Top-1 accuracy")
        ax.plot(x, flag, "--s", color=AMBER, lw=1.8, ms=4, label="Flagged \"unknown\"")
        for xi, v in zip(x, top1):
            ax.annotate(f"{v:.0f}", (xi, v), textcoords="offset points", xytext=(0, 7),
                        ha="center", fontsize=10, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(["clean"] + [str(r["level"]) for r in rs[1:]], fontsize=10.5, color=INK)
        ax.set_title(TITLE[kind], fontsize=13, color=INK, weight="bold", loc="left")
        ax.set_xlabel({"blur": "sigma (px)", "noise": "noise std", "downscale": "shrink factor",
                       "jpeg": "JPEG quality"}[kind], fontsize=10.5, color=MUTED)
        ax.set_ylim(0, 100)
        ax.grid(axis="y", color=INK, alpha=0.1)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(INK)
        ax.tick_params(colors=INK, labelsize=10)
    axes[0][0].set_ylabel("Share of test photos (%)", fontsize=11, color=INK)
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper right", ncol=2, fontsize=10.5, frameon=False,
               bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(f"Robustness of the {label} on {clean['n']:,} test photos", x=0.01, ha="left",
                 fontsize=13.5, color=INK)
    fig.text(0.01, -0.04, "Shaded band: 95% bootstrap interval for top-1. Every photo is resized to "
             "256 px on its short side before damage.", fontsize=9.5, color=MUTED)
    fig.tight_layout()
    path = out / "robustness.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def plot_examples(photo: Path, conds: list[tuple[str, object]], out: Path, seed: int = 0) -> Path:
    """What each damage level looks like on one test photo (the 224 px crop the model sees)."""
    plt = setup_plt()
    with Image.open(photo) as im:
        base = resize_short(im.convert("RGB"))
    kinds = [k for k in LEVELS if any(c[0] == k for c in conds)]
    fig, axes = plt.subplots(len(kinds), 4, figsize=(8.4, 2.25 * len(kinds)), squeeze=False)
    for row, kind in zip(axes, kinds):
        cells = [("clean", 0)] + [(kind, lv) for lv in LEVELS[kind]]
        for ax, (k, lv) in zip(row, cells):
            img = centre_crop(damage(base, k, lv, np.random.default_rng(seed)))
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title("clean" if k == "clean" else f"{TITLE[kind]}: {level_text(k, lv)}",
                         fontsize=9.5, color=INK)
    fig.tight_layout()
    path = out / "robustness_examples.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# ------------------------------------------------------------------ scoring (torch)
def score(runs, tf_index, loader) -> tuple[np.ndarray, np.ndarray]:
    import torch
    probs, labels = [], []
    with torch.no_grad():
        for xs, y in loader:
            p = 0.0
            for run, k in zip(runs, tf_index):
                p = p + torch.softmax(run.model(xs[k].to(run.device)).float(), 1).cpu().numpy()
            probs.append(p / len(runs))
            labels.append(np.asarray(y))
    return np.concatenate(probs), np.concatenate(labels)


def main():
    ap = argparse.ArgumentParser(description="Score the classifier on blurred, noisy, downscaled and "
                                             "compressed test photos")
    ap.add_argument("--runs", nargs="*", default=[], help="classifier run folders (default: the 3-model ensemble)")
    ap.add_argument("--fraction", type=float, default=0.2,
                    help="share of each class's test photos to use (default 0.2, about 4,500 photos)")
    ap.add_argument("--only", nargs="*", default=None, help=f"damage types to run: {' '.join(LEVELS)}")
    ap.add_argument("--threshold", type=float, default=None,
                    help="unknown-insect threshold (default: 0.31 for the ensemble, else the runs' own)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=-1, help="-1 = choose automatically")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    import src  # noqa: F401  (sets the Apple GPU fallback before torch loads)
    from torch.utils.data import DataLoader

    from src.data import default_num_workers, stratified_subset
    from src.dataset_index import BAD_FILES_LIST, load_split_index, read_exclude_list
    from src.metrics import bootstrap_ci, compute_metrics
    from src.predict import load_run

    dirs = [Path(r) for r in args.runs] or [RUNS / r for r in ENSEMBLE]
    missing = [d for d in dirs if not (d / "config.json").exists()]
    if missing:
        sys.exit("Not found: " + ", ".join(map(str, missing)))
    runs = [load_run(d, device=args.device) for d in dirs]
    label = runs[0].cfg.model if len(runs) == 1 else f"{len(runs)}-model ensemble"
    if args.threshold is not None:
        thr = args.threshold
    elif not args.runs:
        thr = ENSEMBLE_THRESHOLD
    else:
        thr = float(np.mean([r.unknown_threshold for r in runs]))

    # One tensor per distinct transform, so the two EfficientNets share their input.
    keys, transforms, tf_index = {}, [], []
    for r in runs:
        k = repr(r.transform)
        if k not in keys:
            keys[k] = len(transforms)
            transforms.append(r.transform)
        tf_index.append(keys[k])

    index = load_split_index(runs[0].cfg.data_root, exclude=read_exclude_list(BAD_FILES_LIST))
    samples = stratified_subset(index.samples["test"], args.fraction, args.seed)
    conds = conditions(args.only)
    dev_type = runs[0].device.type
    workers = default_num_workers(dev_type) if args.workers < 0 else args.workers

    stamp = datetime.now().strftime("%m%d-%H%M")
    tag = "ensemble3" if not args.runs and len(runs) == 3 else runs[0].cfg.model
    out = OUT_ROOT / f"{stamp}_{tag}_{round(100 * args.fraction)}pct"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{label}: {len(samples):,} test photos ({100 * args.fraction:.0f}% of each class), "
          f"{len(conds)} conditions, unknown threshold {thr:.2f}, device {dev_type}, {workers} workers")
    print(f"Writing to {out}\n")

    rows, t_all = [], time.perf_counter()
    for i, (kind, level) in enumerate(conds, 1):
        t0 = time.perf_counter()
        ds = DamagedPhotos(samples, kind, level, transforms, args.seed)
        loader = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=workers,
                            persistent_workers=False)
        probs, labels = score(runs, tf_index, loader)
        m = compute_metrics(labels, probs)
        pred, conf = probs.argmax(1), probs.max(1)
        lo, hi = bootstrap_ci(labels, pred, "top1", n_boot=500)
        kept = conf >= thr
        row = {"damage": kind, "level": level, "level_text": level_text(kind, level), "n": int(len(labels)),
               "top1": m["top1"], "top1_lo": lo, "top1_hi": hi, "top5": m["top5"], "macro_f1": m["macro_f1"],
               "flagged": float(np.mean(~kept)),
               "top1_kept": float(np.mean(pred[kept] == labels[kept])) if kept.any() else float("nan")}
        rows.append(row)
        print(f"[{i:2d}/{len(conds)}] {kind:9s} {row['level_text']:12s} top-1 {100 * row['top1']:5.1f}%  "
              f"macro F1 {row['macro_f1']:.3f}  flagged {100 * row['flagged']:4.1f}%  "
              f"({time.perf_counter() - t0:.0f} s)")
        with open(out / "results.csv", "w", newline="") as f:  # rewritten each step, so a stop keeps what ran
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    clean = rows[0]
    summary = {"model": label, "runs": [d.name for d in dirs], "fraction": args.fraction, "n": clean["n"],
               "threshold": thr, "seed": args.seed, "minutes": round((time.perf_counter() - t_all) / 60, 1),
               "levels": LEVELS, "results": rows}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2))

    print(f"\nDone in {summary['minutes']} min. Drop in top-1 from clean ({100 * clean['top1']:.1f}%):")
    for kind in [k for k in LEVELS if any(r["damage"] == k for r in rows)]:
        drops = ", ".join(f"{r['level_text']} {100 * (r['top1'] - clean['top1']):+.1f}"
                          for r in rows if r["damage"] == kind)
        print(f"  {TITLE[kind]:17s} {drops}")

    figs = [plot_results(rows, label, out)]
    lantern = [p for p, y in samples if y == LANTERNFLY]
    figs.append(plot_examples(lantern[0] if lantern else samples[0][0], conds, out, args.seed))
    FIGS.mkdir(parents=True, exist_ok=True)
    for p in figs:
        shutil.copy2(p, FIGS / p.name)
    print(f"Figures: {', '.join(str(FIGS / p.name) for p in figs)}")


if __name__ == "__main__":  # required on macOS for data-loading worker processes
    main()
