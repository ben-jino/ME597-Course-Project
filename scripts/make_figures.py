"""Figures that need the trained models (PyTorch), for the slides and the report.

    python scripts/make_figures.py          # about 1 to 2 min on the Mac

Writes to reports/figures/:
  gradcam_comparison.png   2 test photos through the small CNN, EfficientNet-B0 and ConvNeXt-Tiny
  demo_classification.png  what the Classify tab shows: photo, top 5 guesses, Grad-CAM (ConvNeXt-Tiny)
  demo_detection.png       what the Detect tab shows: 4 test photos neither model has seen,
                           every insect boxed by YOLO and named by the 3-model ensemble
  demo_detection_<n>.png   the same 4 photos one by one
Photos are picked with a fixed seed from the test split, so the figures are the same on every run.
The figures without PyTorch (results, curves, dataset) come from scripts/report_figures.py.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import src  # noqa: E402,F401  (sets the Apple GPU fallback before torch loads)

OUT = ROOT / "reports" / "figures"
RUNS = ROOT / "runs"
SMALL = RUNS / "1203-1644_small_cnn_full_weighted_loss"
EFFNET = RUNS / "1203-0249_efficientnet_b0_full_weighted_loss"
CONVNEXT = RUNS / "1203-2201_convnext_tiny_full_weighted_loss"
ENSEMBLE = [CONVNEXT, EFFNET, RUNS / "1203-1237_efficientnet_b0_full_weighted_loss_strong"]
LANTERNFLY, APHIDS = 67, 24  # class indices (0-101)

INK, MUTED, RIGHT, WRONG, AMBER, BAR = "#14261C", "#6B7A70", "#2F6B4F", "#B5452E", "#E3A23F", "#A9B5AC"


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white"})
    return plt


def centre_crop(img, size: int = 224):
    from torchvision import transforms as T
    return T.Compose([T.Resize(int(round(size * 256 / 224))), T.CenterCrop(size)])(img)


def pick_photos(rng):
    """4 test photos: spotted lanternfly, aphids, one the small CNN gets wrong but ConvNeXt
    gets right, and one ConvNeXt gets wrong. Chosen from the saved test predictions."""
    import numpy as np
    cnx = np.load(CONVNEXT / "test_predictions.npz")
    small = np.load(SMALL / "test_predictions.npz")
    y, paths = cnx["labels"], cnx["paths"]
    pc, ps = cnx["probs"].argmax(1), small["probs"].argmax(1)
    conf = cnx["probs"].max(1)
    picks = []

    def choose(mask):
        idx = np.flatnonzero(mask & ~np.isin(np.arange(len(y)), picks))
        return int(rng.choice(idx)) if len(idx) else None

    for c in (LANTERNFLY, APHIDS):
        i = choose((y == c) & (pc == y) & (conf > 0.8))
        if i is not None:
            picks.append(i)
    i = choose((pc == y) & (ps != y) & (conf > 0.8) & ~np.isin(y, [LANTERNFLY, APHIDS]))
    if i is not None:
        picks.append(i)
    i = choose((pc != y) & (cnx["probs"].max(1) > 0.5))
    if i is not None:
        picks.append(i)
    return [(Path(str(paths[i])), int(y[i])) for i in picks]


def clear_lanternfly():
    """The spotted-lanternfly test photo all three models get right, with ConvNeXt's highest
    confidence: a clear, typical photo for the demo (IP102 also holds microscope images)."""
    import numpy as np
    d = {k: np.load(r / "test_predictions.npz") for k, r in (("cnx", CONVNEXT), ("eff", EFFNET), ("small", SMALL))}
    y = d["cnx"]["labels"]
    ok = (y == LANTERNFLY)
    for v in d.values():
        ok &= v["probs"].argmax(1) == y
    conf = np.where(ok, d["cnx"]["probs"].max(1), -1)
    i = int(conf.argmax())
    return Path(str(d["cnx"]["paths"][i])), int(y[i])


def gradcam_figure(plt, models, photos, names):
    from PIL import Image
    from src.predict import explain, predict
    titles = ["Small CNN (ours)", "EfficientNet-B0", "ConvNeXt-Tiny"]
    fig, axes = plt.subplots(len(photos), 4, figsize=(12, 3.75 * len(photos)), squeeze=False)
    for r, (path, y) in enumerate(photos):
        img = Image.open(path).convert("RGB")
        ax = axes[r, 0]
        ax.imshow(centre_crop(img))
        ax.set_title(f"True: {names[y]}", fontsize=16, color=INK, loc="left")
        for c, run in enumerate(models):
            top, _ = predict(run, img, topk=1)
            k, name, p = top[0]
            ax = axes[r, c + 1]
            ax.imshow(explain(run, img))
            ax.set_title(f"{titles[c]}\n{name} {p:.0%}", fontsize=15, loc="left",
                         color=RIGHT if k == y else WRONG)
        for ax in axes[r]:
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
    fig.text(0.0, -0.02, "Green = right, red = wrong. Red/yellow areas raised the predicted pest's score most. "
             "Test photos.", color=MUTED, fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "gradcam_comparison.png")
    plt.close(fig)


def classification_demo(plt, run, path, y, names):
    from PIL import Image
    from src.predict import explain, predict
    img = Image.open(path).convert("RGB")
    top, _ = predict(run, img, topk=5)
    fig = plt.figure(figsize=(13, 4.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.25, 1], wspace=0.25)
    ax = fig.add_subplot(gs[0])
    ax.imshow(centre_crop(img)), ax.axis("off")
    ax.set_title("Input photo (test split)", loc="left", color=INK, fontsize=15)
    ax = fig.add_subplot(gs[1])
    labels = [n for _, n, _ in top][::-1]
    probs = [p for _, _, p in top][::-1]
    colours = [BAR] * 4 + [AMBER]
    ax.barh(range(5), probs, color=colours, height=0.42)
    for yy, (name, p) in enumerate(zip(labels, probs)):
        ax.text(0, yy + 0.36, name, va="bottom", color=INK, fontsize=14)
        ax.text(max(p, 0.004) + 0.02, yy, f"{p:.1%}", va="center", color=INK, fontsize=14)
    ax.set_xlim(0, 1.15), ax.set_ylim(-0.6, 4.9), ax.set_xticks([]), ax.set_yticks([])
    for s in ("top", "right", "bottom", "left"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"Top 5 guesses ({run.cfg.model.replace('_', '-')})", loc="left", color=INK, fontsize=15)
    flag = "  |  below the unknown threshold" if top[0][2] < run.unknown_threshold else ""
    ax.text(0, -0.55, f"True label: {names[y]}{flag}", color=MUTED, fontsize=13, va="top")
    ax = fig.add_subplot(gs[2])
    ax.imshow(explain(run, img)), ax.axis("off")
    ax.set_title("Grad-CAM: where it looked", loc="left", color=INK, fontsize=15)
    fig.savefig(OUT / "demo_classification.png")
    plt.close(fig)


def detection_demo(plt, rng, names):
    import numpy as np
    from PIL import Image
    import cascade as cz
    from ultralytics import YOLO
    det = YOLO(str(cz.default_detector()))
    ydev = cz.yolo_device("auto")
    clf = cz.Classifier([str(p) for p in ENSEMBLE], "auto")
    img_dir = cz.data_dir("ip102_yolo", "images", "test")
    ann = cz.annotations_dir()
    copies = cz.data_dir("ip102_yolo") / "test_copies.csv"
    with copies.open(newline="") as f:
        unseen = [img_dir / r["detection_image"] for r in csv.DictReader(f) if r["cls_split"] == "test"]
    # photos with 2 or more insects, each from a different species
    multi, seen_species = [], set()
    for p in rng.permutation(np.array(unseen, dtype=object)):
        t = cz.read_truth(ann / f"{Path(p).stem}.xml")
        k = t[0][4] if t else None
        if len(t) >= 2 and k not in seen_species:
            multi.append(Path(p))
            seen_species.add(k)
        if len(multi) == 4:
            break
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for n, (path, ax) in enumerate(zip(multi, axes.flat), start=1):
        img = Image.open(path).convert("RGB")
        W, H = img.size
        truth = np.array([(max(0, a), max(0, b), min(W, c), min(H, d), k)
                          for a, b, c, d, k in cz.read_truth(ann / f"{path.stem}.xml")], float).reshape(-1, 5)
        r = det.predict(img, imgsz=640, conf=0.25, device=ydev, verbose=False)[0]
        boxes, conf = r.boxes.xyxy.cpu().numpy().reshape(-1, 4), r.boxes.conf.cpu().numpy()
        probs = clf([cz.crop(img, b, 0.15, True) for b in boxes])
        to_truth = cz.match(boxes, conf, truth[:, :4], 0.5)[0]
        items, right = [], 0
        for b, p, t in zip(boxes, probs, to_truth):
            k = int(p.argmax())
            ok = t >= 0 and k == int(truth[t, 4])
            right += ok
            items.append({"box": b, "colour": cz.GREEN if ok else (cz.ORANGE if t >= 0 else cz.RED),
                          "text": f"{cz.short(clf.names[k])} {p[k]:.0%}"})
        drawn = cz.draw(img, items, truth)
        drawn.save(OUT / f"demo_detection_{n}.png")
        ax.imshow(drawn), ax.axis("off")
        species = ", ".join(sorted({names[int(k)] for k in truth[:, 4]}))
        ax.set_title(f"{species}: {len(truth)} insects, found {int((to_truth >= 0).sum())}, "
                     f"named right {right}", loc="left", fontsize=13, color=INK)
    fig.text(0.0, 0.0, "Green = right species, orange = found but wrong species, red = box with no insect, "
             "white = true boxes. Test photos the classifier never saw.", color=MUTED, fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "demo_detection.png")
    plt.close(fig)


def main():
    import numpy as np
    from src.dataset_index import load_class_names
    from src.predict import load_run
    OUT.mkdir(parents=True, exist_ok=True)
    plt = setup_matplotlib()
    names = load_class_names()
    rng = np.random.default_rng(0)
    print("Loading the three classifiers...")
    models = [load_run(p) for p in (SMALL, EFFNET, CONVNEXT)]
    photos = pick_photos(rng)
    rows = [p for p in photos if p[1] not in (LANTERNFLY, APHIDS)]  # a small-CNN shortcut and a ConvNeXt miss
    print(f"Grad-CAM on {len(rows)} test photos...")
    gradcam_figure(plt, models, rows, names)
    classification_demo(plt, models[2], *clear_lanternfly(), names)
    try:
        print("Detection demo (YOLO + 3-model ensemble)...")
        detection_demo(plt, rng, names)
    except (ImportError, SystemExit, FileNotFoundError) as e:
        print(f"Skipped the detection demo: {e}")
    print(f"Saved to {OUT}:")
    for p in sorted(OUT.glob("*.png")):
        print("  ", p.name)


if __name__ == "__main__":
    main()
