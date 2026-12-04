"""Detect-then-classify cascade: the YOLO detector finds each insect, the classifier names it.

    python scripts/cascade.py --limit 100 --save_images 10     # quick check, about 1 min
    python scripts/cascade.py                                  # all 3,798 detection test photos
    python scripts/cascade.py --classifiers runs/<A> runs/<B> runs/<C>   # average several classifiers
    python scripts/cascade.py --image photo1.jpg photo2.jpg    # your own photos: boxes and names drawn

Defaults: the newest full detector run in runs/detect/ and the classifier run with the best
validation macro F1. Each scored run writes runs/cascade/<run_name>/ (metrics.json, insects.csv,
examples/) and adds a row to runs/cascade/experiments.csv.

How an insect is scored (every true box in the IP102 detection test photos, each with its species):
  found        a predicted box overlaps the true box with IoU >= 0.5 (each box is used once)
  species      of the found insects, the share the classifier names correctly
  end to end   right = found AND named correctly; recall = right / true insects,
               precision = right / predicted boxes, F1 combines the two
  oracle       the classifier alone on crops of the TRUE boxes, as if the detector were perfect

Leakage: most IP102 detection photos are byte-identical copies of classification photos, and
more than half of the detection test photos have their copy in the classifier's TRAINING split.
The script matches every photo to its copy (cached in Data/ip102_yolo/test_copies.csv) and reports
each group separately. The honest score is "unseen": photos whose copy is in the classification
test split, which no training run or choice has used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src  # noqa: E402,F401  (sets the Apple GPU fallback before torch loads)
from src.config import PROJECT_ROOT, Config  # noqa: E402
from src.dataset_index import find_data_root  # noqa: E402

RUNS = PROJECT_ROOT / "runs" / "cascade"
GROUP_OF_SPLIT = {"test": "unseen", "val": "val_copy", "train": "train_copy", None: "no_copy"}
GROUPS = ["unseen", "val_copy", "train_copy", "no_copy", "all"]
GROUP_TEXT = {
    "unseen": "copy in the classification test split: never used to train or choose (honest score)",
    "val_copy": "copy in the classification validation split: used to choose settings",
    "train_copy": "copy in the classification training split: the classifier trained on it",
    "no_copy": "no identical classification photo found",
    "all": "every photo",
}


# ------------------------------------------------------------------ data
def data_dir(*parts: str) -> Path:
    for base in ("Data", "data"):
        p = PROJECT_ROOT.joinpath(base, *parts)
        if p.exists():
            return p
    return PROJECT_ROOT.joinpath("Data", *parts)


def annotations_dir() -> Path:
    voc = data_dir("Detection", "VOC2007")
    for p in [voc / "Annotations", *sorted(voc.glob("*/Annotations"))]:
        if p.is_dir():
            return p
    sys.exit(f"No Annotations folder under {voc}. Run: python scripts/voc_to_yolo.py")


def read_truth(xml_path: Path) -> list[tuple[float, float, float, float, int]]:
    """True boxes (x1, y1, x2, y2, class 0-101) from one VOC file. A few IP102 files hold their
    annotation twice (invalid XML): keep the first copy, as voc_to_yolo.py does."""
    text = xml_path.read_text(encoding="utf-8", errors="replace")
    end = text.find("</annotation>")
    root = ET.fromstring(text[: end + len("</annotation>")] if end != -1 else text)
    boxes = []
    for obj in root.findall("object"):
        b = obj.find("bndbox")
        if b is None:
            continue
        x1, y1, x2, y2 = (float(b.findtext(k, "0")) for k in ("xmin", "ymin", "xmax", "ymax"))
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        try:
            cls = int(obj.findtext("name", "-1").strip())
        except ValueError:
            continue
        if x2 - x1 >= 1 and y2 - y1 >= 1 and 0 <= cls <= 101:
            boxes.append((x1, y1, x2, y2, cls))
    return boxes


def copy_groups(images: list[Path], cache: Path) -> dict[str, tuple[str | None, str | None]]:
    """Detection photo name -> (classification split, file name) of its byte-identical copy."""
    if cache.exists():
        with cache.open(newline="") as f:
            got = {r["detection_image"]: (r["cls_split"] or None, r["cls_image"] or None)
                   for r in csv.DictReader(f)}
        if all(p.name in got for p in images):
            return got
    print("Matching detection photos to identical classification photos (one time)...")
    root = find_data_root(Config().data_root)
    split_of = {}
    for s in ("train", "val", "test"):
        for line in (root / f"{s}.txt").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.strip():
                split_of[line.split()[0]] = s
    img_dir = root / "images" if (root / "images").is_dir() else root
    by_size = defaultdict(list)
    for p in img_dir.iterdir():
        if p.is_file():
            by_size[p.stat().st_size].append(p)

    def md5(p: Path) -> str:
        return hashlib.md5(p.read_bytes()).hexdigest()

    seen_md5, out = {}, {}
    for d in images:
        hit, cands = None, by_size.get(d.stat().st_size, [])
        if cands:
            h = md5(d)
            for c in cands:
                if c not in seen_md5:
                    seen_md5[c] = md5(c)
                if seen_md5[c] == h:
                    hit = c
                    break
        out[d.name] = (split_of.get(hit.name) if hit else None, hit.name if hit else None)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["detection_image", "cls_split", "cls_image"])
        for name, (s, c) in sorted(out.items()):
            w.writerow([name, s or "", c or ""])
    return out


# ------------------------------------------------------------------ boxes
def crop(img, box, margin: float, square: bool):
    """The box plus a margin on every side; square keeps the whole insect inside the
    classifier's centre crop."""
    x1, y1, x2, y2 = box[:4]
    W, H = img.size
    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    if square:
        half_w = half_h = max(w, h) * (1 + 2 * margin) / 2
    else:
        half_w, half_h = w * (0.5 + margin), h * (0.5 + margin)
    left, upper = max(0, int(cx - half_w)), max(0, int(cy - half_h))
    right, lower = min(W, int(np.ceil(cx + half_w))), min(H, int(np.ceil(cy + half_h)))
    return img.crop((left, upper, max(right, left + 1), max(lower, upper + 1)))


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box in a (n, 4) and every box in b (m, 4)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def match(pred: np.ndarray, conf: np.ndarray, truth: np.ndarray, thr: float):
    """Greedy, most confident box first: each predicted box takes the unmatched true box it
    overlaps most, if IoU >= thr. Returns truth index per predicted box (-1 = none) and the IoU."""
    iou = iou_matrix(pred, truth)
    to_truth, best = -np.ones(len(pred), dtype=int), np.zeros(len(pred))
    used = np.zeros(len(truth), dtype=bool)
    for p in np.argsort(-conf):
        if len(truth) == 0:
            break
        cand = np.where(used, -1.0, iou[p])
        t = int(cand.argmax())
        if cand[t] >= thr:
            to_truth[p], best[p], used[t] = t, cand[t], True
    return to_truth, best


# ------------------------------------------------------------------ models
def default_detector() -> Path:
    runs = [p for p in (PROJECT_ROOT / "runs" / "detect").glob("*/weights/best.pt")
            if "pct" not in p.parent.parent.name]
    if not runs:
        sys.exit("No detector in runs/detect/. Train one: python scripts/train_yolo.py")
    return max(runs, key=lambda p: p.stat().st_mtime)


class Classifier:
    """One run, or several averaged (an ensemble). Crops are prepared once per distinct transform."""

    def __init__(self, run_dirs: list[str], device: str):
        from src.predict import latest_run, load_run
        dirs = run_dirs or [str(latest_run())]
        self.runs = [load_run(d, device=device) for d in dirs]
        self.names = self.runs[0].class_names
        if any(r.class_names != self.names for r in self.runs):
            sys.exit("These classifier runs use different class lists")
        self.threshold = float(np.mean([r.unknown_threshold for r in self.runs]))
        self.label = (self.runs[0].cfg.model if len(self.runs) == 1 else f"ensemble{len(self.runs)}")

    def __call__(self, crops: list, batch: int = 64) -> np.ndarray:
        import torch
        if not crops:
            return np.zeros((0, len(self.names)))
        total, tensors = 0.0, {}
        with torch.no_grad():
            for run in self.runs:
                key = repr(run.transform)
                if key not in tensors:
                    tensors[key] = torch.stack([run.transform(c) for c in crops])
                x_all, probs = tensors[key], []
                for i in range(0, len(crops), batch):
                    x = x_all[i:i + batch].to(run.device)
                    probs.append(torch.softmax(run.model(x).float(), 1).cpu().numpy())
                total = total + np.concatenate(probs)
        return total / len(self.runs)


def yolo_device(pref: str) -> str:
    from src.train import get_device
    dev = get_device(pref)
    return {"cuda": "0", "mps": "mps"}.get(dev.type, "cpu")


# ------------------------------------------------------------------ drawing
def font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow older than 10.1
        return ImageFont.load_default()


def draw(img, items: list[dict], truths=None):
    """items: dicts with box, text, colour. Truth boxes in thin white."""
    from PIL import ImageDraw
    img = img.copy()
    d = ImageDraw.Draw(img)
    width = max(2, img.size[0] // 300)
    f = font(max(14, img.size[0] // 45))
    for t in ([] if truths is None else truths):
        d.rectangle(tuple(float(v) for v in t[:4]), outline=(255, 255, 255), width=max(1, width // 2))
    for it in items:
        box = tuple(float(v) for v in it["box"][:4])
        x1, y1 = box[0], box[1]
        d.rectangle(box, outline=it["colour"], width=width)
        tb = d.textbbox((x1, y1), it["text"], font=f)
        h = tb[3] - tb[1] + 4
        y_text = y1 - h if y1 - h >= 0 else y1
        d.rectangle((x1, y_text, x1 + tb[2] - tb[0] + 6, y_text + h), fill=it["colour"])
        d.text((x1 + 3, y_text + 1), it["text"], fill=(0, 0, 0), font=f)
    return img


GREEN, ORANGE, RED, BLUE = (60, 200, 90), (255, 170, 40), (235, 70, 60), (80, 160, 255)


def short(name: str, n: int = 28) -> str:
    return name if len(name) <= n else name[: n - 1] + "…"


# ------------------------------------------------------------------ scoring
def summarize(recs: list[dict], n_boot: int = 1000, seed: int = 0) -> dict:
    if not recs:
        return {}
    T, P, F, R, R5, O = (np.array([r[k] for r in recs], dtype=float)
                         for k in ("truth", "pred", "found", "right", "right5", "oracle"))

    def f1(t, p, r):
        rec, prec = r / np.maximum(t, 1), r / np.maximum(p, 1)
        return np.where(rec + prec > 0, 2 * rec * prec / np.maximum(rec + prec, 1e-12), 0.0)

    s = {k: v.sum() for k, v in zip(("truth", "pred", "found", "right", "right5", "oracle"), (T, P, F, R, R5, O))}
    out = {
        "photos": len(recs), "insects": int(s["truth"]), "predicted_boxes": int(s["pred"]),
        "found_recall": s["found"] / max(s["truth"], 1),
        "box_precision": s["found"] / max(s["pred"], 1),
        "species_acc_of_found": s["right"] / max(s["found"], 1),
        "species_top5_of_found": s["right5"] / max(s["found"], 1),
        "e2e_recall": s["right"] / max(s["truth"], 1),
        "e2e_precision": s["right"] / max(s["pred"], 1),
        "e2e_f1": float(f1(s["truth"], s["pred"], s["right"])),
        "oracle_species_acc": s["oracle"] / max(s["truth"], 1),
    }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(recs), (n_boot, len(recs)))
    boot = f1(T[idx].sum(1), P[idx].sum(1), R[idx].sum(1))
    out["e2e_f1_ci95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    return {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for k, v in out.items()}


def print_table(metrics: dict) -> None:
    print(f"\n{'Group':11s} {'photos':>6s} {'insects':>7s} {'found':>6s} {'species':>7s} "
          f"{'end-to-end F1 (95% CI)':>23s} {'oracle':>6s}")
    for g in GROUPS:
        m = metrics.get(g)
        if not m:
            continue
        lo, hi = m["e2e_f1_ci95"]
        print(f"{g:11s} {m['photos']:6,d} {m['insects']:7,d} {m['found_recall']:6.1%} "
              f"{m['species_acc_of_found']:7.1%} {m['e2e_f1']:9.3f} ({lo:.3f} to {hi:.3f}) "
              f"{m['oracle_species_acc']:6.1%}")
    print("\nfound = true insects the detector boxed (IoU >= 0.5); species = of those, named right;"
          "\noracle = classifier on the true boxes. 'unseen' is the honest group: its photos were never"
          "\nused to train or tune the classifier. 'train_copy' is inflated: the classifier trained on them.")


def log_row(row: dict) -> None:
    path = RUNS / "experiments.csv"
    exists = path.exists()
    fields = list(row)
    if exists:
        with path.open(newline="") as f:
            old = list(csv.DictReader(f))
        fields = list(dict.fromkeys([*(old[0].keys() if old else []), *row]))
    else:
        old = []
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in old + [row]:
            w.writerow(r)


# ------------------------------------------------------------------ main
def run_on_photos(args, det, clf, ydev):
    """--image mode: draw boxes and names on your own photos."""
    from PIL import Image
    out_dir = RUNS / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    for path in map(Path, args.image):
        img = Image.open(path).convert("RGB")
        r = det.predict(img, imgsz=args.imgsz, conf=args.conf, device=ydev, verbose=False)[0]
        boxes, conf = r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()
        probs = clf([crop(img, b, args.margin, args.crop == "square") for b in boxes])
        print(f"\n{path.name}: {len(boxes)} insect(s)")
        items = []
        for b, c, p in zip(boxes, conf, probs):
            order = np.argsort(-p)[:3]
            guesses = ", ".join(f"{clf.names[i]} {p[i]:.0%}" for i in order)
            flag = "  [low confidence: unknown insect?]" if p[order[0]] < clf.threshold else ""
            print(f"  box {b.round().astype(int).tolist()} (detector {c:.2f}): {guesses}{flag}")
            items.append({"box": b, "colour": BLUE, "text": f"{short(clf.names[order[0]])} {p[order[0]]:.0%}"})
        dest = out_dir / f"{path.stem}_cascade.jpg"
        draw(img, items).save(dest, quality=92)
        print(f"  saved {dest}")


def main():
    ap = argparse.ArgumentParser(description="YOLO finds the insects, the classifier names them")
    ap.add_argument("--detector", default="", help="YOLO weights (default: newest runs/detect/*/weights/best.pt)")
    ap.add_argument("--classifiers", nargs="*", default=[], help="classifier run folders; several = averaged")
    ap.add_argument("--image", nargs="*", default=[], help="your own photos (no scoring)")
    ap.add_argument("--split", default="test", choices=["test", "val"], help="detection split to score")
    ap.add_argument("--limit", type=int, default=0, help="score only this many photos (random, fixed seed)")
    ap.add_argument("--conf", type=float, default=0.25, help="detector confidence needed to keep a box")
    ap.add_argument("--iou", type=float, default=0.5, help="overlap needed to count an insect as found")
    ap.add_argument("--margin", type=float, default=0.15, help="extra border around each box, as a share of its size")
    ap.add_argument("--crop", default="square", choices=["square", "box"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16, help="photos per detector batch")
    ap.add_argument("--save_images", type=int, default=12, help="drawn examples to save from the 'unseen' group")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("Ultralytics is not installed. Run: pip install ultralytics")
    from PIL import Image

    weights = Path(args.detector) if args.detector else default_detector()
    ydev = yolo_device(args.device)
    det = YOLO(str(weights))
    clf = Classifier(args.classifiers, args.device)
    print(f"Detector: {weights}\nClassifier: {', '.join(r.run_dir.name for r in clf.runs)}")
    if args.image:
        run_on_photos(args, det, clf, ydev)
        return

    img_dir = data_dir("ip102_yolo", "images", args.split)
    images = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if not images:
        sys.exit(f"No photos in {img_dir}. Run: python scripts/voc_to_yolo.py")
    # Shuffled with a fixed seed, so --limit and the drawn examples cover many species
    # (the files are sorted by species). The scores do not depend on the order.
    images = [images[i] for i in np.random.default_rng(0).permutation(len(images))]
    if args.limit:
        images = images[: args.limit]
    ann = annotations_dir()
    groups = copy_groups(images, data_dir("ip102_yolo") / f"{args.split}_copies.csv")

    det_name = next((s for s in weights.parent.parent.name.split("_") if s.startswith("yolo")), "yolo")
    parts = [datetime.now().strftime("%m%d-%H%M"), det_name, clf.label]
    if args.limit:
        parts.append(f"{args.limit}img")
    run_dir = RUNS / "_".join(parts)
    (run_dir / "examples").mkdir(parents=True, exist_ok=True)

    recs, rows, saved = [], [], 0
    square = args.crop == "square"
    t0 = time.perf_counter()
    for start in range(0, len(images), args.batch):
        chunk = images[start:start + args.batch]
        pils = [Image.open(p).convert("RGB") for p in chunk]
        results = det.predict(pils, imgsz=args.imgsz, conf=args.conf, device=ydev, verbose=False)
        per_img, crops = [], []
        for p, img, r in zip(chunk, pils, results):
            W, H = img.size
            truth = np.array([(max(0, a), max(0, b), min(W, c), min(H, d), k)
                              for a, b, c, d, k in read_truth(ann / f"{p.stem}.xml")], dtype=float).reshape(-1, 5)
            boxes, conf = r.boxes.xyxy.cpu().numpy().reshape(-1, 4), r.boxes.conf.cpu().numpy()
            first = len(crops)
            crops += [crop(img, b, args.margin, square) for b in boxes]
            crops += [crop(img, t, args.margin, square) for t in truth]
            per_img.append((p, img, truth, boxes, conf, first))
        probs = clf(crops)

        for p, img, truth, boxes, conf, first in per_img:
            n_pred = len(boxes)
            pp, tp = probs[first:first + n_pred], probs[first + n_pred:first + n_pred + len(truth)]
            to_truth, iou = match(boxes, conf, truth[:, :4], args.iou)
            split, copy_name = groups.get(p.name, (None, None))
            group = GROUP_OF_SPLIT[split]
            right = right5 = 0
            truth_hit = {int(t): b for b, t in enumerate(to_truth) if t >= 0}
            items = []
            for b in range(n_pred):
                pred = int(pp[b].argmax())
                t = int(to_truth[b])
                ok = t >= 0 and pred == int(truth[t, 4])
                right += ok
                right5 += t >= 0 and int(truth[t, 4]) in np.argsort(-pp[b])[:5]
                colour = GREEN if ok else (ORANGE if t >= 0 else RED)
                items.append({"box": boxes[b], "colour": colour,
                              "text": f"{short(clf.names[pred])} {pp[b, pred]:.0%}"})
                if t < 0:  # a box with no true insect under it
                    rows.append({"image": p.name, "group": group, "kind": "extra box",
                                 "box": [round(float(v)) for v in boxes[b]], "detector_conf": round(float(conf[b]), 3),
                                 "true_class": "", "found": "", "iou": "", "cascade_pred": clf.names[pred],
                                 "cascade_prob": round(float(pp[b, pred]), 3), "cascade_right": 0,
                                 "oracle_pred": "", "oracle_right": ""})
            oracle = 0
            for t in range(len(truth)):
                k = int(truth[t, 4])
                o = int(tp[t].argmax())
                oracle += o == k
                b = truth_hit.get(t)
                cp = int(pp[b].argmax()) if b is not None else None
                rows.append({"image": p.name, "group": group, "kind": "true insect",
                             "box": [round(float(v)) for v in truth[t, :4]],
                             "detector_conf": round(float(conf[b]), 3) if b is not None else "",
                             "true_class": clf.names[k], "found": int(b is not None),
                             "iou": round(float(iou[b]), 3) if b is not None else "",
                             "cascade_pred": clf.names[cp] if cp is not None else "",
                             "cascade_prob": round(float(pp[b, cp]), 3) if b is not None else "",
                             "cascade_right": int(cp == k), "oracle_pred": clf.names[o], "oracle_right": int(o == k)})
            recs.append({"group": group, "truth": len(truth), "pred": n_pred, "found": len(truth_hit),
                         "right": right, "right5": right5, "oracle": oracle})
            if group == "unseen" and saved < args.save_images and len(truth):
                true_names = ", ".join(short(clf.names[int(k)]) for k in sorted(set(truth[:, 4].astype(int))))
                pic = draw(img, items, truth)
                pic.save(run_dir / "examples" / f"{p.stem}_true-{true_names.replace('/', '-')[:40]}.jpg", quality=90)
                saved += 1

        done = min(start + args.batch, len(images))
        if done % (args.batch * 25) == 0 or done == len(images):
            rate = done / (time.perf_counter() - t0)
            print(f"  {done:,}/{len(images):,} photos, {rate:.1f}/s, about {(len(images) - done) / rate / 60:.1f} min left")

    minutes = (time.perf_counter() - t0) / 60
    metrics = {g: summarize([r for r in recs if g == "all" or r["group"] == g]) for g in GROUPS}
    metrics = {g: m for g, m in metrics.items() if m}
    out = {"run_name": run_dir.name, "detector": str(weights),
           "classifiers": [r.run_dir.name for r in clf.runs], "split": args.split,
           "settings": {k: getattr(args, k) for k in ("conf", "iou", "margin", "crop", "imgsz", "limit")},
           "groups": {g: GROUP_TEXT[g] for g in metrics}, "metrics": metrics, "minutes": round(minutes, 1)}
    (run_dir / "metrics.json").write_text(json.dumps(out, indent=2))
    with (run_dir / "insects.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["image"])
        w.writeheader()
        w.writerows(rows)
    print_table(metrics)
    main_group = "unseen" if "unseen" in metrics else "all"
    m = metrics[main_group]
    log_row({"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"), "run_name": run_dir.name,
             "detector": weights.parent.parent.name, "classifiers": ";".join(out["classifiers"]),
             "split": args.split, "photos": len(images), "group": main_group,
             **{k: m[k] for k in ("found_recall", "species_acc_of_found", "e2e_recall", "e2e_precision",
                                  "e2e_f1", "oracle_species_acc")},
             "e2e_f1_all_photos": metrics["all"]["e2e_f1"], "conf": args.conf, "margin": args.margin,
             "crop": args.crop, "minutes": round(minutes, 1), "notes": args.notes})
    print(f"\nSaved {run_dir} ({minutes:.1f} min): metrics.json, insects.csv, {saved} drawn examples")
    print("Colours in examples: green = right species, orange = found but wrong species, "
          "red = box with no insect, white = true boxes")


if __name__ == "__main__":
    main()
