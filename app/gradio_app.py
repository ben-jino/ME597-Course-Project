"""Interactive demo with two tabs.

Classify one insect: pick a validation/test image or upload a photo, see the top-5
predictions, the true label, and a Grad-CAM heatmap of where the network looked.
Detect insects: YOLO finds every insect in a full photo and the classifier (by default
the 3-model ensemble) names each one, the same pipeline as scripts/cascade.py.

    python app/gradio_app.py                       # best run in runs/experiments.csv
    python app/gradio_app.py --run runs/<name>     # a specific run for the Classify tab
    python app/gradio_app.py --device cpu          # leave the GPU free while a run trains
    python app/gradio_app.py --det_classifiers runs/<A> runs/<B>   # classifiers for the Detect tab
Then open the address it prints (http://127.0.0.1:7860) in a browser.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src  # noqa: E402,F401
import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from src.dataset_index import (BAD_FILES_LIST, CROP_NAMES, class_to_crop,  # noqa: E402
                               load_split_index, read_exclude_list)
from src.predict import explain, load_run, predict  # noqa: E402

# The final classifier: average of these three runs (falls back to the Classify tab's run)
ENSEMBLE_RUNS = ["1203-2201_convnext_tiny_full_weighted_loss",
                 "1203-0249_efficientnet_b0_full_weighted_loss",
                 "1203-1237_efficientnet_b0_full_weighted_loss_strong"]


class Detector:
    """YOLO insect detector + classifier, reusing the helpers in scripts/cascade.py."""

    def __init__(self, classifier_runs: list[str], device: str):
        sys.path.insert(0, str(ROOT / "scripts"))
        import cascade as cz  # noqa: E402  (scripts/cascade.py)
        from ultralytics import YOLO
        self.cz = cz
        weights = cz.default_detector()
        self.model = YOLO(str(weights))
        self.ydev = cz.yolo_device(device)
        self.clf = cz.Classifier(classifier_runs, device)
        self.label = (f"Detector `{weights.parent.parent.name}` + classifier "
                      f"{', '.join('`' + r.run_dir.name + '`' for r in self.clf.runs)}")
        # Test photos whose classification copy is in the classification TEST split:
        # neither model has seen them, so they make an honest demo.
        img_dir = cz.data_dir("ip102_yolo", "images", "test")
        copies = cz.data_dir("ip102_yolo") / "test_copies.csv"
        if copies.exists():
            with copies.open(newline="") as f:
                self.pool = [img_dir / r["detection_image"] for r in csv.DictReader(f)
                             if r["cls_split"] == "test"]
        else:
            self.pool = sorted(img_dir.glob("*.jpg"))
        try:
            self.ann = cz.annotations_dir()
        except SystemExit:
            self.ann = None

    def truth(self, path: Path, img: Image.Image) -> np.ndarray:
        if self.ann is None or not (self.ann / f"{path.stem}.xml").exists():
            return np.zeros((0, 5))
        W, H = img.size
        rows = [(max(0, a), max(0, b), min(W, c), min(H, d), k)
                for a, b, c, d, k in self.cz.read_truth(self.ann / f"{path.stem}.xml")]
        return np.array(rows, dtype=float).reshape(-1, 5)

    def run(self, img: Image.Image, conf: float, truth: np.ndarray | None = None):
        cz, clf = self.cz, self.clf
        img = img.convert("RGB")
        r = self.model.predict(img, imgsz=640, conf=conf, device=self.ydev, verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy().reshape(-1, 4)
        bconf = r.boxes.conf.cpu().numpy()
        probs = clf([cz.crop(img, b, 0.15, True) for b in boxes])
        has_truth = truth is not None and len(truth) > 0
        to_truth = cz.match(boxes, bconf, truth[:, :4], 0.5)[0] if has_truth else -np.ones(len(boxes), int)
        items, rows, right = [], [], 0
        for i, (b, c, p) in enumerate(zip(boxes, bconf, probs)):
            k = int(p.argmax())
            t = int(to_truth[i])
            if has_truth:
                ok = t >= 0 and k == int(truth[t, 4])
                right += ok
                colour = cz.GREEN if ok else (cz.ORANGE if t >= 0 else cz.RED)
            else:
                colour = cz.BLUE
            items.append({"box": b, "colour": colour, "text": f"{i + 1}. {cz.short(clf.names[k])} {p[k]:.0%}"})
            others = ", ".join(f"{clf.names[j]} {p[j]:.0%}" for j in np.argsort(-p)[1:3])
            rows.append([i + 1, clf.names[k], f"{p[k]:.0%}", f"{c:.2f}", others,
                         "unknown?" if p[k] < clf.threshold else ""])
        drawn = cz.draw(img, items, truth if has_truth else None)
        lines = [f"**{len(boxes)} insect(s) found** (detector confidence at least {conf:.2f})"]
        if has_truth:
            names = sorted({clf.names[int(k)] for k in truth[:, 4]})
            found = int((to_truth >= 0).sum())
            lines.append(f"True insects: {len(truth)} ({', '.join(names)}). "
                         f"Found {found} of {len(truth)}, named correctly {right}.")
            lines.append("Box colours: green = right species, orange = found but wrong species, "
                         "red = box with no insect, white = true boxes")
        return drawn, rows, "\n\n".join(lines)


def build_app(run_dir=None, split="val", device="auto", det_classifiers=None):
    run = load_run(run_dir, device=device)
    idx = load_split_index(run.cfg.data_root, exclude=read_exclude_list(BAD_FILES_LIST))
    samples = idx.samples[split]
    names = run.class_names
    crops = class_to_crop()
    class_choices = ["Any class"] + [f"{i + 1}. {n}" for i, n in enumerate(names)]

    def analyse(img: Image.Image, true_label: int | None):
        top, _ = predict(run, img, topk=5)
        label_dict = {f"{n} ({CROP_NAMES[crops[i]]})": p for i, n, p in top}
        best_i, best_name, best_p = top[0]
        lines = [f"Prediction: **{best_name}** ({best_p:.1%})"]
        if best_p < run.unknown_threshold:
            lines.append(f"Low confidence (below {run.unknown_threshold:.2f}): "
                         "flagged as a possible **unknown insect**")
        if true_label is not None:
            ok = "correct" if best_i == true_label else "wrong"
            lines.append(f"True label: **{names[true_label]}** ({ok})")
        return label_dict, explain(run, img), "\n\n".join(lines)

    def pick(class_choice: str):
        pool = samples
        if class_choice != "Any class":
            c = int(class_choice.split(".")[0]) - 1
            pool = [s for s in samples if s[1] == c]
        path, y = random.choice(pool)
        img = Image.open(path).convert("RGB")
        label_dict, cam, text = analyse(img, y)
        return img, label_dict, cam, text + f"\n\nFile: `{path.name}`"

    def upload(img):
        if img is None:
            return None, None, "Upload an image first."
        return analyse(img.convert("RGB"), None)

    # Detect tab: the 3-model ensemble if its runs are here, else the Classify tab's run
    if not det_classifiers:
        ens = [ROOT / "runs" / r for r in ENSEMBLE_RUNS]
        have = all(any((p / f).exists() for f in ("best.pth", "best_fp16.pth")) for p in ens)
        det_classifiers = [str(p) for p in ens] if have else [str(run.run_dir)]
    detector, det_error = None, ""
    try:
        detector = Detector(det_classifiers, device)
    except (ImportError, SystemExit, FileNotFoundError) as e:
        det_error = f"Detection is unavailable here: {e}"

    with gr.Blocks(title="IP102 insect pests: classify and detect") as demo:
        gr.Markdown("## IP102 insect pests: classify and detect")
        with gr.Tab("Classify one insect"):
            gr.Markdown(f"Model: `{run.cfg.model}` from `{run.run_dir.name}` | "
                        f"images from the **{split}** split")
            with gr.Row():
                with gr.Column():
                    class_dd = gr.Dropdown(class_choices, value="Any class", label="Class to draw from")
                    pick_btn = gr.Button("Random image from the dataset", variant="primary")
                    image = gr.Image(type="pil", label="Image (or drop your own photo here)")
                    upload_btn = gr.Button("Classify this image")
                with gr.Column():
                    info = gr.Markdown()
                    labels = gr.Label(num_top_classes=5, label="Top 5 predictions")
                    cam = gr.Image(type="pil", label="Grad-CAM: where the network looked")
            pick_btn.click(pick, inputs=class_dd, outputs=[image, labels, cam, info])
            upload_btn.click(upload, inputs=image, outputs=[labels, cam, info])

        with gr.Tab("Detect insects in a photo"):
            if detector is None:
                gr.Markdown(det_error)
            else:
                gr.Markdown(detector.label)
                with gr.Row():
                    with gr.Column():
                        det_pick = gr.Button("Random test photo neither model has seen", variant="primary")
                        det_image = gr.Image(type="pil", label="Photo (or drop your own here)")
                        det_conf = gr.Slider(0.05, 0.9, value=0.25, step=0.05,
                                             label="Detector confidence needed to keep a box")
                        det_btn = gr.Button("Find and name the insects")
                    with gr.Column():
                        det_info = gr.Markdown()
                        det_out = gr.Image(type="pil", label="Detections")
                        det_table = gr.Dataframe(
                            headers=["#", "Species", "Confidence", "Detector score", "Next guesses", "Flag"],
                            interactive=False, label="Each insect")

                def det_random(conf):
                    path = random.choice(detector.pool)
                    img = Image.open(path).convert("RGB")
                    drawn, rows, text = detector.run(img, conf, detector.truth(path, img))
                    return img, drawn, rows, text + f"\n\nFile: `{path.name}`"

                def det_upload(img, conf):
                    if img is None:
                        return None, [], "Upload a photo first."
                    return detector.run(img, conf)

                det_pick.click(det_random, inputs=det_conf, outputs=[det_image, det_out, det_table, det_info])
                det_btn.click(det_upload, inputs=[det_image, det_conf], outputs=[det_out, det_table, det_info])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="run folder; default = best in runs/experiments.csv")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--share", action="store_true", help="public link, e.g. for a teammate")
    ap.add_argument("--device", default="auto", help="cpu leaves the GPU free while a run trains")
    ap.add_argument("--det_classifiers", nargs="*", default=None,
                    help="classifier runs for the Detect tab (default: the 3-model ensemble)")
    args = ap.parse_args()
    build_app(args.run, args.split, args.device, args.det_classifiers).launch(share=args.share)
