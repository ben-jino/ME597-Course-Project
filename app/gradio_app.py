"""Interactive demo: pick a validation/test image or upload a photo, see the top-5
predictions, the true label, and a Grad-CAM heatmap of where the network looked.

    python app/gradio_app.py                       # best run in runs/experiments.csv
    python app/gradio_app.py --run runs/<name>     # a specific run
    python app/gradio_app.py --device cpu          # leave the GPU free while a run trains
Then open the address it prints (http://127.0.0.1:7860) in a browser.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src  # noqa: E402,F401
import gradio as gr  # noqa: E402
from PIL import Image  # noqa: E402

from src.dataset_index import (BAD_FILES_LIST, CROP_NAMES, class_to_crop,  # noqa: E402
                               load_split_index, read_exclude_list)
from src.predict import explain, load_run, predict  # noqa: E402


def build_app(run_dir=None, split="val", device="auto"):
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
        return analyse(img, None)

    with gr.Blocks(title="IP102 insect pest classifier") as demo:
        gr.Markdown(f"## IP102 insect pest classifier\nModel: `{run.cfg.model}` from "
                    f"`{run.run_dir.name}` | images from the **{split}** split")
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
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="run folder; default = best in runs/experiments.csv")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--share", action="store_true", help="public link, e.g. for a teammate")
    ap.add_argument("--device", default="auto", help="cpu leaves the GPU free while a run trains")
    args = ap.parse_args()
    build_app(args.run, args.split, args.device).launch(share=args.share)
