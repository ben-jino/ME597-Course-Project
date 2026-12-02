"""Notebook widget: browse validation images and see what the network predicted.

    from src.explorer import show_explorer
    show_explorer(run)          # run = src.predict.load_run(...)
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
from PIL import Image

from .dataset_index import CROP_NAMES, class_to_crop
from .predict import LoadedRun, explain, predict


def show_explorer(run: LoadedRun, split: str = "val"):
    import ipywidgets as w
    import matplotlib.pyplot as plt
    from IPython.display import display

    npz = np.load(run.run_dir / f"{split}_predictions.npz", allow_pickle=False)
    labels, probs = npz["labels"], npz["probs"]
    paths = [Path(p) for p in npz["paths"]]
    preds = probs.argmax(1)
    conf = probs.max(1)
    names = run.class_names
    crops = class_to_crop()

    show = w.Dropdown(options=["All", "Correct", "Wrong", "Low confidence (unknown)"],
                      value="Wrong", description="Show")
    cls = w.Dropdown(options=[("Any class", -1)] + [(f"{i + 1}. {n}", i) for i, n in enumerate(names)],
                     value=-1, description="True class")
    slider = w.IntSlider(min=0, max=0, description="Image #", continuous_update=False)
    rand = w.Button(description="Random", icon="random")
    status = w.HTML()
    out = w.Output()

    def filtered():
        keep = np.ones(len(labels), bool)
        if show.value == "Correct":
            keep &= preds == labels
        elif show.value == "Wrong":
            keep &= preds != labels
        elif show.value.startswith("Low"):
            keep &= conf < run.unknown_threshold
        if cls.value >= 0:
            keep &= labels == cls.value
        return np.flatnonzero(keep)

    busy = {"on": False}

    def draw(*_):
        if busy["on"]:  # changing slider.max below can fire the slider callback again
            return
        busy["on"] = True
        try:
            _draw()
        finally:
            busy["on"] = False

    def resolve(p: Path) -> Path:
        if p.exists():
            return p
        from .dataset_index import find_data_root  # run trained on another computer
        root = find_data_root(run.cfg.data_root)
        return root / "images" / p.name

    def _draw():
        idx = filtered()
        slider.max = max(len(idx) - 1, 0)
        out.clear_output(wait=True)
        if len(idx) == 0:
            status.value = "<b>No images match this filter.</b>"
            return
        i = int(idx[min(slider.value, len(idx) - 1)])
        status.value = (f"{len(idx):,} matching images of {len(labels):,} in the {split} set "
                        f"| file <code>{paths[i].name}</code>")
        img = Image.open(resolve(paths[i])).convert("RGB")
        top, _ = predict(run, img, topk=5)
        cam = explain(run, img)
        with out:
            fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1, 1, 1.3]})
            ax[0].imshow(img); ax[0].axis("off")
            ax[0].set_title(f"True: {names[labels[i]]}\n({CROP_NAMES[crops[labels[i]]]})", fontsize=10)
            if cam is not None:
                ax[1].imshow(cam)
            ax[1].axis("off"); ax[1].set_title("Grad-CAM (red = most influence)", fontsize=10)
            bar_names = [n[:30] for _, n, _ in top][::-1]
            bar_p = [p for _, _, p in top][::-1]
            colors = ["tab:green" if c == labels[i] else "tab:gray" for c, _, _ in top][::-1]
            ax[2].barh(bar_names, bar_p, color=colors)
            ax[2].set_xlim(0, 1); ax[2].set_xlabel("probability")
            verdict = "correct" if top[0][0] == labels[i] else "wrong"
            flag = " | below unknown threshold" if top[0][2] < run.unknown_threshold else ""
            ax[2].set_title(f"Top 5 ({verdict}{flag})", fontsize=10)
            fig.tight_layout()
            plt.show()

    def randomize(_):
        if slider.max > 0:
            slider.value = random.randint(0, slider.max)
        else:
            draw()

    def reset(_):
        if slider.value == 0:
            draw()
        else:
            slider.value = 0  # the slider callback redraws

    show.observe(reset, names="value")
    cls.observe(reset, names="value")
    slider.observe(draw, names="value")
    rand.on_click(randomize)
    display(w.VBox([w.HBox([show, cls]), w.HBox([slider, rand]), status, out]))
    draw()
