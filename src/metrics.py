"""Validation and test metrics, plus the plots used in the notebook and report.

NumPy / scikit-learn / matplotlib only, so it works without a GPU.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

from .dataset_index import CROP_NAMES, class_to_crop


# ---------------------------------------------------------------- core numbers
def topk_accuracy(y_true: np.ndarray, probs: np.ndarray, k: int) -> float:
    topk = np.argsort(-probs, axis=1)[:, :k]
    return float(np.mean(np.any(topk == y_true[:, None], axis=1)))


def compute_metrics(y_true, probs, num_classes: int = 102) -> dict:
    """Top-1, top-5, macro F1 (main metric), weighted F1, macro precision and recall."""
    y_true = np.asarray(y_true)
    probs = np.asarray(probs)
    y_pred = probs.argmax(1)
    labels = np.arange(num_classes)
    p, r, _, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels,
                                                 average="macro", zero_division=0)
    return {
        "top1": float(np.mean(y_pred == y_true)),
        "top5": topk_accuracy(y_true, probs, 5),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels, average="weighted",
                                      zero_division=0)),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "n": int(len(y_true)),
    }


def majority_baseline(train_labels, eval_labels, num_classes: int = 102) -> dict:
    """Always predict the most common training class."""
    most_common = int(np.bincount(train_labels, minlength=num_classes).argmax())
    y = np.asarray(eval_labels)
    pred = np.full_like(y, most_common)
    return {"class": most_common,
            "top1": float(np.mean(pred == y)),
            "macro_f1": float(f1_score(y, pred, labels=np.arange(num_classes), average="macro",
                                       zero_division=0))}


def bootstrap_ci(y_true, y_pred, metric: str = "top1", n_boot: int = 1000, seed: int = 0,
                 num_classes: int = 102) -> tuple[float, float]:
    """95% bootstrap interval: resample the evaluated images with replacement."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    labels = np.arange(num_classes)
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        if metric == "top1":
            vals.append(np.mean(y_true[i] == y_pred[i]))
        else:
            vals.append(f1_score(y_true[i], y_pred[i], labels=labels, average="macro",
                                 zero_division=0))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


# ---------------------------------------------------------------- tables
def per_class_table(y_true, y_pred, class_names, num_classes: int = 102) -> pd.DataFrame:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=np.arange(num_classes),
                                                 zero_division=0)
    crops = class_to_crop()
    return pd.DataFrame({
        "class_id": np.arange(1, num_classes + 1),       # numbering as in classes.txt
        "name": class_names,
        "crop": [CROP_NAMES[c] for c in crops],
        "support": s, "precision": p, "recall": r, "f1": f,
    })


def top_confused_pairs(y_true, y_pred, class_names, n: int = 15) -> pd.DataFrame:
    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    np.fill_diagonal(cm, 0)
    flat = np.argsort(-cm, axis=None)[:n]
    rows = []
    crops = class_to_crop()
    for idx in flat:
        t, p = np.unravel_index(idx, cm.shape)
        if cm[t, p] == 0:
            break
        rows.append({"true": class_names[t], "predicted": class_names[p], "count": int(cm[t, p]),
                     "same_crop": crops[t] == crops[p]})
    return pd.DataFrame(rows)


def crop_confusion(y_true, y_pred) -> np.ndarray:
    """8x8 confusion matrix after mapping each class to its crop."""
    m = np.asarray(class_to_crop())
    return confusion_matrix(m[np.asarray(y_true)], m[np.asarray(y_pred)],
                            labels=np.arange(len(CROP_NAMES)))


def unknown_threshold(y_true, probs, keep: float = 0.95) -> float:
    """Confidence cut-off that keeps `keep` of the correct validation predictions.

    Anything below it is flagged as "unknown insect". Chosen on validation data only.
    """
    probs = np.asarray(probs)
    conf = probs.max(1)
    correct = probs.argmax(1) == np.asarray(y_true)
    return float(np.quantile(conf[correct], 1 - keep)) if correct.any() else 0.0


def coverage_curve(y_true, probs, thresholds=None) -> pd.DataFrame:
    """Accuracy on the images kept vs share kept, as the confidence threshold rises."""
    probs = np.asarray(probs)
    y_true = np.asarray(y_true)
    conf = probs.max(1)
    correct = probs.argmax(1) == y_true
    thresholds = np.linspace(0, 0.95, 20) if thresholds is None else thresholds
    rows = []
    for t in thresholds:
        keep = conf >= t
        rows.append({"threshold": float(t), "coverage": float(keep.mean()),
                     "accuracy_kept": float(correct[keep].mean()) if keep.any() else np.nan})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- plots
def plot_history(history: pd.DataFrame, title: str = ""):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(history["epoch"], history["train_loss"], label="train")
    axes[0].plot(history["epoch"], history["val_loss"], label="validation")
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("loss"); axes[0].legend()
    axes[0].set_title("Loss")
    axes[1].plot(history["epoch"], history["train_top1"], label="train top-1")
    axes[1].plot(history["epoch"], history["val_top1"], label="val top-1")
    axes[1].plot(history["epoch"], history["val_macro_f1"], label="val macro F1")
    axes[1].set_xlabel("epoch"); axes[1].set_ylim(0, 1); axes[1].legend()
    axes[1].set_title("Accuracy and macro F1")
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_class_distribution(counts, class_names=None, title="Training images per class"):
    import matplotlib.pyplot as plt
    counts = np.asarray(counts)
    order = np.argsort(-counts)
    crops = np.asarray(class_to_crop())
    fig, ax = plt.subplots(figsize=(12, 3.8))
    cmap = plt.get_cmap("tab10")
    ax.bar(np.arange(len(counts)), counts[order], color=[cmap(c) for c in crops[order]], width=0.9)
    ax.set_yscale("log")
    ax.set_xlabel("class (sorted by count)"); ax.set_ylabel("images (log scale)")
    ax.set_title(title)
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(i)) for i in range(len(CROP_NAMES))]
    ax.legend(handles, CROP_NAMES, ncol=4, fontsize=8)
    fig.tight_layout()
    return fig


def plot_crop_confusion(cm: np.ndarray, normalize: bool = True):
    import matplotlib.pyplot as plt
    m = cm / np.maximum(cm.sum(1, keepdims=True), 1) if normalize else cm
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(m, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(CROP_NAMES)), CROP_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(len(CROP_NAMES)), CROP_NAMES)
    ax.set_xlabel("predicted crop"); ax.set_ylabel("true crop")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, f"{m[i, j]:.2f}" if normalize else int(m[i, j]), ha="center",
                    va="center", fontsize=7, color="white" if m[i, j] > 0.5 * m.max() else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax.set_title("Confusion by crop" + (" (row share)" if normalize else ""))
    fig.tight_layout()
    return fig


def plot_per_class_f1(table: pd.DataFrame, n: int = 10):
    import matplotlib.pyplot as plt
    t = table.sort_values("f1")
    worst, best = t.head(n), t.tail(n)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, part, title in [(axes[0], worst, f"Worst {n} classes"), (axes[1], best, f"Best {n} classes")]:
        ax.barh([f"{r.name[:28]} ({r.support})" for r in part.itertuples()], part["f1"])
        ax.set_xlim(0, 1); ax.set_xlabel("F1 (support in brackets)"); ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_coverage(curve: pd.DataFrame, threshold: float | None = None):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.plot(curve["coverage"], curve["accuracy_kept"], marker="o", ms=3)
    ax.set_xlabel("share of images the model answers"); ax.set_ylabel("accuracy on those images")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3)
    ax.set_title("Confidence vs coverage")
    if threshold is not None:
        ax.annotate(f"unknown threshold = {threshold:.2f}", xy=(0.03, 0.05), xycoords="axes fraction")
    fig.tight_layout()
    return fig
