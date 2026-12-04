"""Score the final classifiers on the test split, once, plus their ensemble.

    python scripts/final_test.py                            # 3 ensemble models + 2 from-scratch baselines
    python scripts/final_test.py --runs runs/<A> runs/<B>   # other runs (ensemble = all of them)

Use this only after every choice has been made on validation. The test score is the honest
number for the report, and it stops being honest once it is used to pick anything.
Runs that already have test_metrics.json are not scored again (--force redoes them).

Writes runs/<run>/test_metrics.json and test_predictions.npz for each run,
runs/ensemble_test_metrics.json, and the summary table runs/final_test.csv.
Time on the Mac: about 2 to 3 min per EfficientNet-B0, 5 min for ConvNeXt-Tiny.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import src  # noqa: E402,F401  (sets the Apple GPU fallback before torch loads)
from src.config import PROJECT_ROOT  # noqa: E402

RUNS = PROJECT_ROOT / "runs"
ENSEMBLE = ["1203-2201_convnext_tiny_full_weighted_loss",
            "1203-0249_efficientnet_b0_full_weighted_loss",
            "1203-1237_efficientnet_b0_full_weighted_loss_strong"]
BASELINES = ["1203-1644_small_cnn_full_weighted_loss",
             "1203-1730_efficientnet_b0_full_weighted_loss_scratch"]


def main():
    ap = argparse.ArgumentParser(description="Final test-set scores, once per model, plus the ensemble")
    ap.add_argument("--runs", nargs="*", default=[], help="run folders (default: the 3 ensemble models + 2 baselines)")
    ap.add_argument("--no_baselines", action="store_true", help="skip the two from-scratch baselines")
    ap.add_argument("--force", action="store_true", help="score again even if test_metrics.json exists")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    import numpy as np

    from src.metrics import bootstrap_ci, compute_metrics
    from src.train import evaluate_split

    if args.runs:
        runs, ensemble = [Path(r) for r in args.runs], [Path(r) for r in args.runs]
    else:
        ensemble = [RUNS / r for r in ENSEMBLE]
        runs = ensemble + ([] if args.no_baselines else [RUNS / r for r in BASELINES])
    missing = [r for r in runs if not (r / "config.json").exists()]
    if missing:
        sys.exit("Not found: " + ", ".join(map(str, missing)))

    print("Test split: 22,619 photos. Only for final models, after all choices were made on validation.\n")
    rows = []
    for run in runs:
        done = run / "test_metrics.json"
        if done.exists() and not args.force:
            m = json.loads(done.read_text())
            print(f"{run.name}: already scored, reading {done.name}")
        else:
            t0 = time.perf_counter()
            m = evaluate_split(run, "test", args.device)
            print(f"{run.name}: scored in {(time.perf_counter() - t0) / 60:.1f} min")
        rows.append({"model": run.name, **{k: m[k] for k in ("top1", "top5", "macro_f1")},
                     "top1_ci95": m.get("top1_ci95"), "macro_f1_ci95": m.get("macro_f1_ci95")})

    if len(ensemble) > 1:
        preds = [np.load(r / "test_predictions.npz") for r in ensemble]
        labels = preds[0]["labels"]
        for p in preds[1:]:
            if not (np.array_equal(p["labels"], labels) and np.array_equal(p["paths"], preds[0]["paths"])):
                sys.exit("The runs' test predictions are not in the same photo order; cannot average them")
        probs = np.mean([p["probs"] for p in preds], axis=0)
        m = compute_metrics(labels, probs)
        pred = probs.argmax(1)
        m["top1_ci95"] = bootstrap_ci(labels, pred, "top1")
        m["macro_f1_ci95"] = bootstrap_ci(labels, pred, "macro_f1", n_boot=300)
        m["members"] = [r.name for r in ensemble]
        (RUNS / "ensemble_test_metrics.json").write_text(json.dumps(m, indent=2))
        rows.insert(0, {"model": f"ensemble of {len(ensemble)} (average)",
                        **{k: m[k] for k in ("top1", "top5", "macro_f1")},
                        "top1_ci95": m["top1_ci95"], "macro_f1_ci95": m["macro_f1_ci95"]})

    with (RUNS / "final_test.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def ci(v):
        return f"({v[0]:.3f} to {v[1]:.3f})" if v else ""

    print(f"\n{'Model':55s} {'top-1':>6s} {'top-5':>6s} {'macro F1':>8s}   95% CI top-1 / macro F1")
    for r in rows:
        print(f"{r['model'][:55]:55s} {r['top1']:6.1%} {r['top5']:6.1%} {r['macro_f1']:8.3f}   "
              f"{ci(r['top1_ci95'])} / {ci(r['macro_f1_ci95'])}")
    print("\nIP102 paper, ResNet-50 on the same test split: 49.4% top-1. Saved runs/final_test.csv")


if __name__ == "__main__":  # needed on macOS and Windows for multi-process data loading
    main()
