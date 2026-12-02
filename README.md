# ME597-Course-Project

Insect pest classification on the [IP102 dataset](https://github.com/xpwu95/IP102) (102 classes, 75,222 images),
as the insect ID stage of a drone-based invasive species monitoring pipeline. ME 597, University of Waterloo, Fall 2026.
Team: Mridul Thakur, Benjamin Ngo, Yuming He.

The same code runs on **Mac** (Apple GPU), **Windows or Linux** (NVIDIA GPU), or any CPU. It picks the device itself.

## Folder layout

```
ME597-Course-Project/
├── notebooks/
│   ├── 01_explore_data.ipynb        dataset figures (no PyTorch needed)
│   └── 02_train_and_validate.ipynb  settings → data → network → training → validation metrics → interactive explorer
├── src/
│   ├── config.py         every training setting, with defaults (one place to look)
│   ├── dataset_index.py  finds the data, reads the official train/val/test split, class names, crops
│   ├── data.py           PyTorch dataset, augmentation, loaders, class weights
│   ├── models.py         pretrained timm backbones + a small CNN trained from scratch
│   ├── train.py          training loop, validation, checkpoints, experiment log, test evaluation
│   ├── metrics.py        top-1/top-5, macro F1, per-class and per-crop results, plots
│   ├── explain.py        Grad-CAM heatmaps
│   ├── predict.py        load a trained run and predict single images
│   └── explorer.py       notebook widget for browsing predictions
├── scripts/
│   ├── check_data.py     verify the download, count images, find unreadable files
│   ├── resize_images.py  optional smaller copy of the data (faster loading)
│   └── benchmark.py      how fast this computer trains
├── app/gradio_app.py     web demo: pick or upload an image, see top-5 + Grad-CAM
├── resources/classes.txt the 102 class names (from the IP102 repo)
├── data/                 put IP102 here (git-ignored, see data/README.md)
└── runs/                 one folder per training run + experiments.csv (weights are git-ignored)
```

## 1. Set up Python (once per computer)

Use Python 3.10 to 3.12. Run these from the project folder.

**Mac (Terminal)**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Windows (Command Prompt)**
```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
```
If the computer has an NVIDIA GPU, first install PyTorch with CUDA using the command from
<https://pytorch.org/get-started/locally/> (Stable, Windows, Pip, Python, the newest CUDA listed). Then:
```bat
pip install -r requirements.txt
```
No NVIDIA GPU (or an old one): skip the PyTorch step. Everything runs on CPU, which is fine for checks,
the notebooks and the demo, but too slow for full training.

In VS Code or Jupyter, pick `.venv` as the notebook kernel.

## 2. Get the data

See [`data/README.md`](data/README.md). In short: download `Classification/ip102_v1.1.tar` (3 GB) from the
IP102 Google Drive into the project's `data/` folder and extract it there. If you downloaded the whole Drive
folder into `Data/`, from the project folder run (Mac Terminal or Windows Command Prompt):
```bash
tar -xf Data/Classification/ip102_v1.1.tar -C Data
```
This creates `Data/ip102_v1.1/` with `images/` and the three split files. Extracting takes a few minutes.

Then check it:
```bash
python scripts/check_data.py
```
It prints image counts per split (expect 45,095 / 7,508 / 22,619), the class imbalance, and lists any
unreadable images in `data/bad_files.txt` so training skips them. Add `--full` to open every image.

## 3. Check speed (optional, 2 minutes)

```bash
python scripts/benchmark.py                        # efficientnet_b0
python scripts/benchmark.py --model convnext_tiny --with_data
```
Prints images per second and minutes per epoch. If image loading is the bottleneck, run
`python scripts/resize_images.py` once and train with `--data_root data/ip102_256`.

## 4. Train and validate

**Notebook:** open `notebooks/02_train_and_validate.ipynb`. Run it top to bottom with `SMOKE_TEST = True`
first (5% of the data, 2 epochs, a few minutes), then set it to `False`.

**Terminal** (same code; good for long runs):
```bash
python -m src.train --subset_fraction 0.05 --epochs 2 --notes "smoke test"
python -m src.train --model efficientnet_b0 --epochs 15 --notes "baseline"
python -m src.train --model efficientnet_b0 --finetune staged --notes "staged fine-tuning"
python -m src.train --model convnext_tiny --epochs 20 --batch_size 32 --notes "final model"
```
Every option in `src/config.py` works as a flag (`--lr 1e-4`, `--imbalance balanced_sampler`, ...).

Each run creates `runs/<run_name>/` with `config.json`, `history.csv`, `best.pth` (best validation macro F1),
`val_predictions.npz` and `metrics.json`, and adds a row to `runs/experiments.csv`.

## 5. Explore predictions

- In the notebook, section 6: a widget to browse validation images (all, correct, wrong, low confidence,
  or one class) with the top-5 predictions and a Grad-CAM heatmap.
- Web demo, which also accepts your own photos:
  ```bash
  python app/gradio_app.py                  # uses the run with the best validation macro F1
  python app/gradio_app.py --run runs/<run_name>
  ```
  then open <http://127.0.0.1:7860>.

## 6. Test set (final models only)

Choose everything (model, settings, epoch, threshold) on the validation set. Then, once per final model,
set `RUN_TEST = True` in notebook section 8, or run:
```bash
python -c "from src.train import evaluate_split; print(evaluate_split('runs/<run_name>', 'test'))"
```

## Long runs and stopped runs

- Start long runs from the macOS **Terminal app** (or Windows Command Prompt), not the terminal inside
  VS Code: closing or reopening a VS Code window ends whatever runs in its terminal.
- On a Mac, `caffeinate -i` in front of the command stops idle sleep. Keep the lid open: closing it
  still sleeps the Mac and pauses training.
- After every epoch the run saves `runs/<run_name>/last.pth`. If a run stops, continue it with
  ```bash
  python -m src.train --resume runs/<run_name>
  ```
  It reuses the run's own settings and folder and carries on from the last finished epoch. Runs started
  before this option existed continue from `best.pth` instead (the optimizer's running averages restart).

## Troubleshooting

- **Out of memory:** lower `--batch_size` to 32 or 16.
- **Data loader errors in Jupyter on Windows:** set `num_workers=0` in the Config cell (slower but always works).
- **An operation is not supported on MPS:** importing `src` before `torch` (the notebooks do this) lets
  PyTorch fall back to the CPU for that one operation.
- **Pretrained weights download** from Hugging Face on first use of each model, so the first run needs internet.

## Credits

IP102: Wu et al., "IP102: A Large-Scale Benchmark Dataset for Insect Pest Recognition", CVPR 2019. Free for
academic use. Pretrained models from [timm](https://github.com/huggingface/pytorch-image-models).
Parts of this code were written with an AI assistant (Claude); disclosed per the course AI-use policy.
