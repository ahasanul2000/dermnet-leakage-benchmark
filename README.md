# DermHiera: a leakage-free benchmark on DermNet (23 classes)

Code, configurations and raw results of a leakage-free benchmark of deep networks for 23-class skin disease classification on DermNet, including the DermHiera model, a near-duplicate leakage study and an explanation (XAI) analysis.

## Main results (test folds, 5-fold group-aware CV; Swin-T and DermHiera repeated 3x)

| Model | Runs | Macro-F1 | Accuracy | Balanced acc. | Macro AUC | Top-5 acc. |
|---|---|---|---|---|---|---|
| DermHiera + CAM zoom | 15 | 0.715 ± 0.007 | 0.741 | 0.713 | 0.969 | 0.929 |
| Swin-T | 15 | 0.713 ± 0.007 | 0.739 | 0.711 | 0.969 | 0.929 |
| DermHiera | 15 | 0.713 ± 0.009 | 0.739 | 0.710 | 0.969 | 0.929 |
| ViT-B/16 | 5 | 0.701 ± 0.010 | 0.726 | 0.697 | 0.964 | 0.916 |
| ConvNeXt-T | 5 | 0.694 ± 0.009 | 0.722 | 0.691 | 0.966 | 0.921 |
| ResNet-50 | 5 | 0.686 ± 0.008 | 0.714 | 0.685 | 0.963 | 0.921 |
| DenseNet-121 | 5 | 0.674 ± 0.007 | 0.706 | 0.672 | 0.961 | 0.919 |
| MobileNetV3-L | 5 | 0.666 ± 0.007 | 0.694 | 0.664 | 0.959 | 0.909 |
| Xception | 5 | 0.663 ± 0.008 | 0.696 | 0.660 | 0.955 | 0.908 |
| EfficientNet-B3 | 5 | 0.653 ± 0.008 | 0.682 | 0.650 | 0.953 | 0.902 |
| Inception-v3 | 5 | 0.634 ± 0.013 | 0.666 | 0.629 | 0.950 | 0.898 |
| VGG-19 | 5 | 0.604 ± 0.014 | 0.635 | 0.600 | 0.937 | 0.881 |

DermHiera does **not** beat Swin-T (Nadeau-Bengio corrected t-test p = 0.67 for the zoom variant, p = 0.93 without zoom).
Near-duplicates across the official Kaggle split raise accuracy on the affected test images by about 8-9 points,
but overall accuracy by only 1-2 points (see `results/leak/`).

## Layout

| Path | Contents |
|---|---|
| `src/dermhiera.py` | Single-file experiment runner: data cleaning and grouped folds (`prepare`), near-duplicate re-check (`dedup`), training/evaluation of all models (`jobs`), XAI evaluation (`xai`) |
| `configs/*.json` | Every Kaggle run that was executed (tuning, development rounds, CV, leakage study, shortcut audit, XAI) |
| `tools/launch.py` | Builds a Kaggle script kernel from `src/dermhiera.py` + one config and pushes it |
| `tools/watch.sh` | Waits for kernels and downloads their outputs to `results/<name>/` |
| `tools/stats.py` | Paired statistics: Nadeau-Bengio corrected t-test, McNemar, class-stratified bootstrap, Holm |
| `results/<run>/` | Per run: `result_<tag>.json` (metrics, history, confusion matrix), `oof_<tag>.csv` (per-image class probabilities), `folds.csv`, `audit.json`, kernel log |
| `results/stats_*.md` | Statistical comparisons between models |
| `docs/dev_log.md` | Every DermHiera configuration tried during development (about 65), so the number of attempts can be reported |

Not in git: model weights (`*.pt`, about 1.9 GB), the 256-px image cache, generated kernel folders, and any file that contains DermNet images.

## Data

* **DermNet** (Kaggle, shubhamgoel27, 19,559 images, 23 classes; CC BY-NC-ND 4.0; images from dermnet.com): https://www.kaggle.com/datasets/shubhamgoel27/dermnet
* **Companion** with picture ids for byte-identical and near-identical copies (R. Das Gupta, 2026; CC BY-NC 4.0): https://www.kaggle.com/datasets/rajandasguptaml/dermnet-copies-shared-pictures-and-grouped-folds

No images are redistributed here. `results/*/folds.csv` lists, per file, the picture/group id and the fold used.

## Reproducing

Everything ran on Kaggle (2 x Tesla T4 per kernel) in the default Kaggle Python 3.13 image of December 2026, with the PyTorch and timm versions it shipped (the exact versions were not logged).

```bash
pip install kaggle            # and put your own API token in ~/.kaggle/
# 1. clean data, build grouped folds, cache images (CPU kernel)
python tools/launch.py configs/data.json --push
# 2. any experiment, e.g. the final 3x5 CV of DermHiera + zoom
python tools/launch.py configs/cv_zoom_a.json --push
python tools/launch.py configs/cv_zoom_b.json --push
tools/watch.sh cv-zoom-a cv-zoom-b
# 3. statistics
python tools/stats.py results/cv-base-a results/cv-base-b results/cv-final-a results/cv-final-b \
       results/cv-zoom-a results/cv-zoom-b --ref dhzoom --out results/stats_dhzoom.md
```

`tools/launch.py` has the Kaggle user name and the data kernel name at the top; change them to your own.
Seeds: data split 42; training seed 42 + 1000 x repeat + fold.

## Use of AI tools

The code and the experiments were produced with an AI coding assistant (Claude, Anthropic)
working under the authors' direction; the authors are responsible for checking every result and claim.
