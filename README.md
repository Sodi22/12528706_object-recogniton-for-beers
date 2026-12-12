# Beer Packaging Recognition

 194.077 Applied Deep Learning 2026W, TU Wien – Péter Sorosánszki, matriculation number 12528706

Image classification of beer packaging into four classes: **beer bottle**, **beer can**, **beer glass** and **not beer**.
The project type is *bring your own data*: the dataset (own phone videos and photos) is the main contribution,
an ImageNet-pretrained ResNet-50 is the baseline model.

The original project proposal (Assignment 1) is kept unchanged in [docs/assignment1_proposal.md](docs/assignment1_proposal.md).
Section 1 lists where the implementation differs from it.

---

## 1. Overview

- **Classes:** `beer_bottle`, `beer_can`, `beer_glass`, `not_beer`.
  `not_beer` contains look-alikes: cans, milk cartons, bottles, water, similar coloured drinks in glasses, other objects.
- **Hardest case:** a glass of beer vs. a glass of another amber drink, and a beer glass vs. a beer bottle (both: amber liquid behind glass).
- **Model:** ResNet-50 pretrained on ImageNet [4], [5], with a new 4-class output layer (transfer learning).
- **Main metric:** macro F1 on the test split. **Second metric:** beer vs. not beer accuracy (the three beer classes merged).
- **Why look-alikes:** the `not_beer` images are chosen to look like the beer classes (cans,
  similar coloured drinks), so the model cannot simply learn "a can or a bottle means beer".
- **Related work:** [1] and [2] review deep learning for object recognition, [3] classifies beer bottles by brand label
  with transfer learning, which is the closest to this project.

### Plan (Assignment 1) vs. implementation

| Planned | Implemented |
|---|---|
| About 1200 images, about 300 per class. | 1090 images extracted, 826 after filtering (`beer_glass`: 135). More glass recordings raised the macro F1 from 0.78 to 0.95. |
| A frame every 0.5 s from 30–60 s videos. | As planned (the step comes from each video's fps). Many videos are shorter. |
| Split by **recording session or scene**. | Split by **recording** (one video or one photo). Videos filmed a few minutes apart can still show the same scene in train and test (see Limitations). |
| Metadata file (session, brand, background) and a separate datasheet. | Not done. The dataset is described in sections 2–3 of this README. |
| Baseline vs. stronger augmentation and label smoothing. | As planned, each trained with 4 seeds. |
| Accuracy, per-class metrics, confusion matrix, beer vs. not beer accuracy, error analysis. | Macro F1 (main metric), beer vs. not beer accuracy, confusion matrix and error analysis. |

## 2. Dataset

All images come from my own phone recordings (60 fps or 30 fps videos and photos) and a **few** from photos sent by friends,
used with their permission, they were sorted by hand into one folder per class.

| Class | Videos | Photos | Images after extraction | Images after filtering |
|---|---|---|---|---|
| beer_bottle | 4 | 23 | 193 | 176 |
| beer_can | 17 | 128 | 373 | 287 |
| beer_glass | 6 | 32 | 202 | 135 |
| not_beer | 14 | 84 | 322 | 228 |
| **Total** | **41** | **267** | **1090** | **826** |

The raw videos and images are not in Git (size and privacy).
**Download:** the processed dataset (826 images) with its split is published as a GitHub release:
[beer_dataset.zip](https://github.com/Sodi22/12528706_object-recogniton-for-beers/releases/download/v1.0-dataset/beer_dataset.zip)
([release v1.0-dataset](https://github.com/Sodi22/12528706_object-recogniton-for-beers/releases/tag/v1.0-dataset)).
File names are neutral (no recording dates) and the images contain no metadata (`scripts/export_dataset.py`).

## 3. Data pipeline

```
beer_raw/<class>/*.mp4, *.jpg
   │  scripts/extract_frames.py   About 2 frames per second (step from each video's fps), name keeps the video name.
   │                              Photos are copied as photo_<name>.jpg.
   ▼
data/images/<class>/              VID_..._frame0000.jpg, photo_....jpg
   │  scripts/preprocess_images.py
   ▼
data/processed/<class>/           Shorter side 512 px. Too dark/bright, near-duplicate and hand-excluded images removed.
   │  scripts/split_dataset.py
   ▼
data/splits.csv                   train / val / test, about 70 / 15 / 15, per recording
```

**Filtering** (`scripts/preprocess_images.py`):

- **Resize** so the shorter side is 512 px. This keeps the aspect ratio, leaves room for random crops and makes loading much faster than 4K images.
- **Too dark / too bright** (mean grey value < 10 or > 245): 0 images removed. A dark pub photo (mean 18) is a valid image, so the threshold is low on purpose.
- **Near duplicates**: images are compared as 32×32 greyscale images within one video (photos: within one class), a mean pixel difference below 8 counts as a duplicate. 263 images removed, among them 43 pairs of byte-identical photos (downloaded twice).
  The threshold was chosen by looking at image pairs: below 8 they were almost identical, around 10 already a new view.
- **Excluded by hand** (`excluded_images.txt`): 1 frame that shows only a hand and a watch.
- **Tried and dropped:** a sharpness filter (variance of the Laplacian). It flagged 266 of 860 images, almost all of them usable:
  plain walls and transparent glasses have few edges, so the score measured the background, not blur.

**Split per recording** (`scripts/split_dataset.py`): one recording is one video (all its frames) or one photo.
A recording is never split across train/val/test, because frames of one video are almost identical (data leakage).
Videos and photos are split separately, so every split contains both (otherwise the small photos fill val/test and all videos end up in train).
The split is reproducible (seed 42). Current split, images (recordings):

| Class | train | val | test |
|---|---|---|---|
| beer_bottle | 111 (17) | 33 (4) | 32 (4) |
| beer_can | 203 (75) | 42 (15) | 42 (18) |
| beer_glass | 100 (19) | 21 (4) | 14 (6) |
| not_beer | 164 (48) | 31 (11) | 33 (14) |

## 4. Model and training

- ResNet-50 with ImageNet weights (`IMAGENET1K_V2`), last layer replaced by `Linear(2048, 4)`, the whole network is fine-tuned.
- Images are normalised with the ImageNet mean and standard deviation [5], [11].
- Loss: cross-entropy. Optimizer: AdamW [10], learning rate 1e-4, weight decay 1e-4. ReduceLROnPlateau on the validation loss.
- Batch size 32. 32-bit floating point (fp32), because 16-bit mixed precision gave NaN values on the GTX 1660 Ti.
- At most 30 epochs. The checkpoint with the best validation macro F1 is kept and used for testing.
- Early stopping: training stops when the validation macro F1 has not improved for 7 epochs (patience 7).

Two experiments, identical except for augmentation and label smoothing:

| | Baseline | Improved |
|---|---|---|
| Augmentation | RandomResizedCrop (scale 0.6–1.0) [7] + horizontal flip [6] | baseline + ColorJitter [6] + RandomRotation(15°) + RandomErasing(p=0.25) [9] |

Own choices: crop scale 0.6–1.0 instead of 0.08–1.0 (smaller crops often cut the object out),
very small hue change (0.02, the beer colour is an important cue), rotation only ±15° (a phone held at an angle).

## 5. Error metric and target

| Metric | Target | Why |
|---|---|---|
| Macro F1 (test split) | **≥ 0.85** | the classes are not balance, macro F1 gives every class the same weight, so the small `beer_glass` class counts as much as `beer_can` |
| Beer vs. not beer accuracy (test split) | **≥ 0.95** | the simplest use case: is it beer at all? |

## 6. Results

Final dataset (826 images), each experiment trained 4 times with different seeds (12345, 1, 2, 3),
the split is the same, only weight initialisation, batch order and augmentation change. Mean ± standard deviation:

| | Best val macro F1 | **Test macro F1** (target ≥ 0.85) | **Test beer accuracy** (target ≥ 0.95) |
|---|---|---|---|
| Baseline | 0.990 ± 0.007 | **0.913 ± 0.056** | 0.942 ± 0.029 |
| Improved | 0.962 ± 0.031 | **0.922 ± 0.019** | **0.959 ± 0.012** |

Single runs (test macro F1 / test beer accuracy):

| Seed | Baseline | Improved |
|---|---|---|
| 12345 | 0.952 / 0.959 | 0.914 / 0.959 |
| 1 | 0.932 / 0.942 | 0.947 / 0.967 |
| 2 | 0.830 / 0.901 | 0.902 / 0.942 |
| 3 | 0.937 / 0.967 | 0.926 / 0.967 |

**Achieved:** the macro F1 target (≥ 0.85) is reached on average by both experiments.
The beer vs. not beer target (≥ 0.95) is reached on average only by the improved experiment (0.959),
the baseline reaches it in 2 of 4 runs.
The two experiments are not clearly different in mean F1, but the improved one is much more stable
(standard deviation 0.019 instead of 0.056) and one baseline run (seed 2) dropped to 0.830.

### More data mattered most

The first training used an earlier version of the dataset (648 images, only 49 training images of `beer_glass` from 2 videos).
All rows use seed 12345.

| Dataset | Experiment | Test macro F1 | Test beer accuracy | beer_glass correct (test) |
|---|---|---|---|---|
| first (648 images) | baseline | 0.781 | 1.000 | 1 of 8 |
| first (648 images) | improved | 0.783 | 1.000 | 1 of 8 |
| final (826 images) | baseline | **0.952** | 0.959 | **13 of 14** |
| final (826 images) | improved | 0.914 | 0.959 | 10 of 14 |

With the first dataset the model called almost every beer glass a beer bottle.
Recording more beer glasses (and more `not_beer` videos) raised the macro F1 from 0.78 to 0.95.

### Confusion matrix (baseline, seed 12345, final dataset, test split)

| true ↓ / predicted → | bottle | can | glass | not_beer |
|---|---|---|---|---|
| beer_bottle | 32 | 0 | 0 | 0 |
| beer_can | 0 | 42 | 0 | 0 |
| beer_glass | 1 | 0 | 13 | 0 |
| not_beer | 0 | 5 | 0 | 28 |

### Findings

1. **Data was the bottleneck, not the model.** More and more varied glass recordings fixed the weakest class.
2. **Augmentation mainly makes training more stable.** On the first dataset the improved setting raised the best validation F1 from 0.76 to 0.84.
   On the final dataset the mean test F1 is about the same (0.922 vs. 0.913), but the spread over seeds is three times smaller.
   A single run can be misleading: with seed 12345 alone the baseline looked clearly better (0.952 vs. 0.914).
3. **The validation split is too easy to choose models with.** The best validation F1 is about 0.99 in almost every run, while the test F1 varies from 0.83 to 0.95.
   The validation split is small (127 images) and the checkpoint (after every epoch) is chosen on it, so its score is optimistic.
4. **Overfitting:** the training F1 reaches 1.0 after 3–4 epochs while the validation F1 stays lower. Early stopping keeps the best epoch.
5. **Remaining errors:** 5 of 33 `not_beer` test images are predicted as `beer_can` (soda and energy drink cans have the same shape).
   Because of this the beer vs. not beer accuracy is close to the target.
6. **Limitations:** small validation and test splits (14 glass images in test: one image changes the glass recall by 7 %),
   all recordings from one person and few places, and the val F1 changes by several points from epoch to epoch.
   The split is per recording, not per recording session: videos filmed a few minutes apart (same object, table and light)
   can end up in train and test, so the test score may be somewhat optimistic. Grouping recordings by session would fix this.

## 7. Time spent

| Task (work breakdown, Assignment 1) | Planned (h) | Actual (h) |
|---|---|---|
| Planning, project proposal | 4 | 4 |
| Dataset collection and preparation (recording, sorting, extraction, filtering, split) | 20 | 19 |
| Network design and implementation (data module, model, configs, tests, CI) | 5 | 6 |
| Training, fine-tuning and evaluation | 8 | 7 |
| Application (Assignment 3) | 5 | TBD |
| Report (Assignment 3) | 7 | TBD |
| Presentation (Assignment 3) | 4 | TBD |

## 8. How to run

**Environment:** Python 3.10 (conda), NVIDIA GPU optional. Tested on Windows 11 with a GTX 1660 Ti.

```bash
conda create -n beer python=3.10 -y
conda activate beer
# PyTorch with CUDA (or without --index-url for CPU only), see https://pytorch.org/get-started/locally/
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

**Data, option 1: use the published dataset** (no raw videos needed). Download and unzip
[beer_dataset.zip](https://github.com/Sodi22/12528706_object-recogniton-for-beers/releases/download/v1.0-dataset/beer_dataset.zip),
then point the data config to it:

```bash
python src/train.py experiment=beer_baseline logger=csv data.data_dir=<unzipped>/beer_dataset data.splits_csv=<unzipped>/beer_dataset/splits.csv
```

**Data, option 2: build it from raw recordings** (run from the project folder):

```bash
python scripts/extract_frames.py --raw_folder <folder with one subfolder of videos and photos per class>
python scripts/preprocess_images.py   # deletes the old images in data/processed first
python scripts/split_dataset.py
```

**Training and evaluation** (the test split is evaluated with the best checkpoint at the end):

```bash
python src/train.py experiment=beer_baseline logger=csv
python src/train.py experiment=beer_improved logger=csv
```

**Tests** (25 tests on small generated data, no real images needed, they also run in GitHub Actions on Ubuntu and Windows):

```bash
python -m pytest
```

## 9. Project structure

```
configs/
  data/beer.yaml                   data module settings
  model/resnet50.yaml              model, optimizer, scheduler
  experiment/beer_baseline.yaml    experiment 1
  experiment/beer_improved.yaml    experiment 2
scripts/
  extract_frames.py                videos → frames, photos → photo_<name>.jpg
  preprocess_images.py             resize, filters, near duplicates
  split_dataset.py                 split per recording → data/splits.csv
  export_dataset.py                shareable copy: neutral file names, no metadata
src/
  data/beer_datamodule.py          transforms, dataset, LightningDataModule
  models/beer_module.py            ResNet-50 LightningModule, metrics
  train.py, eval.py                from the template
tests/                             tests for scripts, data module and model (incl. one CPU training epoch)
excluded_images.txt                images excluded by hand
docs/                              project proposal and references
```

## 10. References

[1]–[3] are the references of the Assignment 1 proposal, [4]–[11] were added for the implementation.

1. Z.-Q. Zhao, P. Zheng, S.-T. Xu, and X. Wu, "Object detection with deep learning: A review," *IEEE Trans. Neural Netw. Learn. Syst.*, vol. 30, no. 11, pp. 3212–3232, Nov. 2019, doi: 10.1109/TNNLS.2018.2876865.
2. P. Tsirtsakis, G. Zacharis, G. S. Maraslidis, and G. F. Fragulis, "Deep learning for object recognition: A comprehensive review of models and algorithms," *Int. J. Cogn. Comput. Eng.*, vol. 6, pp. 298–312, 2025, doi: 10.1016/j.ijcce.2025.01.004.
3. P. Hohlfeld, T. Ostermeier, and D. Brandl, "Classification of beer bottles using object detection and transfer learning," arXiv:2201.03791 [cs.CV], Jan. 2022. [Online]. Available: https://arxiv.org/abs/2201.03791
4. K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770–778.
5. J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, "ImageNet: A large-scale hierarchical image database," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2009, pp. 248–255.
6. A. Krizhevsky, I. Sutskever, and G. E. Hinton, "ImageNet classification with deep convolutional neural networks," in *Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2012, pp. 1097–1105.
7. C. Szegedy et al., "Going deeper with convolutions," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2015, pp. 1–9.
8. C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna, "Rethinking the Inception architecture for computer vision," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 2818–2826.
9. Z. Zhong, L. Zheng, G. Kang, S. Li, and Y. Yang, "Random erasing data augmentation," in *Proc. AAAI Conf. Artif. Intell.*, vol. 34, no. 7, 2020, pp. 13001–13008.
10. I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2019.
11. TorchVision maintainers and contributors, "TorchVision: PyTorch's computer vision library," 2016. [Online]. Available: https://github.com/pytorch/vision

## Acknowledgement

The project structure (PyTorch Lightning + Hydra configs, training script, test and CI setup) is based on the
[Lightning-Hydra-Template](https://github.com/ashleve/lightning-hydra-template).
