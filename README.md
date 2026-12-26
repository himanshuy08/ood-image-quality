# Can an image classifier say "I don't know"?

**Or does it confuse poor image quality with unknown objects?**

An image classifier always gives an answer, even for an object it has never seen.
A common fix is to compute a "how familiar is this image?" score and reject images
that score too low. This project asks what happens when a familiar object is simply
**blurred or dark**. Does the classifier wrongly reject it as unknown?

> **This is an evaluation study, not a new method.** All three scores are existing,
> published methods. The models are pretrained, nothing is trained here, and all
> images are small (32x32 pixels).

## Short answer

**Strong blur and darkness do make the classifier confuse familiar objects with unknown
ones, and none of the three scores avoids it.** At the strongest blur, all three can
barely separate blurred familiar images from CIFAR-100 images: AUROC is 45% to 50%,
where 50% is guessing. Mild blur and mild darkness have little effect.

![Example mistakes](results/full/mistakes.png)

*Top two rows: the model names the object correctly, but the score rejects it as unknown.
Bottom two rows: truly unknown images that the score accepts. Picked at random, not by hand.*

### At a glance

| | |
|---|---|
| **Task** | Out-of-distribution detection under poor image quality |
| **Model** | 3 pretrained ResNet-18 checkpoints from OpenOOD, no training |
| **Scores tested** | MSP, Energy, KNN |
| **Data** | CIFAR-10 (known), CIFAR-100 and SVHN (unknown), 32x32 pixels |
| **Hardware** | GTX 1650 Ti, 4 GB |

**Contents:** [Results](#results) · [Data](#data) · [Method](#method) ·
[How to read the numbers](#how-to-read-the-numbers) · [Setup](#setup) ·
[Limits](#limits-of-this-study) · [Credits](#credits)

## Results

All numbers are percentages: mean ± standard deviation over the 3 models. They use
9,000 known images and 10,000 images from each unknown set.

**Accuracy check.** The models score 95.17%, 94.67% and 95.24% on all 10,000 clean
CIFAR-10 test images.

### A. Clean known images vs unknown images

| Score | CIFAR-100 AUROC | CIFAR-100 FPR | SVHN AUROC | SVHN FPR |
|---|---|---|---|---|
| MSP | 87.2 ± 0.5 | 59.7 ± 4.3 | 91.4 ± 1.5 | 52.8 ± 4.4 |
| Energy | 86.4 ± 0.8 | 55.0 ± 5.3 | 92.1 ± 1.8 | 42.1 ± 6.9 |
| KNN | 89.7 ± 0.2 | 53.6 ± 2.2 | 93.1 ± 1.2 | 49.0 ± 7.4 |

FPR is measured at the threshold that accepts 95% of the held-out known images. Even
with clean images, about half of the unknown images are accepted.

### B. How often are known images wrongly flagged as unknown?

| Images | Accuracy | MSP | Energy | KNN |
|---|---|---|---|---|
| Clean | 95.1 ± 0.4 | 5.3 ± 0.8 | 4.2 ± 1.0 | 4.6 ± 0.6 |
| Blur 0.5 | 93.5 ± 0.4 | 6.8 ± 0.8 | 5.2 ± 1.3 | 5.9 ± 0.4 |
| Blur 0.75 | 70.2 ± 2.4 | 24.6 ± 3.6 | 25.7 ± 6.6 | 25.1 ± 3.3 |
| Blur 1.0 | 35.3 ± 4.9 | 44.4 ± 5.6 | 52.0 ± 11.4 | 46.0 ± 7.4 |
| Brightness 0.6 | 93.7 ± 0.5 | 6.6 ± 0.9 | 5.3 ± 1.1 | 6.1 ± 0.4 |
| Brightness 0.4 | 89.2 ± 0.7 | 10.3 ± 1.3 | 9.2 ± 2.3 | 9.9 ± 0.6 |
| Brightness 0.2 | 50.7 ± 2.8 | 21.5 ± 5.5 | 25.6 ± 11.6 | 22.7 ± 2.7 |

Some of these flags are sensible, because the model is often wrong on badly damaged
images. The clear mistakes are images it **classifies correctly** but still rejects:

| Images | MSP | Energy | KNN |
|---|---|---|---|
| Clean | 3.0 ± 0.7 | 2.5 ± 0.7 | 2.6 ± 0.4 |
| Blur 0.5 | 3.8 ± 0.7 | 3.1 ± 0.9 | 3.4 ± 0.3 |
| Blur 0.75 | 14.4 ± 2.7 | 15.9 ± 4.7 | 15.5 ± 2.0 |
| Blur 1.0 | 30.7 ± 5.9 | 37.5 ± 10.6 | 32.9 ± 5.9 |
| Brightness 0.6 | 3.7 ± 0.8 | 3.2 ± 0.9 | 3.4 ± 0.3 |
| Brightness 0.4 | 5.7 ± 1.0 | 5.4 ± 1.7 | 5.6 ± 0.4 |
| Brightness 0.2 | 16.6 ± 2.7 | 18.0 ± 6.8 | 17.3 ± 1.3 |

![False-flag rate vs corruption strength](results/full/false_flags.png)

### C. How far does AUROC fall when the known images are damaged?

| Known images | CIFAR-100: MSP | Energy | KNN | SVHN: MSP | Energy | KNN |
|---|---|---|---|---|---|---|
| Clean | 87.2 | 86.4 | 89.7 | 91.4 | 92.1 | 93.1 |
| Blur 0.5 | 85.4 | 85.3 | 87.9 | 89.8 | 91.1 | 91.6 |
| Blur 0.75 | 64.3 | 65.1 | 66.9 | 70.6 | 73.8 | 72.1 |
| Blur 1.0 | 46.5 | 45.4 | 49.7 | 53.0 | 54.7 | 54.2 |
| Brightness 0.6 | 85.4 | 85.2 | 87.8 | 89.9 | 91.1 | 91.5 |
| Brightness 0.4 | 80.6 | 80.9 | 82.8 | 85.6 | 87.4 | 87.2 |
| Brightness 0.2 | 65.6 | 64.4 | 67.3 | 72.1 | 72.9 | 73.0 |

Standard deviations, and the result of each model, are in `results/full/results.csv`.

### Score histograms (first model)

![Score histograms](results/full/histograms.png)

Top: clean known images and unknown images overlap only partly. Bottom: blur and darkness
push known images down into the range where unknown images sit.

### What this does and does not show

- The scores measure "does this look like the training images?". A blurred cat and an
  unknown animal both look unusual, so a low score cannot say which one it is.
- KNN has the best average AUROC on clean images, but it falls just as far as the others.
- With only 3 models, small differences between the scores should not be trusted.

## Data

| Dataset | Role | Images used |
|---|---|---|
| CIFAR-10 test | Known: the 10 classes the model learned | 10,000 |
| CIFAR-100 test | Hard unknown: similar photos, different classes | 10,000 |
| SVHN test | Easy unknown: house numbers | 10,000 (random, fixed seed) |
| CIFAR-10 train | Reference images for the KNN score only | 50,000 |

## Model

ResNet-18 for 32x32 images, trained on CIFAR-10 with cross-entropy loss. The
checkpoints come from [OpenOOD](https://github.com/Jingkang50/OpenOOD). There are
3 separate training runs, so results are reported as mean and standard deviation.

## The three scores

For every score, **higher means more "known"**.

| Score | Idea | Formula |
|---|---|---|
| MSP | How confident is the top answer? | largest softmax probability |
| Energy | How strong are all the class scores together? | `logsumexp(logits)` |
| KNN | Is the image close to the training images? | minus the distance to the 50th nearest training feature |

KNN uses the 512 numbers just before the final layer, scaled to length 1.

## Method

1. **Check the models.** Accuracy on clean CIFAR-10 should be about 94% or more.
   If it is not, the setup is wrong and later results would mean nothing.
2. **Set the thresholds.** 1,000 clean CIFAR-10 test images are set aside. Each
   threshold is chosen so that 95% of them are accepted. Unknown and corrupted
   images are never used for this, because that would be cheating.
3. **Report on the other 9,000** CIFAR-10 test images.
4. **Damage the images** before normalising them, like a bad photo from a real camera.
   Blur is a Gaussian blur of 0.5, 0.75 or 1.0 pixels. Darkness multiplies the
   brightness by 0.6, 0.4 or 0.2.

**One change after the trial run.** The trial used 500 images per set and blurs of 0.5,
1.0 and 1.5. Accuracy jumped from 94% to 34% between the first two, so we chose closer
steps for the full run. All three scores see the same images, so this favours none of
them. The original trial results are in `results/trial_500`.

| Experiment | Compares | Question |
|---|---|---|
| A | Clean known vs unknown | Do the scores work in the normal case? |
| B | Clean known vs blurred or darkened known (3 strengths) | How many known images are wrongly rejected? |
| C | Blurred or darkened known vs clean unknown | How far does AUROC fall? |

Experiment B also looks only at images the model **still classifies correctly**.
Rejecting one of those is a clear mistake: the model knew the answer, but the score
threw it away.

## How to read the numbers

- **Accuracy:** percentage of known images given the right class. Higher is better.
- **AUROC:** the chance that a random known image scores higher than a random unknown
  one. 100% is perfect and 50% is guessing.
- **FPR at 95% TPR:** when 95% of known images are accepted, the percentage of unknown
  images that also get in. Lower is better.
- **False-flag rate:** percentage of known images wrongly called unknown. On clean
  images it should be about 5%, because of how the threshold is set.

## Setup

Tested with Python 3.10 on Windows, on a GTX 1650 Ti with 4 GB of memory. An NVIDIA
GPU is needed.

```
git clone https://github.com/himanshuy08/ood-image-quality.git
cd ood-image-quality
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126
python model.py       # download the 3 models (375 MB)
python data.py        # download the images (about 400 MB)
python test_scores.py              # check that the scores point the right way
python evaluate.py --images 500    # quick trial (replaces results/trial_500)
python evaluate.py                 # full run
```

After the downloads, the full run takes about 15 minutes on this GPU.

If the model download fails, get it by hand from
[Google Drive](https://drive.google.com/file/d/1byGeYxM_PlLjT72wZsMQvP6popJeWBgt/view),
save it as `checkpoints/cifar10_res18_v1.5.zip`, and run `python model.py` again.

Model outputs are saved in `cache/`, so each model runs only once per dataset.

## Files

| File | Purpose |
|---|---|
| `data.py` | Download and load the images |
| `model.py` | Download and run the models, and save their outputs |
| `scores.py` | The three scores |
| `evaluate.py` | Accuracy check, experiments, CSV and charts |
| `test_scores.py` | Quick tests, including the AUROC direction |
| `requirements.txt` | Python packages |

## Limits of this study

- It uses one model type and 32x32 images. Results may differ for large photos.
- Three training runs give only a rough idea of the variation.
- Only blur and darkness are tested, and the 3 strengths are our own choice.
- Some CIFAR-100 classes are close to CIFAR-10 ones (for example, pickup truck and
  truck), so "unknown" is not always clear-cut.

## Credits

The model code is adapted from OpenOOD (MIT License, Copyright (c) 2021 Jingkang Yang,
see `LICENSE-OpenOOD.txt`),
which also provides the checkpoints and normalisation values.

- **OpenOOD:** Yang et al., *OpenOOD: Benchmarking Generalized Out-of-Distribution
  Detection*, NeurIPS 2022 Datasets and Benchmarks.
- **OpenOOD v1.5:** Zhang et al., *OpenOOD v1.5: Enhanced Benchmark for
  Out-of-Distribution Detection*, 2023.
- **MSP:** Hendrycks and Gimpel, *A Baseline for Detecting Misclassified and
  Out-of-Distribution Examples in Neural Networks*, ICLR 2017.
- **Energy:** Liu et al., *Energy-based Out-of-distribution Detection*, NeurIPS 2020.
- **KNN:** Sun et al., *Out-of-Distribution Detection with Deep Nearest Neighbors*,
  ICML 2022.
- **ResNet:** He et al., *Deep Residual Learning for Image Recognition*, CVPR 2016.
- **CIFAR-10 and CIFAR-100:** Krizhevsky, *Learning Multiple Layers of Features from
  Tiny Images*, 2009.
- **SVHN:** Netzer et al., *Reading Digits in Natural Images with Unsupervised Feature
  Learning*, NIPS Workshop 2011.
