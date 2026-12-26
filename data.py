"""Download and load the image datasets.

CIFAR-10   = known        (the model was trained on these 10 classes)
CIFAR-100  = hard unknown (similar photos, different classes)
SVHN       = easy unknown (house numbers)

Run: python data.py
"""
import os

import certifi
import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# Use up-to-date security certificates, or the CIFAR download can fail.
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

DATA_DIR = "data"
SEED = 0
SVHN_SIZE = 10_000

# Average and spread of CIFAR-10 colours (same values as OpenOOD).
# We use these for unknown images too, because the model can't tell them apart yet.
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)

# Three strengths each, from weak to strong.
# Blur was 0.5, 1.0, 1.5 in the trial run. That jumped from almost no effect
# to very strong, so the full run uses closer steps.
CORRUPTIONS = {
    "blur": [0.5, 0.75, 1.0],  # width of the blur, in pixels
    "dark": [0.6, 0.4, 0.2],  # brightness is multiplied by this
}


class Darken:
    def __init__(self, factor):
        self.factor = factor

    def __call__(self, image):
        return image * self.factor


def make_transform(corruption=None, strength=0):
    """strength is 1, 2 or 3. Without a corruption, the image stays clean."""
    steps = [transforms.ToTensor()]  # pixels 0-255 become 0-1
    # Damage the image first, then normalise, like a bad photo from a real camera.
    if corruption == "blur":
        steps.append(transforms.GaussianBlur(9, sigma=CORRUPTIONS["blur"][strength - 1]))
    elif corruption == "dark":
        steps.append(Darken(CORRUPTIONS["dark"][strength - 1]))
    steps.append(transforms.Normalize(MEAN, STD))  # same scaling as in training
    return transforms.Compose(steps)


def get_dataset(name, download=False, corruption=None, strength=0):
    to_input = make_transform(corruption, strength)
    if name == "cifar10_train":
        # Used only to compare against in the KNN score, not for training.
        return datasets.CIFAR10(DATA_DIR, train=True, transform=to_input, download=download)
    if name == "cifar10_test":
        return datasets.CIFAR10(DATA_DIR, train=False, transform=to_input, download=download)
    if name == "cifar100_test":
        return datasets.CIFAR100(DATA_DIR, train=False, transform=to_input, download=download)
    if name == "svhn_test":
        full = datasets.SVHN(f"{DATA_DIR}/svhn", split="test", transform=to_input, download=download)
        # Fixed seed = the same 10,000 images every time.
        chosen = np.random.default_rng(SEED).choice(len(full), SVHN_SIZE, replace=False)
        return Subset(full, np.sort(chosen).tolist())
    raise ValueError(f"unknown dataset: {name}")


def get_loader(dataset, batch_size=128):
    # Keep the order fixed, so saved results match the images.
    return DataLoader(dataset, batch_size=batch_size, shuffle=False,
                      num_workers=2, pin_memory=True)


if __name__ == "__main__":
    for name in ("cifar10_train", "cifar10_test", "cifar100_test", "svhn_test"):
        dataset = get_dataset(name, download=True)
        image, label = dataset[0]
        print(f"{name:14s} {len(dataset):6d} images, {tuple(image.shape)}, {image.dtype}")
