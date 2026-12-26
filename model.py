"""Download the trained models, load them, and save their outputs.

The ResNet-18 code is adapted from OpenOOD:
https://github.com/Jingkang50/OpenOOD (MIT License, Copyright (c) 2021 Jingkang Yang)

Run: python model.py
"""
import zipfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import get_loader

CHECKPOINT_DIR = Path("checkpoints")
CACHE_DIR = Path("cache")
DRIVE_ID = "1byGeYxM_PlLjT72wZsMQvP6popJeWBgt"   # CIFAR-10 ResNet-18, 3 runs
MANUAL_LINK = f"https://drive.google.com/file/d/{DRIVE_ID}/view"


class BasicBlock(nn.Module):
    """Two convolutions, plus a shortcut that adds the input back."""

    def __init__(self, in_planes, planes, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes))

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet18_32x32(nn.Module):
    """ResNet-18 for small 32x32 images.

    The normal ResNet-18 shrinks the image at the start.
    This one doesn't, because 32x32 is already small.
    """

    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, 64, stride=1)
        self.layer2 = self._make_layer(64, 128, stride=2)
        self.layer3 = self._make_layer(128, 256, stride=2)
        self.layer4 = self._make_layer(256, 512, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    @staticmethod
    def _make_layer(in_planes, planes, stride):
        return nn.Sequential(BasicBlock(in_planes, planes, stride),
                             BasicBlock(planes, planes, 1))

    def forward(self, x):
        """Return 10 class scores (logits) and 512 features per image."""
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        features = self.avgpool(out).flatten(1)
        return self.fc(features), features


def download_checkpoints():
    if find_checkpoints():
        return
    import gdown
    CHECKPOINT_DIR.mkdir(exist_ok=True)
    archive = CHECKPOINT_DIR / "cifar10_res18_v1.5.zip"
    try:
        if not archive.exists():
            gdown.download(id=DRIVE_ID, output=str(archive))
        with zipfile.ZipFile(archive) as z:
            z.extractall(CHECKPOINT_DIR)
    except Exception as error:
        raise SystemExit(
            f"Checkpoint download failed: {error}\n"
            f"Download it by hand from {MANUAL_LINK}\n"
            f"save it as {archive.resolve()} and run this again.")


def find_checkpoints():
    """Find the 3 model files (s0, s1, s2)."""
    return sorted(CHECKPOINT_DIR.rglob("best.ckpt"))


def load_model(path, device="cuda"):
    model = ResNet18_32x32()
    # weights_only=True is safer: it loads numbers only, never code.
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    # eval() = testing mode, not training mode.
    return model.eval().to(device)


@torch.inference_mode()
def run_model(model, dataset, batch_size=128, device="cuda"):
    """Run the model on every image in a dataset."""
    logits, features, labels = [], [], []
    for images, targets in get_loader(dataset, batch_size):
        batch_logits, batch_features = model(images.to(device, non_blocking=True))
        logits.append(batch_logits.cpu())
        features.append(batch_features.cpu())
        labels.append(targets)
    return {"logits": torch.cat(logits), "features": torch.cat(features),
            "labels": torch.cat(labels)}


def cached_run(run_name, checkpoint, dataset_name, dataset):
    """Run the model once and save the result. Next time, just load it."""
    path = CACHE_DIR / f"{run_name}_{dataset_name}.pt"
    if path.exists():
        return torch.load(path, weights_only=True)
    model = load_model(checkpoint)
    batch_size = 128
    while True:
        try:
            result = run_model(model, dataset, batch_size)
            break
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            batch_size //= 2
        # Out of memory: free it and try again with a smaller batch.
        torch.cuda.empty_cache()
        print(f"out of GPU memory, retrying with batch size {batch_size}")
    CACHE_DIR.mkdir(exist_ok=True)
    torch.save(result, path)
    return result


if __name__ == "__main__":
    download_checkpoints()
    for path in find_checkpoints():
        print(path)
