"""Quick tests on made-up numbers. They prove the scores point the right way.

Run: python test_scores.py
"""
import numpy as np
import torch

from evaluate import auroc, find_threshold
from scores import K, energy_score, knn_score, msp_score


def test_auroc_direction():
    known, unknown = np.array([3.0, 4.0, 5.0]), np.array([0.0, 1.0, 2.0])
    assert auroc(known, unknown) == 100  # known scores higher: perfect
    assert auroc(unknown, known) == 0    # wrong way round: worst
    assert auroc(known, known) == 50     # no difference: guessing


def test_confident_images_score_higher():
    confident = torch.tensor([[10.0, 0.0, 0.0]])
    unsure = torch.tensor([[1.0, 1.0, 1.0]])
    assert msp_score(confident) > msp_score(unsure)
    assert energy_score(confident) > energy_score(unsure)


def test_knn_near_images_score_higher():
    torch.manual_seed(0)
    center = torch.zeros(16)
    center[0] = 1
    train = center + 0.1 * torch.randn(200, 16)
    near, far = center + 0.1 * torch.randn(30, 16), -center + 0.1 * torch.randn(30, 16)
    assert knn_score(near, train).min() > knn_score(far, train).max()


def test_knn_matches_slow_version():
    torch.manual_seed(0)
    images, train = torch.randn(25, 16), torch.randn(300, 16)
    a = images / images.norm(dim=1, keepdim=True)
    b = train / train.norm(dim=1, keepdim=True)
    slow = torch.stack([-(b - x).norm(dim=1).sort().values[K - 1] for x in a])
    assert torch.allclose(knn_score(images, train, chunk=7), slow, atol=1e-4)


def test_threshold_accepts_95_percent():
    scores = np.random.default_rng(0).normal(size=1000)
    assert (scores >= find_threshold(scores)).mean() == 0.95


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("passed:", name)
