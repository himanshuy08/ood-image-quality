"""Three existing scores. For all of them, HIGHER means more "known".

MSP     Hendrycks and Gimpel, 2017
Energy  Liu et al., 2020
KNN     Sun et al., 2022
"""
import torch
import torch.nn.functional as F

K = 50  # KNN uses the 50th nearest training image


def msp_score(logits):
    """How confident is the top answer?"""
    # double() keeps more digits, so very confident images do not all tie at 1.0.
    return logits.double().softmax(dim=1).max(dim=1).values


def energy_score(logits):
    """How strong are all the class scores together?"""
    return logits.double().logsumexp(dim=1)


def knn_score(features, train_features, chunk=1000):
    """Minus the distance to the 50th nearest training image."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_features = F.normalize(train_features.to(device), dim=1)
    scores = []
    # A few images at a time, to save GPU memory.
    for part in F.normalize(features, dim=1).split(chunk):
        similarity = part.to(device) @ train_features.T
        kth = similarity.topk(K, dim=1).values[:, -1]
        # For length-1 features: distance squared = 2 - 2 x similarity.
        scores.append(-(2 - 2 * kth).clamp(min=0).sqrt().cpu())
    return torch.cat(scores)


def all_scores(output, train_features):
    return {
        "MSP": msp_score(output["logits"]).numpy(),
        "Energy": energy_score(output["logits"]).numpy(),
        "KNN": knn_score(output["features"], train_features).numpy(),
    }
