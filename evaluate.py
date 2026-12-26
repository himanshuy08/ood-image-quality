"""Run the experiments and save the results.

Trial run: python evaluate.py --images 500
Full run:  python evaluate.py
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import Subset

from data import CORRUPTIONS, MEAN, SEED, STD, get_dataset
from model import cached_run, find_checkpoints
from scores import all_scores

MIN_ACCURACY = 94.0  # stop if a model scores below this
HELD_OUT = 1000      # clean known images used only to set the thresholds
SCORES = ["MSP", "Energy", "KNN"]
UNKNOWN = {"cifar100_test": "CIFAR-100", "svhn_test": "SVHN"}
DAMAGED = [(c, s) for c in CORRUPTIONS for s in (1, 2, 3)]

INK, GREY = "#191919", "#666666"
SCORE_COLORS = {"MSP": "#257de0", "Energy": "#f47230", "KNN": "#00b894"}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
    "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
    "axes.edgecolor": "#c2c2c2", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": "#e7e7e7", "axes.axisbelow": True,
    "savefig.dpi": 150, "savefig.bbox": "tight",
})


# ---------- measurements ----------

def auroc(known, unknown):
    """Chance (%) that a known image scores higher than an unknown one."""
    is_known = np.r_[np.ones(len(known)), np.zeros(len(unknown))]
    return 100 * roc_auc_score(is_known, np.r_[known, unknown])


def find_threshold(scores):
    """The score that 95% of these images reach."""
    return np.sort(scores)[round(0.05 * len(scores))]


def is_correct(output):
    # The class with the highest score is the model's answer.
    return (output["logits"].argmax(dim=1) == output["labels"]).numpy()


# ---------- run the models ----------

def accuracy_check():
    """Test all 3 models on the 10,000 clean CIFAR-10 test images."""
    checkpoints = find_checkpoints()
    if len(checkpoints) != 3:
        raise SystemExit(f"expected 3 checkpoints, found {len(checkpoints)}: run `python model.py`")
    dataset = get_dataset("cifar10_test")
    accuracies = [100 * is_correct(cached_run(f"run{i}", c, "cifar10_test", dataset)).mean()
                  for i, c in enumerate(checkpoints)]
    print("clean CIFAR-10 accuracy:", ", ".join(f"{a:.2f}%" for a in accuracies))
    if min(accuracies) < MIN_ACCURACY:
        raise SystemExit(f"STOP: a run is below {MIN_ACCURACY}%. Debug before going on.")
    return checkpoints


def pick_images(images=None):
    """Split the CIFAR-10 test set: 1,000 to set thresholds, the rest to report on.

    images: use only this many from each set (for the trial run).
    """
    order = np.random.default_rng(SEED).permutation(10_000)
    held_out, report = order[:HELD_OUT], order[HELD_OUT:]
    return held_out, np.sort(report[:images]), np.sort(order[:images])


def run_one_model(i, checkpoint, images=None):
    """Get the outputs of one model on every image set (saved to disk)."""
    _, report, unknown = pick_images(images)
    size = f"_{images}" if images else ""

    def run(name, dataset):
        return cached_run(f"run{i}", checkpoint, name, dataset)

    outputs = {name: run(name, get_dataset(name)) for name in ("cifar10_train", "cifar10_test")}
    for name in UNKNOWN:
        outputs[name] = run(name + size, Subset(get_dataset(name), unknown.tolist()))
    for corruption, strength in DAMAGED:
        dataset = get_dataset("cifar10_test", corruption=corruption, strength=strength)
        # The file name holds the real value, so new strengths never reuse old files.
        value = CORRUPTIONS[corruption][strength - 1]
        outputs[corruption, strength] = run(f"cifar10_{corruption}_{value}{size}",
                                            Subset(dataset, report.tolist()))
    return outputs


def score_one_model(outputs, images=None):
    """Turn outputs into scores, thresholds and right/wrong answers."""
    held_out, report, _ = pick_images(images)
    train_features = outputs["cifar10_train"]["features"]
    clean = all_scores(outputs["cifar10_test"], train_features)
    # Thresholds use clean known images only. Never unknown or damaged ones.
    thresholds = {s: find_threshold(clean[s][held_out]) for s in SCORES}
    scores = {"clean": {s: clean[s][report] for s in SCORES}}
    correct = {"clean": is_correct(outputs["cifar10_test"])[report]}
    for key in DAMAGED:
        scores[key] = all_scores(outputs[key], train_features)
        correct[key] = is_correct(outputs[key])
    for name in UNKNOWN:
        scores[name] = all_scores(outputs[name], train_features)
    return scores, thresholds, correct


# ---------- experiments ----------

def measure(scores, thresholds, correct):
    """All numbers for one model. Key: (experiment, score, corruption, strength, unknown, metric)."""
    out = {}
    for s in SCORES:
        limit = thresholds[s]
        # A: clean known against unknown.
        for name, title in UNKNOWN.items():
            out["A", s, "none", 0, title, "AUROC"] = auroc(scores["clean"][s], scores[name][s])
            out["A", s, "none", 0, title, "FPR at 95% TPR"] = 100 * (scores[name][s] >= limit).mean()
        # B: how often is a known image wrongly called unknown?
        for key in ["clean"] + DAMAGED:
            corruption, strength = ("none", 0) if key == "clean" else key
            flagged = scores[key][s] < limit
            out["B", s, corruption, strength, "", "accuracy"] = 100 * correct[key].mean()
            out["B", s, corruption, strength, "", "flagged"] = 100 * flagged.mean()
            out["B", s, corruption, strength, "", "flagged if correct"] = 100 * flagged[correct[key]].mean()
        # C: damaged known against unknown. How far does AUROC fall?
        for corruption, strength in DAMAGED:
            for name, title in UNKNOWN.items():
                value = auroc(scores[corruption, strength][s], scores[name][s])
                clean = out["A", s, "none", 0, title, "AUROC"]
                out["C", s, corruption, strength, title, "AUROC"] = value
                out["C", s, corruption, strength, title, "AUROC change"] = value - clean
    return out


def save_csv(path, results):
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment", "score", "corruption", "strength", "unknown_set", "metric",
                         "mean", "std", "run0", "run1", "run2"])
        for key, values in results.items():
            numbers = [np.mean(values), np.std(values, ddof=1), *values]
            writer.writerow([*key, *(f"{n:.2f}" for n in numbers)])


def print_tables(results):
    def cell(*key):
        values = results[key]
        return f"{np.mean(values):6.1f} ±{np.std(values, ddof=1):4.1f}"

    print("\nA. Clean known vs unknown")
    print(f"{'':8s}" + "".join(f"{t + ' ' + m:>27s}" for t in UNKNOWN.values() for m in ("AUROC", "FPR@95TPR")))
    for s in SCORES:
        print(f"{s:8s}" + "".join(f"{cell('A', s, 'none', 0, t, m):>27s}"
                                  for t in UNKNOWN.values() for m in ("AUROC", "FPR at 95% TPR")))
    for metric, title in (("flagged", "% wrongly flagged as unknown"),
                          ("flagged if correct", "% flagged, among correctly classified images")):
        print(f"\nB. {title}")
        print(f"{'':10s}{'accuracy':>14s}" + "".join(f"{s:>14s}" for s in SCORES))
        for corruption, strength in [("none", 0)] + DAMAGED:
            print(f"{corruption + ' ' + str(strength):10s}{cell('B', 'MSP', corruption, strength, '', 'accuracy'):>14s}"
                  + "".join(f"{cell('B', s, corruption, strength, '', metric):>14s}" for s in SCORES))
    print("\nC. Damaged known vs clean unknown: AUROC (change from A)")
    print(f"{'':10s}" + "".join(f"{s + ' ' + t:>25s}" for t in UNKNOWN.values() for s in SCORES))
    for corruption, strength in DAMAGED:
        print(f"{corruption + ' ' + str(strength):10s}" + "".join(
            f"{cell('C', s, corruption, strength, t, 'AUROC'):>16s} "
            f"({np.mean(results['C', s, corruption, strength, t, 'AUROC change']):+5.1f})"
            for t in UNKNOWN.values() for s in SCORES))


# ---------- pictures ----------

def plot_flags(folder, results):
    """False-flag rate against corruption strength."""
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), sharex="col", sharey=True)
    rows = [("flagged", "All images"), ("flagged if correct", "Correctly classified only")]
    names = {"blur": "Blur (width in pixels)", "dark": "Darkness (brightness kept)"}
    for r, (metric, row_title) in enumerate(rows):
        for ax, corruption in zip(axes[r], CORRUPTIONS):
            for j, s in enumerate(SCORES):
                keys = [("B", s, "none", 0, "", metric)] + [("B", s, corruption, k, "", metric) for k in (1, 2, 3)]
                # Move the lines slightly apart, so none hides another.
                ax.errorbar(np.arange(4) + 0.05 * (j - 1), [np.mean(results[k]) for k in keys],
                            yerr=[np.std(results[k], ddof=1) for k in keys], label=s, color=SCORE_COLORS[s],
                            linewidth=2, marker="o", markersize=8, markeredgecolor="white", capsize=3)
            ax.axhline(5, color=GREY, linewidth=1.5, linestyle=(0, (6, 4)), zorder=1,
                       label="target on clean images, 5%")
            ax.set_ylim(bottom=0)
            ax.set_xticks(range(4), ["clean"] + CORRUPTIONS[corruption])
            ax.set_title(f"{row_title}: {corruption}", loc="left", fontsize=11)
            if r == 1:
                ax.set_xlabel(names[corruption])
        axes[r, 0].set_ylabel("Wrongly flagged as unknown (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncols=4, loc="lower left", bbox_to_anchor=(0.06, 0.99))
    fig.tight_layout()
    fig.savefig(folder / "false_flags.png")
    plt.close(fig)


def plot_histograms(folder, scores, thresholds):
    """Score histograms for one model."""
    rows = [
        {"clean": ("known, clean", "#257de0"), "cifar100_test": ("unknown, CIFAR-100", "#f47230"),
         "svhn_test": ("unknown, SVHN", "#00b894")},
        {"clean": ("known, clean", "#257de0"), ("blur", 3): ("known, strongest blur", "#f2a600"),
         ("dark", 3): ("known, darkest", "#ec4647")},
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for axes_row, groups in zip(axes, rows):
        for ax, s in zip(axes_row, SCORES):
            everything = np.concatenate([scores[key][s] for row in rows for key in row])
            bins = np.linspace(everything.min(), everything.max(), 41)
            for key, (label, color) in groups.items():
                values = scores[key][s]
                share = np.full(len(values), 100 / len(values))
                ax.hist(values, bins, weights=share, histtype="stepfilled", color=color, alpha=0.1)
                ax.hist(values, bins, weights=share, histtype="step", color=color, linewidth=2, label=label)
            ax.axvline(thresholds[s], color=GREY, linewidth=1.5, linestyle=(0, (6, 4)), label="threshold")
            ax.set_yscale("log")
            ax.set_title(s, loc="left")
            ax.set_xlabel("Score (higher = more known)")
        axes_row[0].set_ylabel("Images (%), log scale")
        legend = axes_row[0].legend(frameon=False, fontsize=9, loc="lower left",
                                    bbox_to_anchor=(0, 1.08), ncols=4)
        legend.set_in_layout(False)  # so the wide legend does not squeeze the panels
    fig.tight_layout(h_pad=4, rect=(0, 0, 1, 0.95))
    for ax in axes[:, 0]:
        ax.get_legend().set_in_layout(True)  # but do keep it in the saved picture
    fig.savefig(folder / "histograms.png")
    plt.close(fig)


def plot_mistakes(folder, scores, thresholds, correct, outputs, images, s="MSP", columns=8):
    """Random examples of mistakes (not hand-picked) for one model and one score."""
    _, report, unknown = pick_images(images)
    classes = get_dataset("cifar10_test").classes
    rng = np.random.default_rng(SEED)
    rows = []
    for corruption in CORRUPTIONS:
        key = (corruption, 3)
        dataset = Subset(get_dataset("cifar10_test", corruption=corruption, strength=3), report.tolist())
        wrong = np.flatnonzero((scores[key][s] < thresholds[s]) & correct[key])
        rows.append((f"Known, {corruption} 3:\nright class, but\nflagged unknown", key, dataset, wrong))
    for name, title in UNKNOWN.items():
        dataset = Subset(get_dataset(name), unknown.tolist())
        wrong = np.flatnonzero(scores[name][s] >= thresholds[s])
        rows.append((f"Unknown, {title}:\naccepted as known", name, dataset, wrong))
    fig, axes = plt.subplots(len(rows), columns, figsize=(1.35 * columns + 2, 1.65 * len(rows)))
    for axes_row, (title, key, dataset, wrong) in zip(axes, rows):
        for ax in axes_row:
            ax.axis("off")
        axes_row[0].text(-0.15, 0.5, title, transform=axes_row[0].transAxes, ha="right", va="center", fontsize=9)
        for ax, i in zip(axes_row, rng.permutation(wrong)[:columns]):
            image = dataset[i][0].permute(1, 2, 0).numpy() * STD + MEAN  # undo the normalising
            ax.imshow(image.clip(0, 1))
            ax.set_title(f'"{classes[outputs[key]["logits"][i].argmax()]}"', fontsize=9)
    fig.suptitle(f"Random mistakes of the {s} score (label = model's answer)", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(folder / "mistakes.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", type=int, help="use only this many images per set (trial run)")
    images = parser.parse_args().images
    folder = Path("results") / (f"trial_{images}" if images else "full")
    folder.mkdir(parents=True, exist_ok=True)

    results = {}
    for i, checkpoint in enumerate(accuracy_check()):
        outputs = run_one_model(i, checkpoint, images)
        scores, thresholds, correct = score_one_model(outputs, images)
        for key, value in measure(scores, thresholds, correct).items():
            results.setdefault(key, []).append(value)
        if i == 0:  # the example pictures come from the first model
            plot_histograms(folder, scores, thresholds)
            plot_mistakes(folder, scores, thresholds, correct, outputs, images)
    save_csv(folder / "results.csv", results)
    print_tables(results)
    plot_flags(folder, results)


if __name__ == "__main__":
    main()
