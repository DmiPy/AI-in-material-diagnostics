"""Compare channel 1 spectra and evaluate a normal-only baseline."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import welch
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

ROOT = Path(__file__).resolve().parents[1]


def spectra():
    labels, rows = [], []
    for path in sorted((ROOT / "data/measurements/sig").rglob("*Ch1.wav")):
        signal, rate = sf.read(path)
        freq, power = welch(signal, rate, nperseg=2048)
        if rows and not np.array_equal(freq, grid):
            raise ValueError(f"Inconsistent frequency grid in {path}")
        grid = freq
        labels.append(path.name[:3])
        rows.append(power)
    if len(rows) != 220:
        raise ValueError(f"Expected 220 channel 1 files, found {len(rows)}")
    return np.array(labels), grid / 1000, np.array(rows)


def evaluate(labels, freq, power):
    bands = [power[:, (freq >= k) & (freq < k + 5)].mean(axis=1)
             for k in range(0, 100, 5)]
    features = np.log10(np.maximum(np.column_stack(bands), 1e-20))
    scores = []
    for held in ["Z01", "Z02", "Z03", "Z04"]:
        test = np.isin(labels, [held, "Z05"])
        model = make_pipeline(StandardScaler(), OneClassSVM(nu=0.1))
        model.fit(features[~test])
        anomaly = -model.decision_function(features[test])
        scores.append(roc_auc_score(labels[test] == "Z05", anomaly))
        print(held, test.sum(), f"{scores[-1]:.3f}")
    return scores


def main():
    labels, freq, power = spectra()
    scores = evaluate(labels, freq, power)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5),
                                     width_ratios=[1.85, 1])
    fig.subplots_adjust(left=.08, right=.95, bottom=.18, top=.79, wspace=.28)
    fig.set_facecolor("#101e30")
    for ax in (left, right):
        ax.set_facecolor("#101e30")
        ax.spines[:].set_visible(False)
        ax.tick_params(colors="#cedaea", length=0, pad=8)
        ax.grid(axis="x", color="#304159")
        ax.set_axisbelow(True)
    gears = np.unique(labels)
    for gear, color in zip(gears, ["#55dbcb", "#83afff", "#cbabff", "#dce9ff", "#ffae58"]):
        db = 10 * np.log10(np.maximum(np.median(power[labels == gear], axis=0), 1e-20))
        left.plot(freq, db, color=color, label=gear, lw=1.6)
    left.set(xlim=(0, 100))
    left.set_xlabel("Frequency (kHz)", color="white", labelpad=9)
    left.legend(ncol=5, frameon=False, labelcolor="white", fontsize=9,
                handlelength=1, columnspacing=1)
    left.margins(y=.22)
    bars = right.barh(gears[:4], scores, color="#55dbcb", height=.5)
    right.invert_yaxis()
    right.set(xlim=(0, 1.14), xticks=[0, .5, 1])
    right.axvline(.5, color="white", ls=":", alpha=.7)
    right.bar_label(bars, fmt="%.3f", padding=5, color="white")
    right.set_xlabel("ROC AUC", color="white", labelpad=9)
    for ax, title in zip([left, right], ["Median power density (dB/Hz)", "Held-out normal sprocket"]):
        ax.set_title(title, loc="left", color="white", weight="bold", pad=15)
    fig.text(.08, .93, "CHANNEL 01     /     220 RECORDINGS                                     ONE-CLASS SVM     /     Z05 AS ANOMALY",
             color="#92b3d2", size=10, weight="bold")
    fig.savefig(ROOT / "docs/benchmark.png", dpi=160)


if __name__ == "__main__":
    main()
