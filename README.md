# Detecting sprocket defects from acoustic signals

Can a model trained only on healthy sprockets flag a defective one? In this university team project, we studied the acoustic response of five type 2057 sprockets to a 75 kHz excitation. We compared supervised classification with anomaly detection using two receiver channels.

**440 WAV files** · **5 physical specimens** · **2 receivers** · Python, SciPy and scikit-learn

![Median spectra of five sprockets and ROC AUC for four held-out healthy specimens](docs/benchmark.png)

## What changes when we test on a different sprocket?

The same part was measured many times. A random split of recordings can put the same physical part in both training and test sets. The [reproducible baseline](scripts/benchmark.py) added for this portfolio addresses that problem by holding out entire sprockets.

For each run, a one-class SVM learns from three healthy sprockets. It then ranks recordings from the fourth healthy sprocket and the defective Z05 by how unusual they look. The model never sees Z05 during training.

| Held-out healthy part | Healthy recordings | Z05 recordings | ROC AUC |
| --- | ---: | ---: | ---: |
| Z01 | 100 | 20 | 0.797 |
| Z02 | 20 | 20 | 1.000 |
| Z03 | 20 | 20 | 0.997 |
| Z04 | 60 | 20 | 0.983 |

**Z01 was the hardest comparison.** The model ranked every Z05 recording above every Z02 recording, but the rankings overlapped for Z01. All four runs reuse the same defective part. More defective specimens are needed to distinguish a general defect signature from characteristics specific to Z05.

### How the figure was made

- **Left** — Median Welch power spectral density per specimen across 220 channel 1 recordings, using 2,048-sample segments.
- **Right** — Each recording becomes 20 features by averaging spectral density in 5 kHz bands from 0 to 100 kHz and taking the base-10 logarithm. Each fold fits its own standard scaler and RBF one-class SVM with ν = 0.1. ROC AUC measures the ranking of anomaly scores across thresholds.

## Explore the team project

| Analysis | What to look for |
| --- | --- |
| [Signal inspection](scripts/spectrograms.py) | Compare eight short-time Fourier transforms on a shared decibel scale. |
| [Supervised classification](notebooks/01_classification.ipynb) | Explore feature distributions, random forests and multilayer perceptrons. |
| [One-class SVM](notebooks/02_one_class_svm.ipynb) | Examine specimen-based splits and receiver channels. |
| [Alternative analysis by Talib](notebooks/03_anomaly_detection_talib.ipynb) | Compare one-class SVM and Isolation Forest. |

The notebooks preserve the original coursework, including German and English notes and historical outputs. Their experiments use different features and splits from the baseline above.

## Run locally

From the repository root with Python 3.12, create an environment and activate it.

```sh
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS or Linux
# source .venv/bin/activate
```

```sh
python -m pip install -r requirements.txt
python scripts/benchmark.py
```

The benchmark prints the held-out part, test set size and ROC AUC, then regenerates [the figure](docs/benchmark.png). The reported run used NumPy 1.26.1, SciPy 1.14.1 and scikit-learn 1.7.0.

Run `python scripts/spectrograms.py` for the interactive plots or `jupyter lab` to explore the notebooks.

## Data and course materials

The [measurement notes](data/measurements/README.txt) describe the two receivers, sampling rate of approximately 1.042 MHz and file naming convention. The [example recordings](data/examples/) are for signal inspection and are excluded from the benchmark input directory. The [original anomaly detection assignment](docs/anomaly-detection-assignment.pdf) provides course context.
