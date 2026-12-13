"""Display the eight example recordings as time-frequency maps."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import stft


def main():
    folder = Path(__file__).resolve().parents[1] / "data/examples"
    files = sorted(folder.rglob("*.wav"))
    if len(files) != 8:
        raise ValueError(f"Expected eight example files, found {len(files)}")
    fig, axes = plt.subplots(4, 2, figsize=(11, 9), layout="constrained",
                             sharex=True, sharey=True)
    for ax, path in zip(axes.flat, files):
        signal, rate = sf.read(path)
        freq, time, spectrum = stft(signal, rate, window="hann",
                                    nperseg=256, noverlap=128)
        keep = freq <= 100000
        db = 20 * np.log10(np.maximum(np.abs(spectrum[keep]), 1e-10))
        mesh = ax.pcolormesh(time * 1000, freq[keep] / 1000, db,
                             shading="auto", cmap="magma", vmin=-100, vmax=0)
        parts = path.stem.split("_")
        ax.set_title(f"{parts[0]} / {parts[1]} / take {int(parts[-3])} / {parts[-1]}")
    fig.supxlabel("Time (ms)")
    fig.supylabel("Frequency (kHz)")
    fig.colorbar(mesh, ax=axes, label="Magnitude (dB re 1)")
    plt.show()


if __name__ == "__main__":
    main()
