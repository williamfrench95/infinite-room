"""Turn a folder of measured impulse responses into the discriminator's "real" set.

A recording is kept when its broadband T60 is between 0.3 and 5.0 s, close to the range of
the simulated rooms, and its direct-to-reverberant ratio is finite. Kept files become
float32 .npy, 2 x 120000 at 48 kHz, DC-free, peak 0.99.

    python prepare_real_irs.py --input recordings/ --out data/real --mono skip
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

FS = 48000
SAMPLES = 120_000
FADE = 12_000            # 250 ms fade when a recording is cut to length
MONO_DELAY = 9           # samples, about 0.19 ms


def t60(ir, sr=FS):
    """Broadband T60 from the -5 to -35 dB span of the Schroeder decay curve."""
    decay = np.cumsum(ir[::-1] ** 2)[::-1]
    decay_db = 10 * np.log10(decay / decay.max() + 1e-10)
    start, end = np.flatnonzero(decay_db <= -5), np.flatnonzero(decay_db <= -35)
    if len(start) == 0 or len(end) == 0:
        return 0.0
    return 2 * (end[0] - start[0]) / sr


def direct_to_reverberant(ir, sr=FS):
    split = int(0.0025 * sr)
    direct, reverberant = np.sum(ir[:split] ** 2), np.sum(ir[split:] ** 2)
    if direct == 0 or reverberant == 0:
        return float("inf")
    return 10 * np.log10(direct / reverberant)


def load(path, mono):
    """Return (2 x n audio at 48 kHz, was_mono), or (None, True) for a skipped mono file."""
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.T[:2]
    was_mono = len(audio) == 1
    if was_mono:
        if mono == "skip":
            return None, True
        delayed = np.pad(audio[0], (MONO_DELAY, 0))[: audio.shape[1]]
        audio = np.stack([audio[0], delayed])
    if sr != FS:
        audio = resample_poly(audio, FS, sr, axis=1)
    return audio, was_mono


def fit(audio):
    audio = audio - audio.mean(axis=1, keepdims=True)
    if audio.shape[1] > SAMPLES:
        audio = audio[:, :SAMPLES]
        audio[:, -FADE:] *= np.linspace(1, 0, FADE)
    else:
        audio = np.pad(audio, ((0, 0), (0, SAMPLES - audio.shape[1])))
    return (audio * (0.99 / np.abs(audio).max())).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mono", choices=("skip", "delay"), default="skip",
                        help="skip mono recordings, or widen them with a short inter-channel delay")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    for path in sorted(args.input.rglob("*.wav")):
        name = "_".join(path.relative_to(args.input).with_suffix("").parts)
        audio, was_mono = load(path, args.mono)
        if audio is None:
            rows.append([name, was_mono, "", "", "mono"])
            continue
        if not np.isfinite(audio).all() or np.abs(audio).max() < 1e-6:
            rows.append([name, was_mono, "", "", "silent or invalid"])
            continue
        seconds, drr = t60(audio[0]), direct_to_reverberant(audio[0])
        keep = 0.3 <= seconds <= 5.0 and np.isfinite(drr)
        if keep:
            np.save(args.out / f"{name}.npy", fit(audio))
        rows.append([name, was_mono, f"{seconds:.3f}", f"{drr:.2f}", "kept" if keep else "out of range"])

    with open(args.out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["name", "was_mono", "t60_s", "drr_db", "result"])
        writer.writerows(rows)
    print(f"kept {sum(r[-1] == 'kept' for r in rows)} of {len(rows)} recordings")


if __name__ == "__main__":
    main()
