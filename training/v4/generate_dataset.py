"""Simulate the stage-one training set: shoebox rooms rendered with pyroomacoustics.

Each room becomes audio/sample_<i>.npy (float32, 2 x 120000, 48 kHz, peak-normalised) and
row i of features_v4.npy:

    width, length, height (m) | T60 (s) | absorption x 6 bands | source xyz (m) | mic xyz (m)

All six absorption values are the same number, derived from T60 with the inverse Sabine
formula. The network therefore cannot learn frequency-dependent absorption from this set.

    python generate_dataset.py --out data/synthetic --count 25000
"""
import os

# One thread per worker: without this every process starts a full BLAS thread pool.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import multiprocessing as mp
from functools import partial
from pathlib import Path

import numpy as np
from tqdm import tqdm

FS = 48000
SAMPLES = 120_000        # 2.5 s
MIC_OFFSET = 0.085       # 17 cm stereo spacing
MARGIN = 0.5             # distance kept from the walls


def simulate(dims, absorption, source, mic):
    """Stereo impulse response of a shoebox room, cut or padded to 2.5 s."""
    import pyroomacoustics as pra

    offset = np.array([MIC_OFFSET, 0.0, 0.0])
    # Hybrid simulation: image sources for the early part, ray tracing for the tail.
    room = pra.ShoeBox(dims, fs=FS, materials=pra.Material(absorption), max_order=15, ray_tracing=True)
    room.set_ray_tracing(receiver_radius=0.5, n_rays=5000, energy_thres=1e-7)
    room.add_source(source)
    room.add_microphone_array(np.stack([mic - offset, mic + offset], axis=1))
    room.compute_rir()

    ir = np.zeros((2, SAMPLES), dtype=np.float32)
    for channel in range(2):
        rendered = room.rir[channel][0][:SAMPLES]
        ir[channel, : len(rendered)] = rendered
    return ir


def render_room(index, seed=0):
    """Return (stereo impulse response, 16 features) for one random room."""
    import pyroomacoustics as pra

    rng = np.random.default_rng([seed, index])
    dims = rng.uniform([3.0, 3.0, 2.5], [15.0, 20.0, 6.0])
    t60 = rng.uniform(0.5, 4.0)
    absorption, _ = pra.inverse_sabine(t60, dims)
    absorption = float(np.clip(absorption, 0.01, 0.99))

    source = rng.uniform([MARGIN, MARGIN, 1.0], dims - MARGIN)
    mic = rng.uniform([MARGIN, MARGIN, 1.0], dims - MARGIN)

    ir = simulate(dims, absorption, source, mic)
    peak = np.abs(ir).max()
    if peak < 1e-8:
        raise RuntimeError(f"room {index} rendered silence")

    features = np.concatenate([dims, [t60], [absorption] * 6, source, mic]).astype(np.float32)
    return ir / peak, features


def render_to_disk(index, out, seed):
    ir, features = render_room(index, seed)
    np.save(out / "audio" / f"sample_{index}.npy", ir)
    return index, features


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=25_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args()

    (args.out / "audio").mkdir(parents=True, exist_ok=True)
    features_path = args.out / "features_v4.npy"

    # Rows of NaN are rooms still to render, so an interrupted run resumes where it stopped.
    features = np.full((args.count, 16), np.nan, dtype=np.float32)
    if features_path.exists():
        done = np.load(features_path)[: args.count]
        features[: len(done)] = done
    todo = np.flatnonzero(np.isnan(features[:, 0])).tolist()

    # "spawn": forked workers fail silently inside pyroomacoustics.
    with mp.get_context("spawn").Pool(args.workers) as pool:
        jobs = pool.imap_unordered(partial(render_to_disk, out=args.out, seed=args.seed), todo)
        for n, (index, row) in enumerate(tqdm(jobs, total=len(todo)), start=1):
            features[index] = row
            if n % 500 == 0:
                np.save(features_path, features)
    np.save(features_path, features)


if __name__ == "__main__":
    main()
