"""Score the model on simulated rooms it has never seen, against the simulation itself.

The baseline is white noise with an exponential decay, starting when the direct sound arrives.
Where the network does not beat it, it has learnt nothing that a formula does not give.

A simulated room does not decay exactly as asked. The first two rows know only what was asked, as
in training. The last two get the decay the simulation turned out to have: the plugin forces the
network's output to the decay on its knob, so that is the fair setting for it.

    python evaluate.py ../Resources/reverb_model_v7.onnx
"""
import argparse
import multiprocessing as mp
import sys
from functools import partial
from pathlib import Path

import numpy as np

from generate_dataset import FS, SAMPLES, render_room

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "analysis"))
from condition import condition_ir  # noqa: E402
from irmetrics import OCTAVE_BANDS, onset, schroeder_t60  # noqa: E402

SEED = 20_000_000        # generate_dataset.py uses 0


def decay_curve(ir):
    """Schroeder decay curve in dB, both channels together."""
    energy = np.cumsum((ir ** 2).sum(axis=0)[::-1])[::-1]
    return 10 * np.log10(energy / energy[0] + 1e-12)


def clarity(ir):
    """C50: energy in the first 50 ms after the direct sound against the rest, in dB."""
    split = onset(ir) + FS // 20
    return 10 * np.log10((ir[:, :split] ** 2).sum() / (ir[:, split:] ** 2).sum())


def band_levels(ir):
    """Level per octave band from 125 Hz to 8 kHz, in dB relative to their mean."""
    power = (np.abs(np.fft.rfft(ir)) ** 2).sum(axis=0)
    frequency = np.fft.rfftfreq(ir.shape[1], 1 / FS)
    levels = np.array([10 * np.log10(power[(frequency >= low) & (frequency < high)].sum())
                       for low, high, _ in OCTAVE_BANDS[:-1]])
    return levels - levels.mean()


def reverberation_time(ir):
    return np.mean([schroeder_t60(channel, FS) for channel in ir])


def reflections(ir):
    """Level in each of the first 80 ms, in dB: the direct sound and the early reflections."""
    windows = ir[:, : 80 * FS // 1000].reshape(2, 80, -1)
    level = 10 * np.log10((windows ** 2).sum(axis=(0, 2)) + 1e-12)
    return np.maximum(level, level.max() - 40)


def compare(ir, reference):
    """Errors of one response against the simulated one."""
    curve, wanted = decay_curve(ir), decay_curve(reference)
    audible = wanted > -30
    t60 = reverberation_time(reference)
    return [100 * abs(reverberation_time(ir) - t60) / t60,
            np.sqrt(np.mean((curve[audible] - wanted[audible]) ** 2)),
            np.corrcoef(reflections(ir), reflections(reference))[0, 1],
            abs(clarity(ir) - clarity(reference)),
            np.abs(band_levels(ir) - band_levels(reference)).mean()]


def noise_room(features, t60, rng):
    distance = np.linalg.norm(features[10:13] - features[13:16])
    start = int(distance / 343 * FS)
    ir = np.zeros((2, SAMPLES))
    time = np.arange(SAMPLES - start) / FS
    ir[:, start:] = rng.standard_normal((2, len(time))) * 10 ** (-3 * time / t60)
    return ir


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--workers", type=int, default=max(1, mp.cpu_count() // 2))
    args = parser.parse_args()

    import onnxruntime as ort

    with mp.get_context("spawn").Pool(args.workers) as pool:
        rooms = pool.map(partial(render_room, seed=SEED), range(args.count))

    session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    errors = {}
    for reference, features in rooms:
        network = session.run(["ir"], {"features": features[None]})[0][0]
        t60 = reverberation_time(reference)
        plugin, _ = condition_ir(network, FS, damping=0.0, t60_target=t60, room_volume=np.prod(features[:3]))
        for name, ir in (("Noise", noise_room(features, features[3], rng)),
                         ("Network", network),
                         ("Noise, true decay", noise_room(features, t60, rng)),
                         ("Plugin, true decay", plugin)):
            errors.setdefault(name, []).append(compare(ir, reference))

    print(f"Medians over {args.count} unseen rooms\n")
    print("| | T60 error | Decay curve error | Early reflections, correlation | C50 error | Octave band error |")
    print("|---|---|---|---|---|---|")
    for name, rows in errors.items():
        t60, curve, early, c50, bands = np.nanmedian(rows, axis=0)
        print(f"| {name} | {t60:.0f} % | {curve:.1f} dB | {early:.2f} | {c50:.1f} dB | {bands:.1f} dB |")


if __name__ == "__main__":
    main()
