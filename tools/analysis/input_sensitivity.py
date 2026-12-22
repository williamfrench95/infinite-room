"""Change one group of the network's inputs at a time and measure what happens to its output.

This is how the missing damping was found. A room that absorbs highs comes out with the same
balance of treble and bass as one that absorbs lows.

Changing one group alone gives rooms that contradict themselves, such as a short T60 with little
absorption. The plugin never asks for those.

    python input_sensitivity.py ../../Resources/reverb_model_v7.onnx
"""
import sys

import numpy as np
import onnxruntime as ort

from irmetrics import onset, schroeder_t60

FS = 48000

# width, length, height | T60 | absorption x 6 | source xyz | mic xyz
ROOM = [10.0, 14.0, 5.0, 1.8, *[0.3] * 6, 3.0, 5.0, 2.0, 7.0, 9.0, 2.0]
DIMENSIONS, T60, ABSORPTION, SOURCE, MIC = slice(0, 3), slice(3, 4), slice(4, 10), slice(10, 13), slice(13, 16)

CHANGES = [
    ("T60 0.5 s", T60, [0.5]),
    ("T60 4 s", T60, [4.0]),
    ("absorption 0.05", ABSORPTION, [0.05] * 6),
    ("absorption 0.95", ABSORPTION, [0.95] * 6),
    ("absorbs highs", ABSORPTION, [0.1, 0.15, 0.3, 0.5, 0.8, 0.9]),
    ("absorbs lows", ABSORPTION, [0.9, 0.8, 0.5, 0.3, 0.15, 0.1]),
    ("source near the mic", SOURCE, [6.0, 8.0, 2.0]),
    ("mic in a corner", MIC, [1.0, 1.0, 2.0]),
    ("small room", DIMENSIONS, [8.0, 10.0, 2.6]),
]


def treble_against_bass(ir):
    power = (np.abs(np.fft.rfft(ir)) ** 2).sum(axis=0)
    frequency = np.fft.rfftfreq(ir.shape[1], 1 / FS)
    return 10 * np.log10(power[(frequency > 4000) & (frequency < 12000)].sum()
                         / power[(frequency > 125) & (frequency < 500)].sum())


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    session = ort.InferenceSession(sys.argv[1], providers=["CPUExecutionProvider"])

    def run(room):
        return session.run(["ir"], {"features": np.array([room], dtype=np.float32)})[0][0].astype(np.float64)

    base = run(ROOM)
    print(f"{'':22}   T60   onset  treble-bass  difference from the first room")
    for name, inputs, values in [("reference room", T60, ROOM[T60]), *CHANGES]:
        room = list(ROOM)
        room[inputs] = values
        ir = run(room)
        difference = 10 * np.log10(((ir - base) ** 2).sum() / (base ** 2).sum() + 1e-12)
        t60 = np.mean([schroeder_t60(channel, FS) for channel in ir])
        print(f"{name:22} {t60:4.2f} s {1000 * onset(ir) / FS:5.1f} ms  "
              f"{treble_against_bass(ir):6.1f} dB  {difference:8.1f} dB")


if __name__ == "__main__":
    main()
