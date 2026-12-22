"""Click / discontinuity detector for rendered reverb output.

    python tools/analysis/clicks.py out.wav [--ratio 8] [--floor 0.02]

A click is a sample-to-sample jump that is far larger than the signal's local "roughness":
the first difference is compared with its own RMS over the surrounding 50 ms. Diffuse reverb
of pink noise has a smooth difference envelope, so a genuine discontinuity (engine swap
without a fade, buffer underrun, wrong-sized block) stands out by a factor of ten or more.
Prints every event with its time and ratio, plus a summary line; exits 1 if any event
exceeds the threshold.
"""
import sys

import numpy as np
import soundfile as sf


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return 2
    path = args[0]
    ratio_thr = float(args[args.index('--ratio') + 1]) if '--ratio' in args else 8.0
    floor = float(args[args.index('--floor') + 1]) if '--floor' in args else 0.02
    x, sr = sf.read(path, dtype='float32', always_2d=True)
    win = int(0.05 * sr)
    events = []
    for ch in range(x.shape[1]):
        d = np.abs(np.diff(x[:, ch]))
        # local RMS of the difference signal (moving window)
        k = np.ones(win, dtype=np.float64) / win
        local = np.sqrt(np.convolve(d.astype(np.float64) ** 2, k, mode='same') + 1e-12)
        ratio = d / local
        idx = np.where((ratio > ratio_thr) & (d > floor))[0]
        # merge events closer than 5 ms
        last = -10 ** 9
        for i in idx:
            if i - last > 0.005 * sr:
                events.append((i / sr, ch, float(ratio[i]), float(d[i])))
            last = i
    events.sort()
    for t, ch, r, a in events[:60]:
        print(f"  {t:8.3f} s  ch{ch}  ratio {r:6.1f}  jump {a:.3f}")
    n = len(events)
    dur = x.shape[0] / sr
    print(f"{n} click events in {dur:.1f} s (ratio > {ratio_thr}, jump > {floor})  ->  {'PASS' if n == 0 else 'FAIL'}")
    return 1 if n else 0


if __name__ == '__main__':
    sys.exit(main())
