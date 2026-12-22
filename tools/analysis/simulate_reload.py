"""Simulate the JUCE engine-swap tail loss.

Convolve two noise bursts through a saved IR two ways: once as a single
clean convolution, and once as if the convolution engine were reinstalled
from scratch every --period seconds with a --fade crossfade (the bug that
truncates the reverb tail).  Prints the wet-level envelope table and writes
three WAVs (dry, correct, reloaded).

CLI:
  python simulate_reload.py <ir.wav> [--period 0.2] [--fade 0.05] [--out dir]
"""
import os
import sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import fftconvolve

import irmetrics

SR = 48000
T = 4.0
ENV_TIMES = [0.32, 0.40, 0.50, 0.58, 0.65, 0.75, 0.85, 0.95, 1.05, 1.20, 1.40, 1.60, 1.80]


def _bursts(n):
    rng = np.random.default_rng(0)
    x = np.zeros(n)
    bl = int(0.02 * SR)
    burst = rng.standard_normal(bl) * np.hanning(bl) * 0.5
    for t0 in (0.3, 2.0):
        x[int(t0 * SR):int(t0 * SR) + bl] = burst
    return x


def _env_db(y, t):
    i = int(t * SR)
    w = y[:, i:i + int(0.02 * SR)]
    return 20.0 * np.log10(np.sqrt((w ** 2).mean()) + 1e-9)


def simulate(ir, period, fade):
    ir = ir / (np.abs(ir).max() + 1e-20) * 0.891  # plugin -1 dBFS peak norm
    nch = ir.shape[0]
    n = int(T * SR)
    x = _bursts(n)

    def conv(xx):
        return np.stack([fftconvolve(xx, ir[c])[:n] for c in range(nch)])

    clean = conv(x)
    installs = np.arange(0.0, T, period)
    ys = []
    for s in installs:
        gate = np.zeros(n)
        gate[int(s * SR):] = 1.0
        ys.append(conv(x * gate))
    y = ys[0].copy()
    for k in range(1, len(installs)):
        s = int(installs[k] * SR)
        f = int(fade * SR)
        a = np.zeros(n)
        a[s:s + f] = np.linspace(0, 1, f, endpoint=False)
        a[s + f:] = 1.0
        y = (1 - a) * y + a * ys[k]
    return x, clean, y


def main(argv):
    args = argv[1:]
    flags = {'--period': '0.2', '--fade': '0.05', '--out': None}
    positionals = []
    i = 0
    while i < len(args):
        a = args[i]
        if a in flags:
            flags[a] = args[i + 1]
            i += 2
        else:
            positionals.append(a)
            i += 1

    def get(flag, default):
        return flags[flag] if flags[flag] is not None else default

    if not positionals:
        print(__doc__)
        return 2
    ir_path = positionals[0]
    period = float(get('--period', 0.2))
    fade = float(get('--fade', 0.05))
    out_dir = get('--out', os.path.join(os.path.dirname(os.path.abspath(ir_path)), 'sim'))
    os.makedirs(out_dir, exist_ok=True)

    sr, ir = irmetrics.load_wav(ir_path)
    x, clean, sw = simulate(ir, period, fade)

    ref = _env_db(clean, 0.32)
    print("burst at 0.30s; wet level in dB relative to the burst's own wet peak")
    print(" t(s)   clean-convolution   IR-reloaded-every-%dms (JUCE fresh engine + %dms fade)"
          % (round(period * 1000), round(fade * 1000)))
    for t in ENV_TIMES:
        print(" %4.2f      %6.1f              %6.1f" % (t, _env_db(clean, t) - ref, _env_db(sw, t) - ref))
    print("\nwet peak gain vs dry burst peak (clean conv, -1dBFS peak-normalised IR): %+.1f dB"
          % (20 * np.log10(np.abs(clean).max() / (np.abs(x).max() + 1e-20))))

    g = 0.9 / max(np.abs(clean).max(), np.abs(sw).max())
    stem = os.path.splitext(os.path.basename(ir_path))[0]
    wavfile.write(os.path.join(out_dir, 'A_dry_two_bursts.wav'), SR,
                  (np.stack([x, x]) * 0.9).T.astype(np.float32))
    wavfile.write(os.path.join(out_dir, 'B_%s_correct_convolution.wav' % stem), SR,
                  (clean * g).T.astype(np.float32))
    wavfile.write(os.path.join(out_dir, 'C_%s_with_IR_reload.wav' % stem), SR,
                  (sw * g).T.astype(np.float32))
    print("wrote", sorted(os.listdir(out_dir)))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
