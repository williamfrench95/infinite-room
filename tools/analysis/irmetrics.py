"""Impulse-response metrics for the Infinite Room reverb IRs.

Pure numpy/scipy helpers plus a small CLI.  The math matches the one-off
scripts used to diagnose the model: Schroeder T20*3 decay times,
octave-band decay, onset detection, narrowband tail-peak search and stereo
correlation.
"""
import os
import sys
import json
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfiltfilt

EPS = 1e-20

OCTAVE_BANDS = [(88, 177, '125'), (177, 354, '250'), (354, 707, '500'),
                (707, 1414, '1k'), (1414, 2828, '2k'), (2828, 5657, '4k'),
                (5657, 11314, '8k'), (11314, 22000, '16k')]


def load_wav(path):
    """Read a WAV as (sample_rate, float64 array shaped [channels, samples])."""
    sr, data = wavfile.read(path)
    x = np.asarray(data)
    if x.ndim == 1:
        x = x[:, None]
    out = x.T.astype(np.float64)
    if np.issubdtype(x.dtype, np.integer):
        out = out / float(np.iinfo(x.dtype).max)
    return int(sr), out


def _edc_db(h):
    """Schroeder backward-integrated energy decay curve, normalised to 0 dB."""
    h = np.asarray(h, dtype=np.float64)
    e = np.cumsum(h[::-1] ** 2)[::-1]
    e = e / (e[0] + EPS)
    return 10.0 * np.log10(e + EPS)


def schroeder_t60(h, sr):
    """T60 from the -5..-25 dB (T20) slope, extrapolated x3.  NaN if flat."""
    db = _edc_db(h)
    i5 = int(np.argmax(db <= -5.0))
    i25 = int(np.argmax(db <= -25.0))
    return (i25 - i5) / sr * 3.0 if i25 > i5 else float('nan')


def _band_filter(h, lo, hi, sr):
    top = min(hi, sr / 2.0 - 1000.0)
    sos = butter(4, [lo, top], btype='band', fs=sr, output='sos')
    return sosfiltfilt(sos, h)


def band_t60_table(x, sr):
    """Per-channel octave-band decay table (125 Hz .. 16 kHz).

    Returns a list of dicts, one per band, each with the band label plus
    per-channel T60, early (0-0.1 s) and late (1.5 s+) RMS levels in dB.
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    nch = x.shape[0]
    rows = []
    n_late = int(1.5 * sr)
    for lo, hi, label in OCTAVE_BANDS:
        row = {'band': label, 't60': [], 'early_db': [], 'late_db': []}
        for c in range(nch):
            y = _band_filter(x[c], lo, hi, sr)
            row['t60'].append(schroeder_t60(y, sr))
            row['early_db'].append(float(10.0 * np.log10((y[:int(0.1 * sr)] ** 2).mean() + EPS)))
            late = y[n_late:] if y.shape[0] > n_late else y[-1:]
            row['late_db'].append(float(10.0 * np.log10((late ** 2).mean() + EPS)))
        rows.append(row)
    return rows


def onset(x):
    """First sample index within 30 dB of the peak (across all channels)."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    env = np.abs(x).max(axis=0)
    peak = float(env.max())
    if peak <= 0.0:
        return 0
    thr = peak * 10.0 ** (-30.0 / 20.0)
    return int(np.argmax(env > thr))


def energy_db(x):
    """Overall RMS energy of the signal in dB (10*log10 of the mean square)."""
    x = np.asarray(x, dtype=np.float64)
    return float(10.0 * np.log10((x ** 2).mean() + EPS))


def tail_peaks(x, sr, tail_start=0.5, top=6, half_hz=300.0):
    """Top narrowband peaks in the (channel-averaged) tail spectrum.

    Scores each rfft bin of the Hann-windowed tail against the median of a
    +-half_hz neighbourhood.  Returns a list of (freq_hz, prominence_db)
    sorted by descending prominence.
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    tail = x[:, int(tail_start * sr):].mean(axis=0)
    n = tail.shape[0]
    if n < 16:
        return []
    spec = 20.0 * np.log10(np.abs(np.fft.rfft(tail * np.hanning(n))) + 1e-12)
    fr = np.fft.rfftfreq(n, 1.0 / sr)
    k = max(int(half_hz / (sr / n)), 1)
    prom = np.full_like(spec, -np.inf)
    for i in range(k, len(spec) - k):
        prom[i] = spec[i] - np.median(spec[i - k:i + k])
    order = np.argsort(prom)[::-1]
    out = []
    for i in order:
        if len(out) >= top:
            break
        if np.isfinite(prom[i]):
            out.append((float(fr[i]), float(prom[i])))
    return out


def stereo_corr(x):
    """Pearson correlation between the first two channels (NaN if mono)."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    if x.shape[0] < 2 or x.shape[1] < 2:
        return float('nan')
    return float(np.corrcoef(x[0], x[1])[0, 1])


def _rbj_notch(fs, f0, q):
    """RBJ cookbook notch biquad (matches ir::detail::makeNotch)."""
    w0 = 2.0 * np.pi * f0 / fs
    alpha = np.sin(w0) / (2.0 * q)
    cosw0 = np.cos(w0)
    a0 = 1.0 + alpha
    b = np.array([1.0 / a0, -2.0 * cosw0 / a0, 1.0 / a0])
    a = np.array([1.0, -2.0 * cosw0 / a0, (1.0 - alpha) / a0])
    return b, a


def upsampler_notch_freqs(sr):
    """The stride-2 upsampler comb: k*fs/16 for k=1..7, below Nyquist."""
    return [k * sr / 16.0 for k in range(1, 8) if k * sr / 16.0 < sr * 0.499]


def notch_filter(x, sr, freqs, Q=30.0):
    """Forward RBJ notch cascade over `freqs` (Hz).  Mirrors ir::notchUpsamplerTones.

    x is [ch, n]; each notch is a causal (forward) biquad in series, the same
    single-pass processing the plugin does on the inference thread (not
    zero-phase filtfilt).
    """
    from scipy.signal import lfilter
    y = np.atleast_2d(np.asarray(x, dtype=np.float64))
    for f0 in freqs:
        b, a = _rbj_notch(sr, f0, Q)
        y = lfilter(b, a, y, axis=-1)
    return y


def summarize(x, sr):
    """Combine the single-number metrics into a dict."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    peak = float(np.abs(x).max())
    on = onset(x)
    t60 = [schroeder_t60(x[c], sr) for c in range(x.shape[0])]
    peaks = tail_peaks(x, sr)
    top = peaks[0] if peaks else (float('nan'), float('nan'))
    return {
        'channels': int(x.shape[0]),
        'samples': int(x.shape[1]),
        'sr': int(sr),
        'peak': peak,
        'onset_smp': int(on),
        'onset_ms': float(on / sr * 1000.0),
        't60_s': t60,
        'energy_db': energy_db(x),
        'stereo_corr': stereo_corr(x),
        'tail_peak_hz': top[0],
        'tail_peak_db': top[1],
    }


def _fmt_line(name, s):
    t60 = '/'.join('%.2f' % v for v in s['t60_s'])
    return ("%-26s ch=%d n=%d peak=%.3f onset=%5dsmp(%5.1fms) "
            "T60(L/R)=%ss energy=%+6.1fdB corr=%+.2f tailpeak=%5.0fHz+%4.1fdB"
            % (name, s['channels'], s['samples'], s['peak'], s['onset_smp'],
               s['onset_ms'], t60, s['energy_db'], s['stereo_corr'],
               s['tail_peak_hz'], s['tail_peak_db']))


def _iter_wavs(path):
    if os.path.isdir(path):
        for fn in sorted(os.listdir(path)):
            if fn.lower().endswith('.wav'):
                yield os.path.join(path, fn)
    else:
        yield path


def main(argv):
    args = argv[1:]
    json_out = None
    if '--json' in args:
        j = args.index('--json')
        json_out = args[j + 1]
        args = args[:j] + args[j + 2:]
    if not args:
        print('usage: python irmetrics.py <wav-or-directory> [--json out.json]')
        return 2
    results = {}
    for wav in _iter_wavs(args[0]):
        sr, x = load_wav(wav)
        s = summarize(x, sr)
        name = os.path.basename(wav)
        print(_fmt_line(name, s))
        results[name] = s
    if json_out:
        with open(json_out, 'w') as fh:
            json.dump(results, fh, indent=2)
        print('wrote', json_out)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
