"""Python mirror of Source/model/IRConditioner.cpp.

Everything the plugin does to a fresh model IR before the convolver, at the
model's 48 kHz:
  1. notch the k*fs/16 upsampler comb (3..21 kHz), RBJ Q=30, forward cascade
  2. damping: one-pole low/high split (fc = 20000*0.1^damping), the high band
     given an extra exponential decay (highs die up to 2x faster)
  3. decay enforcement: pull the smoothed late envelope down to the requested
     exponential wherever it sits above it (early part untouched)
  4. resynthesis: noise from a FIXED seed with the network's level in each band
     over time, then the requested decay
  5. a 200 ms fade at the end
  6. energy normalisation: unit mean per-channel energy

condition_ir(x, sr, damping, t60_target, ...) -> (conditioned [ch,n], info).
"""
import numpy as np

import irmetrics


def _fade_out_end(x, sr):
    """Fade the last 200 ms, where the response stops at 2.5 s."""
    n = min(x.shape[1], int(0.2 * sr))
    x[:, -n:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(1, n + 1) / n)
    return x


def _damping(x, sr, damping, t60):
    """One-pole split with extra HF decay (mirror of ir::applyDamping)."""
    damping = min(max(float(damping), 0.0), 1.0)
    if damping < 1e-3:
        return x
    from scipy.signal import lfilter
    fc = 20000.0 * 0.1 ** damping                       # 20 kHz -> 2 kHz
    a = np.exp(-2.0 * np.pi * min(fc, sr * 0.45) / sr)  # one-pole coefficient
    extra_rate = 6.907755 * 1.0 * damping / max(0.1, t60)  # highs die up to 2x faster
    env_step = np.exp(-extra_rate / sr)
    lp = lfilter([1.0 - a], [1.0, -a], x, axis=-1)      # low band
    env = env_step ** np.arange(x.shape[1])
    hf = x - lp                                         # high band
    return lp + hf * env[None, :]


def _moving_average(v, k):
    """Edge-normalised moving average over +-k/2 samples (mirror of the C++ loop)."""
    m = len(v)
    half = k // 2
    out = np.empty(m)
    for i in range(m):
        lo = max(0, i - half)
        hi = min(m - 1, i + half)
        out[i] = v[lo:hi + 1].mean()
    return out


def enforce_decay(x, sr, t60_target, tref_s=0.05, win_s=0.02, hop_s=0.01,
                   smooth_s=0.1, max_cut_db=80.0):
    """Pull the late envelope down to t60_target (mirror of ir::enforceDecay)."""
    n = x.shape[1]
    n_ch = x.shape[0]
    win = max(8, int(win_s * sr))
    hop = max(1, int(hop_s * sr))
    if n_ch == 0 or n < 2 * win or t60_target <= 0.05:
        return x
    centres = []
    env_db = []
    c = win // 2
    while c + win // 2 <= n:
        seg = x[:, c - win // 2:c + win // 2]
        e = float((seg ** 2).sum()) / (win * n_ch)     # mean square over ch+win
        centres.append(c)
        env_db.append(10.0 * np.log10(e + 1e-18))      # power dB (== 20log10 RMS)
        c += hop
    m = len(centres)
    if m < 4:
        return x
    t = np.asarray(centres, dtype=np.float64) / sr
    env_db = np.asarray(env_db)
    k = max(1, int(round(smooth_s / hop_s)))
    smooth = _moving_average(env_db, k)
    tref = irmetrics.onset(x) / sr + tref_s
    ref = float(np.interp(tref, t, smooth))
    gain_lin = np.ones(m)
    for i in range(m):
        if t[i] <= tref:
            continue
        target = ref - 60.0 * (t[i] - tref) / t60_target
        cut_db = min(0.0, target - smooth[i])
        cut_db = max(cut_db, -max_cut_db)
        gain_lin[i] = 10.0 ** (cut_db / 20.0)
    g = np.interp(np.arange(n) / sr, t, gain_lin)      # linear-domain per sample
    return x * g[None, :]


def _normalise_energy(x, target=1.0):
    """Scale so mean per-channel energy == target (mirror of ir::normaliseEnergy)."""
    n_ch = x.shape[0]
    if n_ch == 0 or x.shape[1] == 0:
        return x, 1.0
    e = float((x ** 2).sum()) / n_ch
    if e < 1e-12:
        return x, 1.0
    g = np.sqrt(target / e)
    return x * g, g


def _t60_channel_mean(x, sr):
    """Schroeder T20x3 averaged over channels that reach -25 dB (else 0)."""
    vals = [irmetrics.schroeder_t60(x[c], sr) for c in range(x.shape[0])]
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else 0.0


def enforcement_looseness(t60_target):
    """Mirror of ir::enforcementLooseness: multiplier on the enforced decay for short targets."""
    if t60_target <= 0.6:
        return 1.2 + 0.3 * min(1.0, max(0.0, (0.6 - t60_target) / 0.3))
    if t60_target <= 1.0:
        return 1.2
    if t60_target <= 1.5:
        return 1.2 - 0.2 * (t60_target - 1.0) / 0.5
    return 1.0


# ---------------------------------------------------------------------------
# Resynthesis (mirror of Source/model/Resynthesis.cpp, which explains it).
#
# The network sets the levels and fixed noise supplies the waveform. Until the
# mixing time the noise follows the network's level in each band and channel;
# a 40 ms crossfade leads into bands that decay at the requested T60.
# ---------------------------------------------------------------------------
_BANDS = 8
_CROSSOVERS = [125.0, 250.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0]
_RATIO0 = [1.25, 1.15, 1.05, 1.00, 0.95, 0.85, 0.70, 0.50]   # T60_band / T60 at damping 0
_HFDROP = [0.00, 0.00, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80]   # extra shortening at full damping
_COHERENCE = [0.60, 0.45, 0.30, 0.20, 0.12, 0.08, 0.05, 0.05]  # L/R coherence per band
_FADE_SECONDS = 0.040
_LEVEL_SECONDS = 0.004
_DEFAULT_SEED = 0x1B2D3C4E

_NOISE_CACHE = {}


def _start_seconds(room_volume):
    """Mixing time: where the diffuse tail takes over, from the room volume in m^3."""
    v = max(1.0, float(room_volume))
    return min(max(0.03 + 0.0025 * np.sqrt(v), 0.04), 0.15)


def _rbj_lowpass(fs, fc):
    """RBJ cookbook low-pass biquad, Q = 1/sqrt(2) (mirror of tail::makeLowPass)."""
    w0 = 2.0 * np.pi * fc / fs
    alpha = np.sin(w0) / (2.0 * 0.70710678)
    c = np.cos(w0)
    a0 = 1.0 + alpha
    b = [(1.0 - c) * 0.5 / a0, (1.0 - c) / a0, (1.0 - c) * 0.5 / a0]
    a = [1.0, -2.0 * c / a0, (1.0 - alpha) / a0]
    return b, a


def _rbj_highpass(fs, fc):
    """RBJ cookbook high-pass biquad, Q = 1/sqrt(2) (mirror of tail::makeHighPass)."""
    w0 = 2.0 * np.pi * fc / fs
    alpha = np.sin(w0) / (2.0 * 0.70710678)
    c = np.cos(w0)
    a0 = 1.0 + alpha
    b = [(1.0 + c) * 0.5 / a0, -(1.0 + c) / a0, (1.0 + c) * 0.5 / a0]
    a = [1.0, -2.0 * c / a0, (1.0 - alpha) / a0]
    return b, a


def _lr4_split(x, sr):
    """Linkwitz-Riley 4th-order split tree -> list of 8 band arrays.

    Two cascaded RBJ biquads (Q = 1/sqrt(2)) per LP/HP at each crossover, a
    forward lfilter cascade, in the same order as tail::split: band k is the
    low-pass of the running high band, which then becomes the input for the
    next crossover.
    """
    from scipy.signal import lfilter
    rest = np.asarray(x, dtype=np.float64)
    bands = []
    for fc in _CROSSOVERS:
        bl, al = _rbj_lowpass(sr, fc)
        bh, ah = _rbj_highpass(sr, fc)
        low = lfilter(bl, al, lfilter(bl, al, rest))    # two cascaded LP
        high = lfilter(bh, ah, lfilter(bh, ah, rest))   # two cascaded HP
        bands.append(low)
        rest = high
    bands.append(rest)
    return bands


def _mean_square(v, a, b):
    """Mean square of v over [a, b), clamped to bounds (mirror of tail::meanSquare)."""
    a = max(0, a)
    b = min(len(v), b)
    if b <= a:
        return 0.0
    seg = v[a:b]
    return float((seg * seg).sum()) / (b - a)


def _noise_bank(sr, n, seed):
    """Band-split unit-variance noise, generated once per (sr, n, seed) and cached.

    Reproduces the C++ xorshift32 generator: state = seed | 1; each draw does
    s ^= (s << 13); s ^= s >> 17; s ^= (s << 5) (all mod 2**32) then returns
    s / 2**32 - 0.5.  Each sample sums four draws and scales by 1.7320508 (unit
    variance).  Sequences a and b are drawn interleaved exactly as the C++ loop:
    a[i] draws four, then b[i] draws four.  Returns a dict with 'left' (from a)
    and 'independent' (from b), each a list of 8 LR-split band arrays.
    """
    key = (float(sr), int(n), int(seed) & 0xFFFFFFFF)
    cached = _NOISE_CACHE.get(key)
    if cached is not None:
        return cached

    mask = 0xFFFFFFFF
    inv = 1.0 / 4294967296.0
    scale = 1.7320508
    s = (int(seed) | 1) & mask
    a = np.empty(n, dtype=np.float64)
    b = np.empty(n, dtype=np.float64)
    for i in range(n):
        acc = 0.0
        for _ in range(4):
            s ^= (s << 13) & mask
            s ^= s >> 17
            s ^= (s << 5) & mask
            acc += s * inv - 0.5
        a[i] = acc * scale
        acc = 0.0
        for _ in range(4):
            s ^= (s << 13) & mask
            s ^= s >> 17
            s ^= (s << 5) & mask
            acc += s * inv - 0.5
        b[i] = acc * scale

    bank = {
        'sr': float(sr), 'n': int(n), 'seed': int(seed) & mask,
        'left': _lr4_split(a, sr),
        'independent': _lr4_split(b, sr),
    }
    _NOISE_CACHE[key] = bank
    return bank


def _noise_with_levels_of(bands, noise, reference, sr, end):
    """Noise with the level of `bands` at each moment, up to `end` samples."""
    half = int(_LEVEL_SECONDS * sr) // 2
    box = np.ones(2 * half + 1) / (2 * half + 1)
    out = np.zeros(len(bands[0]))
    for band, n, r in zip(bands, noise, reference):
        power = np.convolve(np.convolve(band[:end + 4 * half + 2] ** 2, box, 'same'), box, 'same')[:end]
        out[:end] += np.sqrt(np.maximum(power, 0) / _mean_square(r, 0, len(r))) * n[:end]
    return out


def resynthesise(x, sr, t60_target, damping, room_volume, seed=_DEFAULT_SEED):
    """Rebuild the response from shaped noise (mirror of ir::resynthesise).

    Returns (x_new [ch,n], tx) where tx is the crossover time in seconds
    (0.0 if the buffer was unsuitable, and x is returned unchanged).
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    n = x.shape[1]
    if x.shape[0] < 2 or n < int(0.5 * sr) or t60_target <= 0.05:
        return x, 0.0

    tx = _start_seconds(room_volume)
    damping = min(max(float(damping), 0.0), 1.0)

    bank = _noise_bank(sr, n, seed)

    bL = _lr4_split(x[0], sr)
    bR = _lr4_split(x[1], sr)

    # Per-band decay and gain (gain matches the model's level around the crossover).
    ixA = int((tx - 0.010) * sr)
    ixB = int((tx + 0.030) * sr)
    T = np.empty(_BANDS)
    g = np.empty(_BANDS)
    for bi in range(_BANDS):
        T[bi] = max(0.05, t60_target * _RATIO0[bi] * (1.0 - damping * _HFDROP[bi]))
        lvl = np.sqrt(0.5 * (_mean_square(bL[bi], ixA, ixB) + _mean_square(bR[bi], ixA, ixB)))
        nrms = np.sqrt(_mean_square(bank['left'][bi], 0, n))
        g[bi] = float(lvl / nrms) if nrms > 1e-9 else 0.0

    i0 = max(0, int((tx - 0.5 * _FADE_SECONDS) * sr))
    t_off = i0 / sr - tx                                # <= 0
    k_idx = np.arange(n - i0, dtype=np.float64)         # 0 .. n-i0-1 (sample offset from i0)

    end = min(n, int((tx + 0.5 * _FADE_SECONDS) * sr) + 1)
    right = [c * left + np.sqrt(1 - c * c) * other
             for c, left, other in zip(_COHERENCE, bank['left'], bank['independent'])]
    mL = _noise_with_levels_of(bL, bank['left'], bank['left'], sr, end)
    mR = _noise_with_levels_of(bR, right, bank['left'], sr, end)

    def render(t_scale):
        tL = np.zeros(n)
        tR = np.zeros(n)
        for bi in range(_BANDS):
            c = _COHERENCE[bi]
            ci = np.sqrt(1.0 - c * c)
            gb = g[bi]
            rate = 6.907755 / (T[bi] * t_scale)
            step = np.exp(-rate / sr)
            env0 = np.exp(-rate * t_off)
            env = env0 * step ** k_idx
            nL = bank['left'][bi][i0:n]
            nI = bank['independent'][bi][i0:n]
            e = gb * env
            tL[i0:n] += e * nL
            tR[i0:n] += e * (c * nL + ci * nI)
        return tL, tR

    def blend(tL, tR):
        i = np.arange(n, dtype=np.float64)
        xarg = np.clip((i / sr - tx) / _FADE_SECONDS + 0.5, 0.0, 1.0)
        f = 0.5 - 0.5 * np.cos(np.pi * xarg)
        out = x.copy()
        out[0] = mL * (1.0 - f) + tL * f
        out[1] = mR * (1.0 - f) + tR * f
        return out

    tL, tR = render(1.0)
    out = blend(tL, tR)

    # One correction pass: land the broadband T20 on the target.
    measured = _t60_channel_mean(out, sr)
    if measured > 0.05:
        k = min(max(t60_target / measured, 0.6), 1.6)
        if abs(k - 1.0) > 0.05:
            tL, tR = render(k)
            out = blend(tL, tR)
    return out, tx


def condition_ir(x, sr, damping, t60_target, notch=True, enforce=True,
                 resynthesis=True, room_volume=300.0, seed=_DEFAULT_SEED,
                 target_energy=1.0):
    """Run the full conditioning chain; return (conditioned IR, info dict)."""
    x = np.atleast_2d(np.asarray(x, dtype=np.float64)).copy()
    raw_peak = float(np.abs(x).max())
    raw_energy_db = float(10.0 * np.log10((x ** 2).sum() / max(1, x.shape[0]) + 1e-20))
    if notch:
        x = irmetrics.notch_filter(x, sr, irmetrics.upsampler_notch_freqs(sr))
    x = _damping(x, sr, damping, t60_target)
    if enforce:
        x = enforce_decay(x, sr, t60_target * enforcement_looseness(t60_target))
    tail_start = 0.0
    if resynthesis:
        x, tail_start = resynthesise(x, sr, t60_target, damping, room_volume, seed)
    x = _fade_out_end(x, sr)
    x, g = _normalise_energy(x, target_energy)
    info = {
        'onset': irmetrics.onset(x),
        't60': _t60_channel_mean(x, sr),
        'applied_gain_db': float(20.0 * np.log10(max(g, 1e-9))),
        'raw_peak': raw_peak,
        'raw_energy_db': raw_energy_db,
        'tail_start': tail_start,
    }
    return x, info
