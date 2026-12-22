"""Run the Infinite Room ONNX reverb model over the factory presets.

CLI:
  python model_probe.py --model <onnx> --out <dir> [--presets] [--condition]
                        [--sensitivity] [--old-mapping] [--notch] [--no-tail]

--presets      run the 12 factory presets through the calibrated roommap
               mapping, print a metrics line per preset and save 48 kHz WAVs.
--condition    run the 12 presets through condition_ir (IRConditioner.h mirror)
               at the preset damping and at damping=0; report asked vs measured
               T60, hybrid-tail start, tail stereo correlation and the strongest
               tail peak after conditioning. The room volume driving the tail
               start comes from the mapped room (width*length*height).
--no-tail      with --condition, disable the hybrid tail step.
--notch        notch the k*fs/16 comb 3..21 kHz (RBJ notch, Q=30, forward) out of
               the IR before measuring (and before saving); use with --presets.
--old-mapping  additionally run each preset through the OLD plugin feature
               math (kept for reference) for a side-by-side compare;
               saves <name>_old.wav.
--sensitivity  report which of the 16 inputs move the tail.

Model I/O: input 'features' shape [1,16], output [1,2,120000] at 48 kHz.
"""
import os
import sys
import math
import time
import numpy as np
from scipy.io import wavfile

import irmetrics
import roommap

SR = 48000


def make_session(model_path):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(model_path, so, providers=['CPUExecutionProvider'])
    inp = sess.get_inputs()[0]
    outp = sess.get_outputs()[0]
    print('ONNX input', inp.name, inp.shape, '| output', outp.name, outp.shape)
    return sess, inp.name


def infer(sess, in_name, feat):
    f = np.asarray(feat, np.float32)[None, :]
    t0 = time.perf_counter()
    y = sess.run(None, {in_name: f})[0]
    dt = time.perf_counter() - t0
    return np.asarray(y).reshape(2, -1).astype(np.float64), dt


def old_plugin_features(t60, damping, src_x, src_y, mic_x, mic_y, size=1.0):
    """The plugin's original (non-physical) feature math."""
    absorption = damping * 0.8 + 0.1
    h = 3.0
    room_area = t60 * absorption * h / 0.161
    room_side = math.sqrt(max(room_area, 9.0))
    room_w = float(np.clip(room_side * (0.8 + src_x * 0.4) * size, 2.0, 25.0))
    room_l = float(np.clip(room_side * (0.8 + src_y * 0.4) * size, 2.0, 30.0))
    a = [float(np.clip(absorption * k, 0.01, 0.99)) for k in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2)]
    return [room_w, room_l, h, t60, a[0], a[1], a[2], a[3], a[4], a[5],
            src_x * room_w, src_y * room_l, 1.7, mic_x * room_w, mic_y * room_l, 1.5]


def _safe(name):
    return name.replace(' ', '_')


NOTCH_FREQS = irmetrics.upsampler_notch_freqs(SR)  # 3,6,9,12,15,18,21 kHz comb


def analyze(sess, in_name, label, wav_name, feat, asked, tag, out_dir, notch=False):
    ir, dt = infer(sess, in_name, feat)
    ir2, _ = infer(sess, in_name, feat)
    det = float(np.abs(ir - ir2).max())  # determinism on the raw model output
    meas = irmetrics.notch_filter(ir, SR, NOTCH_FREQS) if notch else ir
    peak = float(np.abs(meas).max())
    on = irmetrics.onset(meas)
    t60 = [irmetrics.schroeder_t60(meas[c], SR) for c in range(meas.shape[0])]
    tail = meas[:, -int(0.1 * SR):]
    tail_floor = 20.0 * np.log10(np.sqrt((tail ** 2).mean()) / (peak + 1e-20) + 1e-12)
    g = 0.891 / (peak + 1e-20)
    egain = 10.0 * np.log10(((meas * g) ** 2).sum(axis=1).mean() + 1e-20)
    corr = irmetrics.stereo_corr(meas)
    peaks = irmetrics.tail_peaks(meas, SR)
    pk = peaks[0] if peaks else (float('nan'), float('nan'))
    fed = float(feat[3])
    absv = float(feat[4])
    print("%-18s [%3s] inf=%4.0fms det=%.1e peak=%.3f onset=%5dsmp(%5.1fms) "
          "T60est L/R=%.2f/%.2f asked=%.2f fed=%.2f abs=%.3f tailfloor=%6.1fdB "
          "egain=%+5.1fdB corr=%+.2f ring=%5.0fHz+%4.1fdB"
          % (label, tag, dt * 1000.0, det, peak, on, on / SR * 1000.0,
             t60[0], t60[1], asked, fed, absv, tail_floor, egain, corr, pk[0], pk[1]))
    wavfile.write(os.path.join(out_dir, wav_name + '.wav'), SR,
                  (meas / (peak + 1e-20) * 0.9).T.astype(np.float32))


def run_presets(sess, in_name, out_dir, old_mapping, notch=False):
    os.makedirs(out_dir, exist_ok=True)
    print("\n--- 12 factory presets through the CALIBRATED room mapping (roommap.py) ---")
    if notch:
        print("    measuring on the 3..21 kHz comb-notched IR (--notch)")
    if old_mapping:
        print("    [old] lines use the original (non-physical) feature math")
    for p in roommap.PRESETS:
        name, decay, damping = p[0], p[1], p[2]
        src_x, src_y, mic_x, mic_y, size = p[4], p[5], p[6], p[7], p[10]
        feat_new = roommap.preset_features(p)
        analyze(sess, in_name, name, _safe(name), feat_new, decay, 'new', out_dir, notch)
        if old_mapping:
            feat_old = old_plugin_features(decay, damping, src_x, src_y, mic_x, mic_y, size)
            analyze(sess, in_name, name, _safe(name) + '_old', feat_old, decay, 'old', out_dir, notch)
    print("\nwrote WAVs to", out_dir)


# ---------------------------------------------------------------------------
# Input sensitivity
# ---------------------------------------------------------------------------
def _sens_t60(h):
    e = np.cumsum(h[::-1] ** 2)[::-1]
    e /= (e[0] + 1e-20)
    db = 10 * np.log10(e + 1e-20)
    i5 = np.argmax(db <= -5)
    i25 = np.argmax(db <= -25)
    return (i25 - i5) / SR * 3 if i25 > i5 else float('nan')


def _sens_tilt(h):
    t = h[int(0.3 * SR):int(1.5 * SR)]
    sp = np.abs(np.fft.rfft(t)) ** 2
    fr = np.fft.rfftfreq(len(t), 1 / SR)
    return 10 * np.log10(sp[(fr > 4000) & (fr < 12000)].sum() / sp[(fr > 125) & (fr < 500)].sum())


def _sens_onset(ir):
    a = np.abs(ir).max(axis=0)
    return int(np.argmax(a > 0.3 * a.max()))


def _sens_early_corr(a, b):
    n = int(0.05 * SR)
    return float(np.corrcoef(a[0, :n], b[0, :n])[0, 1])


def _sens_rel_diff(a, b):
    return 20 * np.log10(np.sqrt(((a - b) ** 2).mean()) / np.sqrt((a ** 2).mean()))


def run_sensitivity(sess, in_name):
    def run(f):
        return infer(sess, in_name, f)[0]
    base = [10.0, 14.0, 5.0, 1.8, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 3.0, 5.0, 2.0, 7.0, 9.0, 2.0]
    B = run(base)
    print("\n--- input sensitivity ---")
    print("Reference room: 10x14x5m, T60 1.8, abs 0.3, src(3,5,2) mic(7,9,2)")
    print("  base: T60 L/R=%.2f/%.2fs onset=%dsmp tiltHF-LF=%+.1fdB\n"
          % (_sens_t60(B[0]), _sens_t60(B[1]), _sens_onset(B), _sens_tilt(B.mean(0))))

    def show(label, f):
        Y = run(f)
        print("  %-44s T60=%.2f/%.2fs onset=%4d tilt=%+.1fdB | vs base: early50ms corr=%+.2f whole-IR diff=%+.1fdB"
              % (label, _sens_t60(Y[0]), _sens_t60(Y[1]), _sens_onset(Y),
                 _sens_tilt(Y.mean(0)), _sens_early_corr(B, Y), _sens_rel_diff(B, Y)))

    print("[T60 only]")
    for t in (0.5, 1.0, 3.0, 4.0):
        f = list(base); f[3] = t; show("T60=%s" % t, f)
    print("[absorption only 4-9]")
    for a in (0.05, 0.6, 0.95):
        f = list(base); f[4:10] = [a] * 6; show("abs=%s" % a, f)
    print("[per-band absorption tilt only: LF 0.1 / HF 0.9 vs LF 0.9 / HF 0.1]")
    f = list(base); f[4:10] = [0.1, 0.15, 0.3, 0.5, 0.8, 0.9]; show("dark room (HF absorbed)", f)
    f = list(base); f[4:10] = [0.9, 0.8, 0.5, 0.3, 0.15, 0.1]; show("bright room (LF absorbed)", f)
    print("[source position only]")
    for p in ((1.0, 1.0, 2.0), (5.0, 7.0, 2.0), (9.0, 13.0, 2.0)):
        f = list(base); f[10:13] = p; show("src=%s" % (p,), f)
    print("[mic position only]")
    for p in ((1.0, 1.0, 2.0), (5.0, 7.0, 2.0), (9.0, 13.0, 2.0)):
        f = list(base); f[13:16] = p; show("mic=%s" % (p,), f)
    print("[room size only, T60/abs fixed]")
    for d in ((4.0, 4.0, 2.6), (14.0, 19.0, 5.8)):
        f = list(base); f[0:3] = d; show("dims=%s" % (d,), f)
    print("[src-mic distance: same spot vs far]")
    f = list(base); f[10:13] = [7.0, 9.0, 2.0]; show("src==mic", f)


def run_condition_presets(sess, in_name, out_dir, tail=True):
    import condition
    os.makedirs(out_dir, exist_ok=True)
    print("\n--- 12 presets: knobs -> model -> condition_ir (IRConditioner.h mirror) ---")
    print("    hybrid tail: %s; T60est L/R, tail start, tail corr (0.3s+) and ring measured "
          "on the conditioned IR; two damping settings each" % ('on' if tail else 'off'))
    for p in roommap.PRESETS:
        name, decay, damping = p[0], p[1], p[2]
        src_x, src_y, mic_x, mic_y, size = p[4], p[5], p[6], p[7], p[10]
        r = roommap.map_knobs(decay, size, src_x, src_y, mic_x, mic_y)
        feat = r['features']
        room_volume = r['width'] * r['length'] * r['height']
        ir, _ = infer(sess, in_name, feat)
        for dmp in (damping, 0.0):
            y, info = condition.condition_ir(ir, SR, dmp, decay,
                                             hybrid_tail=tail, room_volume=room_volume)
            t60 = [irmetrics.schroeder_t60(y[c], SR) for c in range(y.shape[0])]
            errs = [(v - decay) / decay * 100.0 for v in t60]
            worst = max(errs, key=abs)
            tcorr = irmetrics.stereo_corr(y[:, int(0.3 * SR):])
            peaks = irmetrics.tail_peaks(y, SR)
            pk = peaks[0] if peaks else (float('nan'), float('nan'))
            print("%-18s [d=%.2f] asked=%.2f T60est L/R=%.2f/%.2f (worst %+5.1f%%) "
                  "tail=%5.1fms tcorr=%+.2f gain=%+5.1fdB ring=%5.0fHz+%4.1fdB"
                  % (name, dmp, decay, t60[0], t60[1], worst,
                     info['tail_start'] * 1000.0, tcorr,
                     info['applied_gain_db'], pk[0], pk[1]))
            peak = float(np.abs(y).max()) + 1e-20
            tag = 'd%02d' % round(dmp * 100)
            if not tail:
                tag += '_notail'
            wavfile.write(os.path.join(out_dir, _safe(name) + '_' + tag + '.wav'), SR,
                          (y / peak * 0.9).T.astype(np.float32))
    print("\nwrote WAVs to", out_dir)


def _get(args, flag, default=None):
    if flag in args:
        return args[args.index(flag) + 1]
    return default


def main(argv):
    args = argv[1:]
    model = _get(args, '--model')
    out_dir = _get(args, '--out')
    want_presets = '--presets' in args
    want_condition = '--condition' in args
    want_sensitivity = '--sensitivity' in args
    old_mapping = '--old-mapping' in args
    notch = '--notch' in args
    no_tail = '--no-tail' in args
    if not model or not (want_presets or want_condition or want_sensitivity):
        print(__doc__)
        return 2
    sess, in_name = make_session(model)
    if want_presets:
        if not out_dir:
            print('error: --presets requires --out <dir>')
            return 2
        run_presets(sess, in_name, out_dir, old_mapping, notch)
    if want_condition:
        if not out_dir:
            print('error: --condition requires --out <dir>')
            return 2
        run_condition_presets(sess, in_name, out_dir, tail=not no_tail)
    if want_sensitivity:
        run_sensitivity(sess, in_name)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
