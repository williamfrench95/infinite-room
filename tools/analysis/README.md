# Infinite Room analysis toolkit

Small Python tools for measuring the neural reverb model's impulse responses
and for validating the room-mapping contract the plugin uses. These are the
measurements behind the model diagnosis (feature mapping, upsampler tones,
late-tail floor, engine-reload tail loss).

## Requirements

```
pip install -r requirements.txt
```

- numpy
- scipy
- onnxruntime (CPU provider is enough)

Everything targets Python 3.x and is ASCII-only, pure functions where it can be.

## Tools

### irmetrics.py
IR measurement library plus a CLI. Functions: `load_wav`, `schroeder_t60`
(T20 x3), `band_t60_table` (octave bands 125 Hz .. 16 kHz, per channel),
`onset` (first sample within 30 dB of the peak), `energy_db`, `tail_peaks`
(narrowband tail peaks vs a +-300 Hz median), `stereo_corr`, and `summarize`.

```
python irmetrics.py <wav-or-directory> [--json out.json]
```

Prints one metrics line per WAV; with `--json` also dumps the per-file
`summarize` dicts.

### roommap.py
Python mirror of the C++ room mapping (`Source/RoomMapper.h`). This is the
contract: six user knobs -> the 16 geometry features the ONNX model consumes.

- `room_dims(size)` -> width, length, height
- `inverse_sabine(t60, w, l, h)` / `sabine_t60(w, l, h, absorption)`
- `fed_t60_for_target(size, target)` / `expected_measured_t60(size, fed)` --
  the T60 calibration. The shipped model decays a little longer than the T60
  it is fed, so `fed_t60_for_target` inverts a measured response grid
  (`CALIB_MEASURED`, mirror of `ir::calib::kMeasured`) to feed the value that
  lands the *measured* decay on the knob.
- `map_knobs(decay, size, srcX, srcY, micX, micY)` -> dict with dims,
  `t60_target` (the ask), `t60_model` (the calibrated fed value), absorption,
  positions and the 16-value feature vector
- `knobs_to_features(...)` -> the 16 floats (feeds the calibrated value)
- `features_for_fed(size, fed, ...)` -> features feeding a raw T60, no
  calibration (used by `calibrate_t60.py`)
- `PRESETS` and `preset_features(preset)` for the 12 factory presets

Run it directly to dump every preset's target/fed/absorption:

```
python roommap.py
```

### model_probe.py
Runs the ONNX model over the presets and reports per-preset metrics.

```
python model_probe.py --model <onnx> --out <dir> --presets [--notch] [--old-mapping]
python model_probe.py --model <onnx> --out <dir> --condition
python model_probe.py --model <onnx> --sensitivity
```

`--presets` runs the 12 presets through `roommap`, prints a metrics line each
(inference ms, determinism, peak, onset, T60 est L/R vs asked, fed T60,
absorption, tail floor, energy gain dB, stereo corr, strongest tail peak) and
writes 48 kHz float WAVs to `--out`. `--notch` notches the k*fs/16 comb
(3, 6, 9, 12, 15, 18, 21 kHz; RBJ notch Q=30, forward cascade) out of the IR
before measuring and before saving. `--condition` runs each preset through
`condition_ir` (the full IRConditioner chain) at the preset damping and at
damping=0, reporting asked vs measured T60, the hybrid-tail start, the tail
stereo correlation (0.3 s onward) and the strongest tail peak after
conditioning; the tail-start room volume is the mapped room's
width*length*height. Add `--no-tail` to disable the hybrid tail step. `--old-mapping` additionally runs each preset through the
plugin's original, non-physical feature math and writes `<name>_old.wav`.
`--sensitivity` reports which of the 16 inputs move the tail.

Model I/O: input `features` shape `[1,16]`, output `[1,2,120000]` at 48 kHz.

### condition.py
Python mirror of `Source/IRConditioner.h`: the full pre-convolver chain, at
the model's 48 kHz.

- notch the k*fs/16 upsampler comb (RBJ, Q=30, forward cascade)
- damping: one-pole low/high split (fc = 20000*0.1^damping), the high band
  given extra exponential decay so highs die up to 3x faster
- decay enforcement: pull the smoothed late envelope down to the requested
  exponential wherever it sits above the target line (early part untouched)
- hybrid tail: keep the model's direct sound and early reflections, then replace
  the diffuse tail with decorrelated shaped noise from a fixed seed. The tail
  starts at a room-volume-dependent mixing time (40-150 ms), matches the model's
  per-octave level and an exactly exponential per-band decay (target T60 scaled
  longer for lows and shorter for highs, damping shortening the highs further),
  joins the model with a 40 ms raised-cosine crossfade, and gets one correction
  pass so the broadband Schroeder T20 lands on the target.
- energy normalisation to unit mean per-channel energy

`condition_ir(x, sr, damping, t60_target, ..., hybrid_tail=True,
room_volume=300.0, seed=...)` returns the conditioned IR and an info dict
(onset, Schroeder T20x3 channel mean, applied gain dB, `tail_start`). The tail
math is exposed as `synthesise_tail`, `_lr4_split`, `_noise_bank` (a bit-exact
mirror of the C++ xorshift32 noise generator).

### calibrate_t60.py
Regenerates the T60 calibration grid that `roommap.fed_t60_for_target` (and
`ir::calib::kMeasured` in `Source/RoomMapper.h`) invert. The grid is the
model's natural early decay with only the late floor removed: for each
`CALIB_FED` value at each `CALIB_SIZES` knob, feed it through the consistent
mapping, notch the k*fs/16 comb, run `enforce_decay` with target = 2*fed (strips
the slow late floor while keeping the natural early decay), no damping, then
measure the mean-of-L/R Schroeder T20x3. Enforcing at the actual target would
pin the measurement to the knob and make calibration meaningless, hence the 2x.
Prints the grid (rows = size, cols = fed) plus its diff against the current
table. Run it when the model changes and paste the rows into both
`RoomMapper.h` and `roommap.py`.

```
python calibrate_t60.py --model <onnx> [--out grid.csv]
```

### simulate_reload.py
Reproduces the JUCE engine-swap tail loss. Convolves two noise bursts through
a saved IR both cleanly and as if the convolver were reinstalled from scratch
every `--period` seconds with a `--fade` crossfade.

```
python simulate_reload.py <ir.wav> [--period 0.2] [--fade 0.05] [--out dir]
```

Prints the wet-level envelope table and writes three WAVs (dry, correct
convolution, reloaded) to `--out` (default: a `sim/` folder next to the IR).

## Typical run

```
python model_probe.py --model ../../Resources/reverb_model_v7.onnx \
    --out /tmp/probe --presets --notch
python irmetrics.py /tmp/probe
python simulate_reload.py /tmp/probe/Cathedral.wav
python calibrate_t60.py --model ../../Resources/reverb_model_v7.onnx
```
