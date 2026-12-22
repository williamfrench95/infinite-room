# Infinite Room — architecture

Version 2.1.0, Windows and macOS. A conditional neural generator produces a stereo
impulse response from room parameters; a zero-latency partitioned convolver
applies it. This document describes the signal flow, the threads, the life of an
impulse response, why the IR is conditioned the way it is, the decay
calibration, the acceptance gates, the known limits of the shipped model, and
the problems that shaped the design.

Key files: `Source/PluginProcessor.{h,cpp}` (orchestration, audio thread),
`Source/RoomMapper.h` (knobs → room → 16 features + calibration),
`Source/IRConditioner.h` (IR conditioning), `Source/ONNXEngine.{h,cpp}`
(inference), `Source/IRResampler.{h,cpp}` (r8brain resample),
`Source/OfflineRenderer.{h,cpp}` (export and harness share the real-time path),
`Source/ui/*` (theme, stage and controls). The build bundles the OFL fonts as
binary data (`InfiniteRoomFonts`) and links `juce_opengl` for the stage; see
`docs/BUILD.md`.

## Signal flow (audio thread, `processBlock`)

```
  input (stereo)
    |
    +--> dryBuffer  (kept at unity for the final mix)
    |
    v
  wetBuffer (copy of input)
    |
    v
  Focus              harmonic gate, transient suppression BEFORE the convolver
    |
    v
  Shimmer feedback   + previous block's octave-up wet (only while Shimmer > 0)
    |
    v
  Reverb core        fallback juce::dsp::Reverb  ---100 ms fade--->  RoomConvolver
    |                (fallback runs until the first neural room plays, then fades out
    |                 over 100 ms; each new room is a 150 ms equal-power crossfade of
    |                 impulse responses over the shared input history, see below)
    |
    v
  Shimmer voice      octave-up of the wet, 180 Hz high-pass, soft limiter: heard at 0.35 x
    |                amount and stored as next block's feedback (only while Shimmer > 0)
    v
  DC blocker         ~40 Hz one-pole high-pass
    |
    v
  Low cut / High cut  (only when "EQ Post-Reverb" is on)
    |
    v
  Movement           Rate / Depth: two opposed moving taps around a 0.4 ms centre, no dry
    |                copy (TailModulator; always runs, a near-identity at depth 0)
    v
  Pre-Delay          extra delay on top of the room's own propagation delay
                     (length changes crossfade two read heads over 30 ms)
    |
    v
  Stereo Width       mid/side on the wet signal (0.5 = as generated)
    |
    v
  Mix + Ducking + safety clip
       out = (1 - mix) * dry  +  mix * 10^(wetTrim/20) * duck * wet
       (dry is unity; the wet path is trimmed, default -6 dB; a knee soft clip
        above |0.8| is a ceiling-only safety, transparent below it)
    |
    v
  output (stereo)
```

The audio thread never locks or allocates. Rooms arrive through a spin try-lock
inside `RoomConvolver::process()`; if the lock is busy the room waits a block.

## The convolver (`RoomConvolver.h`)

`juce::dsp::Convolution` was replaced after measuring what a DAW's 64-sample
blocks do to it: its non-uniform engine computes a whole tail partition
inside one callback (about 0.9 ms for a 2.5 s room at 44.1 kHz), and a room change
runs two or three engines whose bursts land in the same 1.45 ms budget. That is an
overrun, and the host plays overruns as crackles.

The replacement splits the impulse response into a 64-tap direct segment, two
uniformly partitioned sections computed on the audio thread (64-sample partitions
to 23 ms, 512-sample partitions to 186 ms; each chunk's output is computed at its
first sample from history already in hand, so latency is 0 and each burst is tens
of microseconds), and a tail of 4096-sample partitions computed on a worker
thread. The tail for output chunk *c* needs input only up to chunk *c-2*, so the
worker has a full chunk (93 ms) of slack; a missed deadline costs the tail of one
chunk and is counted (`getTailUnderruns`), never a click or a crash. Offline
renders set the plugin non-realtime, which makes the tail synchronous and exact.

Input histories are frequency-domain rings shared by all rooms. A new room is a
`Room` object (partition spectra) built by the producer thread; the audio thread
takes it wait-free and crossfades equal-power over 150 ms between the outputs of
the old and the new spectra over the *same* history. The new room is therefore
applied to everything already played, so the tail never restarts from silence and
there is no install detection, padding or reset. Rooms the audio thread retires
are freed by the regeneration timer (`collectGarbage`).

`InfiniteRoomRender --conv-test` checks the convolver against a double-precision
direct convolution (relative RMS error 3e-7 in steady state; the fade matches a
crossfade of the two exact convolutions to 3e-5). `InfiniteRoomHostTest --stress`
runs the built VST3 at a host block size while moving the room every 100 ms and
reports processBlock timing percentiles and blocks over budget.

## Audio smoothing

The audio path never clicks, zippers or dips when a control moves. Mix, wet level,
width, low/high cut and the ducking amount are `juce::SmoothedValue`s ramped per
sample over 20 ms. Pre-delay length changes are not jumped: two read heads
crossfade over 30 ms. Room changes crossfade the old and new impulse responses equal-power over 150 ms
on a shared input history (above), and the synthesised tail reuses the same
fixed-seed noise so successive rooms stay coherent and the fades between them do
not flutter.

**Movement (Rate / Depth).** The wet signal passes through a short delay line
read by two taps that move in opposite directions around a 0.4 ms centre. Their
average keeps the tail's timing while each tap's pitch wanders by a few cents; the
opposite motion cancels most of the perceived vibrato and the channels move a
quarter cycle apart. Depth maps to an excursion of up to 2.5 ms, scaled down at
higher rates so the pitch deviation stays musical; a slow random component breaks
the periodicity. There is no dry copy, so nothing comb-filters, and the module
always runs so engaging it never switches a delay in or out.

**Shimmer.** A feedback loop through the room: the wet output is shifted up an
octave (granular, 100 ms Hann grains), low-passed at 4 kHz, high-passed at 180 Hz,
soft-limited, and added to the next block's convolver input at 0.6 x amount; it is
also heard directly at 0.35 x amount. Each pass through the room climbs another
octave and dissolves into the tail, which is what a shimmer is. The room is
unit-energy so the loop gain stays below one; the limiter bounds it for resonant
material.

## Visual meters

`processBlock` fills a lock-free `VisualMeters` struct that the UI reads without
locking. It carries the dry RMS, the wet RMS, the wet level in four bands (one-pole
crossovers at 250 Hz / 1 kHz / 4 kHz), and a 16-slot ring of the most recent
dry-input transients — each a stream time and a linear level — detected by a
fast/slow envelope ratio (2 ms vs 80 ms, 50 ms refractory). The times are on the
audio clock (`getStreamTimeSeconds`, from a sample counter), so the stage can place
a wavefront at the exact moment a transient occurred and align its arrival at the
listener with the IR's own onset. `INFINITE_ROOM_AUTOPLAY=<wav>` (standalone) loads
and loops a file at the first `prepareToPlay`, so the meters and stage can be driven
without a DAW.

## Thread map

| Thread | Role |
|---|---|
| Audio (`processBlock`) | Fallback reverb / RoomConvolver (direct + two sections, tail read, room fades, wait-free room hand-off), post DSP, mix. Detects parameter changes and sets the regen flag. |
| Tail worker | Inside `RoomConvolver`. Computes 4096-sample tail partitions one chunk ahead of the audio thread (93 ms of slack at 44.1 kHz). |
| Regeneration timer | A 50 ms `HighResolutionTimer` created once in the constructor (never from the audio thread). Polls the pending flag; generates at most once per 100 ms while changes keep arriving, and the last change always lands. Skips identical feature vectors. If only damping/reverse/host-rate changed, it re-conditions the cached raw model output instead of re-running the model. |
| Inference | Inside `ONNXEngine`. Runs the ONNX session on a dedicated worker; its completion callback conditions the IR, resamples it to the host rate, and parks it for the audio thread. |
| Model-load | One-shot, started at the first `prepareToPlay`. Loads the 139 MB ONNX session and runs a warm-up inference. |
| Export | One-shot per WAV export; drives `OfflineRenderer`. |
| Message | UI, the editor's 30 Hz refresh timer (status/engine pill/decay), and the 25 Hz preset-morph timer. |

## The life of an impulse response

1. **Change detected (audio thread).** `parametersChanged()` compares decay,
   damping, size, source/mic positions and reverse against their last values
   (small dead-bands so tiny jitter does not trigger); a change calls
   `requestRegeneration()`, which sets an atomic pending flag.

2. **Throttle (regen timer).** Every 50 ms `regenTimerTick()` returns unless a
   change is pending, the model is loaded, no generation is in flight, and at
   least 100 ms have passed since the last one. Dragging the XY pad therefore
   streams IRs at up to ~10 Hz and the final position always renders.

3. **Map (regen timer).** `ir::mapKnobsToRoom()` turns the knobs into a room in
   metres and seconds inside the model's training manifold, then
   `ir::roomToFeatures()` lays out the 16-value feature vector:
   `[w, l, h, t60, absorption x6, src_xyz, mic_xyz]`.

4. **Skip / cache (regen timer).** If the feature vector and the conditioning
   key are identical to last time, nothing happens. If the features match but
   damping / reverse / host rate changed, the cached raw model output is
   re-conditioned without touching the model. Otherwise the model runs.

5. **Inference (inference thread).** `ONNXEngine::generateIR` runs the session
   (`features` `[1,16]` → output `[1,2,120000]`, i.e. a stereo 2.5 s IR at
   48 kHz). The raw output is cached (for step 4) and handed to conditioning.

6. **Condition (inference thread, 48 kHz).** `ir::conditionIR()` runs the full
   chain (below), measures onset and Schroeder T60, and stores a copy for the
   UI waveform. If Reverse is on, the buffer is reversed.

7. **Resample and build (inference thread).** `IRResampler` (r8brain) converts
   the conditioned 48 kHz IR to the host sample rate; mono output is duplicated
   to stereo. `RoomConvolver::buildRoom` turns it into a `Room` (direct taps and
   partition spectra) and `queueRoom` parks it under a spin lock. The IR
   generation counter is bumped here.

8. **Fade (audio thread).** `RoomConvolver::process` takes the queued room under
   a try-lock. If no room is playing it starts at once (the fallback reverb fades
   out over 100 ms); otherwise it becomes the *next* room and, as soon as the tail
   worker has produced a chunk for it, the outputs of the current and next spectra
   over the shared input history crossfade equal-power (cos/sin) over 150 ms. A
   further room is accepted only once the fade has finished, so a fast pad drag
   becomes a chain of smooth fades, never a pile-up.

9. **Fallback hand-off.** Once the convolver reports an IR longer than the
   64-sample silent placeholder, `neuralIRActive` flips true and the algorithmic
   fallback reverb crossfades out over 100 ms.

At start-up a silent 64-sample IR is loaded before `prepare()` so the convolver
never passes the dry signal through while the model loads.

## Why the IR is conditioned (`IRConditioner.h`)

Every IR passes through `conditionIR()` at 48 kHz, before resampling. Each step
exists for a concrete, measured reason:

- **Notch comb at multiples of fs/16 (3, 6, 9, 12, 15, 18, 21 kHz).** The V4.2
  generator's stride-2 `ConvTranspose1d` upsampling stages leave a comb of narrow
  tonal lines at every multiple of fs/16 in the tail, decaying far slower than the
  room; which lines dominate depends on the room and the source/mic positions.
  Seven narrow RBJ notches (Q = 30) remove the whole comb up to 21 kHz at no
  audible cost.

- **Damping filter.** The model ignores its per-band absorption inputs — the
  training data held six identical absorption values — so Damping cannot be a
  model input. It is realised here: the IR is split with a one-pole low-pass, the
  high band is given an extra exponential decay so highs die up to twice as fast
  as the broadband tail at full damping, and the split frequency itself falls
  from 20 kHz to 2 kHz as damping rises.

- **Decay enforcement.** The model's late tail is a slowly decaying floor (about
  a 10 s slope for a 1 s room) whose level rises as the mic gets closer to the
  source, so without this step the audible decay depended on distance and
  overshot the knob. The channel-mean RMS envelope (20 ms windows, 10 ms hop,
  100 ms smoothing, in dB) is compared with a target line that starts at its own
  level 50 ms after the onset and falls 60 dB per T60; wherever the envelope is
  above the line a smooth cut is applied. Nothing before the reference point and
  nothing already below the line is touched — the early reflections are
  untouched. Measured decay now lands within about 10 % of the knob for rooms of
  0.8 s and longer at any source/mic distance.

Short targets get a looser line: enforcing exactly at the target makes the Schroeder T20 of a front-loaded small-room IR read about 0.6× the target, so the enforced decay is 1.5× the knob at 0.3 s, 1.2× from 0.6 to 1.0 s, and tapers to exact by 1.5 s (`ir::enforcementLooseness`, mirrored in `tools/analysis/condition.py`). Measured over sizes 0.5–2.0 and several placements, T20 lands within about 10 % of the knob from 0.4 s upward.

- **Hybrid tail.** The model keeps the direct sound and the early reflections;
  from a room-size-dependent mixing time (40–150 ms, `0.03 + 0.0025·√V` s clamped,
  V the room volume in m³) the diffuse tail is replaced by band-shaped noise with
  a fixed seed. An 8-band Linkwitz–Riley split; each band's level is matched to
  the model's own level around the crossover, its decay is the target T60 times a
  physical profile (lows up to 1.25×, highs down to 0.5×, and damping shortens the
  highs further), and left/right share a frequency-dependent coherence (0.6 in the
  low band down to 0.05 in the highs). A 40 ms raised-cosine join blends model and
  tail, then one correction pass scales the band decays so the broadband Schroeder
  T20 lands on the target. Why: after the notch comb the model's tail still carried
  a finer comb of tones every ~1.5 kHz (+16 to +25 dB) heard as grain, and because
  each generated IR was a different noise realisation, morph crossfades between
  successive IRs fluttered; the fixed-seed synthesised tail has neither problem —
  only the per-band envelopes change from room to room. Measured: the strongest
  residual tail line drops from +21…+38 dB to about the noise floor (~+11 dB),
  decay lands within ~5 % of the knob, and the twelve presets pass every sweep gate
  twice. `getTailStartSeconds()` reports the mixing time for the decay display; the
  tail can be disabled per IR (`ConditionerSettings::hybridTail`) and via the
  toolkit's `--no-tail`.

- **Unit-energy normalisation (per channel).** Peak normalisation gave a booth
  and a cathedral the same peak but ~6 dB different loudness and up to +21 dB of
  gain, so the wet path ran hot. Scaling to unit energy per channel gives unity
  RMS gain for noise-like input in every room, so rooms match in loudness and the
  wet path is not hot.

- **The direct-sound onset is kept.** The onset is not trimmed: it is the
  room's physical pre-delay and the thing that makes source and mic position
  audible.

## Knobs to room (`RoomMapper.h`)

The training generator sampled room dimensions uniformly in
[3, 15] x [3, 20] x [2.5, 6] metres, chose a target T60, and derived one energy
absorption coefficient with `pyroomacoustics.inverse_sabine(t60, dims)`,
repeated in all six absorption slots; source and mic sat at least 0.5 m from
every wall. The mapper reproduces exactly that manifold:

- **Size** sets the dimensions inside the training range (`sizeToDimensions`).
- **Decay** sets T60. Absorption is `inverseSabine(T60, dims)`. If a room cannot
  physically reach the requested decay (absorption would exceed 0.99), it clamps
  and reports the achievable decay.
- **Positions** are placed in metres with a 0.5 m wall margin and forced at least
  0.5 m apart (the model was never trained on a mic sitting on the source).
- **Damping and Reverse never reach the model.** They are IR conditioning only.

The model responds to decay, size and positions.

## Decay calibration

Even with consistent inputs the shipped model's early decay does not equal the
T60 it is fed (longer for mid and large rooms, shorter for the smallest).
`RoomMapper.h` carries a measured response table (`ir::calib::kMeasured[6][8]`):
the model's **natural early decay** for a grid of six Size-knob values (`kSizes`)
x eight fed-T60 values (`kFed`) — Schroeder T20x3 (mean of L/R) after the fs/16
notch comb and with the late floor removed (decay enforcement run at a loose
2x the fed value, so the number reflects the model's own early decay, which
enforcement then only trims). `fedT60ForTarget(size, target)` inverts that table
so the natural early decay lands on the knob; `expectedMeasuredT60` is the
forward direction, used when a room is physically clamped. Targets below the
table floor (about 0.2 s for a booth) are fed the minimum and read about 0.2 s —
that is the model's genuine minimum room.

**Regenerating the table.** `tools/analysis/calibrate_t60.py` drives the ONNX
model over the `kSizes` x `kFed` grid using the consistent mapping
(`roommap.knobs_to_features`), measures each output with `irmetrics.schroeder_t60`
(T20x3, notch comb, late floor removed), and prints the `kMeasured[][]` literal
to paste back into `RoomMapper.h`. Re-measure and paste whenever the shipped
model changes. `tools/analysis/condition.py` mirrors the C++ conditioner so the
Python measurements match the plugin; see `tools/analysis/README.md`.

## Acceptance gates

Run by `InfiniteRoomRender --sweep`:

1. A 20 ms burst through Cathedral has wet energy above −40 dB at 1.5 s after the
   burst (the tail survives).
2. All twelve presets: measured T20x3 decay (Schroeder) within
   `max(25 % of target, 0.12 s)` of the target, where the target is the Decay
   knob, or the Sabine-limited value when the room cannot physically reach the
   knob.
3. Wet-only pink noise within ±3 dB of the dry input RMS at 100 % mix (loudness
   is consistent, the wet path is not hot).
4. No narrowband tail peak above +15 dB across the notch-comb frequencies after
   conditioning (the upsampler comb is gone).
5. Reported latency equals the convolver's latency (0).
6. Plugin state round-trips (save, load, same feature vector).

Current sweep: all twelve presets pass all six gates. G1 reads −6.4 dB for
Cathedral and +8.5 dB for Ambient at 1.5 s; decay is within 6.1 % of the target and
loudness within 1.4 dB of the dry signal on every preset; with the hybrid tail the
strongest residual tail line sits near the noise floor (about +11 dB above the local
median, down from +21…+38 dB before); latency is 0; state round-trips.

## Known limitations of the shipped model

- **Per-band absorption is ignored.** The model was trained on six identical
  absorption values, so it has no per-band frequency control. Damping is done as
  a filter on the IR instead.
- **Upsampler comb.** The generator emits a comb of narrow lines at every
  multiple of fs/16 (3–21 kHz). These are removed by the conditioning notches,
  not by the model.
- **Slow late floor.** The raw tail ends in a slowly decaying floor whose level
  rises as the mic approaches the source. Decay enforcement removes it; without
  that step the audible decay would depend on distance.
- **Left/right level asymmetry.** The raw output carries a consistent small L/R
  level imbalance. Energy normalisation uses the per-channel mean and a single
  gain, so the relative imbalance is preserved, not corrected.
- **Minimum room.** The smallest room the model produces is about 0.2 s. Decay
  targets below the calibration floor (about 0.2 s for a booth) are fed the
  minimum and read about that; the sweep judges physically clamped presets
  against the achievable value.

## User interface

The editor is a single dark window, resizable at a fixed 1000 : 712 aspect, drawn
with vectors and one warm light (`Source/ui/Theme.h`). The look — night glass
lit from the upper left at 24°, one amber hue, bundled OFL fonts (Archivo, Familjen
Grotesk, JetBrains Mono) — and its brief are in `docs/DESIGN.md`. Plugin and standalone share the layout and differ only in
the footer.

- **Header** — title, preset selector with prev/next and a Morph toggle
  (`getPresetParameter`/`setPresetParameter`, `applyPreset`, `morphToPreset`), and
  an engine pill showing the execution provider (`getExecutionProviderName`),
  inference time (`getLastInferenceMs`) and CPU load (`getCpuLoadPercent`).
- **Stage** (`Source/ui/RoomStage`, OpenGL) — a live 3D
  glass room from `getCurrentRoom()`: source and listener dragged on the floor
  (writing `src_x/src_y` and `mic_x/mic_y`), wavefronts spawned from the dry-input
  transients in the visual meters, a diffuse haze whose brightness is the wet level
  per band. It owns an
  `OpenGLContext`; when a context cannot be created it falls back to a 30 Hz 2.5D
  software wireframe (no haze).
- **Decay view** (`Source/ui/DecayView`) — the IR envelope in dB from
  `copyDecayCurveForDisplay()`, with the enforcement target line and a tail marker
  at `getTailStartSeconds()`.
- **Knobs** in three groups — ROOM, OUTPUT (including the Wet level knob) and
  TEXTURE — plus a morph-pad strip (`updateMorphPad`) and, in standalone only, a
  file-player footer (`Source/ui/FilePlayerBar`).

Motion is eased throughout (docs/DESIGN.md §5); a "Motion" chip in the footer
(the `uimotion` parameter, stored with the session, not automatable) turns the
ambient animation off while keeping information motion such as wavefronts.
`--ui-snapshot` (below) renders the 2D layer headless;
the OpenGL stage needs the on-screen screenshot tool (below).

## Loading the ONNX Runtime (`ONNXEngine::ensureRuntimeLoaded`)

The plugin does not link `onnxruntime.lib`. On Windows the library that ships next to the
binary is loaded by absolute path (`LoadLibraryExW` with `LOAD_WITH_ALTERED_SEARCH_PATH`),
`OrtGetApiBase` is resolved from that module, the API table for `ORT_API_VERSION` is checked
for null, and the C++ wrapper is bound to it with `Ort::InitApi` (`ORT_API_MANUAL_INIT`). The
execution-provider entry points (`OrtSessionOptionsAppendExecutionProvider_DML` and the CUDA
one) are resolved from the same module handle, never from `GetModuleHandle("onnxruntime.dll")`.

The reason is a host-process fact that the standalone never shows: Windows 11 ships its own
`onnxruntime.dll` in `System32` (an older API version, no DirectML provider). A plugin DLL's
implicit imports resolve through the *host's* search order, which reaches `System32` before the
plugin's folder, so an import-library link bound the plugin to the inbox runtime, `GetApi(18)`
returned null and the model-load thread crashed Ableton Live 12.4 on the first call (Live
itself sidesteps the same trap by naming its runtime `onnxruntime_abl.dll`). Two modules with
the same base name may coexist when their full paths differ, which is what the explicit load
relies on. If no usable runtime is found the engine reports the reason through the status pill
and the plugin runs on the fallback reverb instead of crashing.

On macOS and Linux the same mechanism uses `dlopen` with an absolute path on the runtime
shipped with the binary (`libonnxruntime.1.18.1.dylib` / `libonnxruntime.so`), looked up next
to the binary and in the bundle's `Contents/Resources`; `OrtGetApiBase` and the CoreML provider
entry point (`OrtSessionOptionsAppendExecutionProvider_CoreML`) are resolved with `dlsym` from
that same handle. Nothing is linked against the dylib, so there is no rpath or install-name
editing, and copying the dylib into `Contents/Resources` is all a bundle needs.

`InfiniteRoomHostTest` (see BUILD.md) loads the built VST3 the way a DAW does and fails if the
plugin does not reach a neural engine, so this cannot regress silently.

## Diagnostics

- **`INFINITE_ROOM_DUMP_IR=<dir>`.** When this environment variable names a
  directory, the plugin writes every generated IR into it as 48 kHz 32-bit float
  WAV — both the raw model output (`ir_NNN_raw.wav`) and the conditioned IR
  (`ir_NNN_conditioned.wav`) — so the in-plugin path can be analysed offline.
- **`InfiniteRoomRender --ui-snapshot <out.png> [--preset <index|name>] [--as-standalone] [--wait-ir] [--scale 1|2]`.**
  Renders the editor to a PNG without a display, for UI review; `--as-standalone`
  shows the file-player footer.
- **`tools/analysis/`.** `condition.py` mirrors the C++ conditioner (including the
  hybrid tail: `synthesise_tail`, `_lr4_split`, `_noise_bank`),
  `calibrate_t60.py` regenerates the calibration table, `irmetrics.py` measures
  IRs, `model_probe.py` runs the model over the presets (`--no-tail` to disable
  the hybrid tail), and `simulate_reload.py` reproduces the old engine-swap tail
  loss. See `tools/analysis/README.md`.

## Problems found and fixed

**Perpetual regeneration.** A never-stopping 200 ms timer reloaded the impulse
response about five times a second, and each reload restarted the convolver's
crossfade, so no tail ever survived. It is now a 50 ms timer that generates only
when a change is pending and at least 100 ms have passed, skips identical feature
vectors, and lets the last change always land.

**Non-physical room mapping.** The old feature math effectively sent the model a
3 m cube for every preset, off the training manifold. `RoomMapper` now maps Size
to dimensions inside the trained range, Decay to a Sabine-consistent absorption,
and places source and mic in metres with the trained margins.

**Hot wet path.** Peak normalisation made the wet signal 14–21 dB hot and varied
loudness room to room. Conditioning now normalises to unit energy per channel,
so loudness is consistent and the wet path sits at a sane level.

**Wrong latency report.** The plugin reported 512 samples of latency for a
zero-latency engine. It now reports 0, which `RoomConvolver` guarantees (the
first 64 taps run in the time domain).

**Model missing from the install.** The installed VST3 shipped without the model,
so it ran the fallback reverb in the DAW. The build now copies
`reverb_model_v7.onnx` into `Contents/Resources`, and `install-vst3.ps1` refuses
to install a bundle that lacks it.

**Abrupt transitions and a reload race.** The fallback-to-neural switch was
abrupt, and the reload path had a wake-up race. The fallback now crossfades out
over 100 ms, IR generation is throttled and single-flight, and the hand-off to
the audio thread is a wait-free try-lock.

**Start-up double-generation.** The ONNX session reported loaded before the
model-load thread's own forced regeneration request had run, so the first block's
parameter change and the load thread both generated the same first IR; the second
engine swap cut the tail once at start-up (the log showed this on 32 of 115
renders). `regenTimerTick()` now also waits for `modelLoading` to be false, so the
load thread fully finishes (session, warm-up, worker) before the first IR is
generated — one IR at start-up, not two.

**Export differed from real time.** Export used a different code path. It now
renders through `OfflineRenderer`, which drives a private processor instance
block by block, so export equals real time by construction — and the same class
powers the `InfiniteRoomRender` harness.
