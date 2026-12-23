# Architecture

A network generates impulse responses in the background and a convolver plays them. Most of
the design follows from two constraints: the audio thread may never wait, and the network's
output is not good enough to play as it is.

## Threads

| Thread | Work |
|---|---|
| Audio | `InfiniteRoomProcessor::process`: convolution of the first 8192 samples of the response, effects, mix |
| Tail worker | The rest of the convolution, one 4096-sample partition ahead (`TailConvolver`) |
| Generator timer | Every 50 ms: has a control changed, and is the network free? (`RoomGenerator`) |
| Inference | Network, conditioning, resampling and partitioning (`InferenceEngine`) |
| Model loader | Once, at the first `prepareToPlay` |
| File reader, export | Standalone file player and offline rendering |
| Message | Interface, preset morphs |

The audio thread shares three things with the others:

- **Parameters** are atomics.
- **Rooms** are pointers behind a spin lock. The audio thread only tries the lock; if it is
  taken, the room waits a block. Rooms it is done with are freed by the generator timer.
- **The tail** goes through two rings with atomic counters. The worker polls for new input,
  because waking it would take a mutex on the audio thread.

## Signal path

```
input -> Focus -> [+ shimmer feedback] -> convolver -> shimmer -> DC and tone filters
      -> movement -> pre-delay -> width, ducking, mix with the dry signal -> soft clip
```

Until the first room is ready an algorithmic reverb plays in the convolver's place, and fades
out over 100 ms. Every continuous control is smoothed. Pre-delay changes crossfade two read
heads instead of moving one. Blocks are cut into pieces of 512 samples at most, so shimmer's
20 ms feedback loop is the same at every host block size.

**Shimmer** returns an octave to the convolver's input at 0.6. The room has unit energy, so the
loop dies away. `OctaveUp` splits the signal into 128 complex bands and doubles the phase in
each. The usual method, a delay line read at twice the speed with two overlapping heads, was
the first version. Its heads jump by a fixed 100 ms, so it could only produce the octave of
notes with a whole number of cycles in that time. Other notes came out as two wrong pitches
that beat, and each pass round the loop added more.

**Movement** averages two taps whose delays move in opposite directions by up to 2.5 ms. It
is a gentle moving comb filter without a dry copy, more subtle than a chorus.

## The convolver

A 2.5 s response at 44.1 kHz has 110,000 taps, and at 64 samples a block has 1.45 ms.
`RoomConvolver` splits the response:

| Taps | Method | Where |
|---|---|---|
| 0–63 | direct | audio thread |
| 64–1023 | 15 partitions of 64 | audio thread |
| 1024–8191 | 14 partitions of 512 | audio thread |
| 8192– | partitions of 4096 | worker |

A partition of P samples that starts at P or later needs only input that is already complete,
so nothing adds latency. The tail starts at twice its partition size, which gives the worker
one partition, 93 ms, to deliver. If it does not, the tail drops out for that chunk with its
edges smoothed, and `getTailUnderruns()` counts it. Offline renders compute the tail inline.

The input spectra are kept once and shared by all rooms. Changing rooms means computing two
outputs from one history and crossfading them with equal gain over 150 ms. The next room is
taken when the fade is done, so a fast drag on the morph pad is a chain of fades. Rooms are built
from the same noise, so neighbours are alike and equal gain keeps the level steady. Between
very different rooms, or into a reversed one, it can dip by up to 3 dB in the middle.

`juce::dsp::Convolution` was the first choice. Its non-uniform engine computes a whole tail
partition inside one callback, about 0.9 ms, and runs two or three engines during a change.
Those bursts overran the deadline and crackled.

## From knobs to a room

1. `RoomGenerator` notices a change and starts at most one generation every 100 ms. The last
   change always gets through.
2. `RoomMapper` turns the knobs into a room like those in the training set. Size gives the
   dimensions, and absorption follows from decay and dimensions by Sabine's formula. The
   network's decay is not quite the T60 it is given, so a measured table is inverted to find
   the value to give it.
3. The network returns 120,000 stereo samples at 48 kHz.
4. `IRConditioner` corrects them, see below.
5. r8brain resamples to the host's rate, and `RoomConvolver` transforms the partitions.

If only damping, reverse or the sample rate changed, the network's last output is reused.

## Conditioning

| Step | Why |
|---|---|
| Notches at multiples of fs/16 | The generator's strided transposed convolutions leave tones there that outlast the room |
| Damping filter | The network cannot absorb highs and lows differently, see [training](../training/README.md) |
| Decay enforcement | The raw tail falls too slowly, and more so with the mic near the source |
| Resynthesis from noise | The network repeats itself every 768 or 1024 samples, heard as metal, and after the notches a finer comb of tones remained, heard as grain |
| 200 ms fade at the end | The response stops at 2.5 s whatever the decay |
| Unit energy per channel | With equal peaks, rooms differed by 6 dB in loudness |

`Resynthesis` keeps the network's levels and replaces its waveform with noise in eight bands. For
the first 40–150 ms, depending on the room's volume, the noise follows the network's level in
each band and channel, averaged over about 4 ms. After that each band decays at its own rate.
The channels are more alike in the lows than in the highs. The noise is always the same, so
successive rooms stay coherent and fades between them do not flutter.

The repetition shows as a peak in the autocorrelation of the first part of the response, after
flattening its spectrum. The peak was 0.13 to 0.26 at the same two lags in eight of ten presets.
Now none has a peak there, and the largest anywhere is 0.12; plain noise gives 0.06 to 0.10.

For decays under 1.5 s the enforced decay is a little longer than the knob, because T20 reads
short on responses that have most of their energy at the start.

## Loading ONNX Runtime

The plugin does not link to ONNX Runtime. `OrtRuntime` loads the library shipped next to the
binary by absolute path and binds the C++ API to it by hand (`ORT_API_MANUAL_INIT`).

A plugin's ordinary imports are resolved with the host's search path. Windows 11 has its own,
older `onnxruntime.dll` in `System32`, which comes before the plugin's folder. Linked normally,
the plugin got that one, received a null API table, and crashed Ableton Live. The standalone
never showed it. `InfiniteRoomHostTest` exists for this: it loads the VST3 from another
program and reports which runtime it got.

Providers are tried in order: DirectML or CUDA on Windows, CoreML on macOS, then the CPU. If
none works, the plugin says why and stays on the fallback reverb.

## Interface

The room is drawn with OpenGL from the processor's own state. Transients leave the source as
wavefronts at the speed of sound, wall reflections follow from image sources, and the haze
follows the level of the reverb in four bands. `SignalMeters` passes these from the audio
thread as atomics. Without OpenGL, `RoomSoftwareRenderer` draws the same scene as a wireframe.
