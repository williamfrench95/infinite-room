# Infinite Room

A reverb plugin that generates its rooms with a neural network instead of playing back
recordings. Move a control and a 34.8 M-parameter generator produces a new stereo impulse
response, which a zero-latency convolver fades into the running audio.

The whole stack is here: room simulation and training in PyTorch, ONNX export, and the
real-time C++ plugin. Windows (VST3, Standalone) and macOS (VST3, AU, Standalone).

![Infinite Room](docs/ui.png)

```mermaid
flowchart LR
    K["Knobs, morph pad"] --> M["Room mapping<br/>16 physical features"]
    subgraph bg["Background threads"]
        M --> G["Generator (ONNX)<br/>2.5 s stereo response"]
        G --> C["Conditioning<br/>levels and decay, rebuilt from noise"]
        C --> R["Resample,<br/>partition spectra"]
        T["Tail worker<br/>4096-sample partitions"]
    end
    subgraph rt["Audio thread: never waits, never allocates"]
        I["Audio in"] --> V["Partitioned convolver<br/>zero latency"]
        V --> W["Shimmer, filters,<br/>movement, ducking"]
        W --> O["Audio out"]
    end
    R -- "try-lock hand-off,<br/>150 ms crossfade" --> V
    T <--> V
```

## Engineering trade-offs

- **Own convolver instead of JUCE's.** JUCE's non-uniform engine computes a whole tail
  partition in one callback, which put 1.2 % of 64-sample blocks over budget while the room
  moved. This one keeps the audio thread's work small and even, and leaves the long tail to a
  worker with 93 ms to deliver. The cost is that a starved worker loses a chunk of tail. It
  is faded so that it does not click, and counted.
- **One input history for every room.** A new room applies to everything already played, so
  the tail never restarts. During a fade the convolver does the work of two rooms.
- **DSP around the model instead of retraining.** The generator's waveform sounds metallic: it
  repeats itself every 16 or 21.3 ms in most rooms, and carries tones at multiples of fs/16. So the plugin takes only levels from it. Noise supplies the waveform, and follows the
  network's level in eight bands for the first 40–150 ms, then the requested decay. The cost is
  that single reflections are blurred over about 4 ms.
- **ONNX Runtime loaded by absolute path, not linked.** Windows 11 ships an older copy that a
  plugin inside a DAW would otherwise pick up, and that crashed Ableton Live.

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) covers these in depth. To read the code, start
with [RoomConvolver](Source/dsp/RoomConvolver.h) and
[IRConditioner](Source/model/IRConditioner.h) for the audio, or
[train_adversarial.py](training/train_adversarial.py) for the model.

## The model

The generator maps 16 values (room dimensions, T60, absorption, source and listener position)
to 120,000 stereo samples. It was trained in two stages:

1. **Regression** on 25,000 simulated rooms (image sources and ray tracing in
   pyroomacoustics) with multi-resolution STFT, waveform and stereo losses.
2. **Adversarial fine-tuning** with HiFi-GAN-style multi-period and multi-scale
   discriminators against 1,187 measured impulse responses.

On 200 simulated rooms it has not seen, against white noise with the requested decay
(medians):

| | T60 error | Decay curve error | Early reflections, correlation | C50 error | Octave band error |
|---|---|---|---|---|---|
| Shaped noise | 23 % | 4.4 dB | 0.80 | 0.5 dB | 0.4 dB |
| Network | 7 % | 1.9 dB | 0.75 | 1.0 dB | 1.4 dB |

It learned how a room decays, which differs from the T60 that was asked for. It did not learn
early reflections or tonal balance better than the noise has them, and noise that is given the
true decay matches it.

[training/](training/README.md) has the code and what I learned. The
[model page](https://huggingface.co/williamfrench/infinite-room-35m) on Hugging Face has the
inputs, outputs and a usage example.

## Measured in the plugin

| | |
|---|---|
| Convolver against direct convolution in double precision | relative RMS error 2 × 10⁻⁷ |
| 64-sample blocks at 44.1 kHz (1.45 ms), room moving every 100 ms for 30 s, Shimmer at full | median 0.15 ms, longest 0.64 ms, no clicks |
| Decay of the generated room against the knob, twelve presets | within 6 % without damping; with it, one preset is 18 % short |
| Loudness of the reverb against the dry signal, twelve presets | within 1.5 dB |
| Latency | 0 samples |

Everything here can be reproduced with the commands under [Test](#test). The timing is from
one Windows laptop with little else running. With other audio software and a browser busy, up to
0.3 % of the blocks were late.

## Known limits

- The network cannot absorb highs and lows differently, because its training rooms used one
  absorption value for all six bands. Damping is therefore a filter on the impulse response.
- It places the direct sound within a few milliseconds of where the geometry puts it, and
  some energy arrives before that.
- Responses are 2.5 s long. A 4 s decay is about 37 dB down by then and fades out.
- Below 0.5 s of decay the network works outside its training range.
- While one room fades into a very different one, the level can dip by up to 3 dB.
- There has been no listening test against real rooms.
- The macOS build is compiled, tested and validated with `auval` in CI, but has not been used
  in a DAW on a Mac.

## Build

The trained model, `reverb_model_v7.onnx` (139 MB), is not included. Request access on its
[Hugging Face page](https://huggingface.co/williamfrench/infinite-room-35m), then put the file
in `Resources/` before building. Without it the plugin builds and runs on an algorithmic
fallback reverb, and says so.

**Windows** (Visual Studio 2022 or newer, CMake, git):

```powershell
.\build_windows.ps1
```

**macOS** (Xcode Command Line Tools, CMake):

```bash
./build_macos.sh --install
```

Both fetch JUCE, r8brain and ONNX Runtime, build Release and install.
[docs/BUILD.md](docs/BUILD.md) has the options, and
[docs/INSTALL-MAC.md](docs/INSTALL-MAC.md) is a step-by-step guide for a Mac.

## Test

```
ctest -C Release                                 convolver, effects and room maths
InfiniteRoomRender --sweep                       decay, loudness, tones and latency of every preset
InfiniteRoomHostTest "<path to .vst3>"           loads the plugin the way a DAW does
InfiniteRoomHostTest "<path to .vst3>" --stress  block timing while the room moves
python training/test_pipeline.py                 simulate, train and export on a few rooms
python training/evaluate.py <onnx>               the model against rooms it has not seen
```

CI builds both platforms and runs everything that does not need the model.

## Controls

| Control | What it does |
|---|---|
| Decay, Size | Decay time (0.3–4.0 s) and room dimensions |
| Source, Listener | Dragged on the floor of the room; change the early reflections |
| Morph pad | Blends four presets; new rooms stream as you drag |
| Damping | How fast the highs die relative to the rest |
| Mix, Wet, Width | Dry/wet balance, reverb level, stereo width |
| Pre-delay, Ducking | Extra delay; lowers the reverb while the dry signal is loud |
| Low cut, High cut | Filters on the reverb |
| Rate, Depth | Slow movement in the tail |
| Shimmer | Octave-up feedback through the room |
| Focus | Softens transients before the reverb |
| Reverse | Plays the impulse response backwards |

## Repository

| Path | |
|---|---|
| `Source/` | The plugin: processor, parameters, presets, file player, export |
| `Source/dsp/` | Audio-thread code: convolver, shimmer, filters, output stage |
| `Source/model/` | From knobs to impulse response: mapping, inference, conditioning |
| `Source/ui/` | Editor and the OpenGL room |
| `tests/` | Unit tests |
| `training/` | PyTorch: simulation, both training stages, export, evaluation |
| `tools/render/` | Command-line renderer and preset sweep |
| `tools/host_test/` | A small VST3 host for load and stress tests |
| `tools/analysis/` | Python measurements of impulse responses |

## License

All rights reserved. This is a portfolio project, not open source: you may read the code and
build it privately to evaluate it, and nothing else without permission. The model weights are
covered too. See [LICENSE](LICENSE).

Third-party components keep their own terms: **JUCE** (AGPLv3 or commercial, fetched
separately), **ONNX Runtime** and **r8brain-free-src** (MIT), and the fonts (SIL Open Font
License, texts in [Resources/fonts](Resources/fonts)).
