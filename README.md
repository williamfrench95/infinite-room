# Infinite Room

A reverb plugin that generates its rooms with a neural network instead of playing back
recordings. Move a control and a 34.8 M-parameter generator produces a new stereo impulse
response, which a zero-latency convolver crossfades into the running audio.

The whole stack is here: room simulation and training in PyTorch, ONNX export, and the
real-time C++ plugin. Windows (VST3, Standalone) and macOS (VST3, AU, Standalone).

![Infinite Room](docs/ui.png)

```mermaid
flowchart LR
    K["Knobs, XY pad"] --> M["Room mapping<br/>16 physical features"]
    subgraph bg["Background threads"]
        M --> G["Generator (ONNX)<br/>2.5 s stereo IR"]
        G --> C["IR conditioning<br/>notches, decay, diffuse tail"]
        C --> R["Resample,<br/>partition spectra"]
        T["Tail worker<br/>4096-sample partitions"]
    end
    subgraph rt["Audio thread, no locks or allocation"]
        I["Audio in"] --> V["Partitioned convolver<br/>zero latency"]
        V --> W["Movement, shimmer,<br/>EQ, ducking"]
        W --> O["Audio out"]
    end
    R -- "wait-free hand-off,<br/>150 ms crossfade" --> V
    T <--> V
```

## Engineering trade-offs

- **Own convolver instead of JUCE's.** JUCE's non-uniform engine computes a whole tail
  partition in one callback, which put 1.2 % of 64-sample blocks over budget while the
  room moved. This one spreads the work: 64 direct taps and two small partition sizes on
  the audio thread, the long tail on a worker with 93 ms of slack. If the worker ever
  misses, one chunk of tail is lost and the audio does not glitch.
- **One input history for every room.** Changing rooms crossfades impulse-response
  spectra over the same history, so the tail never restarts. During a fade the convolver
  does the work of two rooms.
- **DSP around the model instead of retraining.** The generator leaves tones at multiples
  of fs/16 and a tail that decays too slowly. Notches, a measured decay calibration and a
  synthesised diffuse tail fix both. The cost is that the network supplies only the direct
  sound and early reflections, about the first 40–150 ms.
- **ONNX Runtime loaded by absolute path, not linked.** Windows 11 ships an older copy
  that a plugin inside a DAW would otherwise pick up, and that crashed Ableton Live.

[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) covers these in depth. To read the code,
start with [RoomConvolver](Source/RoomConvolver.cpp) and
[IRConditioner](Source/IRConditioner.h) for the audio side, or
[train_adversarial.py](training/v4/train_adversarial.py) for the model.

## The model

The convolutional generator maps 16 values (room dimensions, T60, six
absorption bands, source and listener position) to 120,000 stereo samples. It was trained
in two stages:

1. **Regression** on 25,000 simulated rooms (pyroomacoustics: image source and ray
   tracing) with multi-resolution STFT, waveform and stereo losses.
2. **Adversarial fine-tuning** with multi-period and multi-scale discriminators
   (HiFi-GAN style) against 1,187 measured real impulse responses.

[training/](training/README.md) has the code, the data preparation and what went wrong along
the way. The [model page](https://huggingface.co/williamfrench/infinite-room-35m) on Hugging
Face has the inputs, outputs and a usage example.

## Measured

| | |
|---|---|
| Convolver error against direct convolution | 2–3 × 10⁻⁷ relative RMS |
| `processBlock` at 64 samples / 44.1 kHz, room moving every 100 ms | median under 0.1 ms, p99 up to 0.40 ms (budget 1.45 ms) |
| Measured decay against the target, twelve presets | within 6.1 % |
| Reverb loudness against the dry signal, twelve presets | within 1.4 dB |
| Reported latency | 0 samples |

The [render tool](tools/render_harness/README.md) and host test reproduce these; the
timing figures come from one Windows laptop.

## Known limits

- The generator ignores its absorption inputs, because the training rooms used one
  absorption value for all six bands. Damping is therefore a filter on the impulse
  response.
- The model has not been evaluated against real rooms in a listening test.
- The macOS build is compiled and its convolver tested in CI, but it has not been run in
  a DAW on a Mac.

## Build

The trained model, `reverb_model_v7.onnx` (139 MB), is not included. Request access on its
[Hugging Face page](https://huggingface.co/williamfrench/infinite-room-35m), then put the
file in `Resources/` before building. Without it the plugin builds and runs on an
algorithmic fallback reverb, and says so in the status pill.

**Windows** (Visual Studio 2022 or newer, CMake, git):

```powershell
.\build_windows.ps1
```

**macOS** (Xcode Command Line Tools, CMake):

```bash
./build_macos.sh --install
```

Both scripts fetch JUCE, r8brain and ONNX Runtime, build Release and install. See
[docs/BUILD.md](docs/BUILD.md) for options and CI, or
[docs/INSTALL-MAC.md](docs/INSTALL-MAC.md) for a step-by-step Mac guide.

## Test

```
InfiniteRoomRender --conv-test                  convolver against direct convolution
InfiniteRoomRender --sweep --out-dir <dir>      twelve presets through six acceptance gates
InfiniteRoomHostTest "<path to .vst3>"          loads the plugin the way a DAW does
InfiniteRoomHostTest "<path to .vst3>" --stress block timing while the room moves
python training/v4/test_pipeline.py             simulate, train and export on a few rooms
```

## Controls

| Control | What it does |
|---|---|
| Decay, Size | Decay time (0.3–4.0 s) and room dimensions, booth to cathedral |
| Damping | How fast the highs die relative to the rest of the tail |
| Source, Listener | Dragged on the floor of the room; changes early reflections and natural pre-delay |
| Pre-delay | Extra delay on top of the room's own (0–100 ms) |
| Mix, Wet, Width | Dry/wet balance, reverb trim (−24 to +12 dB), stereo width |
| Low cut, High cut | Filters on the reverb |
| Rate, Depth | Slow movement in the tail, without chorus-style comb filtering |
| Shimmer | Octave-up feedback through the room |
| Focus | Softens transients before the reverb |
| Ducking | Lowers the reverb while the dry signal is loud |
| Reverse | Reverses the impulse response |
| Morph pad | Blends four presets; new rooms stream as you drag |

## Repository

| Path | |
|---|---|
| `Source/` | Plugin: processor, inference, room mapping, IR conditioning, convolver, texture DSP |
| `Source/ui/` | Editor, OpenGL room stage, controls |
| `training/v4/` | PyTorch: dataset generation, both training stages, ONNX export |
| `tools/render_harness/` | Offline renderer, acceptance sweep, convolver test |
| `tools/host_test/` | VST3 host and real-time stress test |
| `tools/analysis/` | Python: IR metrics, model probing, decay calibration, click detection |
| `docs/` | [Architecture](docs/ARCHITECTURE.md), [build](docs/BUILD.md), [Mac install](docs/INSTALL-MAC.md), [design](docs/DESIGN.md) |

## License

All rights reserved. This is a portfolio project, not open source: you may read the code and
build it privately to evaluate it, and nothing else without permission. The model weights
are covered too. See [LICENSE](LICENSE).

Third-party components keep their own terms:

- **JUCE** is fetched separately under its own terms (AGPLv3 or commercial), which apply
  to binaries you distribute.
- **ONNX Runtime** and **r8brain-free-src:** MIT.
- **Fonts:** SIL Open Font License 1.1, texts in [Resources/fonts](Resources/fonts).
