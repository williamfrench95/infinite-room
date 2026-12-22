# Building

| | Windows | macOS |
|---|---|---|
| Needs | Visual Studio 2022 or newer, CMake 3.22+, git | macOS 11+, Xcode Command Line Tools, CMake 3.22+ |
| Script | `.\build_windows.ps1` | `./build_macos.sh` |
| Formats | VST3, Standalone | VST3, AU, Standalone |

[INSTALL-MAC.md](INSTALL-MAC.md) is a step-by-step guide for a Mac.

## The model

`reverb_model_v7.onnx` (139 MB) is not in the repository. Request access on its
[Hugging Face page](https://huggingface.co/williamfrench/infinite-room-35m) and put it in
`Resources/` before building. The build copies it into every bundle. Without it everything
builds, and the plugin runs on its fallback reverb.

At run time the plugin looks at the `INFINITE_ROOM_MODEL` environment variable, then next to
its binary, then in the bundle's `Resources`.

## Options

| Windows | macOS | |
|---|---|---|
| `-SkipInstall` | default | Build only |
| default | `--install` | Copy the plugins to the system (Windows) or user (macOS) folders |
| `-Incremental` | `--incremental` | Skip the CMake configure step |
| `-Run` | `--run` | Open the standalone afterwards |
| `-Sweep` | `--sweep` | Check every preset afterwards; needs the model |
| `-BuildDir <path>` | | Default `%USERPROFILE%\InfiniteRoom-build` |
| | `--universal` | Apple Silicon and Intel in one build |

On Windows, writing to `C:\Program Files\Common Files\VST3` needs an administrator prompt. The
script prints the command if it cannot. `install-vst3.ps1` installs an existing build.

## Dependencies

The scripts fetch these into the git-ignored `ThirdParty/` or the build folder:

| | Version | |
|---|---|---|
| JUCE | 8.0.12 | |
| r8brain-free-src | 7.1 | pinned by commit, as the project has no 7.x tags |
| ONNX Runtime | 1.18.1 | DirectML package on Windows, universal2 archive on macOS |

To use another copy of ONNX Runtime, pass `-DORT_DIR=<folder with the library>` and
`-DORT_INCLUDE_DIR=<headers>` to CMake.

## Tests

Paths are relative to the CMake build folder: `<BuildDir>\cmake-build` on Windows,
`build-macos` on macOS.

```
ctest -C Release --output-on-failure
```

runs the unit tests: the convolver against direct convolution, the effects, and the room
maths. They need neither the model nor ONNX Runtime.

```
InfiniteRoomRender_artefacts/Release/InfiniteRoomRender --sweep [--out-dir <folder>]
```

plays test signals through every preset and checks decay, loudness, leftover tones, latency
and saved state. It needs the model. `--help` shows how to render files and draw the
interface to an image.

```
InfiniteRoomHostTest_artefacts/Release/InfiniteRoomHostTest "<path to .vst3>" [--no-editor]
InfiniteRoomHostTest_artefacts/Release/InfiniteRoomHostTest "<path to .vst3>" --stress --out wet.wav
python tools/analysis/clicks.py wet.wav
```

load the built VST3 in a separate program, as a DAW does. Run the first after any change to
how libraries are loaded or copied. The second plays in real time while the room moves and
times every block; close your DAW first, because it competes for the same cores.
