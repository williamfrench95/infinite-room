# Building Infinite Room

Neural room reverb VST3 / AU / Standalone, built with JUCE 8.0.12 and ONNX Runtime 1.18.1.
Windows builds VST3 and Standalone; macOS builds VST3, AU and Standalone. A
step-by-step macOS page is [INSTALL-MAC.md](INSTALL-MAC.md).

## Prerequisites

Both platforms:

- **CMake** 3.22+ on `PATH`.
- **git** on `PATH` (used to fetch the ThirdParty dependencies).
- A working **OpenGL** driver for the 3D stage. `juce_opengl` is linked into the
  plugin and standalone; if a context cannot be created (remote desktop, broken
  driver) the UI falls back to a 2.5D software render, so a driver is not strictly
  required to run.

Windows:

- **Windows** with Visual Studio (2022 or newer — CMake selects the installed
  generator automatically, do not pin one).

macOS:

- **macOS 11** or newer (the default deployment target), Apple Silicon or Intel.
- **Xcode Command Line Tools** (`xcode-select --install`); full Xcode is not
  required — the default Unix Makefiles generator is enough.
- **CMake** from Homebrew (`brew install cmake`); git comes with the Command Line Tools.

## The neural model

The model file `reverb_model_v7.onnx` (~139 MB) is **not** tracked in git
(`*.onnx` is gitignored). Request access on its
[Hugging Face page](https://huggingface.co/williamfrench/infinite-room-35m), then place it at:

```
Resources/reverb_model_v7.onnx
```

The build copies it next to every binary that needs it:

- Standalone: beside the `.exe`.
- VST3: into `Contents/Resources` inside the `.vst3` bundle.
- Render tool: beside `InfiniteRoomRender.exe`.
- macOS: into `Contents/Resources` of the `.vst3`, `.component` and `.app`
  bundles, together with `libonnxruntime.1.18.1.dylib`; the build then ad-hoc
  codesigns each bundle, so every bundle is self-contained.

Without the model the plugin still builds and runs, but falls back to a
non-neural reverb. `build_windows.ps1` and `build_macos.sh` print a loud warning
when it is missing. `build_macos.sh --model-url <url>` (or the
`INFINITE_ROOM_MODEL_URL` environment variable) downloads it when missing.

At runtime the plugin resolves the model in this order: the `INFINITE_ROOM_MODEL`
environment variable (an absolute path to an alternate `.onnx`), then the folder
next to the binary, then `Contents/Resources`, then the developer checkout's
`Resources/`. Set `INFINITE_ROOM_MODEL` to point at a model anywhere on disk
without rebuilding.

## ThirdParty dependencies

`ThirdParty/` is gitignored. `build_windows.ps1`, `build_macos.sh` and the CI
workflows fetch these automatically when missing:

- **JUCE** — `git clone --depth 1 --branch 8.0.12 https://github.com/juce-framework/JUCE ThirdParty/JUCE`
- **r8brain-free-src** — `git clone https://github.com/avaneev/r8brain-free-src ThirdParty/r8brain && git -C ThirdParty/r8brain checkout --quiet 5c44bebe9c477d47b1dc7037fcaae2794ff2b4e1`
  (pinned to the commit carrying `R8B_VERSION "7.1"` in `ThirdParty/r8brain/r8bbase.h`; the
  repository has no 7.x tags).

## Bundled fonts

Unlike the model and `ThirdParty/`, the UI fonts are tracked in git under
`Resources/fonts/`:

- `Archivo-Variable.ttf` — wordmark and panel titles.
- `FamiljenGrotesk-Variable.ttf` — labels, values, buttons, status.
- `JetBrainsMono-Variable.ttf` — live numeric readouts.

Their SIL Open Font Licences sit alongside them (`OFL-Archivo.txt`,
`OFL-FamiljenGrotesk.txt`, `OFL-JetBrainsMono.txt`). CMake compiles the three TTFs
into the binary with `juce_add_binary_data` (target `InfiniteRoomFonts`, header
`InfiniteRoomFonts.h`, namespace `irfonts`); `Source/ui/Theme.h` loads them from
that data, so the UI looks identical in every host with no system-font dependency.

## ONNX Runtime layouts

CMake accepts these `ORT_DIR` layouts:

1. **NuGet DirectML** (what `build_windows.ps1` downloads) — the native folder
   with `onnxruntime.dll` + `onnxruntime.lib` directly inside, headers passed
   separately:
   ```
   -DORT_DIR=<pkg>/runtimes/win-x64/native -DORT_INCLUDE_DIR=<pkg>/build/native/include
   ```
2. **GitHub release zip** `onnxruntime-win-x64-1.18.1` — has `lib/` and
   `include/` subfolders. This is CMake's default when `ORT_DIR` is unset:
   ```
   ThirdParty/onnxruntime/onnxruntime-win-x64-1.18.1/lib/onnxruntime.dll
   ```
3. **macOS release tarball** `onnxruntime-osx-universal2-1.18.1.tgz` (arm64 +
   x86_64, CoreML provider included) from
   <https://github.com/microsoft/onnxruntime/releases/download/v1.18.1/onnxruntime-osx-universal2-1.18.1.tgz>,
   extracted into `ThirdParty/onnxruntime/`. This is CMake's default on Apple
   when `ORT_DIR` is unset, so no `-DORT_DIR` is needed:
   ```
   ThirdParty/onnxruntime/onnxruntime-osx-universal2-1.18.1/lib/libonnxruntime.1.18.1.dylib
   ThirdParty/onnxruntime/onnxruntime-osx-universal2-1.18.1/include/
   ```

## One-liner build (Windows)

From the repo root:

```powershell
.\build_windows.ps1
```

This fetches ThirdParty deps + ONNX Runtime (DirectML) into
`%USERPROFILE%\InfiniteRoom-build`, configures with
`-DINFINITE_ROOM_BUILD_TOOLS=ON`, builds Release, and installs.

Switches:

- `-BuildDir <path>` — build/cache root (default `%USERPROFILE%\InfiniteRoom-build`).
- `-SourceDir <path>` — repo root (default: script location).
- `-Incremental` — skip the CMake configure step and just rebuild.
- `-SkipInstall` — build only, do not copy anything.
- `-Run` — launch the Standalone after building.
- `-Sweep` — after building, run the acceptance sweep (see below).

## One-liner build (macOS)

From the repo root:

```bash
./build_macos.sh
```

This checks for the Command Line Tools, CMake and git (printing the install
command when one is missing), fetches JUCE and r8brain into `ThirdParty/`,
downloads the ONNX Runtime universal2 tarball (SHA-256 checked) into
`ThirdParty/onnxruntime/`, configures `build-macos/` with
`-DINFINITE_ROOM_BUILD_TOOLS=ON`, builds Release and lists the artefacts:

```
build-macos/InfiniteRoom_artefacts/Release/VST3/Infinite Room.vst3
build-macos/InfiniteRoom_artefacts/Release/AU/Infinite Room.component
build-macos/InfiniteRoom_artefacts/Release/Standalone/Infinite Room.app
build-macos/InfiniteRoomRender_artefacts/Release/InfiniteRoomRender
build-macos/InfiniteRoomHostTest_artefacts/Release/InfiniteRoomHostTest
```

Unlike the Windows script it installs only when asked. Flags:

- `--universal` — build arm64 + x86_64 (`-DCMAKE_OSX_ARCHITECTURES="arm64;x86_64"`);
  default is the host architecture.
- `--install` — copy the bundles to the user folders (see Install) and refresh
  the Audio Unit cache.
- `--run` — open the Standalone after building.
- `--sweep` — run the acceptance sweep (needs the model).
- `--incremental` — skip the CMake configure step and just rebuild.
- `--model-url <url>` — download the model when `Resources/reverb_model_v7.onnx`
  is missing (defaults to `$INFINITE_ROOM_MODEL_URL`).
- `--skip-hash` — do not verify the ONNX Runtime download's SHA-256.

The manual equivalent, once the three dependencies are in `ThirdParty/`:

```bash
cmake -S . -B build-macos -DCMAKE_BUILD_TYPE=Release -DINFINITE_ROOM_BUILD_TOOLS=ON
cmake --build build-macos --config Release --parallel
```

## Acceptance sweep

`-Sweep` runs the render tool through the twelve factory presets on the
real-time path and fails the script if any acceptance gate fails:

```powershell
.\build_windows.ps1 -Sweep
```

It invokes:

```
InfiniteRoomRender.exe --sweep --out-dir <BuildDir>\sweep --json <BuildDir>\sweep\sweep.json
```

Exit code 0 means all gates passed. The tool also renders single files:

```
InfiniteRoomRender.exe --preset <n|name> --in in.wav --out out.wav
```

## Host test

The standalone cannot show host-only failures (a plugin's DLL imports resolve through the
host's search order, and Windows 11 ships an older `onnxruntime.dll` in `System32`). The host
test loads the built VST3 into a process that carries none of the plugin's runtime DLLs,
prepares it at 44.1 kHz / 64 samples, processes audio, opens the editor and polls the plugin's
state until the neural engine reports in:

```
InfiniteRoomHostTest_artefacts\Release\InfiniteRoomHostTest.exe ^
    "InfiniteRoom_artefacts\Release\VST3\Infinite Room.vst3" [--no-editor] [--timeout 30]
```

`--stress [--block 64] [--seconds 30] [--move-ms 100] [--out stress.wav]` runs the plugin
at a host block size with the audio loop at time-critical priority, moves Room Size / Decay /
source position every `move-ms` like a pad drag, and prints processBlock timing percentiles and
the number of blocks over budget (exit 3 if more than 0.1 %). Feed the WAV to
`tools/analysis/clicks.py` to prove there are no sample discontinuities. Close your DAW first:
another time-critical audio engine on the same cores contaminates the timing.

`InfiniteRoomRender --conv-test` checks `RoomConvolver` against a double-precision direct
convolution (steady state, room crossfade, irregular block sizes) and prints PASS/FAIL.

On macOS the tool has no extension:

```bash
build-macos/InfiniteRoomHostTest_artefacts/Release/InfiniteRoomHostTest \
    "build-macos/InfiniteRoom_artefacts/Release/VST3/Infinite Room.vst3" --no-editor --timeout 40
```

Exit 0 prints `PASS: neural-DirectML` (or `neural-CPU`; on macOS `neural-CoreML` or
`neural-CPU`); exit 2 means the plugin ran on the
fallback reverb and prints the runtime error; a crash is a crash. Run it after every change to
the runtime loading, the CMake runtime copies or the installer.

## UI capture

Two ways to review the editor without a DAW (see `tools/render_harness/README.md`):

- `InfiniteRoomRender --ui-snapshot <out.png> [--preset <index|name>] [--as-standalone] [--wait-ir] [--scale 1|2]`
  paints the 2D layer with the software renderer, headless. Fast and good for CI,
  but it cannot capture the OpenGL stage.
- `tools/screenshot_standalone.ps1` launches the standalone, waits for it to
  settle, and screen-grabs the real on-screen window, so the OpenGL stage is
  included. `-Autoplay <wav>` sets `INFINITE_ROOM_AUTOPLAY` to drive the UI with
  audio. Windows PowerShell 5.1.

## Install

`build_windows.ps1` (without `-SkipInstall`) copies:

- the whole VST3 bundle to `C:\Program Files\Common Files\VST3\` (the bundle
  already contains the model and `onnxruntime.dll`);
- the whole Standalone folder (exe + `onnxruntime.dll` + model) to
  `%USERPROFILE%\Desktop\Infinite Room\`.

If writing to `Program Files` fails for lack of rights, the script prints the
exact elevated `robocopy` command to run instead of aborting.

To (re)install only the VST3 from an existing build:

```powershell
.\install-vst3.ps1
```

It defaults `-BuildDir` to
`%USERPROFILE%\InfiniteRoom-build\cmake-build\InfiniteRoom_artefacts\Release\VST3`,
verifies the bundle carries `Contents\Resources\reverb_model_v7.onnx` and
`Contents\x86_64-win\onnxruntime.dll`, and refuses to install an incomplete
bundle.

### macOS

`build_macos.sh --install` replaces any previous copy in the user folders (no
sudo needed):

- `Infinite Room.vst3` → `~/Library/Audio/Plug-Ins/VST3/` (Live uses the VST3);
- `Infinite Room.component` → `~/Library/Audio/Plug-Ins/Components/` (Logic,
  GarageBand);
- `Infinite Room.app` → `~/Applications/`.

It then runs `killall -9 AudioComponentRegistrar` so Logic and GarageBand re-scan
Audio Units. By hand:

```bash
cp -R "build-macos/InfiniteRoom_artefacts/Release/VST3/Infinite Room.vst3" ~/Library/Audio/Plug-Ins/VST3/
cp -R "build-macos/InfiniteRoom_artefacts/Release/AU/Infinite Room.component" ~/Library/Audio/Plug-Ins/Components/
cp -R "build-macos/InfiniteRoom_artefacts/Release/Standalone/Infinite Room.app" ~/Applications/
killall -9 AudioComponentRegistrar
```

Each bundle carries the dylib and the model in `Contents/Resources` and is ad-hoc
signed by the build. Bundles downloaded from CI carry the quarantine flag; clear it
with `xattr -dr com.apple.quarantine <bundle>`.

## Continuous integration

`.github/workflows/build-windows.yml` runs on `windows-latest` for pushes to
`main`, `fix/**`, `feature/**`, pull requests to `main`, and manual dispatch.
It fetches JUCE + r8brain, downloads the CPU ONNX Runtime zip, configures with
`cmake -B build -DCMAKE_BUILD_TYPE=Release -DINFINITE_ROOM_BUILD_TOOLS=ON`
(no generator pinning), builds Release, and uploads the VST3 bundle, the
Standalone folder, and `sweep/` as artifacts.

Set the repository variable **`INFINITE_ROOM_MODEL_URL`** to a URL of
`reverb_model_v7.onnx` to have CI download the model before configuring and run
the acceptance sweep (a step that fails the job on a non-zero exit). When the
variable is unset, CI builds without the model and skips the sweep with a notice.

`.github/workflows/build-macos.yml` runs on `macos-latest` (Apple Silicon) for
pushes to `main` and `feature/**` and manual dispatch only — macOS minutes count
10x on private repositories. It fetches JUCE + r8brain, downloads the ONNX Runtime
universal2 tarball (checked against `ORT_SHA256` in `build_macos.sh`), configures and builds `build-macos/`, and always runs
`InfiniteRoomRender --conv-test`. With `INFINITE_ROOM_MODEL_URL` set it also
downloads the model, runs the acceptance sweep and runs `InfiniteRoomHostTest` on
the VST3 with `--no-editor`. It uploads `InfiniteRoom-macOS-VST3`, `-AU`,
`-Standalone` (each bundle zipped with `ditto`, because the artifact upload drops
file permissions) and `-sweep`, then smoke-tests `build_macos.sh --incremental --install`.
