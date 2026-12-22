# Infinite Room on a Mac

This page takes you from nothing to Infinite Room running in your DAW. You build it
from source; there is no installer. Every command is meant to be pasted into
Terminal (Applications → Utilities → Terminal).

> The macOS build is compiled and tested automatically in CI, but has not yet been
> run by a person on a Mac. You may be the first; if something breaks, see
> [If something goes wrong](#if-something-goes-wrong).

## 1. What you need

- macOS 11 (Big Sur) or newer, on Apple Silicon or Intel.
- About 2 GB of free disk space.
- Xcode Command Line Tools (the compiler; full Xcode is not needed):

  ```bash
  xcode-select --install
  ```

  If it says they are already installed, you are done with this step.
- CMake, from Homebrew. If you do not have Homebrew yet, install it from
  <https://brew.sh> first, then:

  ```bash
  brew install cmake
  ```

## 2. Get the code

```bash
cd ~
git clone https://github.com/williamfrench95/infinite-room.git
cd infinite-room
```

Every command below is run from inside this folder.

## 3. Get the model

The neural model `reverb_model_v7.onnx` (~139 MB) is not included. Request access on its
[Hugging Face page](https://huggingface.co/williamfrench/infinite-room-35m), download it once you are
approved, and put it at:

```
Resources/reverb_model_v7.onnx
```

For example, if it landed in Downloads:

```bash
mv ~/Downloads/reverb_model_v7.onnx Resources/
```

If you skip this step everything still builds and runs, but on a simpler fallback
reverb instead of the neural one.

## 4. Build

The one-liner:

```bash
./build_macos.sh
```

It checks the tools above, downloads the libraries it needs into `ThirdParty/`
(JUCE, r8brain and ONNX Runtime), and builds everything into `build-macos/`. The
first build takes a while (10–20 minutes); later ones are faster. When it finishes
it lists where the built files are.

Useful options (combine as you like):

- `./build_macos.sh --install` — build and install (step 5 done for you).
- `./build_macos.sh --install --run` — the same, then open the app.
- `./build_macos.sh --universal` — one build that runs on both Apple Silicon and Intel.
- `./build_macos.sh --incremental` — rebuild after a small change, skipping setup.
- `./build_macos.sh --help` — all options.

If you prefer to see each step, this is what the script does. First the three
libraries:

```bash
git clone --depth 1 --branch 8.0.12 https://github.com/juce-framework/JUCE ThirdParty/JUCE
git clone https://github.com/avaneev/r8brain-free-src ThirdParty/r8brain && git -C ThirdParty/r8brain checkout --quiet 5c44bebe9c477d47b1dc7037fcaae2794ff2b4e1
mkdir -p ThirdParty/onnxruntime
curl -L https://github.com/microsoft/onnxruntime/releases/download/v1.18.1/onnxruntime-osx-universal2-1.18.1.tgz | tar -xz -C ThirdParty/onnxruntime
```

Then configure and build:

```bash
cmake -S . -B build-macos -DCMAKE_BUILD_TYPE=Release -DINFINITE_ROOM_BUILD_TOOLS=ON
cmake --build build-macos --config Release --parallel "$(sysctl -n hw.ncpu)"
```

Add `-DCMAKE_OSX_ARCHITECTURES="arm64;x86_64"` to the first `cmake` line for a
universal build.

## 5. Install

Skip this if you used `--install`. Otherwise copy the three bundles into your
user folders (no password needed):

```bash
cp -R "build-macos/InfiniteRoom_artefacts/Release/VST3/Infinite Room.vst3" ~/Library/Audio/Plug-Ins/VST3/
cp -R "build-macos/InfiniteRoom_artefacts/Release/AU/Infinite Room.component" ~/Library/Audio/Plug-Ins/Components/
mkdir -p ~/Applications && cp -R "build-macos/InfiniteRoom_artefacts/Release/Standalone/Infinite Room.app" ~/Applications/
```

Then make Logic and GarageBand notice the new Audio Unit:

```bash
killall -9 AudioComponentRegistrar
```

(If it says "No matching processes", that is fine.)

When you update later, delete the old copies first (or just use
`./build_macos.sh --install`, which does that for you).

## 6. Check it works

- **Standalone.** Open `~/Applications/Infinite Room.app`. The engine pill in the
  top bar should read **Neural · CoreML** or **Neural · CPU**. If it reads anything
  else, it is telling you why the neural engine did not start.
- **Ableton Live.** Live uses the VST3. In Settings → Plug-Ins, turn on
  "Use VST3 Plug-in System Folders" and press Rescan. Infinite Room appears
  under Plug-Ins.
- **Logic Pro / GarageBand.** These use the AU. It appears under Audio Units →
  Spatial Morph → Infinite Room.

## If something goes wrong

- **The pill says the model is missing, or the reverb sounds plain.** The model
  was not found when you built. Put it at `Resources/reverb_model_v7.onnx`,
  rebuild and reinstall (`./build_macos.sh --install`). The plugin still works on
  its fallback reverb meanwhile, and the pill says why.
- **The plugin does not show up in Logic.** Run
  `killall -9 AudioComponentRegistrar` and restart Logic. Check the bundle is in
  `~/Library/Audio/Plug-Ins/Components/`.
- **"Infinite Room can't be opened because Apple cannot check it for malicious
  software."** This happens with bundles downloaded from the CI page rather than
  built on your Mac. Clear the download flag, for example:

  ```bash
  xattr -dr com.apple.quarantine ~/Applications/"Infinite Room.app"
  xattr -dr com.apple.quarantine ~/Library/Audio/Plug-Ins/VST3/"Infinite Room.vst3"
  xattr -dr com.apple.quarantine ~/Library/Audio/Plug-Ins/Components/"Infinite Room.component"
  ```

- **`cmake: command not found`.** Install it with `brew install cmake` (and
  Homebrew from <https://brew.sh> if `brew` is not found either). Then open a new
  Terminal window.
- **The build stops with an error.** Open an issue on the repository and paste
  the last 30 lines of the output. To capture them:

  ```bash
  ./build_macos.sh 2>&1 | tee build.log
  tail -n 30 build.log
  ```
