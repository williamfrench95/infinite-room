# Render harness & UI capture

Two ways to look at Infinite Room without opening a DAW: the offline render tool
(`InfiniteRoomRender`, built from `RenderMain.cpp`) and a screenshot script that
grabs the real standalone window.

## `InfiniteRoomRender` (offline)

Runs audio through the real `InfiniteRoomProcessor` (same path the plugin's
export uses) and can also snapshot the editor with the software renderer.

```
InfiniteRoomRender --help

# Render a signal or file through one preset
InfiniteRoomRender --preset <index|name> [--room k=v,...] \
    (--in <wav> | --signal burst|click|pink [--seconds N]) \
    --out <wav> [--model <onnx>] [--sr 48000] [--block 512] [--wav-bits 24]

# Acceptance sweep over all factory presets (G1..G6 gates, optional JSON)
InfiniteRoomRender --sweep --out-dir <dir> [--json <file>] [--model <onnx>] [--sr 48000] [--block 512]

# Software-rendered editor snapshot to PNG
InfiniteRoomRender --ui-snapshot <out.png> [--preset <index|name>] [--model <onnx>] [--wait-ir] [--scale 1|2]
```

`--room` keys: `decay, damping, size, srcx, srcy, micx, micy, mix, wettrim,
width, predelay, lowcut, highcut, reverse`.

`--ui-snapshot` flags:

- `--as-standalone` — draw the editor with its standalone footer (file-player bar).
- `--wait-ir` — pump the processor until the neural IR is active (30 s timeout) before snapshotting.
- `--scale 1|2` — render at 1x or 2x.

## `screenshot_standalone.ps1` (real window)

Launches the standalone, waits for it to settle, and screen-grabs the actual
on-screen window to a PNG. Windows PowerShell 5.1.

```
powershell -ExecutionPolicy Bypass -File tools\screenshot_standalone.ps1 [options]
```

- `-Exe <path>`   — standalone executable (default: `%USERPROFILE%\Desktop\Infinite Room\Infinite Room.exe`).
- `-Out <path>`   — output PNG (default: `%TEMP%\infinite_room_screenshot.png`).
- `-Wait <sec>`   — settle time before capture (default 6).
- `-Keep`         — leave the app running afterwards.
- `-Autoplay <wav>` — sets `INFINITE_ROOM_AUTOPLAY` so the standalone loads and loops the WAV.

The script sets `SetProcessDPIAware` up front, brings the window to the
foreground, prefers the DWM extended frame bounds (falls back to
`GetWindowRect`), and captures with `Graphics.CopyFromScreen`.

## Which to use

- **`--ui-snapshot`** — fast, headless, no real window. Good for CI and quick
  layout diffs. It paints with the **software renderer**, so anything drawn by
  the **OpenGL** context (e.g. the morph pad / GL-rendered stage) will **not**
  appear.
- **`screenshot_standalone.ps1`** — the **real** window, including OpenGL
  content. Slower (launches the app, waits to settle) but it is the only way to
  review GL-rendered UI from a file. Use `-Autoplay` to see the UI in a running,
  audio-driven state.
