#!/usr/bin/env bash
# Build Infinite Room on macOS (VST3, AU, Standalone and the test tools).
# The macOS sibling of build_windows.ps1. Run from anywhere: ./build_macos.sh --help
#
# Needs: Xcode Command Line Tools (xcode-select --install), CMake (brew install cmake), git.
# Fetches into the gitignored ThirdParty/: JUCE 8.0.12, r8brain 7.1 (pinned commit) and the
# ONNX Runtime 1.18.1 universal2 tarball. Builds into build-macos/.
#
# Written for the bash 3.2 that ships with macOS.

set -euo pipefail

# ── Pinned dependencies ──────────────────────────────────────────────────────
ORT_VERSION="1.18.1"
ORT_NAME="onnxruntime-osx-universal2-${ORT_VERSION}"
ORT_URL="https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${ORT_NAME}.tgz"
# SHA-256 of ${ORT_NAME}.tgz.
# Recorded from the macOS CI workflow's download on 2026-10-08.
ORT_SHA256="014f6332da3fa51926c57ca973c2d03ceebae069a537f55765848260ab4bf8f7"

JUCE_TAG="8.0.12"
JUCE_URL="https://github.com/juce-framework/JUCE"
R8BRAIN_COMMIT="5c44bebe9c477d47b1dc7037fcaae2794ff2b4e1"   # R8B_VERSION "7.1"; the repo has no 7.x tags, so pin the commit
R8BRAIN_URL="https://github.com/avaneev/r8brain-free-src"

# ── Paths ────────────────────────────────────────────────────────────────────
SOURCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SOURCE_DIR}/build-macos"
JUCE_DIR="${SOURCE_DIR}/ThirdParty/JUCE"
R8BRAIN_DIR="${SOURCE_DIR}/ThirdParty/r8brain"
ORT_PARENT="${SOURCE_DIR}/ThirdParty/onnxruntime"
ORT_DIR="${ORT_PARENT}/${ORT_NAME}"          # CMake's default ORT_DIR on Apple
ORT_TGZ="${ORT_PARENT}/${ORT_NAME}.tgz"
MODEL_FILE="${SOURCE_DIR}/Resources/reverb_model_v7.onnx"

ARTEFACTS="${BUILD_DIR}/InfiniteRoom_artefacts/Release"
VST3_BUNDLE="${ARTEFACTS}/VST3/Infinite Room.vst3"
AU_BUNDLE="${ARTEFACTS}/AU/Infinite Room.component"
APP_BUNDLE="${ARTEFACTS}/Standalone/Infinite Room.app"
RENDER_TOOL="${BUILD_DIR}/InfiniteRoomRender_artefacts/Release/InfiniteRoomRender"
HOST_TEST="${BUILD_DIR}/InfiniteRoomHostTest_artefacts/Release/InfiniteRoomHostTest"

VST3_INSTALL="${HOME}/Library/Audio/Plug-Ins/VST3"
AU_INSTALL="${HOME}/Library/Audio/Plug-Ins/Components"
APP_INSTALL="${HOME}/Applications"

# ── Options ──────────────────────────────────────────────────────────────────
UNIVERSAL=0
INSTALL=0
RUN=0
SWEEP=0
INCREMENTAL=0
SKIP_HASH=0
MODEL_URL="${INFINITE_ROOM_MODEL_URL:-}"

usage() {
    cat <<'EOF'
Usage: ./build_macos.sh [options]

  --universal        Build for Apple Silicon and Intel (arm64;x86_64). Default: this Mac only.
  --install          Copy the VST3, AU and app to ~/Library/Audio/Plug-Ins and ~/Applications
                     (no sudo) and make Logic/GarageBand re-scan Audio Units.
  --run              Open the standalone app after building.
  --sweep            Run the acceptance sweep after building (needs the model).
  --incremental      Skip the CMake configure step and just rebuild.
  --model-url <url>  Download reverb_model_v7.onnx from <url> if it is missing.
                     Defaults to $INFINITE_ROOM_MODEL_URL.
  --skip-hash        Do not verify the SHA-256 of the ONNX Runtime download.
  -h, --help         Show this help.
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --universal)   UNIVERSAL=1 ;;
        --install)     INSTALL=1 ;;
        --run)         RUN=1 ;;
        --sweep)       SWEEP=1 ;;
        --incremental) INCREMENTAL=1 ;;
        --skip-hash)   SKIP_HASH=1 ;;
        --model-url)
            if [ $# -lt 2 ]; then echo "--model-url needs a URL" >&2; exit 1; fi
            MODEL_URL="$2"; shift ;;
        --model-url=*) MODEL_URL="${1#--model-url=}" ;;
        -h|--help)     usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 1 ;;
    esac
    shift
done

# ── Output helpers ───────────────────────────────────────────────────────────
if [ -t 1 ]; then
    C_STEP=$'\033[36m'; C_OK=$'\033[32m'; C_WARN=$'\033[33m'; C_ERR=$'\033[31m'; C_OFF=$'\033[0m'
else
    C_STEP=""; C_OK=""; C_WARN=""; C_ERR=""; C_OFF=""
fi
step() { printf '\n%s==> %s%s\n' "$C_STEP" "$1" "$C_OFF"; }
ok()   { printf '%s    OK: %s%s\n' "$C_OK" "$1" "$C_OFF"; }
warn() { printf '%s    WARN: %s%s\n' "$C_WARN" "$1" "$C_OFF"; }
die()  { printf '%s    ERROR: %s%s\n' "$C_ERR" "$1" "$C_OFF" >&2; exit 1; }

# Clone a gitignored ThirdParty dependency at a pinned tag when it is not already present.
ensure_repo() { # path url tag sentinel name
    local path="$1" url="$2" tag="$3" sentinel="$4" name="$5"
    if [ -f "${path}/${sentinel}" ]; then
        ok "${name} present"
        return
    fi
    step "Fetching ${name} (${tag})"
    mkdir -p "$(dirname "$path")"
    rm -rf "$path"
    if [ "${#tag}" -eq 40 ]; then   # a commit hash: clone, then check it out
        git clone "$url" "$path" || die "Failed to fetch ${name} from ${url}"
        git -C "$path" checkout --quiet "$tag" || die "Commit ${tag} not found in ${url}"
    else
        git clone --depth 1 --branch "$tag" "$url" "$path" || die "Failed to fetch ${name} from ${url}"
    fi
    ok "${name} fetched to ${path}"
}

# Replace an installed bundle with a fresh copy (a merge would leave stale files that
# break the bundle's code signature).
install_bundle() { # src dest_dir name
    local src="$1" dest_dir="$2" name="$3"
    if [ ! -d "$src" ]; then
        warn "${name} not built (${src}); skipping"
        return
    fi
    mkdir -p "$dest_dir"
    rm -rf "${dest_dir}/$(basename "$src")"
    cp -R "$src" "${dest_dir}/"
    ok "${name} installed to ${dest_dir}/$(basename "$src")"
}

# ── Prerequisites ────────────────────────────────────────────────────────────
step "Checking prerequisites"
[ "$(uname -s)" = "Darwin" ] || die "This script is for macOS. On Windows use build_windows.ps1."
if ! xcode-select -p >/dev/null 2>&1; then
    die "Xcode Command Line Tools not found. Install them with:  xcode-select --install"
fi
ok "Command Line Tools at $(xcode-select -p)"
if ! command -v cmake >/dev/null 2>&1; then
    die "cmake not found. Install it with Homebrew:  brew install cmake   (Homebrew itself: https://brew.sh)"
fi
ok "$(cmake --version | head -n 1)"
if ! command -v git >/dev/null 2>&1; then
    die "git not found. It comes with the Command Line Tools:  xcode-select --install"
fi
ok "$(git --version)"

# ── Model (optional; without it the plugin runs the fallback reverb) ─────────
step "Checking the neural model"
if [ ! -f "$MODEL_FILE" ] && [ -n "$MODEL_URL" ]; then
    echo "    Downloading reverb_model_v7.onnx (~139 MB) from ${MODEL_URL}"
    mkdir -p "$(dirname "$MODEL_FILE")"
    if curl -fL --retry 3 -o "${MODEL_FILE}.part" "$MODEL_URL"; then
        mv "${MODEL_FILE}.part" "$MODEL_FILE"
        ok "Model downloaded"
    else
        rm -f "${MODEL_FILE}.part"
        die "Model download failed from ${MODEL_URL}"
    fi
fi
if [ -f "$MODEL_FILE" ]; then
    ok "Model present: ${MODEL_FILE}"
else
    printf '%s\n' "$C_WARN"
    echo "  ***************************************************************"
    echo "  *  MODEL NOT FOUND                                            *"
    echo "  *  ${MODEL_FILE}"
    echo "  *  Binaries will be built WITHOUT the neural model and will   *"
    echo "  *  run the fallback reverb. Place reverb_model_v7.onnx there  *"
    echo "  *  and rebuild for the real engine.                           *"
    echo "  ***************************************************************"
    printf '%s\n' "$C_OFF"
fi
if [ "$SWEEP" -eq 1 ] && [ ! -f "$MODEL_FILE" ]; then
    die "--sweep needs the model at ${MODEL_FILE}"
fi

# ── ThirdParty dependencies ──────────────────────────────────────────────────
step "Checking ThirdParty dependencies"
ensure_repo "$JUCE_DIR"    "$JUCE_URL"    "$JUCE_TAG"    "CMakeLists.txt" "JUCE ${JUCE_TAG}"
ensure_repo "$R8BRAIN_DIR" "$R8BRAIN_URL" "$R8BRAIN_COMMIT" "r8bbase.h"   "r8brain 7.1"

step "Checking ONNX Runtime ${ORT_VERSION}"
if [ -f "${ORT_DIR}/lib/libonnxruntime.${ORT_VERSION}.dylib" ] && [ -d "${ORT_DIR}/include" ]; then
    ok "ONNX Runtime present: ${ORT_DIR}"
else
    mkdir -p "$ORT_PARENT"
    echo "    Downloading ${ORT_URL}"
    curl -fL --retry 3 -o "${ORT_TGZ}.part" "$ORT_URL" || { rm -f "${ORT_TGZ}.part"; die "ONNX Runtime download failed"; }
    mv "${ORT_TGZ}.part" "$ORT_TGZ"
    actual_sha="$(shasum -a 256 "$ORT_TGZ" | awk '{print $1}')"
    echo "    SHA-256: ${actual_sha}"
    if [ "$SKIP_HASH" -eq 1 ]; then
        warn "--skip-hash: not verifying the download"
    elif [ "${#ORT_SHA256}" -ne 64 ]; then
        rm -f "$ORT_TGZ"
        die "ORT_SHA256 in build_macos.sh is still a placeholder, so the download cannot be verified. Re-run with --skip-hash to continue without verification."
    elif [ "$actual_sha" != "$ORT_SHA256" ]; then
        rm -f "$ORT_TGZ"
        die "SHA-256 mismatch for ${ORT_NAME}.tgz (expected ${ORT_SHA256}). Download deleted."
    else
        ok "SHA-256 verified"
    fi
    rm -rf "$ORT_DIR"
    tar -xzf "$ORT_TGZ" -C "$ORT_PARENT"
    rm -f "$ORT_TGZ"
    [ -f "${ORT_DIR}/lib/libonnxruntime.${ORT_VERSION}.dylib" ] \
        || die "Extracted ONNX Runtime but ${ORT_DIR}/lib/libonnxruntime.${ORT_VERSION}.dylib is missing"
    ok "ONNX Runtime ready: ${ORT_DIR}"
fi

# ── Configure ────────────────────────────────────────────────────────────────
if [ "$INCREMENTAL" -eq 0 ]; then
    step "Configuring CMake (build dir: ${BUILD_DIR})"
    CMAKE_ARGS=(-DCMAKE_BUILD_TYPE=Release -DINFINITE_ROOM_BUILD_TOOLS=ON)
    if [ "$UNIVERSAL" -eq 1 ]; then
        CMAKE_ARGS+=("-DCMAKE_OSX_ARCHITECTURES=arm64;x86_64")
    elif grep -q '^CMAKE_OSX_ARCHITECTURES:.*;' "${BUILD_DIR}/CMakeCache.txt" 2>/dev/null; then
        # An earlier --universal run is cached; go back to this Mac's architecture only.
        CMAKE_ARGS+=("-DCMAKE_OSX_ARCHITECTURES=")
    fi
    cmake -S "$SOURCE_DIR" -B "$BUILD_DIR" "${CMAKE_ARGS[@]}" || die "CMake configuration failed"
    ok "CMake configured"
else
    step "Incremental build - skipping CMake configure"
    [ -f "${BUILD_DIR}/CMakeCache.txt" ] || die "Build dir not configured - run without --incremental first"
fi

# ── Build ────────────────────────────────────────────────────────────────────
step "Building"
JOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
cmake --build "$BUILD_DIR" --config Release --parallel "$JOBS" || die "Build failed"
ok "Build complete"

# Each bundle should carry the runtime (and the model, when present) in Contents/Resources.
check_bundle() { # bundle name
    local res="$1/Contents/Resources"
    [ -d "$1" ] || { warn "$2 missing: $1"; return; }
    ls "$res"/libonnxruntime*.dylib >/dev/null 2>&1 || warn "$2 has no libonnxruntime dylib in Contents/Resources"
    if [ -f "$MODEL_FILE" ] && [ ! -f "${res}/reverb_model_v7.onnx" ]; then
        warn "$2 has no reverb_model_v7.onnx in Contents/Resources"
    fi
}
check_bundle "$VST3_BUNDLE" "VST3"
check_bundle "$AU_BUNDLE"   "AU"
check_bundle "$APP_BUNDLE"  "Standalone"

# ── Acceptance sweep ─────────────────────────────────────────────────────────
if [ "$SWEEP" -eq 1 ]; then
    step "Running acceptance sweep"
    [ -x "$RENDER_TOOL" ] || die "Render tool not found at ${RENDER_TOOL}"
    SWEEP_DIR="${BUILD_DIR}/sweep"
    mkdir -p "$SWEEP_DIR"
    "$RENDER_TOOL" --sweep --out-dir "$SWEEP_DIR" --json "${SWEEP_DIR}/sweep.json" \
        || die "Acceptance sweep FAILED. See ${SWEEP_DIR}/sweep.json"
    ok "Acceptance sweep passed"
fi

# ── Install ──────────────────────────────────────────────────────────────────
if [ "$INSTALL" -eq 1 ]; then
    step "Installing (no sudo needed)"
    if pgrep -x "Infinite Room" >/dev/null 2>&1; then
        osascript -e 'quit app "Infinite Room"' >/dev/null 2>&1 || pkill -x "Infinite Room" || true
        sleep 1
        ok "Closed the running standalone"
    fi
    install_bundle "$VST3_BUNDLE" "$VST3_INSTALL" "VST3"
    install_bundle "$AU_BUNDLE"   "$AU_INSTALL"   "AU"
    install_bundle "$APP_BUNDLE"  "$APP_INSTALL"  "Standalone"
    # Make Logic / GarageBand re-scan Audio Units.
    killall -9 AudioComponentRegistrar >/dev/null 2>&1 || true
    ok "Audio Unit cache refreshed"
fi

# ── Launch ───────────────────────────────────────────────────────────────────
if [ "$RUN" -eq 1 ]; then
    step "Launching standalone"
    if [ "$INSTALL" -eq 1 ] && [ -d "${APP_INSTALL}/Infinite Room.app" ]; then
        open "${APP_INSTALL}/Infinite Room.app"
    else
        open "$APP_BUNDLE"
    fi
    ok "Running"
fi

# ── Summary ──────────────────────────────────────────────────────────────────
echo ""
echo "Artefacts:"
for p in "$VST3_BUNDLE" "$AU_BUNDLE" "$APP_BUNDLE" "$RENDER_TOOL" "$HOST_TEST"; do
    if [ -e "$p" ]; then echo "  $p"; else echo "  (missing) $p"; fi
done
if [ "$INSTALL" -eq 0 ]; then
    echo ""
    echo "Not installed. Re-run with --install, or see docs/INSTALL-MAC.md."
fi
printf '\n%sDONE%s\n' "$C_OK" "$C_OFF"
