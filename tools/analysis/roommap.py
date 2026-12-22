"""Python mirror of the NEW C++ room mapping for the Infinite Room plugin.

This is the contract the plugin uses to turn six user knobs into the 16
geometry features the ONNX reverb model consumes.  Keep this in exact sync
with the C++ implementation.
"""
import math

LN10 = math.log(10.0)
C_AIR = 343.0

# name, decay(s), damping, mix, srcX, srcY, micX, micY, predelay(ms), width, size
PRESETS = [
    ("Booth",             0.30, 0.80, 0.25, 0.40, 0.60, 0.60, 0.40, 0, 0.30, 0.5),
    ("Living Room",       0.60, 0.60, 0.35, 0.3, 0.7, 0.7, 0.3, 0, 0.50, 0.7),
    ("Studio",            0.80, 0.50, 0.30, 0.4, 0.6, 0.6, 0.4, 0, 0.40, 0.8),
    ("Garage",            1.20, 0.35, 0.40, 0.35, 0.65, 0.65, 0.35, 0, 0.55, 0.9),
    ("Large Hall",        2.00, 0.25, 0.50, 0.3, 0.4, 0.7, 0.6, 0, 0.65, 1.5),
    ("Concert Hall",      2.80, 0.15, 0.55, 0.4, 0.3, 0.6, 0.7, 0, 0.70, 1.8),
    ("Cathedral",         3.50, 0.10, 0.60, 0.5, 0.2, 0.5, 0.8, 0, 0.75, 2.0),
    ("Ambient Space",     4.00, 0.05, 0.70, 0.5, 0.1, 0.5, 0.9, 0, 0.80, 2.0),
    ("Tiled Bathroom",    0.90, 0.30, 0.40, 0.40, 0.60, 0.60, 0.40, 0, 0.45, 0.6),
    ("Empty Warehouse",   2.50, 0.20, 0.55, 0.3, 0.3, 0.7, 0.7, 0, 0.70, 1.7),
    ("Car Interior",      0.25, 0.85, 0.20, 0.35, 0.60, 0.65, 0.40, 0, 0.30, 0.5),
    ("Underground Vault", 3.20, 0.12, 0.65, 0.4, 0.3, 0.6, 0.7, 0, 0.65, 1.3),
]

PRESET_FIELDS = ("name", "decay", "damping", "mix", "srcX", "srcY",
                 "micX", "micY", "predelay", "width", "size")


def _clamp(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def _place(knob, extent):
    """Map a 0..1 knob to a coordinate 0.5 m .. extent-0.5 m inside the walls."""
    return 0.5 + _clamp(knob, 0.0, 1.0) * (extent - 1.0)


def room_dims(size):
    """size knob 0.5..2.0 -> (width, length, height) in metres."""
    t = _clamp((size - 0.5) / 1.5, 0.0, 1.0)
    width = 3.0 + 12.0 * t ** 0.8
    length = min(20.0, width * 1.35)
    height = 2.5 + 3.5 * t
    return width, length, height


def inverse_sabine(t60, width, length, height):
    """Energy absorption for a target T60 (pyroomacoustics.inverse_sabine)."""
    V = width * length * height
    S = 2.0 * (width * length + width * height + length * height)
    return 24.0 * LN10 * V / (C_AIR * S * t60)


def sabine_t60(width, length, height, absorption):
    """T60 a room with the given uniform absorption produces (Sabine)."""
    V = width * length * height
    S = 2.0 * (width * length + width * height + length * height)
    return 24.0 * LN10 * V / (C_AIR * S * absorption)


# ---------------------------------------------------------------------------
# T60 calibration.  The shipped model's NATURAL EARLY DECAY differs from the
# T60 it is fed, so this grid is inverted (fed_t60_for_target) to land the
# measured decay on the knob.  Grid definition (Schroeder T20x3, mean of L/R):
# notch the k*fs/16 comb, run enforce_decay with target = 2*fed to strip the
# slow late floor while keeping the natural early decay, no damping.  Exact
# mirror of ir::calib in Source/RoomMapper.h; regenerate with calibrate_t60.py.
# ---------------------------------------------------------------------------
CALIB_SIZES = [0.5, 0.8, 1.1, 1.4, 1.7, 2.0]
CALIB_FED = [0.3, 0.5, 0.8, 1.2, 1.8, 2.5, 3.2, 4.0]
CALIB_MEASURED = [
    [0.200, 0.479, 0.729, 1.358, 2.086, 2.847, 3.639, 4.291],
    [0.383, 0.623, 0.823, 1.453, 2.184, 3.108, 3.960, 4.583],
    [0.446, 0.669, 0.888, 1.553, 2.270, 3.174, 4.023, 4.642],
    [0.514, 0.663, 0.882, 1.584, 2.280, 3.260, 4.053, 4.676],
    [0.518, 0.686, 0.896, 1.572, 2.265, 3.318, 4.165, 4.694],
    [0.524, 0.700, 0.883, 1.522, 2.168, 3.242, 4.147, 4.643],
]


def _curve_for_size(size):
    """Measured-vs-fed response curve for a size knob, made monotonic."""
    n = len(CALIB_SIZES)
    size = _clamp(size, CALIB_SIZES[0], CALIB_SIZES[-1])
    i = 0
    while i < n - 2 and size > CALIB_SIZES[i + 1]:
        i += 1
    a = (size - CALIB_SIZES[i]) / (CALIB_SIZES[i + 1] - CALIB_SIZES[i])
    curve = []
    running_max = 0.0
    for j in range(len(CALIB_FED)):
        v = CALIB_MEASURED[i][j] + a * (CALIB_MEASURED[i + 1][j] - CALIB_MEASURED[i][j])
        running_max = max(running_max, v)
        curve.append(running_max)
    return curve


def fed_t60_for_target(size, target):
    """T60 to feed the model so the measured decay lands on `target`."""
    c = _curve_for_size(size)
    n = len(CALIB_FED)
    if target <= c[0]:
        return CALIB_FED[0]
    for j in range(n - 1):
        if target <= c[j + 1]:
            span = c[j + 1] - c[j]
            a = (target - c[j]) / span if span > 1e-6 else 0.0
            return CALIB_FED[j] + a * (CALIB_FED[j + 1] - CALIB_FED[j])
    slope = (CALIB_FED[n - 1] - CALIB_FED[n - 2]) / max(1e-6, c[n - 1] - c[n - 2])
    return min(4.0, CALIB_FED[n - 1] + (target - c[n - 1]) * slope)


def expected_measured_t60(size, fed):
    """Decay the model is expected to produce for a fed value (forward table)."""
    c = _curve_for_size(size)
    n = len(CALIB_FED)
    if fed <= CALIB_FED[0]:
        return c[0]
    for j in range(n - 1):
        if fed <= CALIB_FED[j + 1]:
            a = (fed - CALIB_FED[j]) / (CALIB_FED[j + 1] - CALIB_FED[j])
            return c[j] + a * (c[j + 1] - c[j])
    return c[n - 1]


def _positions(width, length, height, src_x_knob, src_y_knob, mic_x_knob, mic_y_knob):
    src_x = _place(src_x_knob, width)
    src_y = _place(src_y_knob, length)
    src_z = _clamp(1.7, 1.0, height - 0.5)
    mic_x = _place(mic_x_knob, width)
    mic_y = _place(mic_y_knob, length)
    mic_z = _clamp(1.5, 1.0, height - 0.5)
    # enforce a minimum floor-plane separation between source and mic
    dx = mic_x - src_x
    dy = mic_y - src_y
    dist = math.hypot(dx, dy)
    if dist < 0.5:
        if dist < 1e-3:
            ux, uy = 1.0, 0.0  # coincident -> push along +x
        else:
            ux, uy = dx / dist, dy / dist
        lo_x, hi_x = 0.5, width - 0.5
        lo_y, hi_y = 0.5, length - 0.5
        nx = src_x + 0.5 * ux
        ny = src_y + 0.5 * uy
        if nx < lo_x or nx > hi_x or ny < lo_y or ny > hi_y:
            nx = src_x - 0.5 * ux
            ny = src_y - 0.5 * uy
        mic_x = _clamp(nx, lo_x, hi_x)
        mic_y = _clamp(ny, lo_y, hi_y)
    return src_x, src_y, src_z, mic_x, mic_y, mic_z


def _assemble(width, length, height, t60_model, absorption,
              src_x, src_y, mic_x, mic_y):
    s_x, s_y, s_z, m_x, m_y, m_z = _positions(width, length, height,
                                              src_x, src_y, mic_x, mic_y)
    return [width, length, height, t60_model,
            absorption, absorption, absorption, absorption, absorption, absorption,
            s_x, s_y, s_z, m_x, m_y, m_z]


def features_for_fed(size, fed, src_x=0.3, src_y=0.7, mic_x=0.7, mic_y=0.3):
    """Feature vector feeding `fed` seconds directly, with NO calibration.

    Used to regenerate the calibration grid.  Absorption is inverse-Sabine of
    the fed value, clamped to 0.99 (t60 recomputed) then 0.01.
    """
    width, length, height = room_dims(size)
    t60_model = _clamp(fed, 0.3, 4.0)
    a = inverse_sabine(t60_model, width, length, height)
    if a > 0.99:
        a = 0.99
        t60_model = sabine_t60(width, length, height, a)
    absorption = max(a, 0.01)
    return _assemble(width, length, height, t60_model, absorption,
                     src_x, src_y, mic_x, mic_y)


def map_knobs(decay, size, src_x, src_y, mic_x, mic_y):
    """Six knobs -> a consistent, calibrated room (mirror of mapKnobsToRoom).

    Returns a dict with dims, t60_target (the ask, physically clamped),
    t60_model (the calibrated value fed to the model), absorption, source/mic
    positions and the 16-value feature vector (which uses t60_model).
    """
    width, length, height = room_dims(size)
    t60_target = _clamp(decay, 0.3, 4.0)
    t60_model = _clamp(fed_t60_for_target(size, t60_target), 0.3, 4.0)
    a = inverse_sabine(t60_model, width, length, height)
    if a > 0.99:
        a = 0.99
        t60_model = sabine_t60(width, length, height, a)
        t60_target = max(t60_target, expected_measured_t60(size, t60_model))
    absorption = max(a, 0.01)
    features = _assemble(width, length, height, t60_model, absorption,
                         src_x, src_y, mic_x, mic_y)
    return {
        'width': width, 'length': length, 'height': height,
        't60_target': t60_target, 't60_model': t60_model,
        'absorption': absorption,
        'src': tuple(features[10:13]), 'mic': tuple(features[13:16]),
        'features': features,
    }


def knobs_to_features(decay, size, src_x, src_y, mic_x, mic_y):
    """Six user knobs -> the 16-value, CALIBRATED feature vector.

    Knobs: decay (s), size (0.5..2.0) and four 0..1 position knobs.  Feeds the
    calibrated t60 (fed_t60_for_target) so the measured decay lands on `decay`.
    """
    return map_knobs(decay, size, src_x, src_y, mic_x, mic_y)['features']


def preset_features(preset):
    """Map one PRESETS row through the new mapping -> 16 features."""
    name, decay, damping, mix, src_x, src_y, mic_x, mic_y, predelay, width, size = preset
    return knobs_to_features(decay, size, src_x, src_y, mic_x, mic_y)


if __name__ == '__main__':
    for p in PRESETS:
        r = map_knobs(p[1], p[10], p[4], p[5], p[6], p[7])
        print('%-18s decay=%.2f size=%.2f -> target=%.2f fed=%.2f abs=%.3f '
              'dims=%.1fx%.1fx%.1f'
              % (p[0], p[1], p[10], r['t60_target'], r['t60_model'],
                 r['absorption'], r['width'], r['length'], r['height']))
