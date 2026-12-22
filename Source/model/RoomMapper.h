#pragma once

#include <algorithm>
#include <array>
#include <cmath>

/**
 * Turns the plugin's knobs into a room like the ones the network was trained on.
 *
 * The training rooms were 3-15 x 3-20 x 2.5-6 m, with source and mic at least 0.5 m from every
 * wall, a T60 of 0.5-4.0 s, and one absorption value that follows from T60 and the dimensions by
 * Sabine's formula. Inputs that contradict each other, such as a tiny room with a long decay and
 * high absorption, are outside anything the network has seen.
 *
 * The Decay knob goes down to 0.3 s. Between that and 0.5 s the network extrapolates, and the
 * decay is right because IRConditioner enforces it.
 */
namespace ir
{

/** Knob values in the plugin's own parameter units. */
struct Knobs
{
    float decaySeconds {2.0f};   // "decay" parameter, 0.3 – 4.0 s
    float size         {1.0f};   // "size" parameter, 0.5 (booth) – 2.0 (cathedral)
    float srcX {0.3f}, srcY {0.7f};   // normalised floor position, 0.05 – 0.95
    float micX {0.7f}, micY {0.3f};
};

/** A consistent room in metres and seconds. */
struct Room
{
    float width {6.0f}, length {8.0f}, height {3.0f};
    float t60        {2.0f};   // the decay asked for, or the shortest this room can have
    float t60Model   {2.0f};   // the value given to the network to get it, see calib
    float absorption {0.3f};   // follows from t60Model
    float srcX {2.0f}, srcY {2.0f}, srcZ {1.7f};
    float micX {4.0f}, micY {5.0f}, micZ {1.5f};
};

constexpr float kSpeedOfSound      = 343.0f;
constexpr float kSabineConstant    = 24.0f * 2.302585093f;   // 24·ln(10), pyroomacoustics
constexpr float kMinAbsorption     = 0.01f;
constexpr float kMaxAbsorption     = 0.99f;
constexpr float kWallMargin        = 0.5f;
constexpr float kMinSrcMicDistance = 0.5f;

constexpr float kMinWidth = 3.0f,  kMaxWidth  = 15.0f;
constexpr float kMinLength = 3.0f, kMaxLength = 20.0f;
constexpr float kMinHeight = 2.5f, kMaxHeight = 6.0f;
constexpr float kMinT60 = 0.3f,    kMaxT60    = 4.0f;

inline float roomVolume (float w, float l, float h) noexcept { return w * l * h; }
inline float roomSurface(float w, float l, float h) noexcept { return 2.0f * (w * l + w * h + l * h); }

/** Energy absorption for a target T60, exactly as pyroomacoustics.inverse_sabine. */
inline float inverseSabine(float t60, float w, float l, float h) noexcept
{
    return kSabineConstant * roomVolume(w, l, h) / (kSpeedOfSound * roomSurface(w, l, h) * t60);
}

/** T60 that a room with the given uniform absorption produces (Sabine). */
inline float sabineT60(float w, float l, float h, float absorption) noexcept
{
    return kSabineConstant * roomVolume(w, l, h) / (kSpeedOfSound * roomSurface(w, l, h) * absorption);
}

/** Size knob 0.5–2.0 → dimensions inside the training range. */
inline void sizeToDimensions(float size, float& w, float& l, float& h) noexcept
{
    const float s = std::clamp((size - 0.5f) / 1.5f, 0.0f, 1.0f);
    w = kMinWidth + (kMaxWidth - kMinWidth) * std::pow(s, 0.8f);   // 3 → 15 m
    l = std::min(kMaxLength, w * 1.35f);                            // 4.05 → 20 m
    h = kMinHeight + (kMaxHeight - kMinHeight) * s;                 // 2.5 → 6 m
}

//==============================================================================
namespace calib
{
    // The network's early decay is not quite the T60 it is given. This is what it gives, for
    // each size (row) and T60 (column), measured by tools/analysis/calibrate_t60.py.
    constexpr int   kNumSizes = 6, kNumFed = 8;
    constexpr float kSizes[kNumSizes] = { 0.5f, 0.8f, 1.1f, 1.4f, 1.7f, 2.0f };
    constexpr float kFed[kNumFed]     = { 0.3f, 0.5f, 0.8f, 1.2f, 1.8f, 2.5f, 3.2f, 4.0f };
    constexpr float kMeasured[kNumSizes][kNumFed] = {
        { 0.200f, 0.479f, 0.729f, 1.358f, 2.086f, 2.847f, 3.639f, 4.291f },
        { 0.383f, 0.623f, 0.823f, 1.453f, 2.184f, 3.108f, 3.960f, 4.583f },
        { 0.446f, 0.669f, 0.888f, 1.553f, 2.270f, 3.174f, 4.023f, 4.642f },
        { 0.514f, 0.663f, 0.882f, 1.584f, 2.280f, 3.260f, 4.053f, 4.676f },
        { 0.518f, 0.686f, 0.896f, 1.572f, 2.265f, 3.318f, 4.165f, 4.694f },
        { 0.524f, 0.700f, 0.883f, 1.522f, 2.168f, 3.242f, 4.147f, 4.643f },
    };

    /** Response curve for a size knob value: measured T60 for each kFed entry, made monotonic. */
    inline std::array<float, kNumFed> curveForSize(float size) noexcept
    {
        size = std::clamp(size, kSizes[0], kSizes[kNumSizes - 1]);
        int i = 0;
        while (i < kNumSizes - 2 && size > kSizes[i + 1]) ++i;
        const float a = (size - kSizes[i]) / (kSizes[i + 1] - kSizes[i]);
        std::array<float, kNumFed> c {};
        float runningMax = 0.0f;
        for (int j = 0; j < kNumFed; ++j)
        {
            const float v = kMeasured[i][j] + a * (kMeasured[i + 1][j] - kMeasured[i][j]);
            runningMax = std::max(runningMax, v);
            c[(size_t) j] = runningMax;
        }
        return c;
    }

    /** T60 to feed the model so that the measured decay lands on `target`. */
    inline float fedT60ForTarget(float size, float target) noexcept
    {
        const auto c = curveForSize(size);
        if (target <= c[0]) return kFed[0];
        for (int j = 0; j < kNumFed - 1; ++j)
        {
            if (target <= c[(size_t) j + 1])
            {
                const float span = c[(size_t) j + 1] - c[(size_t) j];
                const float a = span > 1.0e-6f ? (target - c[(size_t) j]) / span : 0.0f;
                return kFed[j] + a * (kFed[j + 1] - kFed[j]);
            }
        }
        // Beyond the table: extrapolate with the last segment's slope.
        const float slope = (kFed[kNumFed - 1] - kFed[kNumFed - 2])
                          / std::max(1.0e-6f, c[kNumFed - 1] - c[kNumFed - 2]);
        return std::min(kMaxT60, kFed[kNumFed - 1] + (target - c[kNumFed - 1]) * slope);
    }

    /** Decay the model is expected to produce for a fed value (the forward table). */
    inline float expectedMeasuredT60(float size, float fed) noexcept
    {
        const auto c = curveForSize(size);
        if (fed <= kFed[0]) return c[0];
        for (int j = 0; j < kNumFed - 1; ++j)
            if (fed <= kFed[j + 1])
            {
                const float a = (fed - kFed[j]) / (kFed[j + 1] - kFed[j]);
                return c[(size_t) j] + a * (c[(size_t) j + 1] - c[(size_t) j]);
            }
        return c[kNumFed - 1];
    }
} // namespace calib

//==============================================================================
inline Room mapKnobsToRoom(const Knobs& k) noexcept
{
    Room r;
    sizeToDimensions(k.size, r.width, r.length, r.height);

    r.t60 = std::clamp(k.decaySeconds, kMinT60, kMaxT60);
    r.t60Model = std::clamp(calib::fedT60ForTarget(k.size, r.t60), kMinT60, kMaxT60);

    // Absorption consistent with the fed decay. If the room cannot physically reach it
    // (absorption would exceed the maximum) clamp and report what the room can do.
    float a = inverseSabine(r.t60Model, r.width, r.length, r.height);
    if (a > kMaxAbsorption)
    {
        a = kMaxAbsorption;
        r.t60Model = sabineT60(r.width, r.length, r.height, a);
        r.t60 = std::max(r.t60, calib::expectedMeasuredT60(k.size, r.t60Model));
    }
    r.absorption = std::max(a, kMinAbsorption);

    auto place = [](float n, float extent)
    {
        return kWallMargin + std::clamp(n, 0.0f, 1.0f) * (extent - 2.0f * kWallMargin);
    };
    r.srcX = place(k.srcX, r.width);
    r.srcY = place(k.srcY, r.length);
    r.micX = place(k.micX, r.width);
    r.micY = place(k.micY, r.length);
    r.srcZ = std::clamp(1.7f, 1.0f, r.height - kWallMargin);
    r.micZ = std::clamp(1.5f, 1.0f, r.height - kWallMargin);

    // The model was never trained on a mic sitting on the source: keep 0.5 m between them.
    float dx = r.micX - r.srcX;
    float dy = r.micY - r.srcY;
    float d  = std::sqrt(dx * dx + dy * dy);
    if (d < kMinSrcMicDistance)
    {
        if (d < 1.0e-3f) { dx = 1.0f; dy = 0.0f; d = 1.0f; }
        const auto placeMic = [&r](float x, float y)
        {
            const float length = kMinSrcMicDistance / std::sqrt(x * x + y * y);
            r.micX = r.srcX + x * length;
            r.micY = r.srcY + y * length;
            return r.micX >= kWallMargin && r.micX <= r.width  - kWallMargin
                && r.micY >= kWallMargin && r.micY <= r.length - kWallMargin;
        };
        // Along the line between them, on the other side, or for a source in a corner towards the middle.
        if (! placeMic(dx, dy) && ! placeMic(-dx, -dy))
            placeMic(0.5f * r.width - r.srcX, 0.5f * r.length - r.srcY);
    }
    return r;
}

/** The network's inputs: dimensions, T60, absorption in six bands, source and mic positions. The
    training data had the same absorption in every band. */
inline std::array<float, 16> roomToFeatures(const Room& r) noexcept
{
    return {
        r.width, r.length, r.height, r.t60Model,
        r.absorption, r.absorption, r.absorption, r.absorption, r.absorption, r.absorption,
        r.srcX, r.srcY, r.srcZ,
        r.micX, r.micY, r.micZ
    };
}

inline bool featuresEqual(const std::array<float, 16>& a, const std::array<float, 16>& b, float tol = 1.0e-4f) noexcept
{
    for (size_t i = 0; i < 16; ++i)
        if (std::abs(a[i] - b[i]) > tol) return false;
    return true;
}

} // namespace ir
