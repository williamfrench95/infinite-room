#pragma once

#include <string>

/**
 * Factory presets for Infinite Room.
 *
 * Every room parameter here goes through ir::mapKnobsToRoom(), so a preset is a
 * physically consistent room inside the model's training range: `size` sets the
 * dimensions, `decayTime` sets T60, and absorption is derived from both.
 */
struct Preset
{
    const char* name;
    float decayTime;   // 0.3 – 4.0 s
    float damping;     // 0 – 1, applied as a filter on the IR (not a model input)
    float mix;         // 0 – 1 dry/wet
    float srcX;        // 0 – 1 normalised floor position
    float srcY;
    float micX;
    float micY;
    float predelay;    // ms, extra on top of the room's own propagation delay
    float width;       // 0 – 1 stereo width (0.5 = as generated)
    float size;        // 0.5 (booth) – 2.0 (cathedral)
};

static constexpr int kNumPresets = 12;

static const Preset kFactoryPresets[kNumPresets] =
{
    //  name                  decay  damp   mix    srcX   srcY   micX   micY   pre    width  size
    { "Booth",               0.3f,  0.80f, 0.25f, 0.40f, 0.60f, 0.60f, 0.40f, 0.f,   0.30f, 0.5f },
    { "Living Room",         0.6f,  0.60f, 0.35f, 0.3f,  0.7f,  0.7f,  0.3f,  0.f,   0.50f, 0.7f },
    { "Studio",              0.8f,  0.50f, 0.30f, 0.4f,  0.6f,  0.6f,  0.4f,  0.f,   0.40f, 0.8f },
    { "Garage",              1.2f,  0.35f, 0.40f, 0.35f, 0.65f, 0.65f, 0.35f, 0.f,   0.55f, 0.9f },
    { "Large Hall",          2.0f,  0.25f, 0.50f, 0.3f,  0.4f,  0.7f,  0.6f,  0.f,   0.65f, 1.5f },
    { "Concert Hall",        2.8f,  0.15f, 0.55f, 0.4f,  0.3f,  0.6f,  0.7f,  0.f,   0.70f, 1.8f },
    { "Cathedral",           3.5f,  0.10f, 0.60f, 0.5f,  0.2f,  0.5f,  0.8f,  0.f,   0.75f, 2.0f },
    { "Ambient Space",       4.0f,  0.05f, 0.70f, 0.5f,  0.1f,  0.5f,  0.9f,  0.f,   0.80f, 2.0f },
    { "Tiled Bathroom",      0.9f,  0.30f, 0.40f, 0.40f, 0.60f, 0.60f, 0.40f, 0.f,   0.45f, 0.6f },
    { "Empty Warehouse",     2.5f,  0.20f, 0.55f, 0.3f,  0.3f,  0.7f,  0.7f,  0.f,   0.70f, 1.7f },
    { "Car Interior",        0.25f, 0.85f, 0.20f, 0.35f, 0.60f, 0.65f, 0.40f, 0.f,   0.30f, 0.5f },
    { "Underground Vault",   3.2f,  0.12f, 0.65f, 0.4f,  0.3f,  0.6f,  0.7f,  0.f,   0.65f, 1.3f },
};

/** Returns the preset index whose name matches, or -1 if not found. */
inline int findPresetByName(const std::string& name)
{
    for (int i = 0; i < kNumPresets; ++i)
        if (name == kFactoryPresets[i].name)
            return i;
    return -1;
}
