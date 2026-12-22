#pragma once

#include <JuceHeader.h>
#include <atomic>
#include "model/RoomMapper.h"

namespace param
{
    inline constexpr auto decay    = "decay";
    inline constexpr auto damping  = "damping";
    inline constexpr auto size     = "size";
    inline constexpr auto srcX     = "src_x";
    inline constexpr auto srcY     = "src_y";
    inline constexpr auto micX     = "mic_x";
    inline constexpr auto micY     = "mic_y";
    inline constexpr auto reverse  = "reverse";
    inline constexpr auto mix      = "mix";
    inline constexpr auto wetTrim  = "wettrim";
    inline constexpr auto width    = "width";
    inline constexpr auto preDelay = "predelay";
    inline constexpr auto ducking  = "ducking";
    inline constexpr auto lowCut   = "lowcut";
    inline constexpr auto highCut  = "highcut";
    inline constexpr auto eqOn     = "eqpost";
    inline constexpr auto modRate  = "modrate";
    inline constexpr auto modDepth = "moddepth";
    inline constexpr auto shimmer  = "shimmer";
    inline constexpr auto focus    = "focus";
    inline constexpr auto preset   = "preset";     // last preset chosen; shown, never re-applied on load
    inline constexpr auto uiMotion = "uimotion";   // interface animation on or off

    juce::AudioProcessorValueTreeState::ParameterLayout createLayout();
}

/** The controls that shape the impulse response. A change to any of them needs a new room. */
struct RoomControls
{
    ir::Knobs knobs;
    float     damping {0.0f};
    bool      reverse {false};
};

/** Lock-free access to the current parameter values from any thread. */
class ParameterValues
{
public:
    explicit ParameterValues(const juce::AudioProcessorValueTreeState&);

    RoomControls roomControls() const;

    const std::atomic<float> &decay, &damping, &size, &srcX, &srcY, &micX, &micY, &reverse;
    const std::atomic<float> &mix, &wetTrim, &width, &preDelay, &ducking;
    const std::atomic<float> &lowCut, &highCut, &eqOn;
    const std::atomic<float> &modRate, &modDepth, &shimmer, &focus;
};
