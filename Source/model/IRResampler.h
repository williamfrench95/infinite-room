#pragma once

#include <JuceHeader.h>

namespace ir
{
    /** Resamples an impulse response with r8brain. Allocates; not for the audio thread. */
    juce::AudioBuffer<float> resample(const juce::AudioBuffer<float>&, double fromRate, double toRate);
}
