#pragma once

#include <JuceHeader.h>
#include <vector>

/** Measurements on impulse responses. */
namespace ir
{
    /** First sample within 30 dB of the peak, in any channel. */
    int detectOnset(const juce::AudioBuffer<float>&);

    /** Decay time from Schroeder backward integration: T20 x 3, averaged over the channels.
        0 if the curve never falls 25 dB. */
    float estimateT60(const juce::AudioBuffer<float>&, double sampleRate);

    /** Sum of squares, averaged over the channels. */
    double meanChannelEnergy(const juce::AudioBuffer<float>&);

    /** RMS over 10 ms windows, in dB below the loudest window. For the decay display. */
    std::vector<float> decayCurveDb(const juce::AudioBuffer<float>&, double sampleRate, int numPoints);
}
