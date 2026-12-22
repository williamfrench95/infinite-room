#pragma once

#include <JuceHeader.h>
#include <vector>

/**
 * IR Resampler — High-quality polyphase resampling for impulse responses.
 *
 * Our model always produces IRs at 48kHz. The host DAW may run at 44.1, 48,
 * 88.2, 96, or 192kHz. This class converts between them using r8brain-free-src.
 *
 * Cost: one-time per IR change (run on inference thread, not audio thread).
 */
class IRResampler
{
public:
    IRResampler() = default;
    ~IRResampler() = default;

    /**
     * Resample a stereo IR from 48kHz to the target sample rate.
     *
     * @param inputIR     Source IR at 48kHz, [2, 120000] layout
     * @param targetRate  DAW sample rate in Hz
     * @return            Resampled IR at targetRate
     */
    juce::AudioBuffer<float> resample(const juce::AudioBuffer<float>& inputIR,
                                      double targetRate);

    static constexpr double kModelSampleRate = 48000.0;
    static constexpr int    kModelIRLength   = 120000;  // 2.5s @ 48kHz

private:
    // Resample a single mono channel
    std::vector<float> resampleMono(const float* src, int srcLength,
                                    double srcRate, double dstRate);
};
