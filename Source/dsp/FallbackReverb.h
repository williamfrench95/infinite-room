#pragma once

#include <JuceHeader.h>

/** Algorithmic reverb heard until the first generated room is playing, then faded out over 100 ms. */
class FallbackReverb
{
public:
    void prepare(double sampleRate, int maxBlockSize)
    {
        reverb.prepare({ sampleRate, (juce::uint32) maxBlockSize, 2 });
        reverb.reset();
        juce::dsp::Reverb::Parameters p;
        p.roomSize = 0.5f;
        p.damping  = 0.5f;
        p.wetLevel = 1.0f;
        p.dryLevel = 0.0f;
        reverb.setParameters(p);
        buffer.setSize(2, maxBlockSize);
        fadeStep = 1.0f / static_cast<float>(0.1 * sampleRate);
    }

    void restart()        { gain = 1.0f; }
    bool isAudible() const { return gain > 0.0f; }

    /** Renders the fallback for this block. Call before the convolver overwrites `input`. */
    void render(const juce::AudioBuffer<float>& input)
    {
        const auto numChannels = (size_t) input.getNumChannels(), numSamples = (size_t) input.getNumSamples();
        for (int ch = 0; ch < input.getNumChannels(); ++ch)
            buffer.copyFrom(ch, 0, input, ch, 0, input.getNumSamples());
        juce::dsp::AudioBlock<float> block(buffer.getArrayOfWritePointers(), numChannels, numSamples);
        reverb.process(juce::dsp::ProcessContextReplacing<float>(block));
    }

    /** Mixes the rendered fallback over `wet`, fading it out once a generated room is playing. */
    void mixInto(juce::AudioBuffer<float>& wet, bool roomIsPlaying)
    {
        for (int n = 0; n < wet.getNumSamples(); ++n)
        {
            if (roomIsPlaying) gain = std::max(0.0f, gain - fadeStep);
            for (int ch = 0; ch < wet.getNumChannels(); ++ch)
            {
                float* w = wet.getWritePointer(ch);
                w[n] = w[n] * (1.0f - gain) + buffer.getSample(ch, n) * gain;
            }
        }
    }

private:
    juce::dsp::Reverb        reverb;
    juce::AudioBuffer<float> buffer;
    float gain {1.0f}, fadeStep {0.0f};
};
