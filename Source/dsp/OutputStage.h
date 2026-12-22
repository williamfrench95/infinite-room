#pragma once

#include <JuceHeader.h>
#include <cmath>
#include <vector>

/** Width, dry/wet mix, wet level, ducking and the final soft clip. Every control is smoothed over 20 ms. */
class OutputStage
{
public:
    struct Settings
    {
        float mix {0.35f};
        float wetGain {0.5f};
        float width {0.5f};     // 0 = mono, 0.5 = as generated, 1 = twice the side signal
        float ducking {0.0f};
    };

    void prepare(double sampleRate, int maxBlockSize, const Settings& s)
    {
        for (auto* v : { &mix, &wetGain, &width, &ducking }) v->reset(sampleRate, 0.02);
        mix.setCurrentAndTargetValue(s.mix);
        wetGain.setCurrentAndTargetValue(s.wetGain);
        width.setCurrentAndTargetValue(s.width);
        ducking.setCurrentAndTargetValue(s.ducking);
        for (auto* g : { &dryGains, &wetGains, &duckGains }) g->assign((size_t) maxBlockSize, 0.0f);
        envelope = 0.0001f;
    }

    /** output = dry and wet mixed. `wet` is modified. */
    void process(juce::AudioBuffer<float>& output, const juce::AudioBuffer<float>& dry,
                 juce::AudioBuffer<float>& wet, const Settings& s)
    {
        mix.setTargetValue(s.mix);
        wetGain.setTargetValue(s.wetGain);
        width.setTargetValue(s.width);
        ducking.setTargetValue(s.ducking);

        applyWidth(wet);
        computeGains(dry);

        for (int ch = 0; ch < output.getNumChannels(); ++ch)
        {
            float* out     = output.getWritePointer(ch);
            const float* d = dry.getReadPointer(ch);
            const float* w = wet.getReadPointer(ch);
            for (int n = 0; n < output.getNumSamples(); ++n)
                out[n] = softClip(dryGains[(size_t) n] * d[n] + wetGains[(size_t) n] * w[n] * duckGains[(size_t) n]);
        }
    }

private:
    void applyWidth(juce::AudioBuffer<float>& wet)
    {
        if (wet.getNumChannels() < 2)
        {
            width.skip(wet.getNumSamples());
            return;
        }
        float* left  = wet.getWritePointer(0);
        float* right = wet.getWritePointer(1);
        for (int n = 0; n < wet.getNumSamples(); ++n)
        {
            const float sideGain = width.getNextValue() * 2.0f;
            const float mid  = 0.5f * (left[n] + right[n]);
            const float side = 0.5f * (left[n] - right[n]);
            left[n]  = mid + side * sideGain;
            right[n] = mid - side * sideGain;
        }
    }

    /** Per-sample gains, computed once for all channels. Ducking follows the mean dry level. */
    void computeGains(const juce::AudioBuffer<float>& dry)
    {
        const int numChannels = dry.getNumChannels();
        for (int n = 0; n < dry.getNumSamples(); ++n)
        {
            float level = 0.0f;
            for (int ch = 0; ch < numChannels; ++ch) level += std::abs(dry.getSample(ch, n));
            level /= (float) numChannels;
            envelope += (level > envelope ? 0.1f : 0.0005f) * (level - envelope);

            const float m = mix.getNextValue();
            dryGains[(size_t) n]  = 1.0f - m;
            wetGains[(size_t) n]  = m * wetGain.getNextValue();
            duckGains[(size_t) n] = 1.0f - ducking.getNextValue() * std::min(1.0f, envelope * 4.0f);
        }
    }

    /** Bit-exact below 0.8, tanh-shaped above, always under 1. */
    static float softClip(float x)
    {
        const float a = std::abs(x);
        return a <= 0.8f ? x : std::copysign(0.8f + 0.2f * std::tanh((a - 0.8f) / 0.2f), x);
    }

    juce::SmoothedValue<float> mix, wetGain, width, ducking;
    std::vector<float> dryGains, wetGains, duckGains;
    float envelope {0.0001f};
};
