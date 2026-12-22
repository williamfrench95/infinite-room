#pragma once

#include <JuceHeader.h>
#include <cmath>

/**
 * The Focus control: a 4:1 compressor with a fast detector, placed before the reverb. Drum hits
 * and consonants excite the room less, sustained material passes unchanged.
 */
class TransientSoftener
{
public:
    void prepare(double sampleRate)
    {
        attack  = std::exp(-1.0f / (0.001f * (float) sampleRate));   // 1 ms
        release = std::exp(-1.0f / (0.150f * (float) sampleRate));   // 150 ms
        envelope[0] = envelope[1] = 0.0f;
    }

    void process(juce::AudioBuffer<float>& audio, float amount)
    {
        if (amount <= 0.001f) return;

        for (int ch = 0; ch < std::min(audio.getNumChannels(), 2); ++ch)
        {
            float* d  = audio.getWritePointer(ch);
            float env = envelope[ch];
            for (int n = 0; n < audio.getNumSamples(); ++n)
            {
                const float level = std::abs(d[n]);
                const float k     = level > env ? attack : release;
                env = k * env + (1.0f - k) * level;

                float gain = 1.0f;
                if (env > kThreshold)
                    gain = (kThreshold + (env - kThreshold) / kRatio) / env;
                d[n] *= 1.0f - amount * (1.0f - gain);
            }
            envelope[ch] = env;
        }
    }

private:
    static constexpr float kThreshold = 0.05f;
    static constexpr float kRatio     = 4.0f;

    float attack {0.0f}, release {0.0f};
    float envelope[2] {};
};
