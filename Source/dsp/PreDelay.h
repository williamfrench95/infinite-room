#pragma once

#include <JuceHeader.h>
#include <vector>

/** Delay in front of the reverb. A change crossfades between two read heads over 30 ms. */
class PreDelay
{
public:
    static constexpr float kMaxSeconds = 0.1f;

    void prepare(double sampleRate, int maxBlockSize, float delayMs)
    {
        sr     = sampleRate;
        length = static_cast<int>(kMaxSeconds * sampleRate) + maxBlockSize + 1;
        for (auto& l : line) l.assign((size_t) length, 0.0f);
        writePos = 0;
        current  = target = toSamples(delayMs);
        fade     = 1.0f;
        fadeStep = 1.0f / static_cast<float>(0.03 * sampleRate);
    }

    void process(juce::AudioBuffer<float>& audio, float delayMs)
    {
        const int wanted = toSamples(delayMs);
        if (wanted != target && fade >= 1.0f)
        {
            current = target;
            target  = wanted;
            fade    = 0.0f;
        }

        const int numChannels = std::min(audio.getNumChannels(), 2);
        for (int n = 0; n < audio.getNumSamples(); ++n)
        {
            const int readCurrent = wrap(writePos - current);
            const int readTarget  = wrap(writePos - target);
            for (int ch = 0; ch < numChannels; ++ch)
            {
                float* d = audio.getWritePointer(ch);
                const float in = d[n];
                const float a  = current == 0 ? in : line[ch][(size_t) readCurrent];
                const float b  = target  == 0 ? in : line[ch][(size_t) readTarget];
                line[ch][(size_t) writePos] = in;   // written even at zero delay, so the next change has a history
                d[n] = a + (b - a) * fade;
            }
            writePos = (writePos + 1) % length;
            if (fade < 1.0f) fade = std::min(1.0f, fade + fadeStep);
        }
        if (fade >= 1.0f) current = target;
    }

private:
    int toSamples(float ms) const { return std::min(static_cast<int>(ms * 0.001f * sr), length - 1); }
    int wrap(int i) const         { return i < 0 ? i + length : i; }

    double sr {48000.0};
    int    length {1};
    std::vector<float> line[2];
    int    writePos {0}, current {0}, target {0};
    float  fade {1.0f}, fadeStep {0.0f};
};
