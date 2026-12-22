#pragma once

#include <JuceHeader.h>

/** 40 Hz one-pole high-pass: keeps DC and rumble out of the wet signal. */
class DcBlocker
{
public:
    void prepare(double sampleRate)
    {
        coefficient = 1.0f - 2.0f * juce::MathConstants<float>::pi * 40.0f / static_cast<float>(sampleRate);
        x1[0] = x1[1] = y1[0] = y1[1] = 0.0f;
    }

    void process(juce::AudioBuffer<float>& audio)
    {
        for (int ch = 0; ch < std::min(audio.getNumChannels(), 2); ++ch)
        {
            float* d = audio.getWritePointer(ch);
            for (int n = 0; n < audio.getNumSamples(); ++n)
            {
                const float x = d[n];
                d[n] = x - x1[ch] + coefficient * y1[ch];
                x1[ch] = x;
                y1[ch] = d[n];
            }
        }
    }

private:
    float coefficient {0.995f};
    float x1[2] {}, y1[2] {};
};

/** Low cut and high cut on the wet signal, with smoothed cutoffs updated every 16 samples. */
class ToneFilters
{
public:
    void prepare(double sampleRate, int maxBlockSize, float lowCutHz, float highCutHz)
    {
        maxCutoff = static_cast<float>(sampleRate * 0.45);
        const juce::dsp::ProcessSpec spec { sampleRate, (juce::uint32) maxBlockSize, 1 };
        for (int ch = 0; ch < 2; ++ch)
        {
            lowCut[ch].prepare(spec);
            lowCut[ch].setType(juce::dsp::StateVariableTPTFilterType::highpass);
            highCut[ch].prepare(spec);
            highCut[ch].setType(juce::dsp::StateVariableTPTFilterType::lowpass);
        }
        lowCutHzSmoothed.reset(sampleRate, 0.02);
        highCutHzSmoothed.reset(sampleRate, 0.02);
        lowCutHzSmoothed.setCurrentAndTargetValue(lowCutHz);
        highCutHzSmoothed.setCurrentAndTargetValue(highCutHz);
    }

    void process(juce::AudioBuffer<float>& audio, float lowCutHz, float highCutHz)
    {
        lowCutHzSmoothed.setTargetValue(lowCutHz);
        highCutHzSmoothed.setTargetValue(std::min(highCutHz, maxCutoff));

        const int numSamples = audio.getNumSamples();
        for (int start = 0; start < numSamples; start += 16)
        {
            const int   length = std::min(16, numSamples - start);
            const float low    = lowCutHzSmoothed.skip(length);
            const float high   = std::min(highCutHzSmoothed.skip(length), maxCutoff);
            for (int ch = 0; ch < std::min(audio.getNumChannels(), 2); ++ch)
            {
                lowCut[ch].setCutoffFrequency(low);
                highCut[ch].setCutoffFrequency(high);
                float* d = audio.getWritePointer(ch);
                for (int n = start; n < start + length; ++n)
                    d[n] = highCut[ch].processSample(0, lowCut[ch].processSample(0, d[n]));
            }
        }
    }

private:
    juce::dsp::StateVariableTPTFilter<float> lowCut[2], highCut[2];
    juce::SmoothedValue<float> lowCutHzSmoothed, highCutHzSmoothed;
    float maxCutoff {20000.0f};
};
