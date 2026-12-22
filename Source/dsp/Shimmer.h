#pragma once

#include <JuceHeader.h>
#include <cmath>

/**
 * Octave-up feedback through the room. The wet signal is shifted up, filtered and soft-limited,
 * then heard directly and sent back into the reverb, so each pass climbs another octave.
 *
 * Call order per block: addFeedback() before the reverb, addVoice() after it.
 */
class Shimmer
{
public:
    void prepare(double sampleRate, int maxBlockSize, float amount)
    {
        grain = static_cast<int>(sampleRate * 0.1);
        delay.setSize(2, grain * 2 + maxBlockSize);
        delay.clear();
        writePos = 0;
        phase = 0.0f;

        lowPass.reset();
        lowPass.state = juce::dsp::IIR::Coefficients<float>::makeLowPass(sampleRate, 4000.0f);
        lowPass.prepare({ sampleRate, (juce::uint32) maxBlockSize, 2 });
        highPassCoefficient = 1.0f - 2.0f * juce::MathConstants<float>::pi * 180.0f / static_cast<float>(sampleRate);
        highPassX[0] = highPassX[1] = highPassY[0] = highPassY[1] = 0.0f;

        amountSmoothed.reset(sampleRate, 0.05);
        amountSmoothed.setCurrentAndTargetValue(amount);
        feedback.setSize(2, maxBlockSize);
        feedback.clear();
        voice.setSize(2, maxBlockSize);
        active = false;
    }

    void addFeedback(juce::AudioBuffer<float>& wet, float amount)
    {
        const bool wasActive = active;
        amountSmoothed.setTargetValue(amount);
        active = amountSmoothed.getTargetValue() > 0.001f || amountSmoothed.getCurrentValue() > 0.001f;
        if (! active)
        {
            if (wasActive) feedback.clear();
            amountSmoothed.skip(wet.getNumSamples());
            return;
        }
        for (int ch = 0; ch < wet.getNumChannels(); ++ch)
        {
            float* w = wet.getWritePointer(ch);
            const float* fb = feedback.getReadPointer(ch);
            for (int n = 0; n < wet.getNumSamples(); ++n)
                w[n] += fb[n] * (0.6f * (ch == 0 ? amountSmoothed.getNextValue() : amountSmoothed.getCurrentValue()));
        }
    }

    void addVoice(juce::AudioBuffer<float>& wet)
    {
        if (! active) return;
        renderOctave(wet);
        const float amount = amountSmoothed.getCurrentValue();
        for (int ch = 0; ch < wet.getNumChannels(); ++ch)
        {
            const float* v = voice.getReadPointer(ch);
            float* fb = feedback.getWritePointer(ch);
            float* w  = wet.getWritePointer(ch);
            for (int n = 0; n < wet.getNumSamples(); ++n)
            {
                const float y = v[n] - highPassX[ch] + highPassCoefficient * highPassY[ch];
                highPassX[ch] = v[n];
                highPassY[ch] = y;
                fb[n] = std::tanh(y * 1.4f) * (1.0f / 1.4f);
                w[n] += fb[n] * 0.35f * amount;
            }
        }
    }

private:
    void renderOctave(const juce::AudioBuffer<float>& in)
    {
        const int length = delay.getNumSamples(), numChannels = in.getNumChannels(), numSamples = in.getNumSamples();
        for (int n = 0; n < numSamples; ++n)
        {
            phase += 2.0f / grain;
            if (phase >= 1.0f) phase -= 1.0f;
            for (int ch = 0; ch < numChannels; ++ch)
            {
                float* d = delay.getWritePointer(ch);
                d[writePos] = in.getSample(ch, n);
                float sum = 0.0f;
                const float phases[2] = { phase, phase + 0.5f >= 1.0f ? phase + 0.5f - 1.0f : phase + 0.5f };
                float tap[2];
                for (int g = 0; g < 2; ++g)
                {
                    float pos = writePos - phases[g] * grain;
                    if (pos < 0) pos += length;
                    const int   i    = static_cast<int>(pos);
                    const float frac = pos - i;
                    const float window = 0.5f * (1.0f - std::cos(juce::MathConstants<float>::twoPi * phases[g]));
                    tap[g] = (d[i] * (1.0f - frac) + d[(i + 1) % length] * frac) * window;
                }
                sum = tap[0] + tap[1];
                voice.setSample(ch, n, sum);
            }
            if (++writePos >= length) writePos = 0;
        }
        juce::dsp::AudioBlock<float> block(voice.getArrayOfWritePointers(), (size_t) numChannels, (size_t) numSamples);
        lowPass.process(juce::dsp::ProcessContextReplacing<float>(block));
    }

    juce::AudioBuffer<float> delay, voice, feedback;
    int   grain {4800}, writePos {0};
    float phase {0.0f};
    juce::dsp::ProcessorDuplicator<juce::dsp::IIR::Filter<float>, juce::dsp::IIR::Coefficients<float>> lowPass;
    float highPassCoefficient {0.98f}, highPassX[2] {}, highPassY[2] {};
    juce::SmoothedValue<float> amountSmoothed;
    bool  active {false};
};
