#pragma once

#include <JuceHeader.h>
#include <cmath>
#include <vector>

/**
 * Octave-up feedback through the room. The wet signal is shifted up an octave, filtered and
 * soft-limited, then heard directly and sent back into the reverb, so each pass climbs further
 * and dissolves into the tail.
 *
 * Call order per block: addFeedback() before the reverb, addVoice() after it. The loop delay is
 * fixed at 20 ms, so the sound does not depend on the host's block size.
 */
class Shimmer
{
public:
    static constexpr int kMinFeedbackDelay = 512;   // blocks must not be longer than this

    void prepare(double sampleRate, int maxBlockSize, float amount)
    {
        jassert(maxBlockSize <= kMinFeedbackDelay);
        feedbackLength = std::max(kMinFeedbackDelay, static_cast<int>(sampleRate * 0.02));
        for (int ch = 0; ch < 2; ++ch)
        {
            octave[ch].prepare(sampleRate);
            feedback[ch].assign((size_t) feedbackLength, 0.0f);
            lowPass[ch].setCoefficients(juce::IIRCoefficients::makeLowPass(sampleRate, 4000.0));
            highPass[ch].setCoefficients(juce::IIRCoefficients::makeHighPass(sampleRate, 180.0));
        }
        reset();
        feedbackPos = 0;
        gains.assign((size_t) maxBlockSize, 0.0f);
        smoothedAmount.reset(sampleRate, 0.05);
        smoothedAmount.setCurrentAndTargetValue(amount);
        active = false;
    }

    void addFeedback(juce::AudioBuffer<float>& wet, float amount)
    {
        smoothedAmount.setTargetValue(amount);
        const bool wasActive = active;
        active = amount > 0.001f || smoothedAmount.isSmoothing();
        if (! active)
        {
            if (wasActive) reset();   // so that old audio cannot return later
            return;
        }
        for (int n = 0; n < wet.getNumSamples(); ++n) gains[(size_t) n] = smoothedAmount.getNextValue();
        for (int ch = 0; ch < wet.getNumChannels(); ++ch)
        {
            float* w = wet.getWritePointer(ch);
            for (int n = 0; n < wet.getNumSamples(); ++n)
                w[n] += kLoopGain * gains[(size_t) n] * feedback[ch][(size_t) ((feedbackPos + n) % feedbackLength)];
        }
    }

    void addVoice(juce::AudioBuffer<float>& wet)
    {
        if (! active) return;
        for (int ch = 0; ch < wet.getNumChannels(); ++ch)
        {
            float* w = wet.getWritePointer(ch);
            for (int n = 0; n < wet.getNumSamples(); ++n)
            {
                const float shifted = octave[ch].process(w[n]);
                const float shaped  = highPass[ch].processSingleSampleRaw(lowPass[ch].processSingleSampleRaw(shifted));
                const float voice   = std::tanh(shaped);   // bounds the loop for any input
                feedback[ch][(size_t) ((feedbackPos + n) % feedbackLength)] = voice;
                w[n] += kVoiceGain * gains[(size_t) n] * voice;
            }
        }
        feedbackPos = (feedbackPos + wet.getNumSamples()) % feedbackLength;
    }

    /** Doubles the pitch: two read heads run through a delay line at twice the write speed. Each
        jumps back every 100 ms, where its window is zero and the other one's is full. */
    class OctaveUp
    {
    public:
        void prepare(double sampleRate)
        {
            grain = static_cast<int>(sampleRate * 0.1);
            line.resize((size_t) grain + 2);
            reset();
        }

        void reset()
        {
            std::fill(line.begin(), line.end(), 0.0f);
            writePos = 0;
            phase = 0.0f;
        }

        float process(float x)
        {
            line[(size_t) writePos] = x;
            const float y = head(phase) + head(phase < 0.5f ? phase + 0.5f : phase - 0.5f);
            writePos = (writePos + 1) % (int) line.size();
            phase += 1.0f / (float) grain;
            if (phase >= 1.0f) phase -= 1.0f;
            return y;
        }

    private:
        /** The delay shrinks by one sample per sample, on top of the write head's own movement. */
        float head(float p) const
        {
            const int   size     = (int) line.size();
            const float position = (float) writePos - (1.0f - p) * (float) grain + (float) size;
            const int   i        = (int) position;
            const float t        = position - (float) i;
            const float window   = 0.5f - 0.5f * std::cos(juce::MathConstants<float>::twoPi * p);
            return window * (line[(size_t) (i % size)] * (1.0f - t) + line[(size_t) ((i + 1) % size)] * t);
        }

        std::vector<float> line;
        int   grain {4800}, writePos {0};
        float phase {0.0f};
    };

private:
    static constexpr float kLoopGain  = 0.6f;    // the room has unit energy, so the loop dies away
    static constexpr float kVoiceGain = 0.35f;

    void reset()
    {
        for (int ch = 0; ch < 2; ++ch)
        {
            octave[ch].reset();
            lowPass[ch].reset();
            highPass[ch].reset();
            std::fill(feedback[ch].begin(), feedback[ch].end(), 0.0f);
        }
    }

    OctaveUp           octave[2];
    juce::IIRFilter    lowPass[2], highPass[2];
    std::vector<float> feedback[2], gains;
    int  feedbackLength {kMinFeedbackDelay}, feedbackPos {0};
    juce::SmoothedValue<float> smoothedAmount;
    bool active {false};
};
