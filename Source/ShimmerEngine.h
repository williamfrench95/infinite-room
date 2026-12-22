#pragma once

#include <JuceHeader.h>
#include <cmath>

/**
 * A real-time Granular Pitch Shifter for the "Neural Shimmer" feedback loop.
 * Uses a circular delay buffer with dual rotating read-heads (Hann-windowed)
 * moving at 2x speed to shift the input up by +1 octave (+12 semitones).
 *
 * Lock-free and allocation-free in the audio callback. The phase accumulator advances once
 * per sample, not per channel, so both channels hear the same grain window.
 */
class ShimmerEngine
{
public:
    ShimmerEngine() = default;

    void prepare(double sampleRate, int maxBlockSize, int numChannels)
    {
        currentSampleRate = sampleRate;
        
        // 100ms window size for the granular grains
        windowSize = static_cast<int>(currentSampleRate * 0.1); 
        
        // Delay buffer needs to hold at least 2 windows
        delayBuffer.setSize(numChannels, windowSize * 2 + maxBlockSize);
        delayBuffer.clear();

        writePointer = 0;
        phaseAcc = 0.0f;
        
        // Low-pass filter for the feedback loop to prevent harsh, infinite high-end feedback
        filter.reset();
        filter.state = juce::dsp::IIR::Coefficients<float>::makeLowPass(currentSampleRate, 4000.0f);
        juce::dsp::ProcessSpec spec { sampleRate, static_cast<juce::uint32>(maxBlockSize), static_cast<juce::uint32>(numChannels) };
        filter.prepare(spec);
    }

    /**
     * Writes the octave-up voice of `in` to `out` (low-passed at 4 kHz), nothing else. The
     * processor runs this on the wet signal and feeds the result back into the room, which is
     * what makes a shimmer: each pass through the reverb climbs another octave and dissolves.
     */
    void renderVoice(const float* const* in, float* const* out, int numChannels, int numSamples)
    {
        const int bufferLength = delayBuffer.getNumSamples();
        numChannels = std::min(numChannels, delayBuffer.getNumChannels());

        // Process per-sample (not per-channel) so phaseAcc advances once per sample
        // This keeps L/R shimmer coherent — both channels hear the same grain
        for (int i = 0; i < numSamples; ++i)
        {
            // Advance phase BEFORE reading so we read the correct grain position
            phaseAcc += 2.0f / windowSize; // 2x speed for +1 octave
            if (phaseAcc >= 1.0f) phaseAcc -= 1.0f; // keep phase in [0, 1)

            for (int ch = 0; ch < numChannels; ++ch)
            {
                const float* inData = in[ch];
                float* delayData = delayBuffer.getWritePointer(ch);

                // Write current input into the delay buffer
                delayData[writePointer] = inData[i];

                // --- Granular Pitch Shifting (+1 Octave = Read 2x as fast as Write) ---
                
                // Read Head 1
                float phase1 = phaseAcc;
                float readPos1 = writePointer - (phase1 * windowSize);
                if (readPos1 < 0) readPos1 += bufferLength;
                
                // Read Head 2 (180 degrees out of phase)
                float phase2 = phaseAcc + 0.5f;
                if (phase2 >= 1.0f) phase2 -= 1.0f;
                float readPos2 = writePointer - (phase2 * windowSize);
                if (readPos2 < 0) readPos2 += bufferLength;

                // Interpolate
                float val1 = getInterpolatedSample(delayData, bufferLength, readPos1);
                float val2 = getInterpolatedSample(delayData, bufferLength, readPos2);

                // Hann Windows for smooth crossfading
                float window1 = 0.5f * (1.0f - std::cos(juce::MathConstants<float>::twoPi * phase1));
                float window2 = 0.5f * (1.0f - std::cos(juce::MathConstants<float>::twoPi * phase2));

                out[ch][i] = (val1 * window1) + (val2 * window2);
            }

            // Advance write pointer once per sample (shared across channels)
            if (++writePointer >= bufferLength)
                writePointer = 0;
        }

        // Low-pass the voice (tames the harsh top of the octave-up)
        juce::dsp::AudioBlock<float> block(out, (size_t) numChannels, (size_t) numSamples);
        juce::dsp::ProcessContextReplacing<float> context(block);
        filter.process(context);
    }

private:
    float getInterpolatedSample(const float* buffer, int length, float pos)
    {
        int idx1 = static_cast<int>(pos);
        int idx2 = (idx1 + 1) % length;
        float frac = pos - idx1;
        return buffer[idx1] * (1.0f - frac) + buffer[idx2] * frac;
    }

    double currentSampleRate = 48000.0;
    juce::AudioBuffer<float> delayBuffer;
    int writePointer = 0;
    int windowSize = 4800; 
    float phaseAcc = 0.0f;  // single shared phase for stereo coherence
    
    juce::dsp::ProcessorDuplicator<juce::dsp::IIR::Filter<float>, juce::dsp::IIR::Coefficients<float>> filter;
};
