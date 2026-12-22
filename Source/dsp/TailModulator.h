#pragma once

#include <JuceHeader.h>
#include <cmath>
#include <vector>

/**
 * Rate and Depth: slow movement of the reverb tail.
 *
 * Each channel is the average of two taps on a short delay line that move in opposite directions
 * around a centre delay. Their pitch shifts are opposite too, so most of the vibrato cancels;
 * what remains is a gentle comb filter that moves slowly, heard as life in a dense tail. Left and
 * right move a quarter cycle apart, and a random component keeps the motion from repeating.
 *
 * At zero depth both taps rest at 0.4 ms and the effect is a plain delay of that length.
 */
class TailModulator
{
public:
    void prepare(double newSampleRate, int maxBlockSize)
    {
        sampleRate = (float) newSampleRate;
        length = juce::nextPowerOfTwo(static_cast<int>(newSampleRate * 0.012) + maxBlockSize + 8);
        for (auto& c : channels)
        {
            c = {};
            c.line.assign((size_t) length, 0.0f);
        }
        channels[1].phase = 0.25f;
        writePos = 0;
        noiseCountdown = 0;
        random.setSeed(0x5EED);
        depth.reset(newSampleRate, 0.08);
        rate.reset(newSampleRate, 0.08);
        depth.setCurrentAndTargetValue(0.0f);
        rate.setCurrentAndTargetValue(1.0f);
    }

    void process(juce::AudioBuffer<float>& audio, float rateHz, float depthAmount)
    {
        rate.setTargetValue(juce::jlimit(0.05f, 8.0f, rateHz));
        depth.setTargetValue(juce::jlimit(0.0f, 1.0f, depthAmount));

        for (int n = 0; n < audio.getNumSamples(); ++n)
        {
            const float d = depth.getNextValue(), r = rate.getNextValue();
            // Up to 2.5 ms, and less at high rates: the pitch deviation grows with rate times excursion.
            const float excursionMs = d * 2.5f * std::min(1.0f, std::sqrt(1.0f / std::max(r, 0.5f)));
            const float excursion   = excursionMs * 0.001f * sampleRate;
            const float centre      = (0.4f + excursionMs) * 0.001f * sampleRate;
            const float step        = r / sampleRate;

            if (--noiseCountdown <= 0)
            {
                noiseCountdown = std::max(1, (int) ((double) sampleRate / r));
                for (auto& c : channels) c.noiseTarget = random.nextFloat() * 2.0f - 1.0f;
            }

            for (int ch = 0; ch < 2; ++ch)
            {
                auto& c = channels[ch];
                const float motion = c.advance(step);
                if (ch >= audio.getNumChannels()) continue;
                float& sample = audio.getWritePointer(ch)[n];
                c.line[(size_t) writePos] = sample;
                sample = 0.5f * (read(c.line, centre + excursion * motion) + read(c.line, centre - excursion * motion));
            }
            writePos = (writePos + 1) & (length - 1);
        }
    }

private:
    struct Channel
    {
        std::vector<float> line;
        float phase {0.0f}, noise {0.0f}, noiseTarget {0.0f};

        /** Moves on by one sample. Returns the tap offset, -1 to 1. */
        float advance(float step)
        {
            phase += step;
            if (phase >= 1.0f) phase -= 1.0f;
            noise += (noiseTarget - noise) * (4.0f * step);
            const float p = phase * 2.0f - 1.0f;
            const float sine = 4.0f * p * (1.0f - std::abs(p));   // parabolic approximation
            return 0.75f * sine + 0.25f * noise;
        }
    };

    /** Third-order Hermite interpolation between samples. */
    float read(const std::vector<float>& line, float delay) const
    {
        const float position = (float) writePos - delay + (float) length;
        const int   i = (int) position;
        const float t = position - (float) i;
        const auto  at = [&](int k) { return line[(size_t) (k & (length - 1))]; };
        const float y0 = at(i - 1), y1 = at(i), y2 = at(i + 1), y3 = at(i + 2);
        const float c1 = 0.5f * (y2 - y0);
        const float c2 = y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3;
        const float c3 = 0.5f * (y3 - y0) + 1.5f * (y1 - y2);
        return ((c3 * t + c2) * t + c1) * t + y1;
    }

    float   sampleRate {48000.0f};
    int     length {1024};            // a power of two, so positions wrap with a mask
    Channel channels[2];
    int     writePos {0}, noiseCountdown {0};
    juce::Random random;
    juce::SmoothedValue<float> depth, rate;
};
