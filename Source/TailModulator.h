#pragma once

#include <JuceHeader.h>
#include <cmath>

/**
 * TailModulator — the "Rate / Depth" texture: slow, gentle movement of the reverb tail.
 *
 * The classic algorithmic-reverb trick, applied to the convolved tail: each channel is read from a
 * short delay line through two taps that move in opposite directions around a small centre delay.
 * Their average keeps the tail's timing while the pitch of each tap wanders up and down by a few
 * cents, so the diffuse field shimmers instead of standing still. The two taps' opposite motion
 * cancels most of the perceived vibrato, and left and right move a quarter cycle apart, which
 * widens the image. A slow random component breaks the periodicity of the sine.
 *
 * Depth maps to a delay excursion of 0 to ~2.5 ms, scaled down at higher rates so the pitch
 * deviation (proportional to rate x excursion) stays musical across the range. Everything is
 * smoothed; there is no dry copy, so nothing comb-filters. Output replaces input. When depth is 0
 * the taps sit at a 0.4 ms centre and the module is a near-identity.
 */
class TailModulator
{
public:
    void prepare(double sampleRate, int maxBlockSize)
    {
        sr = sampleRate;
        lineLength = juce::nextPowerOfTwo(static_cast<int>(sr * 0.012) + maxBlockSize + 8);   // up to 12 ms; power of two so reads mask
        lineMask   = lineLength - 1;
        for (int ch = 0; ch < 2; ++ch)
        {
            line[ch].assign((size_t) lineLength, 0.0f);
            lfoPhase[ch] = ch == 0 ? 0.0f : 0.25f;
            noiseCur[ch] = noiseTarget[ch] = 0.0f;
        }
        writePos = 0;
        depthSm.reset(sr, 0.08);
        rateSm.reset(sr, 0.08);
        depthSm.setCurrentAndTargetValue(0.0f);
        rateSm.setCurrentAndTargetValue(1.0f);
        noiseCountdown = 0;
        rng.setSeed(0x5EED);
    }

    void setRate(float hz)     { rateSm.setTargetValue(juce::jlimit(0.05f, 8.0f, hz)); }
    void setDepth(float depth) { depthSm.setTargetValue(juce::jlimit(0.0f, 1.0f, depth)); }

    /** Replaces io with the modulated signal. Channels beyond 2 are ignored. */
    void process(float* const* io, int numChannels, int numSamples)
    {
        numChannels = std::min(numChannels, 2);
        const float centreMs = 0.4f;
        for (int n = 0; n < numSamples; ++n)
        {
            const float depth = depthSm.getNextValue();
            const float rate  = rateSm.getNextValue();
            // excursion in ms: up to 2.5 ms at slow rates, less at fast ones (pitch deviation ~ rate * excursion)
            const float excursionMs = depth * 2.5f * std::min(1.0f, std::sqrt(1.0f / std::max(rate, 0.5f)));
            const float excursion   = excursionMs * 0.001f * (float) sr;
            const float centre      = (centreMs + excursionMs) * 0.001f * (float) sr;
            const float phaseInc    = rate / (float) sr;

            if (--noiseCountdown <= 0)
            {
                noiseCountdown = std::max(1, (int) (sr / std::max(0.05f, rate)));
                for (int ch = 0; ch < 2; ++ch) noiseTarget[ch] = rng.nextFloat() * 2.0f - 1.0f;
            }

            for (int ch = 0; ch < 2; ++ch)
            {
                const float x = ch < numChannels ? io[ch][n] : io[0][n];
                line[ch][(size_t) writePos] = x;

                lfoPhase[ch] += phaseInc;
                if (lfoPhase[ch] >= 1.0f) lfoPhase[ch] -= 1.0f;
                noiseCur[ch] += (noiseTarget[ch] - noiseCur[ch]) * (4.0f * phaseInc);   // glides between targets
                // parabolic sine: smooth enough for a sub-audio modulator, no libm call per sample
                const float p = lfoPhase[ch] * 2.0f - 1.0f;                 // -1..1
                const float s = 4.0f * p * (1.0f - std::abs(p));            // ~sin(pi*p), peak 1
                const float m = 0.75f * s + 0.25f * noiseCur[ch];

                if (ch < numChannels)
                {
                    const float a = readHermite(ch, centre + excursion * m);
                    const float b = readHermite(ch, centre - excursion * m);
                    io[ch][n] = 0.5f * (a + b);
                }
            }
            if (++writePos >= lineLength) writePos = 0;
        }
    }

private:
    float readHermite(int ch, float delaySamples) const
    {
        // 4-point, 3rd-order Hermite interpolation around the read position
        float rp = (float) writePos - delaySamples + (float) lineLength;   // always positive: delay < lineLength
        const int   i1 = (int) rp;
        const float t  = rp - (float) i1;
        const float* l = line[ch].data();
        const auto at = [&](int i) { return l[i & lineMask]; };
        const float y0 = at(i1 - 1), y1 = at(i1), y2 = at(i1 + 1), y3 = at(i1 + 2);
        const float c0 = y1;
        const float c1 = 0.5f * (y2 - y0);
        const float c2 = y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3;
        const float c3 = 0.5f * (y3 - y0) + 1.5f * (y1 - y2);
        return ((c3 * t + c2) * t + c1) * t + c0;
    }

    double sr {48000.0};
    int lineLength {1024}, lineMask {1023};
    std::vector<float> line[2];
    int writePos {0};
    float lfoPhase[2] {0.0f, 0.25f};
    float noiseCur[2] {}, noiseTarget[2] {};
    int   noiseCountdown {0};
    juce::Random rng;
    juce::SmoothedValue<float> depthSm, rateSm;
};
