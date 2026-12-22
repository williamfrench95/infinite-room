#include "SyntheticTail.h"
#include "Biquad.h"
#include "IRAnalysis.h"
#include <array>
#include <mutex>
#include <vector>

namespace
{
    constexpr int kBands = 8;
    constexpr float kCrossovers[kBands - 1] = { 125.f, 250.f, 500.f, 1000.f, 2000.f, 4000.f, 8000.f };
    constexpr float kDecayRatio[kBands]     = { 1.25f, 1.15f, 1.05f, 1.00f, 0.95f, 0.85f, 0.70f, 0.50f };   // band T60 / T60
    constexpr float kDampingDrop[kBands]    = { 0.00f, 0.00f, 0.10f, 0.20f, 0.35f, 0.50f, 0.65f, 0.80f };   // shortening at full damping
    constexpr float kCoherence[kBands]      = { 0.60f, 0.45f, 0.30f, 0.20f, 0.12f, 0.08f, 0.05f, 0.05f };   // left/right
    constexpr float kFadeSeconds = 0.040f;

    using Signal = std::vector<float>;
    using Bands  = std::array<Signal, kBands>;

    /** Fourth-order Linkwitz-Riley crossovers in series. The bands sum to a flat magnitude. */
    Bands splitIntoBands(Signal rest, double sampleRate)
    {
        Bands bands;
        for (int b = 0; b < kBands - 1; ++b)
        {
            auto low1  = Biquad::lowPass (sampleRate, kCrossovers[b]), low2  = low1;
            auto high1 = Biquad::highPass(sampleRate, kCrossovers[b]), high2 = high1;
            auto& band = bands[(size_t) b];
            band.resize(rest.size());
            for (size_t i = 0; i < rest.size(); ++i)
            {
                const float x = rest[i];
                band[i] = low2.process(low1.process(x));
                rest[i] = high2.process(high1.process(x));
            }
        }
        bands[kBands - 1] = std::move(rest);
        return bands;
    }

    double meanSquare(const Signal& s, int from, int to)
    {
        from = std::max(0, from);
        to   = std::min(static_cast<int>(s.size()), to);
        if (to <= from) return 0.0;
        double sum = 0.0;
        for (int i = from; i < to; ++i) sum += static_cast<double>(s[(size_t) i]) * s[(size_t) i];
        return sum / (to - from);
    }

    /** Two independent noise signals, split into bands. */
    struct Noise
    {
        double sampleRate {0.0};
        int    length {0};
        Bands  left, other;
    };

    /** The fixed noise all rooms and all plugin instances share. Built on first use. Call with noiseMutex held. */
    std::mutex noiseMutex;
    const Noise& sharedNoise(double sampleRate, int length)
    {
        static Noise noise;
        if (noise.sampleRate == sampleRate && noise.length == length) return noise;

        uint32_t seed = 0x1B2D3C4Fu;
        auto uniform = [&seed]   // xorshift32, -0.5 to 0.5
        {
            seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
            return static_cast<float>(seed) * (1.0f / 4294967296.0f) - 0.5f;
        };
        auto gaussian = [&uniform]   // close to normal: four uniforms, scaled to unit variance
        {
            return (uniform() + uniform() + uniform() + uniform()) * 1.7320508f;
        };
        Signal a((size_t) length), b((size_t) length);
        for (size_t i = 0; i < a.size(); ++i)
        {
            a[i] = gaussian();
            b[i] = gaussian();
        }
        noise = { sampleRate, length, splitIntoBands(std::move(a), sampleRate), splitIntoBands(std::move(b), sampleRate) };
        return noise;
    }

    struct BandShape { float t60, gain; };

    struct TailRenderer
    {
        const Noise& noise;
        std::array<BandShape, kBands> shape;
        double sampleRate;
        float  start;   // seconds, the middle of the crossfade
        Signal left, right;

        void render(float t60Scale)
        {
            const int   from   = std::max(0, static_cast<int>((start - 0.5f * kFadeSeconds) * sampleRate));
            const float offset = static_cast<float>(from / sampleRate) - start;
            left.assign ((size_t) noise.length, 0.0f);
            right.assign((size_t) noise.length, 0.0f);
            for (size_t b = 0; b < kBands; ++b)
            {
                const float  shared = kCoherence[b], independent = std::sqrt(1.0f - shared * shared);
                const double rate   = 6.907755 / (shape[b].t60 * t60Scale);   // ln(1000) / T60
                const double step   = std::exp(-rate / sampleRate);
                double envelope     = std::exp(-rate * offset);
                for (size_t i = (size_t) from; i < left.size(); ++i)
                {
                    const float l = noise.left[b][i];
                    const float r = shared * l + independent * noise.other[b][i];
                    const float e = shape[b].gain * static_cast<float>(envelope);
                    left[i]  += e * l;
                    right[i] += e * r;
                    envelope *= step;
                }
            }
        }

        /** Raised-cosine crossfade from the original response to the rendered tail. */
        void blend(const Signal& originalLeft, const Signal& originalRight, juce::AudioBuffer<float>& out) const
        {
            float* l = out.getWritePointer(0);
            float* r = out.getWritePointer(1);
            for (size_t i = 0; i < left.size(); ++i)
            {
                const float x = std::clamp((static_cast<float>(i / sampleRate) - start) / kFadeSeconds + 0.5f, 0.0f, 1.0f);
                const float f = 0.5f - 0.5f * std::cos(juce::MathConstants<float>::pi * x);
                l[i] = originalLeft[i]  * (1.0f - f) + left[i]  * f;
                r[i] = originalRight[i] * (1.0f - f) + right[i] * f;
            }
        }
    };

    float mixingTime(float roomVolume)
    {
        return std::clamp(0.03f + 0.0025f * std::sqrt(std::max(1.0f, roomVolume)), 0.04f, 0.15f);
    }
}

float ir::synthesiseTail(juce::AudioBuffer<float>& ir, double sampleRate, float t60, float damping, float roomVolume)
{
    const int n = ir.getNumSamples();
    if (ir.getNumChannels() < 2 || n < static_cast<int>(0.5 * sampleRate) || t60 <= 0.05f) return 0.0f;

    const std::lock_guard<std::mutex> lock(noiseMutex);
    TailRenderer tail { sharedNoise(sampleRate, n), {}, sampleRate, mixingTime(roomVolume), {}, {} };

    const Signal left (ir.getReadPointer(0), ir.getReadPointer(0) + n);
    const Signal right(ir.getReadPointer(1), ir.getReadPointer(1) + n);
    const Bands leftBands = splitIntoBands(left, sampleRate), rightBands = splitIntoBands(right, sampleRate);

    const int from = static_cast<int>((tail.start - 0.010f) * sampleRate), to = static_cast<int>((tail.start + 0.030f) * sampleRate);
    for (size_t b = 0; b < kBands; ++b)
    {
        const double level      = std::sqrt(0.5 * (meanSquare(leftBands[b], from, to) + meanSquare(rightBands[b], from, to)));
        const double noiseLevel = std::sqrt(meanSquare(tail.noise.left[b], 0, n));
        tail.shape[b].t60  = std::max(0.05f, t60 * kDecayRatio[b] * (1.0f - std::clamp(damping, 0.0f, 1.0f) * kDampingDrop[b]));
        tail.shape[b].gain = noiseLevel > 1.0e-9 ? static_cast<float>(level / noiseLevel) : 0.0f;
    }

    tail.render(1.0f);
    tail.blend(left, right, ir);

    const float measured = estimateT60(ir, sampleRate);
    if (measured > 0.05f)
    {
        const float correction = std::clamp(t60 / measured, 0.6f, 1.6f);
        if (std::abs(correction - 1.0f) > 0.05f)
        {
            tail.render(correction);
            tail.blend(left, right, ir);
        }
    }
    return tail.start;
}
