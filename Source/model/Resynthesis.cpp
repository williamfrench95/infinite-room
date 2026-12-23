#include "Resynthesis.h"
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
    constexpr float kFadeSeconds  = 0.040f;
    constexpr float kLevelSeconds = 0.004f;   // the level of the early part is averaged over this, twice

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

    /** Average over `width` samples around each sample. */
    Signal movingAverage(const Signal& s, int width)
    {
        const int n = static_cast<int>(s.size()), half = width / 2;
        Signal out(s.size());
        double sum = 0.0;
        for (int i = 0; i < std::min(half, n); ++i) sum += s[(size_t) i];
        for (int i = 0; i < n; ++i)
        {
            if (i + half < n)      sum += s[(size_t) (i + half)];
            if (i - half - 1 >= 0) sum -= s[(size_t) (i - half - 1)];
            out[(size_t) i] = static_cast<float>(std::max(0.0, sum) / (2 * half + 1));
        }
        return out;
    }

    /** Two independent noise signals, split into bands. */
    struct Noise
    {
        double sampleRate {0.0};
        int    length {0};
        Bands  left, other;

        /** One sample of a band. Left and right are partly the same signal. */
        float at(int channel, size_t band, size_t i) const
        {
            const float shared = kCoherence[band];
            return channel == 0 ? left[band][i] : shared * left[band][i] + std::sqrt(1.0f - shared * shared) * other[band][i];
        }
    };

    /** Noise with the level that the response has in each band at each moment, up to `end` samples. */
    Signal noiseWithLevelsOf(const Bands& response, const Noise& noise, int channel, int end)
    {
        Signal out(response[0].size(), 0.0f);
        const int width = static_cast<int>(kLevelSeconds * noise.sampleRate);
        const size_t used = std::min(out.size(), static_cast<size_t>(end + 2 * width));
        for (size_t b = 0; b < kBands; ++b)
        {
            Signal power(response[b].begin(), response[b].begin() + (std::ptrdiff_t) used);
            for (auto& v : power) v *= v;
            power = movingAverage(movingAverage(power, width), width);
            const float noiseLevel = static_cast<float>(std::sqrt(meanSquare(noise.left[b], 0, noise.length)));
            for (size_t i = 0; i < std::min(out.size(), (size_t) end); ++i)
                out[i] += std::sqrt(power[i]) / noiseLevel * noise.at(channel, b, i);
        }
        return out;
    }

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
                const double rate   = 6.907755 / (shape[b].t60 * t60Scale);   // ln(1000) / T60
                const double step   = std::exp(-rate / sampleRate);
                double envelope     = std::exp(-rate * offset);
                for (size_t i = (size_t) from; i < left.size(); ++i)
                {
                    const float e = shape[b].gain * static_cast<float>(envelope);
                    left[i]  += e * noise.at(0, b, i);
                    right[i] += e * noise.at(1, b, i);
                    envelope *= step;
                }
            }
        }

        /** Raised-cosine crossfade from the early part to the rendered tail. */
        void blend(const Signal& earlyLeft, const Signal& earlyRight, juce::AudioBuffer<float>& out) const
        {
            float* l = out.getWritePointer(0);
            float* r = out.getWritePointer(1);
            for (size_t i = 0; i < left.size(); ++i)
            {
                const float x = std::clamp((static_cast<float>(i / sampleRate) - start) / kFadeSeconds + 0.5f, 0.0f, 1.0f);
                const float f = 0.5f - 0.5f * std::cos(juce::MathConstants<float>::pi * x);
                l[i] = earlyLeft[i]  * (1.0f - f) + left[i]  * f;
                r[i] = earlyRight[i] * (1.0f - f) + right[i] * f;
            }
        }
    };

    float mixingTime(float roomVolume)
    {
        return std::clamp(0.03f + 0.0025f * std::sqrt(std::max(1.0f, roomVolume)), 0.04f, 0.15f);
    }
}

float ir::resynthesise(juce::AudioBuffer<float>& ir, double sampleRate, float t60, float damping, float roomVolume)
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

    const int end = std::min(n, static_cast<int>((tail.start + 0.5 * kFadeSeconds) * sampleRate) + 1);
    const Signal earlyLeft  = noiseWithLevelsOf(leftBands,  tail.noise, 0, end);
    const Signal earlyRight = noiseWithLevelsOf(rightBands, tail.noise, 1, end);

    tail.render(1.0f);
    tail.blend(earlyLeft, earlyRight, ir);

    const float measured = estimateT60(ir, sampleRate);
    if (measured > 0.05f)
    {
        const float correction = std::clamp(t60 / measured, 0.6f, 1.6f);
        if (std::abs(correction - 1.0f) > 0.05f)
        {
            tail.render(correction);
            tail.blend(earlyLeft, earlyRight, ir);
        }
    }
    return tail.start;
}
