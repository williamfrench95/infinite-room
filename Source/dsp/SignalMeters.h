#pragma once

#include <JuceHeader.h>
#include <atomic>
#include <cmath>

/** Levels and onsets that drive the visuals. Written on the audio thread, read by the editor. */
struct MeterValues
{
    std::atomic<float> dryRms {0.0f};
    std::atomic<float> wetRms {0.0f};
    std::atomic<float> wetBand[4] {};           // RMS below 250 Hz, 250 Hz – 1 kHz, 1 – 4 kHz, above 4 kHz

    // The last 16 onsets of the dry input, as stream time in seconds and linear level.
    static constexpr int kRingSize = 16;
    std::atomic<uint32_t> transientCount {0};   // total so far; the newest is at (count - 1) % kRingSize
    std::atomic<double>   transientTime[kRingSize] {};
    std::atomic<float>    transientLevel[kRingSize] {};
};

class SignalMeters
{
public:
    void prepare(double sampleRate)
    {
        sr = sampleRate;
        fastDecay = std::exp(-1.0f / (0.002f * (float) sr));
        slowDecay = std::exp(-1.0f / (0.080f * (float) sr));
        const float cutoffs[3] = { 250.0f, 1000.0f, 4000.0f };
        for (int b = 0; b < 3; ++b)
            crossover[b] = 1.0f - std::exp(-2.0f * juce::MathConstants<float>::pi * cutoffs[b] / (float) sr);
        fastEnvelope = slowEnvelope = 0.0f;
        holdSamples  = 0;
        samplesProcessed.store(0);
        for (auto& channel : lowPass) for (auto& v : channel) v = 0.0f;
    }

    /** Level and onsets. An onset is a fast envelope well above a slow one, at most every 50 ms. */
    void measureDry(const juce::AudioBuffer<float>& dry)
    {
        const int numChannels = dry.getNumChannels(), numSamples = dry.getNumSamples();
        const int64_t start = samplesProcessed.load(std::memory_order_relaxed);
        double sum = 0.0;
        for (int n = 0; n < numSamples; ++n)
        {
            float x = 0.0f;
            for (int ch = 0; ch < numChannels; ++ch) x += std::abs(dry.getSample(ch, n));
            x /= (float) numChannels;
            sum += (double) x * x;
            fastEnvelope = std::max(x, fastEnvelope * fastDecay);
            slowEnvelope = slowEnvelope * slowDecay + (1.0f - slowDecay) * x;
            if (holdSamples > 0)
                --holdSamples;
            else if (fastEnvelope > 0.02f && fastEnvelope > 2.5f * slowEnvelope)
            {
                pushTransient((double) (start + n) / sr, fastEnvelope);
                holdSamples = (int) (0.05 * sr);
            }
        }
        values.dryRms.store((float) std::sqrt(sum / numSamples));
        samplesProcessed.store(start + numSamples, std::memory_order_relaxed);
    }

    void measureWet(const juce::AudioBuffer<float>& wet)
    {
        double energy[4] = {}, total = 0.0;
        for (int ch = 0; ch < wet.getNumChannels(); ++ch)
        {
            const float* w = wet.getReadPointer(ch);
            float* lp = lowPass[ch];
            for (int n = 0; n < wet.getNumSamples(); ++n)
            {
                const float x = w[n];
                for (int b = 0; b < 3; ++b) lp[b] += crossover[b] * (x - lp[b]);
                const float band[4] = { lp[0], lp[1] - lp[0], lp[2] - lp[1], x - lp[2] };
                for (int b = 0; b < 4; ++b) energy[b] += (double) band[b] * band[b];
                total += (double) x * x;
            }
        }
        const double norm = 1.0 / (wet.getNumSamples() * wet.getNumChannels());
        for (int b = 0; b < 4; ++b) values.wetBand[b].store((float) std::sqrt(energy[b] * norm));
        values.wetRms.store((float) std::sqrt(total * norm));
    }

    const MeterValues& getValues() const { return values; }
    /** Seconds of audio processed since prepare(): the clock transientTime refers to. */
    double getStreamSeconds() const { return (double) samplesProcessed.load() / sr; }

private:
    void pushTransient(double time, float level)
    {
        const uint32_t i = values.transientCount.load(std::memory_order_relaxed);
        const auto slot  = i % (uint32_t) MeterValues::kRingSize;
        values.transientTime[slot].store(time, std::memory_order_relaxed);
        values.transientLevel[slot].store(level, std::memory_order_relaxed);
        values.transientCount.store(i + 1, std::memory_order_release);
    }

    MeterValues values;
    std::atomic<int64_t> samplesProcessed {0};
    double sr {48000.0};
    float  fastDecay {0.0f}, slowDecay {0.0f}, fastEnvelope {0.0f}, slowEnvelope {0.0f};
    int    holdSamples {0};
    float  crossover[3] {};
    float  lowPass[2][3] {};
};

/** Smoothed processBlock() time as a percentage of the block's duration. */
class LoadMeter
{
public:
    void reset() { smoothed = 0.0f; }
    float getPercent() const { return percent.load(); }

    /** Times its own lifetime. */
    struct ScopedBlock
    {
        ScopedBlock(LoadMeter& m, int numSamples, double sampleRate)
            : meter(m), blockSeconds(numSamples / sampleRate), start(juce::Time::getHighResolutionTicks()) {}
        ~ScopedBlock()
        {
            const double elapsed = juce::Time::highResolutionTicksToSeconds(juce::Time::getHighResolutionTicks() - start);
            meter.smoothed += 0.05f * ((float) (100.0 * elapsed / blockSeconds) - meter.smoothed);
            meter.percent.store(meter.smoothed);
        }
        LoadMeter& meter;
        double     blockSeconds;
        juce::int64 start;
    };

private:
    float smoothed {0.0f};
    std::atomic<float> percent {0.0f};
};
