#include "IRConditioner.h"
#include "Biquad.h"
#include "IRAnalysis.h"
#include "SyntheticTail.h"
#include <vector>

namespace
{
    void notchUpsamplerTones(juce::AudioBuffer<float>& ir, double sampleRate)
    {
        for (int ch = 0; ch < ir.getNumChannels(); ++ch)
        {
            float* d = ir.getWritePointer(ch);
            for (int k = 1; k <= 7; ++k)
            {
                auto notch = Biquad::notch(sampleRate, k * sampleRate / 16.0, 30.0);
                for (int i = 0; i < ir.getNumSamples(); ++i) d[i] = notch.process(d[i]);
            }
        }
    }

    /** Splits at a frequency that falls from 20 kHz to 2 kHz, and gives the highs an extra decay of up
        to the room's own rate. */
    void applyDamping(juce::AudioBuffer<float>& ir, double sampleRate, float damping, float t60)
    {
        damping = std::clamp(damping, 0.0f, 1.0f);
        if (damping < 1.0e-3f) return;

        const double cutoff = 20000.0 * std::pow(0.1, static_cast<double>(damping));
        const double a      = std::exp(-2.0 * juce::MathConstants<double>::pi * std::min(cutoff, sampleRate * 0.45) / sampleRate);
        const double step   = std::exp(-6.907755 * damping / std::max(0.1f, t60) / sampleRate);   // ln(1000) / T60

        for (int ch = 0; ch < ir.getNumChannels(); ++ch)
        {
            float* d = ir.getWritePointer(ch);
            double low = 0.0, envelope = 1.0;
            for (int i = 0; i < ir.getNumSamples(); ++i)
            {
                const double x = d[i];
                low = (1.0 - a) * x + a * low;
                d[i] = static_cast<float>(low + (x - low) * envelope);
                envelope *= step;
            }
        }
    }

    /** Values on an increasing time axis, read with linear interpolation. */
    struct Curve
    {
        std::vector<float> time, value;

        /** `hint` is the segment to start searching from; it is moved forward to the one used. */
        float at(float x, size_t& hint) const
        {
            if (x <= time.front()) return value.front();
            if (x >= time.back())  return value.back();
            while (hint + 2 < time.size() && time[hint + 1] < x) ++hint;
            const float a = (x - time[hint]) / std::max(1.0e-6f, time[hint + 1] - time[hint]);
            return value[hint] + a * (value[hint + 1] - value[hint]);
        }
    };

    /** RMS in dB over 20 ms windows every 10 ms, smoothed over 100 ms. */
    Curve envelopeDb(const juce::AudioBuffer<float>& ir, double sampleRate)
    {
        const int window = static_cast<int>(0.02f * sampleRate), hop = static_cast<int>(0.01f * sampleRate);
        Curve raw;
        for (int centre = window / 2; centre + window / 2 <= ir.getNumSamples(); centre += hop)
        {
            double sum = 0.0;
            for (int ch = 0; ch < ir.getNumChannels(); ++ch)
            {
                const float* d = ir.getReadPointer(ch);
                for (int i = centre - window / 2; i < centre + window / 2; ++i) sum += static_cast<double>(d[i]) * d[i];
            }
            sum /= static_cast<double>(window) * ir.getNumChannels();
            raw.time.push_back(static_cast<float>(centre / sampleRate));
            raw.value.push_back(static_cast<float>(10.0 * std::log10(sum + 1.0e-18)));
        }

        Curve smooth { raw.time, raw.value };
        const int last = static_cast<int>(raw.value.size()) - 1;
        for (int i = 0; i <= last; ++i)
        {
            const int from = std::max(0, i - 5), to = std::min(last, i + 5);
            float sum = 0.0f;
            for (int j = from; j <= to; ++j) sum += raw.value[(size_t) j];
            smooth.value[(size_t) i] = sum / static_cast<float>(to - from + 1);
        }
        return smooth;
    }

    /** Pulls the envelope down to a line that starts at its own level 50 ms after the onset and falls
        60 dB per `t60` seconds. Anything earlier, or already below the line, is unchanged. */
    void enforceDecay(juce::AudioBuffer<float>& ir, double sampleRate, float t60)
    {
        const Curve envelope = envelopeDb(ir, sampleRate);
        if (envelope.time.size() < 4 || t60 <= 0.05f) return;

        size_t hint = 0;
        const float startTime = static_cast<float>(ir::detectOnset(ir) / sampleRate) + 0.05f;
        const float startDb   = envelope.at(startTime, hint);

        Curve gain { envelope.time, std::vector<float>(envelope.time.size(), 1.0f) };
        for (size_t i = 0; i < gain.time.size(); ++i)
        {
            if (gain.time[i] <= startTime) continue;
            const float target = startDb - 60.0f * (gain.time[i] - startTime) / t60;
            const float cutDb  = std::clamp(target - envelope.value[i], -80.0f, 0.0f);
            gain.value[i] = std::pow(10.0f, cutDb / 20.0f);
        }

        hint = 0;
        for (int i = 0; i < ir.getNumSamples(); ++i)
        {
            const float g = gain.at(static_cast<float>(i / sampleRate), hint);
            if (g < 1.0f)
                for (int ch = 0; ch < ir.getNumChannels(); ++ch) ir.getWritePointer(ch)[i] *= g;
        }
    }

    /** Factor on the enforced decay time. Cutting exactly at a short target removes the late energy that
        a T20 measurement relies on, and the result reads about 0.6 times the target. With this factor
        it lands within about 10 % from 0.4 s up. */
    float decayMargin(float t60)
    {
        if (t60 <= 0.6f) return 1.2f + 0.3f * std::clamp((0.6f - t60) / 0.3f, 0.0f, 1.0f);
        if (t60 <= 1.0f) return 1.2f;
        if (t60 <= 1.5f) return 1.2f - 0.2f * (t60 - 1.0f) / 0.5f;
        return 1.0f;
    }

    /** The response stops at 2.5 s whatever its decay time. A 4 s decay is only 37 dB down by then, so
        the last 200 ms fade out. */
    void fadeOutEnd(juce::AudioBuffer<float>& ir, double sampleRate)
    {
        const int length = std::min(ir.getNumSamples(), static_cast<int>(0.2 * sampleRate));
        const int start  = ir.getNumSamples() - length;
        for (int i = 0; i < length; ++i)
        {
            const float g = 0.5f + 0.5f * std::cos(juce::MathConstants<float>::pi * (float) (i + 1) / (float) length);
            for (int ch = 0; ch < ir.getNumChannels(); ++ch) ir.getWritePointer(ch)[start + i] *= g;
        }
    }

    void normaliseEnergy(juce::AudioBuffer<float>& ir)
    {
        const double energy = ir::meanChannelEnergy(ir);
        if (energy > 1.0e-12) ir.applyGain(static_cast<float>(std::sqrt(1.0f / energy)));
    }
}

ir::ConditionedInfo ir::condition(juce::AudioBuffer<float>& ir, double sampleRate, const ConditionerSettings& s)
{
    notchUpsamplerTones(ir, sampleRate);
    applyDamping(ir, sampleRate, s.damping, s.t60);
    enforceDecay(ir, sampleRate, s.t60 * decayMargin(s.t60));

    ConditionedInfo info;
    info.tailStartSeconds = synthesiseTail(ir, sampleRate, s.t60, s.damping, s.roomVolume);
    fadeOutEnd(ir, sampleRate);
    normaliseEnergy(ir);
    info.onsetSample = detectOnset(ir);
    info.t60         = estimateT60(ir, sampleRate);
    return info;
}
