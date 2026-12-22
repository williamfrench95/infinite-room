#include "IRAnalysis.h"
#include <cmath>

int ir::detectOnset(const juce::AudioBuffer<float>& ir)
{
    const float peak = ir.getMagnitude(0, ir.getNumSamples());
    if (peak <= 0.0f) return 0;
    const float threshold = peak * 0.0316f;   // -30 dB
    for (int i = 0; i < ir.getNumSamples(); ++i)
        for (int ch = 0; ch < ir.getNumChannels(); ++ch)
            if (std::abs(ir.getSample(ch, i)) >= threshold) return i;
    return 0;
}

float ir::estimateT60(const juce::AudioBuffer<float>& ir, double sampleRate)
{
    const int n = ir.getNumSamples();
    std::vector<double> remaining((size_t) n);   // energy from each sample to the end
    float sum = 0.0f;
    int   count = 0;
    for (int ch = 0; ch < ir.getNumChannels(); ++ch)
    {
        const float* d = ir.getReadPointer(ch);
        double total = 0.0;
        for (int i = n - 1; i >= 0; --i)
        {
            total += static_cast<double>(d[i]) * d[i];
            remaining[(size_t) i] = total;
        }
        if (total <= 0.0) continue;

        int at5 = -1, at25 = -1;
        for (int i = 0; i < n && at25 < 0; ++i)
        {
            const double db = 10.0 * std::log10(remaining[(size_t) i] / total + 1.0e-20);
            if (at5 < 0 && db <= -5.0) at5  = i;
            if (db <= -25.0)           at25 = i;
        }
        if (at5 >= 0 && at25 > at5)
        {
            sum += static_cast<float>((at25 - at5) / sampleRate * 3.0);
            ++count;
        }
    }
    return count > 0 ? sum / count : 0.0f;
}

double ir::meanChannelEnergy(const juce::AudioBuffer<float>& ir)
{
    double sum = 0.0;
    for (int ch = 0; ch < ir.getNumChannels(); ++ch)
    {
        const float* d = ir.getReadPointer(ch);
        double channel = 0.0;
        for (int i = 0; i < ir.getNumSamples(); ++i) channel += static_cast<double>(d[i]) * d[i];
        sum += channel;
    }
    return sum / std::max(1, ir.getNumChannels());
}

std::vector<float> ir::decayCurveDb(const juce::AudioBuffer<float>& ir, double sampleRate, int numPoints)
{
    const int n = ir.getNumSamples(), numChannels = ir.getNumChannels();
    const int window = std::max(1, static_cast<int>(0.010 * sampleRate));
    std::vector<double> power((size_t) numPoints);
    double loudest = 1.0e-20;
    for (int i = 0; i < numPoints; ++i)
    {
        const int centre = static_cast<int>((i + 0.5) * n / numPoints);
        const int from = std::max(0, centre - window / 2), to = std::min(n, centre + window / 2);
        double sum = 0.0;
        for (int ch = 0; ch < numChannels; ++ch)
        {
            const float* d = ir.getReadPointer(ch);
            for (int k = from; k < to; ++k) sum += static_cast<double>(d[k]) * d[k];
        }
        power[(size_t) i] = sum / std::max(1, (to - from) * numChannels);
        loudest = std::max(loudest, power[(size_t) i]);
    }
    std::vector<float> curve((size_t) numPoints);
    for (size_t i = 0; i < curve.size(); ++i)
        curve[i] = static_cast<float>(10.0 * std::log10(power[i] / loudest + 1.0e-12));
    return curve;
}
