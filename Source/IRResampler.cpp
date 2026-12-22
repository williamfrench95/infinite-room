/**
 * IRResampler.cpp — High-quality polyphase IR resampling using r8brain-free-src.
 */

#include "IRResampler.h"

// r8brain is header-only (static members initialised inline with R8B_EXITDTOR)
#include "CDSPResampler.h"

juce::AudioBuffer<float> IRResampler::resample(const juce::AudioBuffer<float>& inputIR,
                                                double targetRate)
{
    if (std::abs(targetRate - kModelSampleRate) < 1.0)
        return inputIR;  // No resampling needed — shallow copy

    const int numChannels = inputIR.getNumChannels();
    const int srcLength   = inputIR.getNumSamples();
    const double ratio    = targetRate / kModelSampleRate;
    const int dstLength   = static_cast<int>(std::ceil(srcLength * ratio)) + 256;

    juce::AudioBuffer<float> output(numChannels, dstLength);
    output.clear();

    for (int ch = 0; ch < numChannels; ++ch)
    {
        auto resampled = resampleMono(inputIR.getReadPointer(ch),
                                      srcLength, kModelSampleRate, targetRate);

        const int outSamples = juce::jmin((int)resampled.size(), dstLength);
        output.copyFrom(ch, 0, resampled.data(), outSamples);
    }

    return output;
}

std::vector<float> IRResampler::resampleMono(const float* src, int srcLength,
                                              double srcRate, double dstRate)
{
    // r8brain operates on doubles
    std::vector<double> srcDouble(srcLength);
    for (int i = 0; i < srcLength; ++i)
        srcDouble[i] = static_cast<double>(src[i]);

    // CDSPResampler24 = 24-bit quality (sufficient for audio, fast)
    r8b::CDSPResampler24 resampler(srcRate, dstRate, srcLength);

    double* outPtr = nullptr;
    const int outCount = resampler.process(srcDouble.data(), srcLength, outPtr);

    std::vector<float> result(outCount);
    if (outPtr && outCount > 0)
        for (int i = 0; i < outCount; ++i)
            result[i] = static_cast<float>(outPtr[i]);

    return result;
}
