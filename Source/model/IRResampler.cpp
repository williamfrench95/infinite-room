#include "IRResampler.h"
#include "CDSPResampler.h"
#include <vector>

juce::AudioBuffer<float> ir::resample(const juce::AudioBuffer<float>& input, double fromRate, double toRate)
{
    if (std::abs(toRate - fromRate) < 1.0) return input;

    const int inputLength  = input.getNumSamples();
    const int outputLength = static_cast<int>(std::ceil(inputLength * toRate / fromRate));
    juce::AudioBuffer<float> output(input.getNumChannels(), outputLength);
    std::vector<double> in((size_t) inputLength), out((size_t) outputLength);

    for (int ch = 0; ch < input.getNumChannels(); ++ch)
    {
        std::copy_n(input.getReadPointer(ch), inputLength, in.begin());
        r8b::CDSPResampler24 resampler(fromRate, toRate, inputLength);
        resampler.oneshot(in.data(), inputLength, out.data(), outputLength);
        std::transform(out.begin(), out.end(), output.getWritePointer(ch), [](double v) { return static_cast<float>(v); });
    }
    return output;
}
