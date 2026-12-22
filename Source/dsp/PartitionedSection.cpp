#include "PartitionedSection.h"

using namespace convolver;

void PartitionedSection::prepare(int sectionIndex)
{
    const auto& layout = kSections[sectionIndex];
    index     = sectionIndex;
    partition = layout.partition;
    stride    = spectrumSize(partition);
    shift     = layout.start / partition;
    ringSize  = layout.maxParts() + shift;
    fft       = std::make_unique<juce::dsp::FFT>(fftOrder(2 * partition));
    reset();
}

void PartitionedSection::reset()
{
    work.assign((size_t) (4 * partition), 0.0f);
    for (int ch = 0; ch < kChannels; ++ch)
    {
        frame[ch].assign((size_t) (2 * partition), 0.0f);
        spectra[ch].assign((size_t) (ringSize * stride), 0.0f);
        output[ch].assign((size_t) partition, 0.0f);
        nextOutput[ch].assign((size_t) partition, 0.0f);
    }
    newest = fill = 0;
    readPos = partition;   // the first sample computes a chunk
}

void PartitionedSection::update(const Room* current, const Room* next)
{
    if (readPos < partition) return;
    compute(current, output);
    if (next != nullptr) compute(next, nextOutput);
    readPos = 0;
}

void PartitionedSection::compute(const Room* room, std::vector<float>* outputs)
{
    const int numParts = room != nullptr ? room->sectionParts[index] : 0;
    for (int ch = 0; ch < kChannels; ++ch)
    {
        if (numParts == 0)
        {
            std::fill(outputs[ch].begin(), outputs[ch].end(), 0.0f);
            continue;
        }
        std::fill(work.begin(), work.end(), 0.0f);
        for (int k = 0; k < numParts; ++k)
        {
            const int slot = (newest - (shift - 1) - k + 2 * ringSize) % ringSize;
            multiplyAccumulate(work.data(), room->sections[index][ch].data() + k * stride,
                               spectra[ch].data() + slot * stride, partition);
        }
        fft->performRealOnlyInverseTransform(work.data());
        std::copy_n(work.begin() + partition, partition, outputs[ch].begin());
    }
}

void PartitionedSection::advance()
{
    ++readPos;
    if (++fill < partition) return;

    fill   = 0;
    newest = (newest + 1) % ringSize;
    for (int ch = 0; ch < kChannels; ++ch)
    {
        std::copy(frame[ch].begin(), frame[ch].end(), work.begin());
        std::fill(work.begin() + 2 * partition, work.end(), 0.0f);
        fft->performRealOnlyForwardTransform(work.data(), true);
        std::copy_n(work.begin(), stride, spectra[ch].begin() + newest * stride);
        std::copy_n(frame[ch].begin() + partition, partition, frame[ch].begin());
    }
}

void PartitionedSection::swapOutputs()
{
    for (int ch = 0; ch < kChannels; ++ch) output[ch].swap(nextOutput[ch]);
}
