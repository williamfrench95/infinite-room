#include "ConvolverRoom.h"
#include <cstring>

namespace
{
    /** Spectra of `numParts` zero-padded partitions of h, starting at `start`. */
    std::vector<float> partitionSpectra(const float* h, int length, int start, int partition, int numParts)
    {
        const int stride = convolver::spectrumSize(partition);
        juce::dsp::FFT fft(convolver::fftOrder(2 * partition));
        std::vector<float> spectra((size_t) (numParts * stride)), work((size_t) (4 * partition));
        for (int k = 0; k < numParts; ++k)
        {
            const int from = start + k * partition;
            std::fill(work.begin(), work.end(), 0.0f);
            std::copy_n(h + from, std::min(partition, length - from), work.begin());
            fft.performRealOnlyForwardTransform(work.data(), true);
            std::copy_n(work.begin(), stride, spectra.begin() + k * stride);
        }
        return spectra;
    }

    int partsFor(int samples, int partition) { return (std::max(0, samples) + partition - 1) / partition; }
}

std::shared_ptr<const convolver::Room> convolver::buildRoom(const juce::AudioBuffer<float>& ir, int maxTailParts)
{
    static std::atomic<uint64_t> lastId {0};

    auto room = std::make_shared<Room>();
    const int length = ir.getNumSamples();
    room->id = ++lastId;
    for (int s = 0; s < kNumSections; ++s)
        room->sectionParts[s] = partsFor(std::min(length, kSections[s].end) - kSections[s].start, kSections[s].partition);
    room->tailParts = std::min(maxTailParts, partsFor(length - kTailStart, kTailPartition));

    for (int ch = 0; ch < kChannels; ++ch)
    {
        const float* h = ir.getReadPointer(std::min(ch, ir.getNumChannels() - 1));

        room->direct[ch].assign(kDirect, 0.0f);
        std::reverse_copy(h, h + std::min(kDirect, length), room->direct[ch].end() - std::min(kDirect, length));

        for (int s = 0; s < kNumSections; ++s)
            room->sections[s][ch] = partitionSpectra(h, length, kSections[s].start, kSections[s].partition, room->sectionParts[s]);
        room->tail[ch] = partitionSpectra(h, length, kTailStart, kTailPartition, room->tailParts);
    }
    return room;
}
