#pragma once

#include <JuceHeader.h>
#include <array>
#include <atomic>
#include <memory>
#include <vector>

/**
 * How RoomConvolver divides an impulse response:
 *
 *   [0, 64)        direct     64 taps in the time domain
 *   [64, 1024)     section 0  15 partitions of 64
 *   [1024, 8192)   section 1  14 partitions of 512
 *   [8192, end)    tail       partitions of 4096, on a worker thread
 *
 * A partition of P samples starting at P or later needs only input that is already complete, so
 * nothing adds latency. The tail starts at twice its partition size, which gives the worker one
 * whole partition (85 ms at 48 kHz) to deliver.
 */
namespace convolver
{
    inline constexpr int kChannels = 2;
    inline constexpr int kDirect   = 64;

    struct SectionLayout
    {
        int partition, start, end;
        constexpr int maxParts() const { return (end - start) / partition; }
    };
    inline constexpr int           kNumSections = 2;
    inline constexpr SectionLayout kSections[kNumSections] = { { 64, 64, 1024 }, { 512, 1024, 8192 } };

    inline constexpr int kTailPartition = 4096;
    inline constexpr int kTailStart     = 2 * kTailPartition;

    /** Floats in the spectrum of one partition: interleaved real and imaginary, DC to Nyquist. */
    constexpr int spectrumSize(int partition) { return 2 * (partition + 1); }

    /** An impulse response, ready to play. Never changes once built. */
    struct Room
    {
        uint64_t id {0};                                          // unique for the life of the process
        std::vector<float> direct[kChannels];                     // time-reversed
        std::vector<float> sections[kNumSections][kChannels];     // partition spectra, one after another
        std::vector<float> tail[kChannels];
        int sectionParts[kNumSections] {};
        int tailParts {0};

        bool hasTail() const { return tailParts > 0; }
    };

    /** Allocates; not for the audio thread. */
    std::shared_ptr<const Room> buildRoom(const juce::AudioBuffer<float>& ir, int maxTailParts);

    /** The rooms in play, shared by the audio thread, the tail worker and the producer. The audio
        thread only ever tries the lock; the others hold it just long enough to copy a pointer. */
    struct RoomSlots
    {
        using Pointer = std::shared_ptr<const Room>;

        juce::SpinLock lock;
        Pointer current, next, pending;
        std::array<Pointer, 4> retired;   // rooms the audio thread is done with, freed by the producer
    };

    /** sum += a * b over the complex bins of one partition. */
    inline void multiplyAccumulate(float* sum, const float* a, const float* b, int partition) noexcept
    {
        for (int i = 0; i < spectrumSize(partition); i += 2)
        {
            sum[i]     += a[i] * b[i]     - a[i + 1] * b[i + 1];
            sum[i + 1] += a[i] * b[i + 1] + a[i + 1] * b[i];
        }
    }

    inline int fftOrder(int size) noexcept { return juce::roundToInt(std::log2(size)); }
}
