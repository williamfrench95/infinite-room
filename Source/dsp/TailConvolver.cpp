#include "TailConvolver.h"

using namespace convolver;

TailConvolver::TailConvolver(RoomSlots& r) : juce::Thread("Infinite Room tail"), rooms(r)
{
    static_assert(2 * kTailPartition == 1 << 13, "fft is 2 * kTailPartition long");
}

TailConvolver::~TailConvolver() { stopThread(2000); }

void TailConvolver::prepare(double sampleRate, int maxParts)
{
    stopThread(2000);
    pollMs      = std::max(1, static_cast<int>(1000.0 * kTailPartition / sampleRate / 8.0));
    spectraRing = maxParts + 1;
    reset();
    startThread(juce::Thread::Priority::high);
}

void TailConvolver::reset()
{
    const juce::SpinLock::ScopedLockType lock(computeLock);
    work.assign(4 * kTailPartition, 0.0f);
    for (int ch = 0; ch < kChannels; ++ch)
    {
        for (auto* ring : { &input[ch], &output[ch], &nextOutput[ch] }) ring->assign(kRing * kTailPartition, 0.0f);
        spectra[ch].assign((size_t) spectraRing * spectrumSize(kTailPartition), 0.0f);
    }
    for (auto& s : slots) s.chunk.store(-1);
    offset = inputStart = 0;
    chunk = chunksDone = 0;
    chunksIn.store(0);
}

//==============================================================================
void TailConvolver::advance()
{
    if (++offset < kTailPartition) return;
    offset = 0;
    ++chunk;
    inputStart = static_cast<int>(chunk % kRing) * kTailPartition;
    chunksIn.store(chunk, std::memory_order_release);
    if (synchronous.load()) computePending();
}

bool TailConvolver::isReady() const
{
    return slots[chunk % kRing].chunk.load(std::memory_order_acquire) == chunk;
}

const float* TailConvolver::find(const Room* room, int ch) const
{
    if (room == nullptr || ! room->hasTail() || ! isReady()) return nullptr;
    const auto& slot = slots[chunk % kRing];
    const auto start = static_cast<size_t>(chunk % kRing) * kTailPartition;
    if (slot.room.load()     == room->id) return output[ch].data() + start;
    if (slot.nextRoom.load() == room->id) return nextOutput[ch].data() + start;
    return nullptr;
}

//==============================================================================
void TailConvolver::run()
{
    while (! threadShouldExit())
    {
        if (! synchronous.load()) computePending();
        wait(pollMs);
    }
}

void TailConvolver::computePending()
{
    const juce::SpinLock::ScopedLockType lock(computeLock);
    for (; chunksDone < chunksIn.load(std::memory_order_acquire); ++chunksDone)
        compute(chunksDone);
}

void TailConvolver::compute(int64_t inputChunk)
{
    transformInput(inputChunk);

    RoomSlots::Pointer current, next;
    {
        const juce::SpinLock::ScopedLockType lock(rooms.lock);
        current = rooms.current;
        next    = rooms.next;
    }
    const int64_t outputChunk = inputChunk + 2;
    auto& slot = slots[outputChunk % kRing];
    const int start = static_cast<int>(outputChunk % kRing) * kTailPartition;
    render(current.get(), inputChunk, output,     start);
    render(next.get(),    inputChunk, nextOutput, start);
    slot.room.store(current != nullptr ? current->id : 0);
    slot.nextRoom.store(next != nullptr ? next->id : 0);
    slot.chunk.store(outputChunk, std::memory_order_release);
}

void TailConvolver::transformInput(int64_t inputChunk)
{
    const int stride = spectrumSize(kTailPartition);
    // If the worker has fallen this far behind, the input is about to be overwritten: use silence.
    const bool lost = chunksIn.load(std::memory_order_acquire) - inputChunk > kRing - 3;
    for (int ch = 0; ch < kChannels; ++ch)
    {
        std::fill(work.begin(), work.end(), 0.0f);
        if (! lost)
        {
            if (inputChunk > 0)
                std::copy_n(input[ch].begin() + ((inputChunk - 1) % kRing) * kTailPartition, kTailPartition, work.begin());
            std::copy_n(input[ch].begin() + (inputChunk % kRing) * kTailPartition, kTailPartition, work.begin() + kTailPartition);
            fft.performRealOnlyForwardTransform(work.data(), true);
        }
        std::copy_n(work.begin(), stride, spectra[ch].begin() + (inputChunk % spectraRing) * stride);
    }
}

void TailConvolver::render(const Room* room, int64_t inputChunk, std::vector<float>* outputs, int outputStart)
{
    if (room == nullptr || ! room->hasTail()) return;   // find() never returns this slot
    const int stride = spectrumSize(kTailPartition);
    for (int ch = 0; ch < kChannels; ++ch)
    {
        std::fill(work.begin(), work.end(), 0.0f);
        for (int k = 0; k < room->tailParts && k <= inputChunk; ++k)
            multiplyAccumulate(work.data(), room->tail[ch].data() + k * stride,
                               spectra[ch].data() + ((inputChunk - k) % spectraRing) * stride, kTailPartition);
        fft.performRealOnlyInverseTransform(work.data());
        std::copy_n(work.begin() + kTailPartition, kTailPartition, outputs[ch].begin() + outputStart);
    }
}
