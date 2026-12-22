#include "RoomConvolver.h"
#include <cmath>

using namespace convolver;

//==============================================================================
void RoomConvolver::prepare(double sampleRate, int maxLength)
{
    {
        const juce::SpinLock::ScopedLockType lock(rooms.lock);
        rooms.current = rooms.next = rooms.pending = nullptr;
    }
    collectGarbage();
    roomPlaying.store(false);

    maxTailParts.store(std::max(1, (maxLength - kTailStart + kTailPartition - 1) / kTailPartition));
    fadeStep     = 1.0f / static_cast<float>(kFadeSeconds * sampleRate);
    declickDecay = static_cast<float>(std::exp(-1.0 / (0.001 * sampleRate)));
    for (int s = 0; s < kNumSections; ++s) sections[s].prepare(s);
    tail.prepare(sampleRate, maxTailParts.load());
    reset();
}

void RoomConvolver::reset()
{
    for (auto& s : sections) s.reset();
    tail.reset();
    for (int ch = 0; ch < kChannels; ++ch)
    {
        std::fill(std::begin(history[ch]), std::end(history[ch]), 0.0f);
        currentTail[ch] = nextTail[ch] = nullptr;
        lastTail[ch] = declickOffset[ch] = 0.0f;
    }
    historyPos  = 0;
    tailMissing = tailJumps = nextReady = false;
    fading = false;
    fade   = 0.0f;
    tailUnderruns.store(0);
}

//==============================================================================
void RoomConvolver::setRoom(const juce::AudioBuffer<float>& ir)
{
    auto room = buildRoom(ir, maxTailParts.load());
    const juce::SpinLock::ScopedLockType lock(rooms.lock);
    rooms.pending.swap(room);   // a room that was still waiting is freed after the lock is released
}

void RoomConvolver::collectGarbage()
{
    RoomSlots::Pointer unused[std::size(rooms.retired)];   // freed after the lock is released
    const juce::SpinLock::ScopedLockType lock(rooms.lock);
    for (size_t i = 0; i < std::size(unused); ++i) unused[i].swap(rooms.retired[i]);
}

//==============================================================================
void RoomConvolver::process(float* const* io, int numChannels, int numSamples)
{
    takePendingRoom();
    updateTail();
    for (int n = 0; n < numSamples; ++n)
    {
        if (n > 0 && tail.getOffset() == 0) updateTail();
        if (! fading && nextReady)
        {
            fading = true;
            fade   = 0.0f;
        }
        processSample(io, numChannels, n);
        if (fading)
        {
            fade = std::min(1.0f, fade + fadeStep);
            if (fade >= 1.0f) finishFade();
        }
    }
}

void RoomConvolver::takePendingRoom()
{
    if (fading) return;
    const juce::SpinLock::ScopedTryLockType lock(rooms.lock);
    if (! lock.isLocked() || rooms.pending == nullptr || rooms.next != nullptr) return;   // try again next block

    if (rooms.current != nullptr)
        rooms.next = std::move(rooms.pending);
    else
    {
        rooms.current = std::move(rooms.pending);
        roomPlaying.store(true);
        roomsStarted.fetch_add(1);
    }
}

void RoomConvolver::finishFade()
{
    const juce::SpinLock::ScopedTryLockType lock(rooms.lock);
    if (! lock.isLocked()) return;   // the new room plays alone; try again next sample
    const auto unused = std::find(std::begin(rooms.retired), std::end(rooms.retired), nullptr);
    if (unused == std::end(rooms.retired)) return;

    *unused       = std::move(rooms.current);   // freeing it is the producer's job
    rooms.current = std::move(rooms.next);
    fading = nextReady = false;
    roomsStarted.fetch_add(1);
    for (auto& s : sections) s.swapOutputs();
    for (int ch = 0; ch < kChannels; ++ch)
    {
        currentTail[ch] = nextTail[ch];
        nextTail[ch]    = nullptr;
    }
}

/** Finds the tail output for the current chunk. Called at each chunk, and at each block because a
    late chunk may have arrived. */
void RoomConvolver::updateTail()
{
    const Room* current = rooms.current.get();
    const Room* next    = rooms.next.get();
    for (int ch = 0; ch < kChannels; ++ch)
    {
        currentTail[ch] = tail.find(current, ch);
        nextTail[ch]    = tail.find(next, ch);
    }
    const auto lacks = [this](const Room* room, const float* output)
    {
        return room != nullptr && room->hasTail() && tail.isDue() && output == nullptr;
    };
    // Without tails to wait for, a fade starts at a chunk boundary, where the sections compute too.
    const bool noTails = next != nullptr && ! next->hasTail() && ! current->hasTail();
    nextReady = nextTail[0] != nullptr || (noTails && tail.getOffset() == 0);

    const bool wasMissing = tailMissing;
    tailMissing = lacks(current, currentTail[0]) || (fading && lacks(next, nextTail[0]));
    tailJumps   = tailMissing || wasMissing;
    if (tailMissing && tail.getOffset() == 0 && ! tail.isReady()) tailUnderruns.fetch_add(1);
}

//==============================================================================
float RoomConvolver::directSound(const Room& room, int ch) const
{
    const float* taps   = room.direct[ch].data();
    const float* recent = history[ch] + historyPos + 1;   // oldest first
    float sum = 0.0f;
    for (int i = 0; i < kDirect; ++i) sum += taps[i] * recent[i];
    return sum;
}

/** Hides a jump in the tail: starts from the last value heard and lets the difference decay. */
float RoomConvolver::declick(int ch, float tailSample)
{
    if (tailJumps) declickOffset[ch] = lastTail[ch] - tailSample;
    const float offset = declickOffset[ch];
    declickOffset[ch] = std::abs(offset) > 1.0e-7f ? offset * declickDecay : 0.0f;
    lastTail[ch] = tailSample + offset;
    return offset;
}

void RoomConvolver::processSample(float* const* io, int numChannels, int n)
{
    const Room* current = rooms.current.get();
    const Room* next    = rooms.next.get();
    const int   offset  = tail.getOffset();
    for (auto& s : sections) s.update(current, next);

    float gain = 1.0f, nextGain = 0.0f;
    if (fading)
    {
        gain     = std::cos(fade * juce::MathConstants<float>::halfPi);
        nextGain = std::sin(fade * juce::MathConstants<float>::halfPi);
    }

    for (int ch = 0; ch < kChannels; ++ch)
    {
        const float x = io[std::min(ch, numChannels - 1)][n];   // with one channel, both histories hear it
        history[ch][historyPos] = history[ch][historyPos + kDirect] = x;
        for (auto& s : sections) s.push(ch, x);
        tail.push(ch, x);
    }

    for (int ch = 0; ch < numChannels; ++ch)
    {
        float y = 0.0f, tailSample = 0.0f;
        if (current != nullptr)
        {
            tailSample = currentTail[ch] != nullptr ? currentTail[ch][offset] : 0.0f;
            y = directSound(*current, ch) + tailSample;
            for (const auto& s : sections) y += s.getCurrent(ch);
        }
        if (fading)
        {
            const float t = nextTail[ch] != nullptr ? nextTail[ch][offset] : 0.0f;
            float z = directSound(*next, ch) + t;
            for (const auto& s : sections) z += s.getNext(ch);
            y          = y * gain + z * nextGain;
            tailSample = tailSample * gain + t * nextGain;
        }
        io[ch][n] = y + declick(ch, tailSample);
    }
    tailJumps = false;

    historyPos = (historyPos + 1) % kDirect;
    for (auto& s : sections) s.advance();
    tail.advance();
}
