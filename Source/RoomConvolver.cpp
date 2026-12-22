#include "RoomConvolver.h"
#include <cmath>
#include <cstring>

//==============================================================================
struct RoomConvolver::Worker : public juce::Thread
{
    explicit Worker(RoomConvolver& o) : juce::Thread("Infinite Room tail"), owner(o) {}

    void run() override
    {
        while (! threadShouldExit())
        {
            owner.wake.wait(20);
            if (owner.synchronous.load(std::memory_order_relaxed)) continue;
            juce::SpinLock::ScopedLockType tl(owner.tailLock);
            while (! threadShouldExit()
                   && owner.tailProcessed < owner.tailChunksIn.load(std::memory_order_acquire)
                   && ! owner.synchronous.load(std::memory_order_relaxed))
            {
                owner.computeTailChunk(owner.tailProcessed);
                ++owner.tailProcessed;
            }
        }
    }

    RoomConvolver& owner;
};

//==============================================================================
namespace
{
    // acc += h * x over interleaved complex bins
    inline void complexMultiplyAccumulate(float* acc, const float* h, const float* x, int bins) noexcept
    {
        for (int i = 0; i < bins; ++i)
        {
            const float hr = h[2 * i], hi = h[2 * i + 1];
            const float xr = x[2 * i], xi = x[2 * i + 1];
            acc[2 * i]     += hr * xr - hi * xi;
            acc[2 * i + 1] += hr * xi + hi * xr;
        }
    }

    inline int log2Int(int n) noexcept { int k = 0; while ((1 << k) < n) ++k; return k; }
}

//==============================================================================
// Section

void RoomConvolver::Section::prepare(int index)
{
    P        = kSectionP[index];
    N        = 2 * P;
    bins     = P + 1;
    shift    = kSectionStart[index] / P;                         // output chunk j uses X up to j - shift
    maxParts = (kSectionEnd[index] - kSectionStart[index]) / P;
    ring     = maxParts + shift;
    fft      = std::make_unique<juce::dsp::FFT>(log2Int(N));
    for (int ch = 0; ch < kChannels; ++ch)
    {
        frame[ch].assign((size_t) N, 0.0f);
        X[ch].assign((size_t) ring * 2 * bins, 0.0f);
        acc[ch].assign((size_t) 2 * N, 0.0f);
        accNext[ch].assign((size_t) 2 * N, 0.0f);
        out[ch].assign((size_t) P, 0.0f);
        outNext[ch].assign((size_t) P, 0.0f);
    }
    reset();
}

void RoomConvolver::Section::reset()
{
    for (int ch = 0; ch < kChannels; ++ch)
    {
        std::fill(frame[ch].begin(), frame[ch].end(), 0.0f);
        std::fill(X[ch].begin(), X[ch].end(), 0.0f);
        std::fill(out[ch].begin(), out[ch].end(), 0.0f);
        std::fill(outNext[ch].begin(), outNext[ch].end(), 0.0f);
    }
    count = 0; write = 0;
    outPos = P;   // forces a compute at the first sample
}

void RoomConvolver::Section::compute(const Room* rc, const Room* rn, int index)
{
    // Output chunk j: y_j = sum_k H_k * X_{j - shift - k}. The newest slot (write) holds X_{j-1}.
    const int numCur = rc != nullptr ? rc->numParts[index] : 0;
    const int numNxt = rn != nullptr ? rn->numParts[index] : 0;
    const int num    = std::max(numCur, numNxt);
    for (int ch = 0; ch < kChannels; ++ch)
    {
        float* a  = acc[ch].data();
        float* an = accNext[ch].data();
        if (numCur > 0) std::fill(acc[ch].begin(), acc[ch].end(), 0.0f);
        if (numNxt > 0) std::fill(accNext[ch].begin(), accNext[ch].end(), 0.0f);
        for (int k = 0; k < num; ++k)
        {
            const int slot = ((write - (shift - 1) - k) % ring + ring) % ring;
            const float* x = X[ch].data() + (size_t) slot * 2 * bins;
            if (k < numCur) complexMultiplyAccumulate(a,  rc->section[index][ch].data() + (size_t) k * 2 * bins, x, bins);
            if (k < numNxt) complexMultiplyAccumulate(an, rn->section[index][ch].data() + (size_t) k * 2 * bins, x, bins);
        }
        if (numCur > 0)
        {
            fft->performRealOnlyInverseTransform(a);
            std::memcpy(out[ch].data(), a + P, sizeof(float) * (size_t) P);   // overlap-save: last P
        }
        else
            std::fill(out[ch].begin(), out[ch].end(), 0.0f);
        if (numNxt > 0)
        {
            fft->performRealOnlyInverseTransform(an);
            std::memcpy(outNext[ch].data(), an + P, sizeof(float) * (size_t) P);
        }
        else
            std::fill(outNext[ch].begin(), outNext[ch].end(), 0.0f);
    }
}

void RoomConvolver::Section::endSample()
{
    ++outPos;
    if (++count == P)
    {
        count = 0;
        write = (write + 1) % ring;
        for (int ch = 0; ch < kChannels; ++ch)
        {
            float* fr   = frame[ch].data();
            float* work = acc[ch].data();                    // free between computes
            std::memcpy(work, fr, sizeof(float) * (size_t) N);
            std::fill(work + N, work + 2 * N, 0.0f);
            fft->performRealOnlyForwardTransform(work, true);
            std::memcpy(X[ch].data() + (size_t) write * 2 * bins, work, sizeof(float) * (size_t) (2 * bins));
            std::memcpy(fr, fr + P, sizeof(float) * (size_t) P);   // current chunk becomes previous
        }
    }
}

//==============================================================================
RoomConvolver::RoomConvolver()  = default;

RoomConvolver::~RoomConvolver()
{
    if (worker != nullptr)
    {
        worker->signalThreadShouldExit();
        wake.signal();
        worker->stopThread(2000);
    }
}

void RoomConvolver::updateFadeStep()
{
    fadeStep = 1.0f / static_cast<float>(std::max(1.0, fadeSeconds * sampleRate));
}

void RoomConvolver::setSynchronous(bool shouldBeSynchronous)
{
    synchronous.store(shouldBeSynchronous, std::memory_order_relaxed);
    if (! shouldBeSynchronous) wake.signal();
}

//==============================================================================
void RoomConvolver::prepare(double newSampleRate, int maxIRSamples)
{
    if (worker != nullptr)
    {
        worker->signalThreadShouldExit();
        wake.signal();
        worker->stopThread(2000);
        worker.reset();
    }

    sampleRate   = newSampleRate;
    maxTailParts = std::max(1, (std::max(0, maxIRSamples - kTailStart) + kTailP - 1) / kTailP + 1);
    updateFadeStep();

    for (int ch = 0; ch < kChannels; ++ch)
    {
        hist[ch].assign(2 * kDirect, 0.0f);
        tailRaw[ch].assign((size_t) kTailRing * kTailP, 0.0f);
        tailOut[ch].assign((size_t) kTailRing * kTailP, 0.0f);
        tailOutNext[ch].assign((size_t) kTailRing * kTailP, 0.0f);
        tailPrev[ch].assign(kTailP, 0.0f);
        tailFrame[ch].assign(2 * kTailN, 0.0f);
        tailX[ch].assign((size_t) (maxTailParts + 1) * 2 * kTailBins, 0.0f);
        tailAcc[ch].assign(2 * kTailN, 0.0f);
        tailAccNext[ch].assign(2 * kTailN, 0.0f);
    }
    for (int s = 0; s < kSections; ++s) sections[s].prepare(s);

    {
        juce::SpinLock::ScopedLockType l(roomLock);
        cur.reset(); next.reset(); pending.reset();
        pendingFlag = false;
        for (auto& r : retired) r.reset();
    }
    roomActive.store(false);
    fading = false;
    fade   = 0.0f;
    reset();

    worker = std::make_unique<Worker>(*this);
    worker->startThread(juce::Thread::Priority::high);
}

void RoomConvolver::reset()
{
    juce::SpinLock::ScopedLockType tl(tailLock);
    for (int ch = 0; ch < kChannels; ++ch)
    {
        std::fill(hist[ch].begin(), hist[ch].end(), 0.0f);
        std::fill(tailRaw[ch].begin(), tailRaw[ch].end(), 0.0f);
        std::fill(tailOut[ch].begin(), tailOut[ch].end(), 0.0f);
        std::fill(tailOutNext[ch].begin(), tailOutNext[ch].end(), 0.0f);
        std::fill(tailPrev[ch].begin(), tailPrev[ch].end(), 0.0f);
        std::fill(tailX[ch].begin(), tailX[ch].end(), 0.0f);
    }
    for (auto& s : sections) s.reset();
    histPos = 0;
    tailRawCount = 0; pos = 0;
    tailChunksIn.store(0); tailProcessed = 0;
    for (int s = 0; s < kTailRing; ++s)
    {
        tailSlotCur[s].store(nullptr); tailSlotNext[s].store(nullptr); tailSlotChunk[s].store(-1);
    }
    tailUnderruns.store(0);
}

//==============================================================================
std::shared_ptr<RoomConvolver::Room> RoomConvolver::buildRoom(const juce::AudioBuffer<float>& ir) const
{
    auto room = std::make_shared<Room>();
    const int L = ir.getNumSamples();
    room->length = L;
    for (int s = 0; s < kSections; ++s)
    {
        const int P = kSectionP[s];
        const int covered = std::max(0, std::min(L, kSectionEnd[s]) - kSectionStart[s]);
        room->numParts[s] = (covered + P - 1) / P;
    }
    room->numTail = L > kTailStart ? std::min(maxTailParts, (L - kTailStart + kTailP - 1) / kTailP) : 0;

    std::vector<float> frame;
    auto buildPartitions = [&](std::vector<float>& dst, const float* h, int start, int P, int num, juce::dsp::FFT& fft)
    {
        const int N = 2 * P, bins = P + 1;
        dst.assign((size_t) num * 2 * bins, 0.0f);
        frame.assign((size_t) 2 * N, 0.0f);
        for (int k = 0; k < num; ++k)
        {
            std::fill(frame.begin(), frame.end(), 0.0f);
            const int from = start + k * P;
            for (int i = 0; i < P && from + i < L; ++i) frame[(size_t) i] = h[from + i];
            fft.performRealOnlyForwardTransform(frame.data(), true);
            std::memcpy(dst.data() + (size_t) k * 2 * bins, frame.data(), sizeof(float) * (size_t) (2 * bins));
        }
    };

    // FFT objects keep scratch state: one set per caller, never the audio thread's.
    juce::dsp::FFT localFFT[kSections] = { juce::dsp::FFT(log2Int(2 * kSectionP[0])), juce::dsp::FFT(log2Int(2 * kSectionP[1])) };
    juce::dsp::FFT localTail(13);

    for (int ch = 0; ch < kChannels; ++ch)
    {
        const float* h = ir.getReadPointer(std::min(ch, ir.getNumChannels() - 1));

        // direct taps, reversed so the audio thread's dot product runs over a contiguous history
        room->direct[ch].assign(kDirect, 0.0f);
        for (int m = 0; m < kDirect && m < L; ++m)
            room->direct[ch][(size_t) (kDirect - 1 - m)] = h[m];

        for (int s = 0; s < kSections; ++s)
            buildPartitions(room->section[s][ch], h, kSectionStart[s], kSectionP[s], room->numParts[s], localFFT[s]);
        buildPartitions(room->tail[ch], h, kTailStart, kTailP, room->numTail, localTail);
    }
    return room;
}

void RoomConvolver::queueRoom(std::shared_ptr<Room> room)
{
    juce::SpinLock::ScopedLockType l(roomLock);
    pending     = std::move(room);
    pendingFlag = pending != nullptr;
}

void RoomConvolver::collectGarbage()
{
    std::shared_ptr<Room> toFree[4];
    {
        juce::SpinLock::ScopedLockType l(roomLock);
        for (int i = 0; i < 4; ++i) toFree[i] = std::move(retired[i]);
    }
    // released here, off the audio thread
}

void RoomConvolver::retire(std::shared_ptr<Room>&& room)
{
    // caller holds roomLock
    for (auto& slot : retired)
        if (slot == nullptr) { slot = std::move(room); return; }
    room.reset();   // four rooms retired without a collection: free here rather than leak
}

//==============================================================================
void RoomConvolver::completeTailChunk()
{
    tailRawCount = 0;
    tailChunksIn.fetch_add(1, std::memory_order_release);
    if (synchronous.load(std::memory_order_relaxed))
    {
        juce::SpinLock::ScopedLockType tl(tailLock);
        while (tailProcessed < tailChunksIn.load(std::memory_order_acquire))
        {
            computeTailChunk(tailProcessed);
            ++tailProcessed;
        }
    }
    else
        wake.signal();
}

void RoomConvolver::computeTailChunk(int64_t j)
{
    // Spectrum of input chunk j (frame = [chunk j-1 | chunk j]), then output chunk j+2.
    const int xRing   = maxTailParts + 1;
    const int rawSlot = (int) (j % kTailRing);
    for (int ch = 0; ch < kChannels; ++ch)
    {
        float* frame = tailFrame[ch].data();
        const float* raw = tailRaw[ch].data() + (size_t) rawSlot * kTailP;
        std::memcpy(frame,          tailPrev[ch].data(), sizeof(float) * kTailP);
        std::memcpy(frame + kTailP, raw,                 sizeof(float) * kTailP);
        std::memcpy(tailPrev[ch].data(), raw,            sizeof(float) * kTailP);
        std::fill(frame + kTailN, frame + 2 * kTailN, 0.0f);
        tailFFT.performRealOnlyForwardTransform(frame, true);
        std::memcpy(tailX[ch].data() + (size_t) (j % xRing) * 2 * kTailBins, frame, sizeof(float) * 2 * kTailBins);
    }

    std::shared_ptr<Room> rc, rn;
    {
        juce::SpinLock::ScopedLockType l(roomLock);
        rc = cur; rn = next;
    }

    const int64_t c    = j + 2;
    const int     slot = (int) (c % kTailRing);
    auto renderRoom = [&](const Room* r, std::vector<float>* accBufs, std::vector<float>* outRings)
    {
        for (int ch = 0; ch < kChannels; ++ch)
        {
            float* a   = accBufs[ch].data();
            float* out = outRings[ch].data() + (size_t) slot * kTailP;
            if (r == nullptr || r->numTail == 0)
            {
                std::fill(out, out + kTailP, 0.0f);
                continue;
            }
            std::fill(a, a + 2 * kTailN, 0.0f);
            for (int k = 0; k < r->numTail && j - k >= 0; ++k)
            {
                const float* x = tailX[ch].data() + (size_t) ((j - k) % xRing) * 2 * kTailBins;
                complexMultiplyAccumulate(a, r->tail[ch].data() + (size_t) k * 2 * kTailBins, x, kTailBins);
            }
            tailFFT.performRealOnlyInverseTransform(a);
            std::memcpy(out, a + kTailP, sizeof(float) * kTailP);
        }
    };
    renderRoom(rc.get(), tailAcc,     tailOut);
    renderRoom(rn.get(), tailAccNext, tailOutNext);

    tailSlotCur[slot].store(rc.get(), std::memory_order_relaxed);
    tailSlotNext[slot].store(rn.get(), std::memory_order_relaxed);
    tailSlotChunk[slot].store(c, std::memory_order_release);
}

//==============================================================================
void RoomConvolver::process(float* const* io, int numChannels, int numSamples)
{
    numChannels = std::min(numChannels, kChannels);

    // Hand-off of a queued room (wait-free: skipped if the lock is busy, retried next block).
    if (! fading)
    {
        juce::SpinLock::ScopedTryLockType tl(roomLock);
        if (tl.isLocked() && pendingFlag)
        {
            pendingFlag = false;
            if (cur == nullptr)
            {
                cur = std::move(pending);
                roomActive.store(true, std::memory_order_relaxed);
                roomsStarted.fetch_add(1, std::memory_order_relaxed);
            }
            else if (next == nullptr)
                next = std::move(pending);
            else
                pendingFlag = true;   // a room is already waiting to fade in; keep this one queued
        }
    }

    const float* tailCurPtr[kChannels]  = {};
    const float* tailNextPtr[kChannels] = {};
    bool nextTailReady = false;

    auto resolveTail = [&](int64_t c, int slot)
    {
        const bool ready = tailSlotChunk[slot].load(std::memory_order_acquire) == c;
        const Room* sc = ready ? tailSlotCur[slot].load(std::memory_order_relaxed)  : nullptr;
        const Room* sn = ready ? tailSlotNext[slot].load(std::memory_order_relaxed) : nullptr;
        auto ringFor = [&](const Room* want, int ch) -> const float*
        {
            if (want == nullptr || ! ready) return nullptr;
            if (sc == want) return tailOut[ch].data()     + (size_t) slot * kTailP;
            if (sn == want) return tailOutNext[ch].data() + (size_t) slot * kTailP;
            return nullptr;
        };
        for (int ch = 0; ch < kChannels; ++ch)
        {
            tailCurPtr[ch]  = ringFor(cur.get(),  ch);
            tailNextPtr[ch] = ringFor(next.get(), ch);
        }
        nextTailReady = next != nullptr
                     && (tailNextPtr[0] != nullptr || (next->numTail == 0 && (cur == nullptr || cur->numTail == 0)));
    };

    for (int n = 0; n < numSamples; ++n)
    {
        const int64_t c    = pos / kTailP;
        const int     o    = (int) (pos % kTailP);
        const int     slot = (int) (c % kTailRing);

        if (o == 0 || n == 0)
        {
            resolveTail(c, slot);
            if (o == 0 && c >= 2 && cur != nullptr && cur->numTail > 0 && tailCurPtr[0] == nullptr)
                tailUnderruns.fetch_add(1, std::memory_order_relaxed);
        }

        if (! fading && next != nullptr && nextTailReady)
        {
            fading = true;
            fade   = 0.0f;
        }

        const Room* rc = cur.get();
        const Room* rn = next.get();
        for (int s = 0; s < kSections; ++s)
            if (sections[s].outPos == sections[s].P)
            {
                sections[s].compute(rc, rn, s);
                sections[s].outPos = 0;
            }

        float ga = 1.0f, gb = 0.0f;
        if (fading)
        {
            const float th = fade * juce::MathConstants<float>::halfPi;
            ga = std::cos(th); gb = std::sin(th);
        }

        for (int ch = 0; ch < kChannels; ++ch)
        {
            const float x = ch < numChannels ? io[ch][n] : io[0][n];   // a mono bus feeds both histories
            float* h = hist[ch].data();
            h[histPos] = x;
            h[histPos + kDirect] = x;

            if (ch < numChannels)
            {
                const float* window = h + histPos + 1;   // the last kDirect inputs, oldest first
                float y = 0.0f;
                if (rc != nullptr)
                {
                    float d = 0.0f;
                    const float* taps = rc->direct[ch].data();
                    for (int i = 0; i < kDirect; ++i) d += taps[i] * window[i];
                    y = d + (tailCurPtr[ch] != nullptr ? tailCurPtr[ch][o] : 0.0f);
                    for (int s = 0; s < kSections; ++s) y += sections[s].out[ch][(size_t) sections[s].outPos];
                }
                if (fading && rn != nullptr)
                {
                    float d = 0.0f;
                    const float* taps = rn->direct[ch].data();
                    for (int i = 0; i < kDirect; ++i) d += taps[i] * window[i];
                    float yn = d + (tailNextPtr[ch] != nullptr ? tailNextPtr[ch][o] : 0.0f);
                    for (int s = 0; s < kSections; ++s) yn += sections[s].outNext[ch][(size_t) sections[s].outPos];
                    y = y * ga + yn * gb;
                }
                io[ch][n] = y;
            }

            for (int s = 0; s < kSections; ++s)
                sections[s].frame[ch][(size_t) (sections[s].P + sections[s].count)] = x;
            tailRaw[ch][(size_t) ((tailChunksIn.load(std::memory_order_relaxed) % kTailRing) * kTailP + tailRawCount)] = x;
        }

        histPos = (histPos + 1) % kDirect;
        ++pos;
        for (auto& s : sections) s.endSample();
        if (++tailRawCount == kTailP)
            completeTailChunk();

        if (fading)
        {
            fade += fadeStep;
            if (fade >= 1.0f)
            {
                juce::SpinLock::ScopedTryLockType tl(roomLock);
                if (tl.isLocked())
                {
                    retire(std::move(cur));
                    cur = std::move(next);
                    next.reset();
                    fading = false;
                    fade   = 0.0f;
                    roomsStarted.fetch_add(1, std::memory_order_relaxed);
                    for (auto& s : sections)
                        for (int ch = 0; ch < kChannels; ++ch)
                            std::swap(s.out[ch], s.outNext[ch]);   // the new room's chunk continues seamlessly
                    resolveTail(c, slot);                           // slots computed for (old, new): re-resolve
                }
                else
                    fade = 1.0f;   // lock busy: keep playing the new room alone, swap next sample
            }
        }
    }
}
