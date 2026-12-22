#pragma once

#include <JuceHeader.h>
#include <atomic>
#include <memory>
#include <vector>

/**
 * RoomConvolver — zero-latency partitioned convolution with the long tail on a worker thread,
 * and room changes as a crossfade of impulse responses over a shared input history.
 *
 * Why not juce::dsp::Convolution: its non-uniform engine computes a whole tail partition inside
 * one audio callback (about 0.9 ms for a 2.5 s room at 44.1 kHz), and a room change runs two or
 * three engines whose bursts land in the same callback. At a 64-sample block (1.45 ms) that is
 * an overrun, which the host plays as a crackle. Measured with InfiniteRoomHostTest --stress.
 *
 * Layout of one impulse response (host rate), three uniform sections plus the tail:
 *
 *   [0, 64)         direct     time-domain taps, per sample (zero latency)
 *   [64, 1024)      section 0  15 partitions of 64,  FFT 128,  audio thread, every 64 samples
 *   [1024, 8192)    section 1  14 partitions of 512, FFT 1024, audio thread, every 512 samples
 *   [8192, end)     tail       partitions of 4096,   FFT 8192, worker thread
 *
 * Each section's output chunk j only needs input chunks up to j-1, so it is computed at the
 * chunk's first sample from history already in hand: zero latency, and the work per chunk is a
 * few tens of microseconds. The tail for output chunk c needs input up to chunk c-2, so the
 * worker has one full chunk (93 ms at 44.1 kHz) to deliver it; a missed deadline costs the tail
 * of that chunk (counted, never a crash).
 *
 * Input histories (frequency-domain rings) are shared by all rooms, so a new room is applied to
 * everything already played: switching rooms is a per-sample equal-power crossfade of two
 * outputs of the same input, never a fresh engine with an empty history.
 *
 * Threads:
 *   producer   buildRoom() (any thread, allocates), queueRoom() (spin-lock, brief),
 *              collectGarbage() (frees rooms retired by the audio thread)
 *   audio      process(): direct + sections, tail read, fades, room hand-off (wait-free)
 *   worker     tail FFTs and multiply-accumulate; owns shared_ptr copies of the rooms it uses
 *
 * Synchronous mode (offline render / export) computes the tail inline on the calling thread.
 */
class RoomConvolver
{
public:
    static constexpr int kChannels  = 2;
    static constexpr int kDirect    = 64;
    static constexpr int kSections  = 2;
    static constexpr int kSectionP[kSections]     = { 64,   512  };
    static constexpr int kSectionStart[kSections] = { 64,   1024 };
    static constexpr int kSectionEnd[kSections]   = { 1024, 8192 };
    static constexpr int kTailP     = 4096;
    static constexpr int kTailN     = 2 * kTailP;
    static constexpr int kTailBins  = kTailP + 1;
    static constexpr int kTailStart = 8192;                // = 2 * kTailP: the worker's slack is one chunk
    static constexpr int kTailRing  = 8;

    /** A prepared room: the impulse response as taps and partition spectra. Immutable once built. */
    struct Room
    {
        int length {0};
        int numParts[kSections] {};
        int numTail {0};
        std::vector<float> direct[kChannels];                 // kDirect taps, reversed
        std::vector<float> section[kSections][kChannels];     // numParts * 2*(P+1) interleaved re,im
        std::vector<float> tail[kChannels];                   // numTail * 2*kTailBins
    };

    RoomConvolver();
    ~RoomConvolver();

    /** Allocates for IRs up to maxIRSamples. Not real-time safe; drops the current rooms. */
    void prepare(double sampleRate, int maxIRSamples);
    /** Clears input histories (rooms stay). Call only while not processing. */
    void reset();

    /** Builds a room from a host-rate IR (1 or 2 channels). Any thread; allocates. */
    std::shared_ptr<Room> buildRoom(const juce::AudioBuffer<float>& ir) const;
    /** Hands a room to the audio thread. Replaces a room still waiting. Producer thread. */
    void queueRoom(std::shared_ptr<Room> room);
    /** Frees rooms the audio thread has retired. Call from a non-audio thread regularly. */
    void collectGarbage();

    /** Offline mode: tail computed on the calling thread so faster-than-real-time renders are exact. */
    void setSynchronous(bool shouldBeSynchronous);

    /** Replaces io with the convolved signal. numChannels 1 or 2; any numSamples. Audio thread. */
    void process(float* const* io, int numChannels, int numSamples);

    bool hasRoom() const noexcept { return roomActive.load(std::memory_order_relaxed); }
    int  getRoomsStarted() const noexcept { return roomsStarted.load(std::memory_order_relaxed); }
    int  getTailUnderruns() const noexcept { return tailUnderruns.load(std::memory_order_relaxed); }
    void setFadeSeconds(double seconds) { fadeSeconds = seconds; updateFadeStep(); }

private:
    struct Worker;
    friend struct Worker;

    /** One uniformly partitioned section of the IR, processed on the audio thread. */
    struct Section
    {
        int P {0}, N {0}, bins {0}, shift {0}, maxParts {0}, ring {0};
        std::unique_ptr<juce::dsp::FFT> fft;
        std::vector<float> frame[kChannels];          // N: [previous chunk | current chunk]
        std::vector<float> X[kChannels];              // ring * 2*bins
        std::vector<float> acc[kChannels], accNext[kChannels];   // 2N work buffers
        std::vector<float> out[kChannels], outNext[kChannels];   // P
        int count {0}, outPos {0}, write {0};

        void prepare(int index);
        void reset();
        void compute(const Room* rc, const Room* rn, int index);   // output chunk from history
        void endSample();                                           // after the sample's pushes
    };

    void updateFadeStep();
    void completeTailChunk();                                    // audio thread
    void computeTailChunk(int64_t inputChunk);                   // worker (or audio thread when synchronous)
    void retire(std::shared_ptr<Room>&& room);                   // audio thread → garbage slot

    double sampleRate {48000.0};
    double fadeSeconds {0.15};
    float  fadeStep {0.0f};
    int    maxTailParts {0};
    std::atomic<bool> synchronous {false};
    juce::SpinLock    tailLock;                  // serialises tail computation (worker vs synchronous caller)

    juce::dsp::FFT tailFFT { 13 };   // 8192

    // ── rooms (roomLock guards cur/next/pending/retired between audio, worker and producer) ──
    juce::SpinLock         roomLock;
    std::shared_ptr<Room>  cur, next, pending;
    std::shared_ptr<Room>  retired[4];
    bool                   pendingFlag {false};
    std::atomic<bool>      roomActive {false};
    std::atomic<int>       roomsStarted {0};

    // ── fade (audio thread) ──
    bool   fading {false};
    float  fade {0.0f};

    // ── direct + sections (audio thread) ──
    std::vector<float> hist[kChannels];          // 2*kDirect, written twice so the last 64 are contiguous
    int     histPos {0};
    Section sections[kSections];

    // ── tail (audio thread writes raw chunks; worker computes) ──
    std::vector<float> tailRaw[kChannels];       // kTailRing * kTailP
    int      tailRawCount {0};
    int64_t  pos {0};                            // samples processed since prepare/reset
    std::atomic<int64_t> tailChunksIn {0};       // raw chunks completed (audio → worker)
    std::vector<float> tailOut[kChannels], tailOutNext[kChannels];   // kTailRing * kTailP
    std::atomic<const Room*> tailSlotCur[kTailRing] {};    // which rooms each output slot was computed with
    std::atomic<const Room*> tailSlotNext[kTailRing] {};
    std::atomic<int64_t>     tailSlotChunk[kTailRing] {};  // output chunk index held by each slot (readiness stamp)
    std::atomic<int> tailUnderruns {0};

    // worker state
    std::vector<float> tailPrev[kChannels];      // previous raw chunk (frame first half)
    std::vector<float> tailFrame[kChannels];     // 2*kTailN
    std::vector<float> tailX[kChannels];         // (maxTailParts+1) slots * 2*kTailBins
    std::vector<float> tailAcc[kChannels], tailAccNext[kChannels];
    int64_t tailProcessed {0};
    std::unique_ptr<Worker> worker;
    juce::WaitableEvent     wake;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(RoomConvolver)
};
