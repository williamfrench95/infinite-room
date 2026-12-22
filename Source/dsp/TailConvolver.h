#pragma once

#include "ConvolverRoom.h"
#include <atomic>

/**
 * The long tail of the response, computed one partition ahead on a worker thread.
 *
 * The audio thread writes input into a ring of chunks and reads finished output from another; the
 * only things shared are the rings and a few atomics. Nothing on the audio thread wakes the
 * worker, because signalling an event takes a mutex: the worker looks for new input eight times
 * per chunk instead.
 *
 * Synchronous mode computes on the calling thread, so that offline renders are exact at any speed.
 */
class TailConvolver : private juce::Thread
{
public:
    explicit TailConvolver(convolver::RoomSlots&);
    ~TailConvolver() override;

    /** Not while processing. */
    void prepare(double sampleRate, int maxParts);
    void reset();
    void setSynchronous(bool shouldBeSynchronous) { synchronous.store(shouldBeSynchronous); }

    // Audio thread
    void push(int ch, float x) { input[ch][(size_t) (inputStart + offset)] = x; }
    /** Moves on by one sample, after both channels have been pushed. */
    void advance();
    int  getOffset() const { return offset; }        // position in the current chunk
    bool isDue() const     { return chunk >= 2; }    // the tail of a sound starts two chunks after it
    /** False if the worker has not delivered the current chunk. */
    bool isReady() const;
    /** The current chunk of output for a room, or nullptr if it was not computed for that room. */
    const float* find(const convolver::Room*, int ch) const;

private:
    static constexpr int kRing = 8;   // chunks

    void run() override;
    void computePending();
    void compute(int64_t inputChunk);
    void transformInput(int64_t inputChunk);
    void render(const convolver::Room*, int64_t inputChunk, std::vector<float>* outputs, int outputStart);

    convolver::RoomSlots& rooms;
    std::atomic<bool>     synchronous {false};
    int                   pollMs {10};

    // Audio thread
    int     offset {0}, inputStart {0};
    int64_t chunk {0};

    // Shared
    std::vector<float>   input[convolver::kChannels];
    std::atomic<int64_t> chunksIn {0};                 // input chunks completed
    std::vector<float>   output[convolver::kChannels], nextOutput[convolver::kChannels];
    struct Slot
    {
        std::atomic<uint64_t> room {0}, nextRoom {0};  // the rooms it was computed for
        std::atomic<int64_t>  chunk {-1};              // written last: the slot is complete
    };
    Slot slots[kRing];

    // Whoever holds computeLock: the worker, or the caller in synchronous mode
    juce::SpinLock     computeLock;
    juce::dsp::FFT     fft { 13 };
    int64_t            chunksDone {0};
    int                spectraRing {1};
    std::vector<float> work;
    std::vector<float> spectra[convolver::kChannels];
};
