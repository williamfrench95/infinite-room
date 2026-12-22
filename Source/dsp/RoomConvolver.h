#pragma once

#include "ConvolverRoom.h"
#include "PartitionedSection.h"
#include "TailConvolver.h"
#include <atomic>

/**
 * Zero-latency convolution with room changes as crossfades.
 *
 * The cost of every audio block is small and even. The start of the response is computed on the
 * audio thread in short partitions, the long tail on a worker (see ConvolverRoom.h). The input
 * history is shared by all rooms, so a new room applies at once to everything already played, and
 * changing rooms is a 150 ms equal-power fade between two outputs of the same input.
 *
 * juce::dsp::Convolution was the first choice. It computes a whole tail partition inside one
 * callback, and two or three engines at once while a room changes; at 64-sample blocks that
 * overran the deadline and crackled.
 *
 * If the worker misses its deadline the tail drops out for that chunk. The step at each edge is
 * smoothed over a few milliseconds so that it does not click.
 */
class RoomConvolver
{
public:
    /** Allocates for responses up to `maxLength` samples and drops all rooms. Not while processing. */
    void prepare(double sampleRate, int maxLength);
    /** Clears the audio history and keeps the rooms. Not while processing. */
    void reset();

    /** Fades to a new impulse response at the output sample rate. If one is already waiting it is
        replaced, so only the latest is played. Any thread but the audio thread. */
    void setRoom(const juce::AudioBuffer<float>& ir);
    /** Frees rooms that are no longer played. Call regularly, not on the audio thread. */
    void collectGarbage();

    /** For offline rendering: compute the tail on the calling thread. */
    void setSynchronous(bool shouldBeSynchronous) { tail.setSynchronous(shouldBeSynchronous); }

    /** Replaces the signal in place, for one or two channels. Audio thread. */
    void process(float* const* io, int numChannels, int numSamples);

    bool hasRoom() const { return roomPlaying.load(); }
    /** Counts the rooms that have become current. */
    int  getRoomsStarted() const { return roomsStarted.load(); }
    /** Counts the chunks that the worker delivered too late. */
    int  getTailUnderruns() const { return tailUnderruns.load(); }

    static constexpr double kFadeSeconds = 0.15;

private:
    void  takePendingRoom();
    void  updateTail();
    void  finishFade();
    void  processSample(float* const* io, int numChannels, int n);
    float directSound(const convolver::Room&, int ch) const;
    float declick(int ch, float tailSample);

    convolver::RoomSlots rooms;            // declared before the tail, whose thread uses it
    PartitionedSection   sections[convolver::kNumSections];
    TailConvolver        tail { rooms };
    std::atomic<int>     maxTailParts {0};

    // The last kDirect inputs, written twice so that they can always be read in one piece
    float history[convolver::kChannels][2 * convolver::kDirect] {};
    int   historyPos {0};

    const float* currentTail[convolver::kChannels] {};   // the chunk being played, or nullptr
    const float* nextTail[convolver::kChannels] {};
    bool  nextReady {false};                             // the next room can start to fade in
    bool  tailMissing {false}, tailJumps {false};
    float lastTail[convolver::kChannels] {}, declickOffset[convolver::kChannels] {};
    float declickDecay {0.0f};

    bool  fading {false};
    float fade {0.0f}, fadeStep {0.0f};

    std::atomic<bool> roomPlaying {false};
    std::atomic<int>  roomsStarted {0}, tailUnderruns {0};
};
