#pragma once

#include "ConvolverRoom.h"

/**
 * One uniformly partitioned section of the response, by overlap-save on the audio thread.
 *
 * The input spectra are kept in a ring that all rooms share, so a new room applies to everything
 * already played. Outputs are computed for two rooms while one fades into the other.
 */
class PartitionedSection
{
public:
    void prepare(int sectionIndex);
    void reset();

    /** Computes the next chunk of output if the last one is used up. `next` may be null. */
    void update(const convolver::Room* current, const convolver::Room* next);
    float getCurrent(int ch) const { return output[ch][(size_t) readPos]; }
    float getNext(int ch) const    { return nextOutput[ch][(size_t) readPos]; }

    void push(int ch, float x) { frame[ch][(size_t) (partition + fill)] = x; }
    /** Moves on by one sample, after both channels have been pushed. */
    void advance();
    /** The next room has become the current one. */
    void swapOutputs();

private:
    void compute(const convolver::Room*, std::vector<float>* outputs);

    int index {0}, partition {0}, stride {0};
    int shift {0};          // chunk j of the output starts from the spectrum of input chunk j - shift
    int ringSize {0}, newest {0}, fill {0}, readPos {0};
    std::unique_ptr<juce::dsp::FFT> fft;
    std::vector<float> work;
    std::vector<float> frame[convolver::kChannels];     // previous chunk, then the one being filled
    std::vector<float> spectra[convolver::kChannels];   // of the last `ringSize` frames
    std::vector<float> output[convolver::kChannels], nextOutput[convolver::kChannels];
};
