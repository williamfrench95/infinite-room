#pragma once

#include <JuceHeader.h>
#include <algorithm>
#include <array>
#include <cmath>

/**
 * Raises the pitch by an octave, for chords as well as single notes, with no added latency.
 *
 * The signal is split into narrow overlapping bands of complex samples z. In each, z * z / |z| has
 * the same level and twice the phase, which is the octave. There are no grains, so there is nothing
 * to splice: a delay line read at double speed puts most notes off pitch, because its heads jump
 * by a fixed time that is not a whole number of cycles.
 *
 * Neighbouring bands see a tone about a quarter cycle apart. Doubled, that would be half a cycle and
 * they would cancel, so every second band is inverted.
 */
class OctaveUp
{
public:
    void prepare(double sampleRate)
    {
        for (int b = 0; b < kBands; ++b)
        {
            const double centre = bandCentre(b);
            const double width  = 2.0 * (bandCentre(b + 1) - centre);
            const double radius = std::exp(-juce::MathConstants<double>::pi * width / sampleRate);
            const double angle  = juce::MathConstants<double>::twoPi * centre / sampleRate;
            const auto   i      = (size_t) b;
            poleRe[i] = (float) (radius * std::cos(angle));
            poleIm[i] = (float) (radius * std::sin(angle));
            gain[i]   = (float) (1.0 - radius);
            sign[i]   = b % 2 == 0 ? 1.0f : -1.0f;
        }
        reset();
    }

    void reset()
    {
        for (auto* state : { &firstRe, &firstIm, &secondRe, &secondIm }) state->fill(0.0f);
    }

    float process(float x)
    {
        // Two complex one-pole filters in series per band.
        for (size_t b = 0; b < kBands; ++b)
        {
            const float re1 = gain[b] * x   + poleRe[b] * firstRe[b]  - poleIm[b] * firstIm[b];
            const float im1 =                 poleRe[b] * firstIm[b]  + poleIm[b] * firstRe[b];
            const float re2 = gain[b] * re1 + poleRe[b] * secondRe[b] - poleIm[b] * secondIm[b];
            const float im2 = gain[b] * im1 + poleRe[b] * secondIm[b] + poleIm[b] * secondRe[b];
            firstRe[b]  = re1;
            firstIm[b]  = im1;
            secondRe[b] = re2;
            secondIm[b] = im2;
            doubled[b]  = sign[b] * (re2 * re2 - im2 * im2) / std::sqrt(re2 * re2 + im2 * im2 + 1.0e-18f);
        }
        float sum[4] {};
        for (size_t b = 0; b < kBands; b += 4)
            for (size_t k = 0; k < 4; ++k) sum[k] += doubled[b + k];
        return sum[0] + sum[1] + sum[2] + sum[3];
    }

private:
    static constexpr int kBands = 128;
    using Values = std::array<float, kBands>;

    /** 35 Hz to 4.5 kHz, spaced more widely the higher they are, as in the ear. */
    static double bandCentre(int b) { return 480.0 * std::pow(2.0, 0.027 * (b - 2)) - 427.0; }

    alignas(32) Values poleRe {}, poleIm {}, gain {}, sign {};
    alignas(32) Values firstRe {}, firstIm {}, secondRe {}, secondIm {}, doubled {};
};
