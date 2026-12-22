#pragma once

#include <JuceHeader.h>
#include <vector>

/**
 * A real-time Transient Suppressor (Spectral Gate) that sits BEFORE the Neural IR engine.
 * Adaptiverb Style: Dulls out percussive attacks (drums, sibilance) and only allows 
 * sustained harmonic tones (chords, vocals) to enter the convolver, creating a 
 * pad-like synth drone out of any audio source.
 * 
 * Lock-free, fast-attack/slow-release envelope follower inversion.
 */
class HarmonicGate
{
public:
    HarmonicGate() = default;

    void prepare(double sampleRate, int maxBlockSize, int numChannels);
    void process(juce::AudioBuffer<float>& buffer, float droneMix);

private:
    double currentSampleRate = 48000.0;
    float attackCoeff = 0.0f;
    float releaseCoeff = 0.0f;
    std::vector<float> envelopeLevels;
};
