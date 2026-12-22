#pragma once

#include <JuceHeader.h>

/**
 * Replaces the diffuse tail of a generated impulse response with shaped noise.
 *
 * The network's direct sound and early reflections are kept. Its tail is not: it carries a comb
 * of faint tones (every 1.5 kHz) heard as grain, and each generated tail is a different noise
 * realisation, so moving between rooms flutters. Here the noise is the same every time and only
 * its envelopes change, so neighbouring rooms crossfade smoothly.
 *
 * The tail takes over at a mixing time set by the room volume (40 to 150 ms). In each octave
 * band its level is matched to the network's own level at that time, and it then decays at the
 * requested T60 scaled by a per-band ratio: longer lows, shorter highs. Left and right share a
 * coherence that falls with frequency. A second pass corrects the decay so that the broadband
 * T60 lands on the target.
 */
namespace ir
{
    /** Works in place on a stereo response at least half a second long. Returns the time in seconds
        at which the tail takes over, or 0 if the response was left alone. */
    float synthesiseTail(juce::AudioBuffer<float>&, double sampleRate, float t60, float damping, float roomVolume);
}
