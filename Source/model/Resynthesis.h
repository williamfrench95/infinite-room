#pragma once

#include <JuceHeader.h>

/**
 * Rebuilds a generated impulse response from noise, keeping what the network got right.
 *
 * The network is good at how loud each part of the spectrum is over time. Its waveform is not
 * usable: its upsampling layers repeat themselves every 16 or 21.3 ms in most rooms, which
 * sounds metallic, and leave faint tones every 1.5 kHz, which sound like grain.
 *
 * So the network sets the levels and noise supplies the waveform. Up to a mixing time given by the
 * room volume (40 to 150 ms), the noise follows the network's level in each octave band and channel.
 * After that it decays at the requested T60, scaled by a ratio per band: longer lows, shorter
 * highs. Left and right have less in common the higher the band. A second pass corrects the decay so
 * that the T60 of the whole response lands on the target.
 *
 * The noise is the same every time, so neighbouring rooms are alike and crossfade smoothly.
 */
namespace ir
{
    /** Works in place on a stereo response at least half a second long. Returns the time in seconds
        at which the requested decay takes over, or 0 if the response was left alone. */
    float resynthesise(juce::AudioBuffer<float>&, double sampleRate, float t60, float damping, float roomVolume);
}
