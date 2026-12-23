#pragma once

#include <JuceHeader.h>

/**
 * Turns the network's raw output into the impulse response the convolver plays:
 *
 *  1. Notches at multiples of fs/16, where the generator's upsampling layers leave tones that
 *     decay far more slowly than the room.
 *  2. Damping. The network cannot absorb highs and lows differently, because its training rooms had
 *     one absorption value for all bands. So the control is a filter: highs die up to twice as fast.
 *  3. Decay. The network's late tail is a floor that falls too slowly. Where the envelope sits
 *     above the requested decay it is pulled down to it.
 *  4. The waveform is replaced by noise with the same levels over time (see Resynthesis.h).
 *  5. A short fade at the end, where the response stops at 2.5 s.
 *  6. Unit energy per channel, so every room has the same loudness for noise-like input.
 *
 * The direct sound stays where the network put it, which is roughly the distance from source to mic.
 */
namespace ir
{
    struct ConditionerSettings
    {
        float damping    {0.0f};     // 0 to 1
        float t60        {2.0f};     // seconds
        float roomVolume {300.0f};   // cubic metres; sets where the requested decay takes over
    };

    struct ConditionedInfo
    {
        int   onsetSample      {0};
        float t60              {0.0f};   // measured on the result
        float tailStartSeconds {0.0f};
    };

    /** Works in place. `sampleRate` is the rate of the response, the network's 48 kHz. */
    ConditionedInfo condition(juce::AudioBuffer<float>&, double sampleRate, const ConditionerSettings&);
}
