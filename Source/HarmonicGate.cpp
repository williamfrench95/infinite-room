#include "HarmonicGate.h"
#include <cmath>

void HarmonicGate::prepare(double sampleRate, int maxBlockSize, int numChannels)
{
    currentSampleRate = sampleRate;
    
    // Attack/Release parameters for the transient detection
    float attackTimeMs = 1.0f;   // Very fast detection
    float releaseTimeMs = 150.0f; // Slow recovery to "smear" the transient out

    attackCoeff = std::exp(-1.0f / (attackTimeMs * 0.001f * currentSampleRate));
    releaseCoeff = std::exp(-1.0f / (releaseTimeMs * 0.001f * currentSampleRate));
    
    envelopeLevels.resize(numChannels, 0.0f);
}

void HarmonicGate::process(juce::AudioBuffer<float>& buffer, float droneMix)
{
    if (droneMix <= 0.0f)
        return; // No processing needed, let transients hit the room normally

    const int numChannels = buffer.getNumChannels();
    const int numSamples = buffer.getNumSamples();

    for (int channel = 0; channel < numChannels; ++channel)
    {
        float* channelData = buffer.getWritePointer(channel);
        float env = envelopeLevels[channel];

        for (int i = 0; i < numSamples; ++i)
        {
            float absInput = std::abs(channelData[i]);
            
            // Classic Envelope Follower
            if (absInput > env)
                env = attackCoeff * env + (1.0f - attackCoeff) * absInput;
            else
                env = releaseCoeff * env + (1.0f - releaseCoeff) * absInput;
            
            // If the envelope spiked (a drum hit), we create an inverse gain multiplier
            // Threshold defines what counts as a transient. 0.05 is a decent starting point.
            float threshold = 0.05f;
            float gainReduction = 1.0f;

            if (env > threshold)
            {
                // The louder the transient, the harder we crush the gain (compressor curve)
                float ratio = 4.0f; // 4:1 compression on transients
                float excess = env - threshold;
                float targetLevel = threshold + (excess / ratio);
                gainReduction = targetLevel / env;
            }

            // Apply transient suppression mixed with the user's "Drone/Focus" dial
            // If droneMix = 1.0, transients are fully ducked.
            // If droneMix = 0.5, transients are 50% ducked.
            float finalGain = 1.0f - (droneMix * (1.0f - gainReduction));
            
            channelData[i] *= finalGain;
        }
        
        envelopeLevels[channel] = env;
    }
}
