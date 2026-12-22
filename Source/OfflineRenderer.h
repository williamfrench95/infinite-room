#pragma once

#include <JuceHeader.h>
#include <atomic>

/**
 * OfflineRenderer — renders audio through a private InfiniteRoomProcessor instance,
 * block by block, exactly as a host would. Used by the plugin's WAV export and by
 * the InfiniteRoomRender command-line tool, so "export" and "real time" are the
 * same code path by construction.
 *
 * Sequence: construct processor → setModelFile (optional) → setStateInformation
 * (optional) → prepareToPlay → push silent blocks until isNeuralIRActive() (or the
 * fallback, if allowed) → settle → push the dry audio → push tailSeconds of silence →
 * collect everything the processor produced.
 */
class OfflineRenderer
{
public:
    struct Options
    {
        double sampleRate     {48000.0};
        int    blockSize      {512};
        double tailSeconds    {2.5};     // silence appended so the full reverb tail is captured
        double settleSeconds  {0.25};    // silent blocks after the neural IR becomes active (lets crossfades finish)
        double maxWaitSeconds {60.0};    // give up if the model or IR never becomes ready
        bool   requireNeuralIR {true};   // fail rather than render through the fallback reverb
        juce::File        modelFile;         // optional override; empty = the processor's own lookup
        juce::MemoryBlock processorState;    // optional APVTS state from getStateInformation(); empty = defaults
    };

    struct Result
    {
        bool ok {false};
        juce::String error;
        juce::AudioBuffer<float> audio;     // stereo at options.sampleRate, length = dry + tail
        double sampleRate {0.0};
        int    irGeneration {0};            // processor's IR generation counter at render time
        float  measuredT60 {0.0f};          // processor's Schroeder estimate of the IR it used
        float  targetT60 {0.0f};            // the decay the room was asked for (getCurrentRoom().t60)
        int    reportedLatency {0};
        juce::String executionProvider;     // "DirectML", "CUDA" or "CPU"
        juce::String modelFile;             // full path of the ONNX model the processor used
        double secondsWaitedForIR {0.0};
    };

    /** Render an in-memory dry buffer. `progress` (0..1) and `cancel` are optional and may be polled from another thread. */
    static Result render(const juce::AudioBuffer<float>& dry,
                         const Options& options,
                         std::atomic<float>* progress = nullptr,
                         std::atomic<bool>*  cancel   = nullptr);

    /** Read any JUCE-supported audio file, resample it to options.sampleRate if needed, and render it. */
    static Result renderFile(const juce::File& input,
                             const Options& options,
                             std::atomic<float>* progress = nullptr,
                             std::atomic<bool>*  cancel   = nullptr);

    /** Write a buffer as WAV (16/24/32-bit PCM or 32-bit float when bitDepth == 0). */
    static bool writeWav(const juce::File& out,
                         const juce::AudioBuffer<float>& audio,
                         double sampleRate,
                         int bitDepth = 24);
};
