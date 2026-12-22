#pragma once

#include <JuceHeader.h>
#include <atomic>
#include <thread>

/** Renders a file through a private processor instance on a background thread and writes a WAV. */
class Exporter
{
public:
    ~Exporter();

    /** Does nothing if an export is already running. `state` is the processor's saved state. */
    void start(const juce::File& input, const juce::File& output,
               const juce::MemoryBlock& state, const juce::File& model);
    void cancel() { cancelled.store(true); }

    bool  isRunning()   const { return running.load(); }
    float getProgress() const { return progress.load(); }

private:
    std::thread        thread;
    std::atomic<bool>  running {false}, cancelled {false};
    std::atomic<float> progress {0.0f};
};
