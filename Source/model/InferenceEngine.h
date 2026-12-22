#pragma once

#include <JuceHeader.h>
#include <onnxruntime_cxx_api.h>
#include <array>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>

/**
 * Runs the network on its own thread. A new request replaces one that has not started yet, so
 * dragging a control never builds up a queue.
 *
 * Uses the GPU where there is one (DirectML, then CUDA on Windows; CoreML on macOS), else the CPU.
 */
class InferenceEngine
{
public:
    using Features = std::array<float, 16>;
    /** Receives the impulse response on the inference thread. Empty if inference failed. */
    using Callback = std::function<void(juce::AudioBuffer<float>)>;

    ~InferenceEngine();

    /** Creates the session, runs it once to compile the graph, and starts the thread. Call once. */
    bool load(const juce::File& modelFile);
    void generate(const Features&, Callback);

    bool isLoaded() const { return loaded.load(std::memory_order_acquire); }
    bool isBusy()   const { return busy.load(); }
    float getLastRunMs() const { return lastRunMs.load(); }
    /** "DirectML", "CUDA", "CoreML" or "CPU". Valid once loaded. */
    juce::String getProviderName() const { return providerName; }
    /** Why load() failed. Read it on the thread that called load(). */
    juce::String getError() const { return error; }

private:
    struct Request { Features features; Callback callback; };

    bool createSession(const juce::File& modelFile, bool allowGpu);
    void run();
    juce::AudioBuffer<float> infer(const Features&);

    std::unique_ptr<Ort::Env>     env;
    std::unique_ptr<Ort::Session> session;
    std::string        inputName, outputName;
    juce::String       providerName { "CPU" }, error;
    std::atomic<bool>  loaded {false}, busy {false};
    std::atomic<float> lastRunMs {0.0f};

    std::thread             thread;
    std::mutex              mutex;                // guards pending and stopping
    std::condition_variable wake;
    std::optional<Request>  pending;
    bool                    stopping {false};
};
