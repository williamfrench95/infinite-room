#pragma once

#include <JuceHeader.h>
#include <onnxruntime_cxx_api.h>
#include <atomic>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <optional>
#include <functional>
#include <array>

/**
 * ONNX Runtime inference engine for neural IR generation.
 *
 * Runs on a dedicated background thread.
 * When parameters change, generateIR() enqueues a request.
 * The worker thread processes it and calls the callback with the result.
 *
 * GPU execution providers are tried in order: DirectML → CUDA (Windows), CoreML (macOS),
 * then the CPU fallback.
 * A warmup inference runs on load to pre-compile GPU kernels.
 *
 * The audio thread is never blocked.
 */
class ONNXEngine
{
public:
    enum class ExecutionProvider { DirectML, CUDA, CoreML, CPU };

    ONNXEngine();
    ~ONNXEngine();

    /** Load model from file. Must be called before generateIR(). */
    bool loadModel(const juce::File& modelFile);

    /** Load model from in-memory data (e.g., embedded binary resource). */
    bool loadModelFromMemory(const void* data, size_t size);

    /**
     * Enqueue IR generation from 16-dimensional feature vector.
     * Callback is invoked on the worker thread when generation completes.
     * If called again before previous finishes, the old request is replaced.
     *
     * Feature layout:
     *   [room_w, room_l, room_h, t60, abs×6, src_x, src_y, src_z, mic_x, mic_y, mic_z]
     */
    void generateIR(const std::array<float, 16>& features,
                    std::function<void(juce::AudioBuffer<float>)> callback);

    bool isLoaded() const noexcept { return session != nullptr; }
    bool isBusy()   const noexcept { return isInferenceRunning.load(); }

    ExecutionProvider getActiveEP() const noexcept { return activeEP; }
    float getLastInferenceTimeMs() const noexcept { return lastInferenceTimeMs.load(); }
    juce::String getLastLoadError()  const { return lastLoadError; }

    /**
     * Loads the ONNX Runtime library that ships next to this binary and binds the C API to it.
     * Idempotent and thread-safe; called by loadModel(). Returns false (with getRuntimeError())
     * if no usable runtime was found.
     *
     * Why this exists: Windows 11 ships its own onnxruntime.dll in System32 (an older API
     * version, no DirectML provider). A plugin DLL loaded into a host resolves implicit imports
     * through the host's search order, which reaches System32 before the plugin's own folder,
     * so an import-library link binds to the wrong runtime and the first API call dereferences
     * null. Loading by absolute path with LOAD_WITH_ALTERED_SEARCH_PATH sidesteps that: two
     * modules with the same base name may coexist when their full paths differ.
     *
     * macOS and Linux use the same scheme with dlopen (RTLD_NOW | RTLD_LOCAL): the library is
     * looked for next to the binary, then in <binary dir>/../Resources (a macOS bundle's
     * Contents/Resources), so the plugin never depends on an rpath or a system-wide copy.
     */
    static bool ensureRuntimeLoaded();
    /** "ONNX Runtime <version> (<path>)" once loaded, empty before. */
    static juce::String getRuntimeInfo();
    /** Why ensureRuntimeLoaded() failed, empty if it succeeded. */
    static juce::String getRuntimeError();

private:
    struct InferenceRequest
    {
        std::array<float, 16>                           features {};
        std::function<void(juce::AudioBuffer<float>)>   callback;
    };

    std::unique_ptr<Ort::Env>            env;
    std::unique_ptr<Ort::Session>        session;

    // Cached node names
    std::vector<Ort::AllocatedStringPtr> allocatedInputNames;
    std::vector<Ort::AllocatedStringPtr> allocatedOutputNames;
    std::vector<const char*>             inputNames;
    std::vector<const char*>             outputNames;

    ExecutionProvider activeEP { ExecutionProvider::CPU };

    // Worker thread
    std::unique_ptr<std::thread>         inferenceThread;
    juce::String                         lastLoadError;
    std::mutex                           queueMutex;
    std::condition_variable              queueCV;
    std::optional<InferenceRequest>      pendingRequest;
    std::atomic<bool>                    shouldCancel {false};
    std::atomic<bool>                    isInferenceRunning {false};
    std::atomic<float>                   lastInferenceTimeMs {0.0f};

    bool initEnv();
    void configureExecutionProviders(Ort::SessionOptions& opts);
    void doWarmupInference();
    void startWorker();
    juce::AudioBuffer<float> runInference(const std::array<float, 16>& features);

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(ONNXEngine)
};
