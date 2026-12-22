/**
 * ONNXEngine.cpp — ONNX Runtime inference for neural IR generation.
 *
 * Runs on a background thread. Parameter changes trigger async inference.
 * GPU execution providers: DirectML → CUDA (Windows), CoreML (macOS), CPU fallback.
 *
 * The runtime is not linked at all: on every platform the library that ships with this binary
 * is loaded by absolute path (LoadLibraryExW / dlopen) and the C API is bound to it
 * (ORT_API_MANUAL_INIT), see ensureRuntimeLoaded(). GPU EP entry points are resolved from that
 * same module (GetProcAddress / dlsym), so the code compiles with CPU-only ORT and activates the
 * GPU when available.
 *
 * The audio thread is never blocked.
 */

#include "ONNXEngine.h"
#include <chrono>
#include <cstdint>
#include <cstring>
#include <mutex>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

//==============================================================================
// Runtime-resolved GPU EP function pointers

using FnOrtSessionOptionsAppendExecutionProvider_DML = OrtStatus*(*)(OrtSessionOptions*, int);
using FnOrtSessionOptionsAppendExecutionProvider_CUDA = OrtStatus*(*)(OrtSessionOptions*, int);
using FnOrtSessionOptionsAppendExecutionProvider_CoreML = OrtStatus*(*)(OrtSessionOptions*, uint32_t);

//==============================================================================
// Runtime library loading

namespace
{
    struct RuntimeState
    {
        bool         ok {false};
        void*        module {nullptr};   // HMODULE on Windows, dlopen handle elsewhere
        juce::String info, error;
    };

    RuntimeState& runtimeState() { static RuntimeState s; return s; }
    std::once_flag runtimeOnce;

    // Library file names, most specific first. The release archives ship the versioned file; the
    // unversioned name is a symlink (or a plain copy where the archive was unpacked without links).
#ifdef _WIN32
    const char* const kRuntimeNames[] = { "onnxruntime.dll" };
#elif defined(__APPLE__)
    const char* const kRuntimeNames[] = { "libonnxruntime.1.18.1.dylib", "libonnxruntime.dylib" };
#else
    const char* const kRuntimeNames[] = { "libonnxruntime.so.1.18.1", "libonnxruntime.so" };
#endif

    /** Opens a library by absolute path; on failure returns nullptr and sets `error`. */
    void* openLibrary(const juce::String& path, juce::String& error)
    {
#ifdef _WIN32
        HMODULE h = LoadLibraryExW(path.toWideCharPointer(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (h == nullptr)
            error = "LoadLibrary failed (error " + juce::String((int) GetLastError()) + "): " + path;
        return h;
#else
        void* h = dlopen(path.toRawUTF8(), RTLD_NOW | RTLD_LOCAL);
        if (h == nullptr)
        {
            const char* why = dlerror();
            error = "dlopen failed (" + juce::String(why != nullptr ? why : "unknown error") + "): " + path;
        }
        return h;
#endif
    }

    void closeLibrary(void* h)
    {
#ifdef _WIN32
        FreeLibrary(static_cast<HMODULE>(h));
#else
        dlclose(h);
#endif
    }

    template <typename Fn>
    Fn findSymbol(void* h, const char* name)
    {
#ifdef _WIN32
        return reinterpret_cast<Fn>(GetProcAddress(static_cast<HMODULE>(h), name));
#else
        return reinterpret_cast<Fn>(dlsym(h, name));
#endif
    }

    void loadRuntimeOnce()
    {
        auto& s = runtimeState();
        // currentExecutableFile is this plugin's binary when hosted, the exe for standalone/tools.
        const auto dir = juce::File::getSpecialLocation(juce::File::currentExecutableFile).getParentDirectory();
        const juce::File dirs[] = {
            dir,                               // next to the binary (Windows VST3, standalone, tools)
            dir.getSiblingFile("Resources")    // bundle Contents/Resources (macOS bundles, VST3)
        };
        for (const auto& d : dirs)
        {
            for (const char* name : kRuntimeNames)
            {
                const auto f = d.getChildFile(name);
                if (! f.existsAsFile()) continue;
                const auto path = f.getFullPathName();
                void* h = openLibrary(path, s.error);
                if (h == nullptr)
                    continue;
                using FnGetApiBase = const OrtApiBase* (ORT_API_CALL*)();
                auto getBase = findSymbol<FnGetApiBase>(h, "OrtGetApiBase");
                const OrtApiBase* base = getBase != nullptr ? getBase() : nullptr;
                const OrtApi*     api  = base != nullptr ? base->GetApi(ORT_API_VERSION) : nullptr;
                if (api == nullptr)
                {
                    s.error = "ONNX Runtime at " + path + (base != nullptr ? " (" + juce::String(base->GetVersionString()) + ")" : juce::String())
                            + " does not provide API version " + juce::String((int) ORT_API_VERSION);
                    closeLibrary(h);
                    continue;
                }
                Ort::InitApi(api);
                s.module = h;
                s.ok     = true;
                s.error  = {};
                s.info   = "ONNX Runtime " + juce::String(base->GetVersionString()) + " (" + path + ")";
                juce::Logger::writeToLog("ONNXEngine: " + s.info);
                return;
            }
        }
        if (s.error.isEmpty())
            s.error = juce::StringArray(kRuntimeNames, (int) std::size(kRuntimeNames)).joinIntoString(" / ")
                    + " not found next to " + dir.getFullPathName();
        juce::Logger::writeToLog("ONNXEngine: " + s.error);
    }
}

bool ONNXEngine::ensureRuntimeLoaded()
{
    std::call_once(runtimeOnce, loadRuntimeOnce);
    return runtimeState().ok;
}

juce::String ONNXEngine::getRuntimeInfo()  { return runtimeState().info; }
juce::String ONNXEngine::getRuntimeError() { return runtimeState().error; }

//==============================================================================
ONNXEngine::ONNXEngine()
{
}

bool ONNXEngine::initEnv()
{
    if (env) return true;
    if (! ensureRuntimeLoaded())
    {
        lastLoadError = getRuntimeError();
        return false;
    }
    try
    {
        env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "InfiniteRoom");
        return true;
    }
    catch (const Ort::Exception& e)
    {
        DBG("ONNXEngine: ORT init failed: " + juce::String(e.what()));
        return false;
    }
    catch (...)
    {
        DBG("ONNXEngine: unknown exception during ORT init");
        return false;
    }
}

ONNXEngine::~ONNXEngine()
{
    shouldCancel.store(true);
    {
        std::lock_guard<std::mutex> lk(queueMutex);
        pendingRequest.reset();
    }
    queueCV.notify_all();

    if (inferenceThread && inferenceThread->joinable())
        inferenceThread->join();

    session.reset();
}

//==============================================================================
void ONNXEngine::configureExecutionProviders(Ort::SessionOptions& opts)
{
    activeEP = ExecutionProvider::CPU;

#ifdef _WIN32
    // Only ever the module ensureRuntimeLoaded() bound the API to: a GetModuleHandle by name
    // could return the System32 copy when both are loaded in a host.
    HMODULE ortModule = static_cast<HMODULE>(runtimeState().module);

    if (ortModule)
    {
        // Try DirectML first (works on any GPU, no CUDA/cuDNN needed)
        auto fnDML = reinterpret_cast<FnOrtSessionOptionsAppendExecutionProvider_DML>(
            GetProcAddress(ortModule, "OrtSessionOptionsAppendExecutionProvider_DML"));

        if (fnDML)
        {
            try
            {
                OrtStatus* status = fnDML((OrtSessionOptions*)opts, /*device_id=*/0);
                if (status == nullptr)
                {
                    activeEP = ExecutionProvider::DirectML;
                    juce::Logger::writeToLog("ONNXEngine: using DirectML EP");
                    return;
                }
                juce::Logger::writeToLog("ONNXEngine: DirectML EP failed: " + juce::String(Ort::GetApi().GetErrorMessage(status)) + ", trying CUDA");
                Ort::GetApi().ReleaseStatus(status);
            }
            catch (...)
            {
                juce::Logger::writeToLog("ONNXEngine: DirectML EP exception, trying CUDA");
            }
        }
        else
        {
            juce::Logger::writeToLog("ONNXEngine: DirectML EP not available, trying CUDA");
        }

        // Try CUDA (needs CUDA + cuDNN installed)
        auto fnCUDA = reinterpret_cast<FnOrtSessionOptionsAppendExecutionProvider_CUDA>(
            GetProcAddress(ortModule, "OrtSessionOptionsAppendExecutionProvider_CUDA"));

        if (fnCUDA)
        {
            try
            {
                OrtStatus* status = fnCUDA((OrtSessionOptions*)opts, /*device_id=*/0);
                if (status == nullptr)
                {
                    activeEP = ExecutionProvider::CUDA;
                    juce::Logger::writeToLog("ONNXEngine: using CUDA EP");
                    return;
                }
                juce::Logger::writeToLog("ONNXEngine: CUDA EP failed: " + juce::String(Ort::GetApi().GetErrorMessage(status)) + ", falling back to CPU");
                Ort::GetApi().ReleaseStatus(status);
            }
            catch (...)
            {
                juce::Logger::writeToLog("ONNXEngine: CUDA EP exception, falling back to CPU");
            }
        }
        else
        {
            juce::Logger::writeToLog("ONNXEngine: CUDA EP not available, falling back to CPU");
        }
    }
    else
    {
        juce::Logger::writeToLog("ONNXEngine: runtime module not loaded, using CPU EP");
    }
#elif defined(__APPLE__)
    // CoreML ships inside the macOS universal2 runtime. Resolved from the module the API was
    // bound to, like the Windows providers, so a runtime built without it just falls to CPU.
    if (void* ortModule = runtimeState().module)
    {
        auto fnCoreML = findSymbol<FnOrtSessionOptionsAppendExecutionProvider_CoreML>(
            ortModule, "OrtSessionOptionsAppendExecutionProvider_CoreML");

        if (fnCoreML)
        {
            try
            {
                OrtStatus* status = fnCoreML((OrtSessionOptions*)opts, /*coreml_flags=*/0u);
                if (status == nullptr)
                {
                    activeEP = ExecutionProvider::CoreML;
                    juce::Logger::writeToLog("ONNXEngine: using CoreML EP");
                    return;
                }
                juce::Logger::writeToLog("ONNXEngine: CoreML EP failed: " + juce::String(Ort::GetApi().GetErrorMessage(status)) + ", falling back to CPU");
                Ort::GetApi().ReleaseStatus(status);
            }
            catch (...)
            {
                juce::Logger::writeToLog("ONNXEngine: CoreML EP exception, falling back to CPU");
            }
        }
        else
        {
            juce::Logger::writeToLog("ONNXEngine: CoreML EP not available, falling back to CPU");
        }
    }
    else
    {
        juce::Logger::writeToLog("ONNXEngine: runtime module not loaded, using CPU EP");
    }
#else
    juce::Logger::writeToLog("ONNXEngine: no GPU EP wired up on this platform, using CPU");
#endif

    juce::Logger::writeToLog("ONNXEngine: using CPU EP (no GPU available)");
}

//==============================================================================
void ONNXEngine::doWarmupInference()
{
    if (!session) return;

    try
    {
        std::array<float, 16> zeros{};
        auto result = runInference(zeros);
        juce::Logger::writeToLog("ONNXEngine: warmup done (" + juce::String(result.getNumSamples()) + " samples)");
    }
    catch (const std::exception& e)
    {
        juce::Logger::writeToLog("ONNXEngine: warmup failed: " + juce::String(e.what()));
    }
}

//==============================================================================
bool ONNXEngine::loadModel(const juce::File& modelFile)
{
    if (!initEnv()) { DBG("ONNXEngine: ORT failed to initialise"); return false; }
    if (!modelFile.existsAsFile())
    {
        DBG("ONNXEngine: model file not found: " + modelFile.getFullPathName());
        return false;
    }

    auto makeOptions = []
    {
        Ort::SessionOptions o;
        o.SetIntraOpNumThreads(2);
        o.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);
        return o;
    };

    auto createSession = [this, &modelFile](Ort::SessionOptions& o) -> bool
    {
        try
        {
#ifdef _WIN32
            session = std::make_unique<Ort::Session>(
                *env,
                modelFile.getFullPathName().toWideCharPointer(),
                o
            );
#else
            session = std::make_unique<Ort::Session>(
                *env,
                modelFile.getFullPathName().toStdString().c_str(),
                o
            );
#endif
            return true;
        }
        catch (const Ort::Exception& e)
        {
            lastLoadError = "ORT session error: " + juce::String(e.what());
        }
        catch (const std::exception& e)
        {
            lastLoadError = "std exception: " + juce::String(e.what());
        }
        catch (...)
        {
            lastLoadError = "Unknown exception during session creation";
        }
        DBG("ONNXEngine: " + lastLoadError);
        return false;
    };

    Ort::SessionOptions opts = makeOptions();
    configureExecutionProviders(opts);

    if (! createSession(opts))
    {
        if (activeEP == ExecutionProvider::CPU)
            return false;
        // A GPU provider can accept the options and still fail to compile this graph (CoreML in
        // particular rejects some shapes); the CPU provider always runs it.
        juce::Logger::writeToLog("ONNXEngine: session creation failed on the GPU EP (" + lastLoadError + "), retrying on CPU");
        activeEP = ExecutionProvider::CPU;
        Ort::SessionOptions cpuOpts = makeOptions();
        if (! createSession(cpuOpts))
            return false;
    }

    Ort::AllocatorWithDefaultOptions alloc;
    inputNames.clear();
    outputNames.clear();
    allocatedInputNames.clear();
    allocatedOutputNames.clear();

    const size_t numInputs = session->GetInputCount();
    for (size_t i = 0; i < numInputs; ++i)
    {
        allocatedInputNames.push_back(session->GetInputNameAllocated(i, alloc));
        inputNames.push_back(allocatedInputNames.back().get());
    }

    const size_t numOutputs = session->GetOutputCount();
    for (size_t i = 0; i < numOutputs; ++i)
    {
        allocatedOutputNames.push_back(session->GetOutputNameAllocated(i, alloc));
        outputNames.push_back(allocatedOutputNames.back().get());
    }

    const char* epName = (activeEP == ExecutionProvider::DirectML) ? "DML" : (activeEP == ExecutionProvider::CUDA) ? "CUDA" : (activeEP == ExecutionProvider::CoreML) ? "CoreML" : "CPU";
    juce::Logger::writeToLog("ONNXEngine: model loaded. Inputs=" + juce::String((int)numInputs)
        + " Outputs=" + juce::String((int)numOutputs)
        + " EP=" + juce::String(epName));

    doWarmupInference();
    startWorker();
    return true;
}

//==============================================================================
bool ONNXEngine::loadModelFromMemory(const void* data, size_t size)
{
    if (!initEnv()) { DBG("ONNXEngine: ORT failed to initialise"); return false; }

    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(2);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);

    configureExecutionProviders(opts);

    try
    {
        session = std::make_unique<Ort::Session>(*env, data, size, opts);
    }
    catch (const Ort::Exception& e)
    {
        DBG("ONNXEngine: failed to load model from memory: " + juce::String(e.what()));
        return false;
    }

    Ort::AllocatorWithDefaultOptions alloc;
    inputNames.clear();
    outputNames.clear();
    allocatedInputNames.clear();
    allocatedOutputNames.clear();

    for (size_t i = 0; i < session->GetInputCount(); ++i)
    {
        allocatedInputNames.push_back(session->GetInputNameAllocated(i, alloc));
        inputNames.push_back(allocatedInputNames.back().get());
    }
    for (size_t i = 0; i < session->GetOutputCount(); ++i)
    {
        allocatedOutputNames.push_back(session->GetOutputNameAllocated(i, alloc));
        outputNames.push_back(allocatedOutputNames.back().get());
    }

    const char* epName = (activeEP == ExecutionProvider::DirectML) ? "DML" : (activeEP == ExecutionProvider::CUDA) ? "CUDA" : (activeEP == ExecutionProvider::CoreML) ? "CoreML" : "CPU";
    juce::Logger::writeToLog("ONNXEngine: model loaded from memory. EP=" + juce::String(epName));

    doWarmupInference();
    startWorker();
    return true;
}

//==============================================================================
void ONNXEngine::generateIR(const std::array<float, 16>& features,
                             std::function<void(juce::AudioBuffer<float>)> callback)
{
    if (!session) return;

    InferenceRequest req;
    req.features = features;
    req.callback = std::move(callback);

    {
        std::lock_guard<std::mutex> lk(queueMutex);
        pendingRequest = std::move(req);
    }
    queueCV.notify_one();
}

//==============================================================================
void ONNXEngine::startWorker()
{
    shouldCancel.store(false);
    inferenceThread = std::make_unique<std::thread>([this]
    {
        while (true)
        {
            std::unique_lock<std::mutex> lk(queueMutex);
            queueCV.wait(lk, [this]
            {
                return pendingRequest.has_value() || shouldCancel.load();
            });

            if (shouldCancel.load()) break;

            auto req = std::move(*pendingRequest);
            pendingRequest.reset();
            lk.unlock();

            isInferenceRunning.store(true);
            auto t0 = std::chrono::high_resolution_clock::now();

            try
            {
                auto result = runInference(req.features);
                auto t1 = std::chrono::high_resolution_clock::now();
                lastInferenceTimeMs.store(
                    std::chrono::duration<float, std::milli>(t1 - t0).count());

                if (req.callback)
                    req.callback(std::move(result));
            }
            catch (const std::exception& e)
            {
                juce::Logger::writeToLog("ONNXEngine: inference error: " + juce::String(e.what()));
                if (req.callback)
                    req.callback(juce::AudioBuffer<float>());   // empty buffer = failure; lets callers clear their state
            }
            catch (...)
            {
                juce::Logger::writeToLog("ONNXEngine: inference error (unknown exception)");
                if (req.callback)
                    req.callback(juce::AudioBuffer<float>());
            }

            isInferenceRunning.store(false);
        }
    });
}

//==============================================================================
juce::AudioBuffer<float> ONNXEngine::runInference(const std::array<float, 16>& features)
{
    constexpr int64_t kBatch = 1;
    constexpr int64_t kFeats = 16;
    std::array<int64_t, 2> inputShape = {kBatch, kFeats};

    auto memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    Ort::Value inputTensor = Ort::Value::CreateTensor<float>(
        memInfo,
        const_cast<float*>(features.data()),
        features.size(),
        inputShape.data(),
        inputShape.size()
    );

    const char* inputNamePtr  = inputNames[0];
    const char* outputNamePtr = outputNames[0];

    auto outputs = session->Run(
        Ort::RunOptions{nullptr},
        &inputNamePtr, &inputTensor, 1,
        &outputNamePtr, 1
    );

    auto& outTensor = outputs[0];
    const float* outData = outTensor.GetTensorMutableData<float>();
    auto shape = outTensor.GetTensorTypeAndShapeInfo().GetShape();

    int numChannels = 2;
    int numSamples  = 120000;

    if (shape.size() >= 3)
    {
        numChannels = static_cast<int>(shape[1]);
        numSamples  = static_cast<int>(shape[2]);
    }
    else if (shape.size() == 2)
    {
        numChannels = static_cast<int>(shape[0]);
        numSamples  = static_cast<int>(shape[1]);
    }

    juce::AudioBuffer<float> result(numChannels, numSamples);
    for (int ch = 0; ch < numChannels; ++ch)
        result.copyFrom(ch, 0, outData + ch * numSamples, numSamples);

    return result;
}
