#include "InferenceEngine.h"
#include "OrtRuntime.h"

namespace
{
    struct GpuProvider { const char* name; const char* entryPoint; };

#ifdef __APPLE__
    using AppendProvider = OrtStatus* (ORT_API_CALL*)(OrtSessionOptions*, uint32_t flags);
    constexpr GpuProvider kGpuProviders[] = {
        { "CoreML", "OrtSessionOptionsAppendExecutionProvider_CoreML" } };
#else
    using AppendProvider = OrtStatus* (ORT_API_CALL*)(OrtSessionOptions*, int deviceId);
    constexpr GpuProvider kGpuProviders[] = {
        { "DirectML", "OrtSessionOptionsAppendExecutionProvider_DML" },
        { "CUDA",     "OrtSessionOptionsAppendExecutionProvider_CUDA" } };
#endif

    /** Adds the first GPU provider this runtime was built with and this machine supports.
        Returns its name, or nullptr. */
    const char* appendGpuProvider(Ort::SessionOptions& options)
    {
        for (const auto& provider : kGpuProviders)
        {
            const auto append = reinterpret_cast<AppendProvider>(ortruntime::findSymbol(provider.entryPoint));
            if (append == nullptr) continue;
            OrtStatus* status = append(options, 0);
            if (status == nullptr) return provider.name;
            juce::Logger::writeToLog(juce::String(provider.name) + " unavailable: " + Ort::GetApi().GetErrorMessage(status));
            Ort::GetApi().ReleaseStatus(status);
        }
        return nullptr;
    }
}

InferenceEngine::~InferenceEngine()
{
    {
        std::lock_guard<std::mutex> lock(mutex);
        stopping = true;
    }
    wake.notify_all();
    if (thread.joinable()) thread.join();
}

bool InferenceEngine::load(const juce::File& modelFile)
{
    jassert(! thread.joinable());

    if (! modelFile.existsAsFile())
    {
        error = "model file not found";
        return false;
    }
    if (! ortruntime::ensureLoaded())
    {
        error = ortruntime::getError();
        return false;
    }
    // A GPU provider can accept the options and still fail to compile this graph; the CPU always runs it.
    if (! createSession(modelFile, true) && ! createSession(modelFile, false))
        return false;

    juce::Logger::writeToLog("Model loaded on " + providerName);
    loaded.store(true, std::memory_order_release);
    thread = std::thread([this] { run(); });
    return true;
}

bool InferenceEngine::createSession(const juce::File& modelFile, bool allowGpu)
{
    try
    {
        if (env == nullptr) env = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "InfiniteRoom");

        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(2);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_BASIC);
        const char* gpu = allowGpu ? appendGpuProvider(options) : nullptr;
        providerName = gpu != nullptr ? gpu : "CPU";

       #ifdef _WIN32
        session = std::make_unique<Ort::Session>(*env, modelFile.getFullPathName().toWideCharPointer(), options);
       #else
        session = std::make_unique<Ort::Session>(*env, modelFile.getFullPathName().toRawUTF8(), options);
       #endif

        Ort::AllocatorWithDefaultOptions allocator;
        inputName  = session->GetInputNameAllocated(0, allocator).get();
        outputName = session->GetOutputNameAllocated(0, allocator).get();

        infer({});   // the first run compiles the graph, which can take a second on a GPU
        return true;
    }
    catch (const std::exception& e)
    {
        error = e.what();
        juce::Logger::writeToLog("Could not create a session on " + providerName + ": " + error);
        return false;
    }
}

void InferenceEngine::generate(const Features& features, Callback callback)
{
    {
        std::lock_guard<std::mutex> lock(mutex);
        pending = Request { features, std::move(callback) };
    }
    wake.notify_one();
}

void InferenceEngine::run()
{
    for (;;)
    {
        Request request;
        {
            std::unique_lock<std::mutex> lock(mutex);
            wake.wait(lock, [this] { return stopping || pending.has_value(); });
            if (stopping) return;
            request = std::move(*pending);
            pending.reset();
        }

        busy.store(true);
        juce::AudioBuffer<float> result;
        try
        {
            const double start = juce::Time::getMillisecondCounterHiRes();
            result = infer(request.features);
            lastRunMs.store((float) (juce::Time::getMillisecondCounterHiRes() - start));
        }
        catch (const std::exception& e)
        {
            juce::Logger::writeToLog("Inference failed: " + juce::String(e.what()));
        }
        request.callback(std::move(result));
        busy.store(false);
    }
}

juce::AudioBuffer<float> InferenceEngine::infer(const Features& features)
{
    constexpr std::array<int64_t, 2> inputShape { 1, (int64_t) std::tuple_size_v<Features> };
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    auto input = Ort::Value::CreateTensor<float>(memory, const_cast<float*>(features.data()), features.size(),
                                                 inputShape.data(), inputShape.size());

    const char* inputs[]  = { inputName.c_str() };
    const char* outputs[] = { outputName.c_str() };
    const auto  result = session->Run(Ort::RunOptions { nullptr }, inputs, &input, 1, outputs, 1);

    const auto shape = result[0].GetTensorTypeAndShapeInfo().GetShape();   // [1, channels, samples]
    if (shape.size() != 3)
        throw std::runtime_error("unexpected output shape");
    const int numChannels = (int) shape[1], numSamples = (int) shape[2];

    juce::AudioBuffer<float> ir(numChannels, numSamples);
    const float* data = result[0].GetTensorData<float>();
    for (int ch = 0; ch < numChannels; ++ch)
        ir.copyFrom(ch, 0, data + (size_t) ch * (size_t) numSamples, numSamples);
    return ir;
}
