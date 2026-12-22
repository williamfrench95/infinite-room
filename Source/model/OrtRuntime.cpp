#include "OrtRuntime.h"
#include <onnxruntime_cxx_api.h>
#include <atomic>
#include <mutex>

#ifdef _WIN32
 #include <windows.h>
#else
 #include <dlfcn.h>
#endif

namespace
{
    // The release archives ship the versioned file; the plain name is usually a link to it.
#if defined(_WIN32)
    constexpr const char* kLibraryNames[] = { "onnxruntime.dll" };
#elif defined(__APPLE__)
    constexpr const char* kLibraryNames[] = { "libonnxruntime.1.18.1.dylib", "libonnxruntime.dylib" };
#else
    constexpr const char* kLibraryNames[] = { "libonnxruntime.so.1.18.1", "libonnxruntime.so" };
#endif

    struct State
    {
        void*             library {nullptr};
        juce::String      info, error;
        std::once_flag    once;
        std::atomic<bool> finished {false};   // info and error are constant once this is set
    };

    State& state() { static State s; return s; }

    void* openLibrary(const juce::String& path, juce::String& error)
    {
#ifdef _WIN32
        // The altered search path makes the library find its own dependencies (DirectML.dll) beside it.
        void* library = LoadLibraryExW(path.toWideCharPointer(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        if (library == nullptr)
            error = "LoadLibrary failed (error " + juce::String((int) GetLastError()) + "): " + path;
#else
        void* library = dlopen(path.toRawUTF8(), RTLD_NOW | RTLD_LOCAL);
        if (library == nullptr)
        {
            const char* reason = dlerror();
            error = "dlopen failed (" + juce::String(reason != nullptr ? reason : "unknown error") + "): " + path;
        }
#endif
        return library;
    }

    void closeLibrary(void* library)
    {
#ifdef _WIN32
        FreeLibrary(static_cast<HMODULE>(library));
#else
        dlclose(library);
#endif
    }

    void* symbolIn(void* library, const char* name)
    {
#ifdef _WIN32
        return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(library), name));
#else
        return dlsym(library, name);
#endif
    }

    bool bindApi(void* library, const juce::String& path, State& s)
    {
        using GetApiBase = const OrtApiBase* (ORT_API_CALL*)();
        const auto getApiBase = reinterpret_cast<GetApiBase>(symbolIn(library, "OrtGetApiBase"));
        const OrtApiBase* base = getApiBase != nullptr ? getApiBase() : nullptr;
        const OrtApi*     api  = base != nullptr ? base->GetApi(ORT_API_VERSION) : nullptr;
        if (api == nullptr)
        {
            s.error = path + " does not provide ONNX Runtime API version " + juce::String((int) ORT_API_VERSION);
            return false;
        }
        Ort::InitApi(api);
        s.library = library;
        s.error   = {};
        s.info    = "ONNX Runtime " + juce::String(base->GetVersionString()) + " (" + path + ")";
        return true;
    }

    void load(State& s)
    {
        const auto binaryDir = juce::File::getSpecialLocation(juce::File::currentExecutableFile).getParentDirectory();
        s.error = "ONNX Runtime not found next to " + binaryDir.getFullPathName();

        for (const auto& dir : { binaryDir, binaryDir.getSiblingFile("Resources") })   // Resources: macOS bundles
            for (const char* name : kLibraryNames)
            {
                const auto file = dir.getChildFile(name);
                if (! file.existsAsFile()) continue;
                const auto path = file.getFullPathName();
                if (void* library = openLibrary(path, s.error))
                {
                    if (bindApi(library, path, s)) return;
                    closeLibrary(library);
                }
            }
    }
}

bool ortruntime::ensureLoaded()
{
    auto& s = state();
    std::call_once(s.once, [&s]
    {
        load(s);
        s.finished.store(true, std::memory_order_release);
        juce::Logger::writeToLog(s.library != nullptr ? s.info : s.error);
    });
    return s.library != nullptr;
}

juce::String ortruntime::getInfo()
{
    return state().finished.load(std::memory_order_acquire) ? state().info : juce::String();
}

juce::String ortruntime::getError()
{
    return state().finished.load(std::memory_order_acquire) ? state().error : juce::String();
}

void* ortruntime::findSymbol(const char* name)
{
    return ensureLoaded() ? symbolIn(state().library, name) : nullptr;
}
