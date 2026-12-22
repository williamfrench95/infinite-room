#pragma once

#include <JuceHeader.h>

/**
 * Loads the ONNX Runtime library that ships with this binary and binds the C API to it.
 *
 * The runtime is never linked. Windows 11 has its own, older onnxruntime.dll in System32, and a
 * plugin's implicit imports follow the host's search order, which reaches System32 before the
 * plugin's folder: the first API call then crashes the host. Loading by absolute path avoids
 * that. macOS and Linux do the same with dlopen, so no rpath is needed.
 */
namespace ortruntime
{
    /** Loads on first use. Thread-safe. False if no usable library was found; see getError(). */
    bool ensureLoaded();

    /** Version and path once loaded, otherwise empty. */
    juce::String getInfo();
    /** Why loading failed, otherwise empty. */
    juce::String getError();

    /** Address of a function exported by the loaded library, or nullptr. */
    void* findSymbol(const char* name);
}
