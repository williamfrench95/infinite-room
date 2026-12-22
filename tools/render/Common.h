#pragma once

#include <JuceHeader.h>
#include <stdexcept>
#include <utility>
#include <vector>

/** A problem to report to the user, such as a missing argument or a failed render. */
struct ToolError : std::runtime_error
{
    explicit ToolError(const juce::String& message) : std::runtime_error(message.toStdString()) {}
};

/** The command line: "--name value" pairs and "--flag"s. */
class Arguments
{
public:
    explicit Arguments(juce::StringArray a) : list(std::move(a)) {}

    bool         has(const juce::String& name) const { return list.contains(name); }
    juce::String get(const juce::String& name, const juce::String& fallback = {}) const;
    double       getNumber(const juce::String& name, double fallback) const;
    /** Throws if the argument is missing. */
    juce::String require(const juce::String& name) const;
    /** --model, or no file to let the plugin find it. */
    juce::File   getModel() const;

private:
    juce::StringArray list;
};

using ParameterValueList = std::vector<std::pair<juce::String, float>>;   // parameter ID, value

/** The index of a preset given by index or name. Throws if there is none. */
int findPreset(const juce::String& indexOrName);

/** The plugin state for a preset with some parameters changed. Throws for an unknown parameter. */
juce::MemoryBlock makeState(int preset, const ParameterValueList& changes = {});

// Test signals, mono
juce::AudioBuffer<float> makeBurst(double sampleRate, double seconds, double startSeconds);   // 20 ms of noise
juce::AudioBuffer<float> makeClick(double sampleRate, double seconds);
juce::AudioBuffer<float> makePinkNoise(double sampleRate, double seconds);                    // -12 dBFS RMS

// The commands. Each returns the exit code.
int runRender(const Arguments&);
int runSweep(const Arguments&);
int runSnapshot(const Arguments&);
