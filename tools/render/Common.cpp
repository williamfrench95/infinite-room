#include "Common.h"
#include "PluginProcessor.h"
#include "Presets.h"

juce::String Arguments::get(const juce::String& name, const juce::String& fallback) const
{
    const int i = list.indexOf(name);
    return i >= 0 && i + 1 < list.size() ? list[i + 1] : fallback;
}

double Arguments::getNumber(const juce::String& name, double fallback) const
{
    return has(name) ? require(name).getDoubleValue() : fallback;
}

juce::String Arguments::require(const juce::String& name) const
{
    const auto value = get(name);
    if (value.isEmpty()) throw ToolError(name + " needs a value");
    return value;
}

juce::File Arguments::getModel() const
{
    return has("--model") ? juce::File::getCurrentWorkingDirectory().getChildFile(require("--model")) : juce::File();
}

//==============================================================================
int findPreset(const juce::String& indexOrName)
{
    const int index = indexOrName.containsOnly("0123456789") ? indexOrName.getIntValue()
                                                             : findPresetByName(indexOrName.toStdString());
    if (indexOrName.isEmpty() || index < 0 || index >= kNumPresets) throw ToolError("no preset \"" + indexOrName + "\"");
    return index;
}

juce::MemoryBlock makeState(int preset, const ParameterValueList& changes)
{
    InfiniteRoomProcessor processor;
    processor.getPresets().apply(preset);
    for (const auto& [id, value] : changes)
    {
        auto* parameter = processor.getParameters().getParameter(id);
        if (parameter == nullptr) throw ToolError("no parameter \"" + id + "\"");
        parameter->setValueNotifyingHost(parameter->convertTo0to1(value));
    }
    juce::MemoryBlock state;
    processor.getStateInformation(state);
    return state;
}

//==============================================================================
namespace
{
    juce::AudioBuffer<float> silence(double sampleRate, double seconds)
    {
        juce::AudioBuffer<float> b(1, std::max(1, juce::roundToInt(seconds * sampleRate)));
        b.clear();
        return b;
    }
}

juce::AudioBuffer<float> makeBurst(double sampleRate, double seconds, double startSeconds)
{
    auto b = silence(sampleRate, seconds);
    juce::Random random(12345);
    const int start = juce::roundToInt(startSeconds * sampleRate), length = juce::roundToInt(0.02 * sampleRate);
    for (int i = 0; i < length && start + i < b.getNumSamples(); ++i)
    {
        const float window = 0.5f - 0.5f * std::cos(juce::MathConstants<float>::twoPi * (float) i / (float) (length - 1));
        b.setSample(0, start + i, 0.5f * window * (random.nextFloat() * 2.0f - 1.0f));
    }
    return b;
}

juce::AudioBuffer<float> makeClick(double sampleRate, double seconds)
{
    auto b = silence(sampleRate, seconds);
    b.setSample(0, std::min(b.getNumSamples() - 1, juce::roundToInt(0.05 * sampleRate)), 1.0f);
    return b;
}

juce::AudioBuffer<float> makePinkNoise(double sampleRate, double seconds)
{
    auto b = silence(sampleRate, seconds);
    juce::Random random(1305);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;   // Paul Kellet's economy filter
    for (int i = 0; i < b.getNumSamples(); ++i)
    {
        const float white = random.nextFloat() * 2.0f - 1.0f;
        s0 = 0.99765f * s0 + white * 0.0990460f;
        s1 = 0.96300f * s1 + white * 0.2965164f;
        s2 = 0.57000f * s2 + white * 1.0526913f;
        b.setSample(0, i, s0 + s1 + s2 + white * 0.1848f);
    }
    b.applyGain(juce::Decibels::decibelsToGain(-12.0f) / b.getRMSLevel(0, 0, b.getNumSamples()));
    return b;
}
