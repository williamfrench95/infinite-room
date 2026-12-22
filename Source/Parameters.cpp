#include "Parameters.h"
#include "Presets.h"

juce::AudioProcessorValueTreeState::ParameterLayout param::createLayout()
{
    using Range = juce::NormalisableRange<float>;
    juce::AudioProcessorValueTreeState::ParameterLayout layout;

    auto addFloat = [&](const char* id, const char* name, Range range, float defaultValue, const char* unit = "")
    {
        layout.add(std::make_unique<juce::AudioParameterFloat>(id, name, range, defaultValue,
            juce::AudioParameterFloatAttributes().withLabel(unit)));
    };

    addFloat(decay,    "Decay Time", Range(0.3f, 4.0f, 0.01f, 0.6f), 2.0f, " s");
    addFloat(damping,  "Damping",    Range(0.0f, 1.0f, 0.01f), 0.4f);
    addFloat(mix,      "Wet/Dry",    Range(0.0f, 1.0f, 0.01f), 0.35f);
    addFloat(srcX,     "Source X",   Range(0.05f, 0.95f, 0.01f), 0.3f);
    addFloat(srcY,     "Source Y",   Range(0.05f, 0.95f, 0.01f), 0.7f);
    addFloat(micX,     "Mic X",      Range(0.05f, 0.95f, 0.01f), 0.7f);
    addFloat(micY,     "Mic Y",      Range(0.05f, 0.95f, 0.01f), 0.3f);
    addFloat(preDelay, "Pre-Delay",  Range(0.0f, 100.0f, 0.1f, 0.5f), 0.0f, " ms");
    addFloat(width,    "Stereo Width", Range(0.0f, 1.0f, 0.01f), 0.5f);
    addFloat(size,     "Room Size",  Range(0.5f, 2.0f, 0.01f), 1.0f, "x");
    layout.add(std::make_unique<juce::AudioParameterInt>(preset, "Preset", 0, kNumPresets - 1, 3,
        juce::AudioParameterIntAttributes().withAutomatable(false)));
    addFloat(wetTrim,  "Wet Level",  Range(-24.0f, 12.0f, 0.1f), -6.0f, " dB");
    addFloat(lowCut,   "Low Cut",    Range(20.0f, 2000.0f, 1.0f, 0.3f), 20.0f, " Hz");
    addFloat(highCut,  "High Cut",   Range(1000.0f, 20000.0f, 10.0f, 0.5f), 20000.0f, " Hz");
    layout.add(std::make_unique<juce::AudioParameterBool>(eqOn, "Tone Filters", true));
    addFloat(modRate,  "Mod Rate",   Range(0.1f, 5.0f, 0.01f), 1.5f, " Hz");
    addFloat(modDepth, "Mod Depth",  Range(0.0f, 1.0f, 0.01f), 0.0f);
    addFloat(shimmer,  "Shimmer",    Range(0.0f, 1.0f, 0.01f), 0.0f);
    addFloat(focus,    "Focus",      Range(0.0f, 1.0f, 0.01f), 0.0f);
    addFloat(ducking,  "Ducking",    Range(0.0f, 1.0f, 0.01f), 0.0f);
    layout.add(std::make_unique<juce::AudioParameterBool>(reverse, "Reverse", false));
    layout.add(std::make_unique<juce::AudioParameterBool>(uiMotion, "UI Motion", true,
        juce::AudioParameterBoolAttributes().withAutomatable(false)));

    return layout;
}

namespace
{
    const std::atomic<float>& valueOf(const juce::AudioProcessorValueTreeState& state, const char* id)
    {
        auto* value = state.getRawParameterValue(id);
        jassert(value != nullptr);
        return *value;
    }
}

ParameterValues::ParameterValues(const juce::AudioProcessorValueTreeState& s)
    : decay(valueOf(s, param::decay)), damping(valueOf(s, param::damping)), size(valueOf(s, param::size)),
      srcX(valueOf(s, param::srcX)), srcY(valueOf(s, param::srcY)),
      micX(valueOf(s, param::micX)), micY(valueOf(s, param::micY)), reverse(valueOf(s, param::reverse)),
      mix(valueOf(s, param::mix)), wetTrim(valueOf(s, param::wetTrim)), width(valueOf(s, param::width)),
      preDelay(valueOf(s, param::preDelay)), ducking(valueOf(s, param::ducking)),
      lowCut(valueOf(s, param::lowCut)), highCut(valueOf(s, param::highCut)), eqOn(valueOf(s, param::eqOn)),
      modRate(valueOf(s, param::modRate)), modDepth(valueOf(s, param::modDepth)),
      shimmer(valueOf(s, param::shimmer)), focus(valueOf(s, param::focus))
{
}

RoomControls ParameterValues::roomControls() const
{
    RoomControls c;
    c.knobs   = { decay.load(), size.load(), srcX.load(), srcY.load(), micX.load(), micY.load() };
    c.damping = damping.load();
    c.reverse = reverse.load() > 0.5f;
    return c;
}
