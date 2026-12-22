#include "Common.h"
#include "OfflineRenderer.h"
#include "Presets.h"
#include <iostream>

namespace
{
    /** Parses "decay=2.5,shimmer=0.4". */
    ParameterValueList parseChanges(const juce::String& text)
    {
        ParameterValueList changes;
        for (const auto& pair : juce::StringArray::fromTokens(text, ",", ""))
        {
            if (! pair.containsChar('=')) throw ToolError("--set takes id=value pairs, not \"" + pair + "\"");
            changes.emplace_back(pair.upToFirstOccurrenceOf("=", false, false).trim(),
                                 pair.fromFirstOccurrenceOf("=", false, false).getFloatValue());
        }
        return changes;
    }

    juce::AudioBuffer<float> makeSignal(const juce::String& name, double sampleRate, double seconds)
    {
        if (name == "burst") return makeBurst(sampleRate, seconds, 0.3);
        if (name == "click") return makeClick(sampleRate, seconds);
        if (name == "pink")  return makePinkNoise(sampleRate, seconds);
        throw ToolError("no signal \"" + name + "\"");
    }
}

/** Renders a file or a test signal through a preset. */
int runRender(const Arguments& args)
{
    const int  preset = findPreset(args.require("--preset"));
    const auto output = juce::File::getCurrentWorkingDirectory().getChildFile(args.require("--out"));

    OfflineRenderer::Options options;
    options.sampleRate     = args.getNumber("--sr", 48000.0);
    options.blockSize      = (int) args.getNumber("--block", 512);
    options.modelFile      = args.getModel();
    options.processorState = makeState(preset, parseChanges(args.get("--set")));

    const auto result = args.has("--in")
        ? OfflineRenderer::renderFile(juce::File::getCurrentWorkingDirectory().getChildFile(args.require("--in")), options)
        : OfflineRenderer::render(makeSignal(args.get("--signal", "burst"), options.sampleRate, args.getNumber("--seconds", 3.0)), options);

    if (! result.ok) throw ToolError(result.error);
    if (! OfflineRenderer::writeWav(output, result.audio, result.sampleRate)) throw ToolError("cannot write " + output.getFullPathName());

    const float peak = result.audio.getMagnitude(0, result.audio.getNumSamples());
    std::cout << kFactoryPresets[preset].name << " -> " << output.getFullPathName() << "\n"
              << "decay " << juce::String(result.measuredT60, 2) << " s (asked " << juce::String(result.targetT60, 2) << "), peak "
              << juce::String(juce::Decibels::gainToDecibels(peak), 1) << " dB, " << result.executionProvider << std::endl;
    return 0;
}
