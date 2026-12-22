#include "Exporter.h"
#include "OfflineRenderer.h"

namespace
{
    double sampleRateOf(const juce::File& file)
    {
        juce::AudioFormatManager formats;
        formats.registerBasicFormats();
        const std::unique_ptr<juce::AudioFormatReader> reader(formats.createReaderFor(file));
        return reader != nullptr ? reader->sampleRate : 48000.0;
    }
}

Exporter::~Exporter()
{
    cancel();
    if (thread.joinable()) thread.join();
}

void Exporter::start(const juce::File& input, const juce::File& output,
                     const juce::MemoryBlock& state, const juce::File& model)
{
    if (! input.existsAsFile() || running.exchange(true)) return;
    if (thread.joinable()) thread.join();
    cancelled.store(false);
    progress.store(0.0f);

    thread = std::thread([this, input, output, state, model]
    {
        OfflineRenderer::Options options;
        options.modelFile      = model;
        options.processorState = state;
        options.tailSeconds    = 2.6;
        options.sampleRate     = sampleRateOf(input);

        auto result = OfflineRenderer::renderFile(input, options, &progress, &cancelled);
        if (! result.ok)
            juce::Logger::writeToLog("Export failed: " + result.error);
        else if (! cancelled.load())
        {
            const float peak = result.audio.getMagnitude(0, result.audio.getNumSamples());
            if (peak > 0.99f) result.audio.applyGain(0.99f / peak);
            if (! OfflineRenderer::writeWav(output, result.audio, result.sampleRate, 24))
                juce::Logger::writeToLog("Export failed: could not write " + output.getFullPathName());
        }
        running.store(false);
    });
}
