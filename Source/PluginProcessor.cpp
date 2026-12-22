#include "PluginProcessor.h"
#include "PluginEditor.h"
#include "model/OrtRuntime.h"
#include <cmath>

//==============================================================================
InfiniteRoomProcessor::InfiniteRoomProcessor()
    : AudioProcessor(BusesProperties()
          .withInput ("Input",  juce::AudioChannelSet::stereo(), true)
          .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      state(*this, nullptr, "InfiniteRoom", param::createLayout()),
      controls(state),
      presets(state),
      rooms(convolver, controls)
{
}

InfiniteRoomProcessor::~InfiniteRoomProcessor() = default;

InfiniteRoomProcessor::SharedLogger::SharedLogger()
    : logger(juce::File::getSpecialLocation(juce::File::tempDirectory).getChildFile("InfiniteRoom.log"),
             "Infinite Room " INFINITE_ROOM_VERSION, 512 * 1024)
{
    juce::Logger::setCurrentLogger(&logger);
}

InfiniteRoomProcessor::SharedLogger::~SharedLogger()
{
    if (juce::Logger::getCurrentLogger() == &logger)
        juce::Logger::setCurrentLogger(nullptr);
}

//==============================================================================
bool InfiniteRoomProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const
{
    const auto output = layouts.getMainOutputChannelSet();
    return output == layouts.getMainInputChannelSet()
        && (output == juce::AudioChannelSet::mono() || output == juce::AudioChannelSet::stereo());
}

void InfiniteRoomProcessor::prepareToPlay(double sampleRate, int samplesPerBlock)
{
    if (! rooms.hasRoom() || std::abs(sampleRate - preparedRate) > 0.5)
    {
        convolver.setSynchronous(isNonRealtime());
        convolver.prepare(sampleRate, static_cast<int>(std::ceil(RoomGenerator::kIRSeconds * sampleRate)) + 256);
        rooms.invalidate();
        fallback.restart();
    }
    else
        convolver.reset();   // same rate: keep the room, drop the old audio
    preparedRate = sampleRate;
    setLatencySamples(0);

    filePlayer.prepare(sampleRate, samplesPerBlock);
    const int blockSize = std::min(samplesPerBlock, kMaxBlock);
    meters.prepare(sampleRate);
    load.reset();
    softener.prepare(sampleRate);
    shimmer.prepare(sampleRate, blockSize, controls.shimmer.load());
    fallback.prepare(sampleRate, blockSize);
    dcBlocker.prepare(sampleRate);
    toneFilters.prepare(sampleRate, blockSize, controls.lowCut.load(), controls.highCut.load());
    modulator.prepare(sampleRate, blockSize);
    preDelay.prepare(sampleRate, blockSize, controls.preDelay.load());
    outputStage.prepare(sampleRate, blockSize, outputSettings());
    dryBuffer.setSize(2, blockSize);
    wetBuffer.setSize(2, blockSize);

    rooms.prepare(sampleRate);
}

void InfiniteRoomProcessor::releaseResources() { filePlayer.release(); }

//==============================================================================
void InfiniteRoomProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer&)
{
    const juce::ScopedNoDenormals noDenormals;
    const int numSamples = buffer.getNumSamples(), numChannels = std::min(buffer.getNumChannels(), 2);
    if (numSamples == 0 || numChannels == 0 || dryBuffer.getNumSamples() == 0) return;
    const LoadMeter::ScopedBlock timer(load, numSamples, preparedRate);

    filePlayer.process(buffer);
    requestRoomIfControlsMoved();
    convolver.setSynchronous(isNonRealtime());

    // In pieces: the shimmer feedback limits the length, and a host may send more than it announced.
    for (int start = 0; start < numSamples;)
    {
        const int length = std::min(numSamples - start, dryBuffer.getNumSamples());
        juce::AudioBuffer<float> block(buffer.getArrayOfWritePointers(), numChannels, start, length);
        process(block);
        start += length;
    }
}

void InfiniteRoomProcessor::process(juce::AudioBuffer<float>& block)
{
    juce::AudioBuffer<float> dry(dryBuffer.getArrayOfWritePointers(), block.getNumChannels(), block.getNumSamples());
    juce::AudioBuffer<float> wet(wetBuffer.getArrayOfWritePointers(), block.getNumChannels(), block.getNumSamples());
    for (int ch = 0; ch < block.getNumChannels(); ++ch)
    {
        dry.copyFrom(ch, 0, block, ch, 0, block.getNumSamples());
        wet.copyFrom(ch, 0, block, ch, 0, block.getNumSamples());
    }

    meters.measureDry(dry);
    softener.process(wet, controls.focus.load());
    shimmer.addFeedback(wet, controls.shimmer.load());
    renderReverb(wet);
    shimmer.addVoice(wet);
    meters.measureWet(wet);

    dcBlocker.process(wet);
    if (controls.eqOn.load() > 0.5f)
        toneFilters.process(wet, controls.lowCut.load(), controls.highCut.load());
    modulator.process(wet, controls.modRate.load(), controls.modDepth.load());
    preDelay.process(wet, controls.preDelay.load());
    outputStage.process(block, dry, wet, outputSettings());
}

void InfiniteRoomProcessor::renderReverb(juce::AudioBuffer<float>& wet)
{
    const bool useFallback = fallback.isAudible();
    if (useFallback) fallback.render(wet);

    if (rooms.hasRoom())
        convolver.process(wet.getArrayOfWritePointers(), wet.getNumChannels(), wet.getNumSamples());
    if (! convolver.hasRoom())
        wet.clear();

    if (useFallback) fallback.mixInto(wet, convolver.hasRoom());
}

OutputStage::Settings InfiniteRoomProcessor::outputSettings() const
{
    return { controls.mix.load(), juce::Decibels::decibelsToGain(controls.wetTrim.load()), controls.width.load(), controls.ducking.load() };
}

void InfiniteRoomProcessor::requestRoomIfControlsMoved()
{
    const auto now = controls.roomControls();
    const auto moved = [](float a, float b, float threshold) { return std::abs(a - b) > threshold; };
    const auto& a = now.knobs;
    const auto& b = lastControls.knobs;
    if (moved(a.decaySeconds, b.decaySeconds, 0.005f) || moved(a.size, b.size, 0.005f)
        || moved(now.damping, lastControls.damping, 0.005f) || now.reverse != lastControls.reverse
        || moved(a.srcX, b.srcX, 0.02f) || moved(a.srcY, b.srcY, 0.02f)
        || moved(a.micX, b.micX, 0.02f) || moved(a.micY, b.micY, 0.02f))
    {
        lastControls = now;
        rooms.requestUpdate();
    }
}

//==============================================================================
void InfiniteRoomProcessor::startExport(const juce::File& output)
{
    juce::MemoryBlock saved;
    getStateInformation(saved);
    exporter.start(filePlayer.getFile(), output, saved, rooms.getModelFile());
}

juce::AudioProcessorEditor* InfiniteRoomProcessor::createEditor() { return new InfiniteRoomEditor(*this); }

void InfiniteRoomProcessor::getStateInformation(juce::MemoryBlock& destination)
{
    const auto xml = state.copyState().createXml();
    // For the host test tool, which can only see the plugin through its saved state.
    xml->setAttribute("engine", isNeuralRoomPlaying() ? "neural-" + rooms.getProviderName()
                                                      : juce::String(rooms.isModelLoading() ? "loading" : "fallback"));
    xml->setAttribute("runtime", ortruntime::getInfo() + ortruntime::getError());
    copyXmlToBinary(*xml, destination);
}

void InfiniteRoomProcessor::setStateInformation(const void* data, int size)
{
    const auto xml = getXmlFromBinary(data, size);
    if (xml == nullptr || ! xml->hasTagName(state.state.getType())) return;
    xml->removeAttribute("engine");
    xml->removeAttribute("runtime");
    state.replaceState(juce::ValueTree::fromXml(*xml));
    rooms.forceUpdate();
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new InfiniteRoomProcessor(); }
