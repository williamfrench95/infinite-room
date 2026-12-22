#pragma once

#include <JuceHeader.h>
#include <atomic>

#include "Exporter.h"
#include "FilePlayer.h"
#include "Parameters.h"
#include "PresetControl.h"
#include "dsp/FallbackReverb.h"
#include "dsp/OutputStage.h"
#include "dsp/PreDelay.h"
#include "dsp/RoomConvolver.h"
#include "dsp/Shimmer.h"
#include "dsp/SignalMeters.h"
#include "dsp/TailModulator.h"
#include "dsp/ToneFilters.h"
#include "dsp/TransientSoftener.h"
#include "model/RoomGenerator.h"

/**
 * The plugin. RoomGenerator makes impulse responses in the background, RoomConvolver plays
 * them, and the classes in dsp/ shape the result. This class holds them together and puts them
 * in order; see process() for the signal path and docs/ARCHITECTURE.md for the threads.
 */
class InfiniteRoomProcessor : public juce::AudioProcessor
{
public:
    InfiniteRoomProcessor();
    ~InfiniteRoomProcessor() override;

    void prepareToPlay(double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    bool isBusesLayoutSupported(const BusesLayout&) const override;
    void processBlock(juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return JucePlugin_Name; }
    bool   acceptsMidi() const override { return false; }
    bool   producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 2.6; }

    int  getNumPrograms() override { return 1; }
    int  getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    void getStateInformation(juce::MemoryBlock&) override;
    void setStateInformation(const void*, int) override;

    juce::AudioProcessorValueTreeState& getParameters() { return state; }
    PresetControl&       getPresets()         { return presets; }
    RoomGenerator&       getRooms()           { return rooms; }
    const RoomGenerator& getRooms() const     { return rooms; }
    FilePlayer&          getFilePlayer()      { return filePlayer; }
    const Exporter&      getExporter() const  { return exporter; }

    /** Renders the loaded file with the current settings to a WAV, in the background. */
    void startExport(const juce::File& output);
    void cancelExport() { exporter.cancel(); }

    /** True once a generated room is playing. Until then the fallback reverb is heard. */
    bool isNeuralRoomPlaying() const { return convolver.hasRoom(); }

    /** The room the controls last asked for. */
    ir::Room getCurrentRoom() const { return rooms.getRequestedRoom(); }

    using VisualMeters = MeterValues;
    const VisualMeters& getVisualMeters() const { return meters.getValues(); }
    double getStreamTimeSeconds() const { return meters.getStreamSeconds(); }
    float  getCpuLoadPercent() const    { return load.getPercent(); }

private:
    /** One log file per process, shared by all instances. */
    struct SharedLogger
    {
        SharedLogger();
        ~SharedLogger();
        juce::FileLogger logger;
    };

    static constexpr int kMaxBlock = Shimmer::kMinFeedbackDelay;

    void process(juce::AudioBuffer<float>& block);   // at most kMaxBlock samples
    void renderReverb(juce::AudioBuffer<float>& wet);
    void requestRoomIfControlsMoved();
    OutputStage::Settings outputSettings() const;

    juce::SharedResourcePointer<SharedLogger> sharedLogger;
    juce::AudioProcessorValueTreeState state;
    ParameterValues controls;
    PresetControl   presets;

    FilePlayer        filePlayer;
    SignalMeters      meters;
    LoadMeter         load;
    TransientSoftener softener;
    Shimmer           shimmer;
    FallbackReverb    fallback;
    RoomConvolver     convolver;
    DcBlocker         dcBlocker;
    ToneFilters       toneFilters;
    TailModulator     modulator;
    PreDelay          preDelay;
    OutputStage       outputStage;

    juce::AudioBuffer<float> dryBuffer, wetBuffer;
    RoomControls lastControls;           // audio thread
    double       preparedRate {0.0};

    RoomGenerator rooms;                 // after the convolver and parameters it uses
    Exporter      exporter;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(InfiniteRoomProcessor)
};
