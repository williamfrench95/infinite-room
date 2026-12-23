#pragma once

#include <JuceHeader.h>
#include <atomic>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include "InferenceEngine.h"
#include "RoomMapper.h"
#include "../Parameters.h"
#include "../dsp/RoomConvolver.h"

/**
 * Turns control changes into rooms for the convolver:
 *
 *   controls -> room -> features -> network -> conditioning -> resampling -> partitions -> convolver
 *
 * A 50 ms timer thread notices changes and starts at most one generation every 100 ms; the last
 * change always gets through. The network runs on the inference thread, which also does the
 * rest of the chain. If only damping, reverse or the sample rate changed, the network's last
 * output is reused.
 */
class RoomGenerator : private juce::HighResolutionTimer
{
public:
    RoomGenerator(RoomConvolver&, const ParameterValues&);
    ~RoomGenerator() override;

    /** Loads the model in the background if that has not been done, then regenerates. */
    void prepare(double hostSampleRate);
    /** Asks for a new room if the controls have changed. Safe on the audio thread. */
    void requestUpdate() { updateRequested.store(true); }
    /** Asks for a new room even if the controls are the same. */
    void forceUpdate();

    /** Call before prepare(). Without it the model is searched for (see ModelFile.h). */
    void       setModelFile(const juce::File&);
    juce::File getModelFile() const { return modelFile; }

    bool isModelLoaded()   const { return engine.isLoaded(); }
    bool isModelLoading()  const { return loading.load(); }
    bool isGenerating()    const { return engine.isBusy(); }
    /** True once a room has been handed to the convolver since the last rate change. */
    bool hasRoom()         const { return roomReady.load(); }
    /** Forget that a room exists: the convolver has been cleared. */
    void invalidate()            { roomReady.store(false); }
    /** Counts the rooms handed to the convolver. */
    int   getGeneration()  const { return generation.load(); }
    float getLastRunMs()   const { return engine.getLastRunMs(); }
    /** "DirectML", "CPU" and so on, or "none" before the model is loaded. */
    juce::String getProviderName() const;
    /** A message for the user while loading or after a failure, otherwise empty. */
    juce::String getStatus() const;

    /** What the current impulse response looks like. */
    struct Info
    {
        ir::Room room;
        float t60 {0.0f};                    // measured
        float tailStartSeconds {0.0f};       // where the requested decay takes over
        std::vector<float> decayCurveDb;     // over kIRSeconds, relative to its peak
    };
    Info getInfo() const;
    /** The room the controls last asked for. It may still be generating. */
    ir::Room getRequestedRoom() const;

    static constexpr double kModelRate = 48000.0;
    static constexpr float  kIRSeconds = 2.5f;

private:
    /** Everything that decides the final impulse response. */
    struct Job
    {
        ir::Room room;
        InferenceEngine::Features features {};
        float  damping {0.0f};
        bool   reverse {false};
        double hostRate {0.0};

        bool sameConditioning(const Job& o) const;
    };

    void hiResTimerCallback() override;
    Job  readControls() const;
    void finish(juce::AudioBuffer<float> ir, const Job&);
    void loadModel();
    void setStatus(const juce::String&);

    RoomConvolver&         convolver;
    const ParameterValues& controls;
    std::atomic<double>    hostRate {48000.0};
    std::atomic<bool>      updateRequested {false}, updateForced {false};
    std::atomic<bool>      roomReady {false}, generating {false}, loading {false};
    std::atomic<int>       generation {0};

    std::optional<Job>     lastJob;               // timer thread only
    double                 lastStartMs {0.0};     // timer thread only

    mutable std::mutex       mutex;               // guards the four members below
    juce::AudioBuffer<float> networkOutput;       // for lastJob's features
    ir::Room                 requestedRoom;
    Info                     info;
    juce::String             status;

    juce::File      modelFile;
    std::thread     loader;
    InferenceEngine engine;                       // last: its thread uses the members above
};
