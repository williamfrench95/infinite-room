#pragma once

#include <JuceHeader.h>
#include <array>
#include <atomic>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include "ONNXEngine.h"
#include "ShimmerEngine.h"
#include "HarmonicGate.h"
#include "RoomConvolver.h"
#include "TailModulator.h"
#include "RoomMapper.h"
#include "IRConditioner.h"

//==============================================================================
/**
 * Infinite Room Neural Reverb Processor
 *
 * Threads
 *   audio thread      processBlock(): fallback reverb / RoomConvolver, post DSP, mix. New rooms are
 *                     picked up inside RoomConvolver::process() under a try-lock.
 *   tail worker       inside RoomConvolver. Computes the long tail partitions ahead of time.
 *   regen timer       50 ms HighResolutionTimer created once in the constructor. Polls the
 *                     "parameters changed" flag; at most one generation per 100 ms while
 *                     changes keep arriving (the XY pad streams IRs at 10 Hz), and the last
 *                     change always lands. Identical feature vectors are not regenerated.
 *                     If only damping/reverse changed, the cached raw model IR is
 *                     re-conditioned without running the model again.
 *   inference thread  inside ONNXEngine. Its completion callback conditions the IR
 *                     (IRConditioner), resamples it to the host rate, and queues it on the convolver.
 *   model-load thread one-shot, loads the ONNX session at first prepareToPlay().
 *   export thread     one-shot per export; renders through OfflineRenderer.
 *   message thread    preset morph timer (juce::Timer), UI.
 *
 * Nothing on the audio thread locks or allocates in steady state.
 */
class InfiniteRoomProcessor : public juce::AudioProcessor
{
public:
    InfiniteRoomProcessor();
    ~InfiniteRoomProcessor() override;

    //── Playback ──────────────────────────────────────────────────────────────
    void prepareToPlay (double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    bool isBusesLayoutSupported (const BusesLayout&) const override;
    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    //── Editor ────────────────────────────────────────────────────────────────
    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    //── Identity ──────────────────────────────────────────────────────────────
    const juce::String getName() const override { return JucePlugin_Name; }
    bool acceptsMidi()    const override { return false; }
    bool producesMidi()   const override { return false; }
    bool isMidiEffect()   const override { return false; }
    double getTailLengthSeconds() const override { return 2.6; }

    //── Programs ──────────────────────────────────────────────────────────────
    int  getNumPrograms()  override { return 1; }
    int  getCurrentProgram() override { return 0; }
    void setCurrentProgram(int) override {}
    const juce::String getProgramName(int) override { return {}; }
    void changeProgramName(int, const juce::String&) override {}

    //── State ─────────────────────────────────────────────────────────────────
    void getStateInformation (juce::MemoryBlock& destData) override;
    void setStateInformation (const void* data, int sizeInBytes) override;

    //── Parameters / presets ──────────────────────────────────────────────────
    juce::AudioProcessorValueTreeState& getParameters() { return parameters; }

    void applyPreset(int presetIndex);          // full preset (all params)
    void applyPresetRoomOnly(int presetIndex);  // room only — preserves mix/width/predelay
    void morphToPreset(int targetPresetIndex);  // 2 s parameter-space morph on the message thread
    bool isMorphing() const { return presetMorph.isTimerRunning(); }

    /** Index stored in the "preset" parameter by applyPreset / morphToPreset (display only; never re-applied on load). */
    int  getPresetParameter() const;
    void setPresetParameter(int presetIndex);

    /** XY pad: bilinear blend of four presets' room parameters. Message thread. */
    void updateMorphPad(int presetTL, int presetTR, int presetBL, int presetBR, float padX, float padY);

    //── Model / IR status (all thread-safe, for UI and tools) ──────────────────
    bool  isOrtReady()          const { return onnxEngine && onnxEngine->isLoaded(); }
    bool  isModelLoading()      const { return modelLoading.load(); }
    bool  isInferenceRunning()  const { return onnxEngine && onnxEngine->isBusy(); }
    float getLastInferenceMs()  const { return onnxEngine ? onnxEngine->getLastInferenceTimeMs() : 0.f; }
    bool  isUsingFallback()     const { return !neuralIRActive.load(); }
    /** True once a neural IR is installed in the convolver (fallback has faded or is fading out). */
    bool  isNeuralIRActive()    const { return neuralIRActive.load(); }
    /** Incremented every time a new IR is handed to the convolver. Tools wait for it to change. */
    int   getIRGeneration()     const { return irGeneration.load(); }
    juce::String getModelStatus() const;
    juce::String getExecutionProviderName() const;

    /** The room most recently sent to the model (metres / seconds). */
    ir::Room getCurrentRoom() const;
    float getCurrentRoomW() const { return lastRoomW.load(); }
    float getCurrentRoomL() const { return lastRoomL.load(); }
    /** Schroeder T60 of the IR currently in use, and its direct-sound onset. */
    float getMeasuredT60()      const { return measuredT60.load(); }
    int   getIROnsetSamples()   const { return irOnsetSamples.load(); }
    /** Where the synthesised diffuse tail takes over from the model's early reflections (s). */
    float getTailStartSeconds() const { return tailStartSeconds.load(); }
    /** Length of the IR in seconds (model output length at the model rate). */
    static constexpr float kIRLengthSeconds = 2.5f;
    /** Audio-thread load: average processBlock time as a percentage of the block's duration. */
    float getCpuLoadPercent()   const { return cpuLoadPercent.load(); }

    /** Smoothed envelope of the IR in use, in dB relative to its peak (0 at the top, falling),
        `numPoints` points spanning kIRLengthSeconds. UI display only. Returns false if none yet. */
    bool copyDecayCurveForDisplay(std::vector<float>& dbPoints, int numPoints = 400) const;

    //── Live meters for the visuals (written on the audio thread, read anywhere) ──
    struct VisualMeters
    {
        std::atomic<float> dryRms  {0.0f};      // linear RMS of the current dry block
        std::atomic<float> wetRms  {0.0f};      // linear RMS of the wet signal after the reverb core
        std::atomic<float> wetBand[4] {};       // wet RMS per band: <250 Hz, 250–1k, 1k–4k, >4k (linear)
        // Transient ring: the last 16 dry-input onsets, as stream time (s) and level (linear peak).
        static constexpr int kRingSize = 16;
        std::atomic<uint32_t> transientCount {0};       // total pushed; index = count % kRingSize
        std::atomic<double>   transientTime[kRingSize] {};
        std::atomic<float>    transientLevel[kRingSize] {};
    };
    const VisualMeters& getVisualMeters() const { return meters; }
    /** Seconds of audio processed since prepareToPlay (audio-thread clock the meters refer to). */
    double getStreamTimeSeconds() const { return streamSamples.load() / std::max(1.0, currentSampleRate.load()); }

    /** Override where the ONNX model is loaded from. Call before prepareToPlay(). */
    void       setModelFile(const juce::File& f);
    juce::File getModelFile() const;
    /** Search order used when no override is set (see PluginProcessor.cpp). */
    static juce::File findModelFile();

    //── Debug / metering ──────────────────────────────────────────────────────
    float getDbgDryDb()  const { return dbgDryDb.load(); }
    float getDbgWetDb()  const { return dbgWetDb.load(); }
    float getDbgOutDb()  const { return dbgOutDb.load(); }
    void  setDebugBypassConvolver(bool b) { dbgBypassConvolver.store(b); }
    bool  isDebugBypassConvolver()  const { return dbgBypassConvolver.load(); }
    double getActiveSampleRate()    const { return currentSampleRate.load(); }
    int    getActiveBufferSize()    const { return currentBufferSize.load(); }

    //── IR data for waveform display ──────────────────────────────────────────
    bool hasNewIR() const { return newIRAvailable.exchange(false); }
    bool copyIRForDisplay(std::vector<float>& outL, std::vector<float>& outR,
                          int numDisplayPoints = 800) const;

    //── File player (standalone use) ──────────────────────────────────────────
    void loadAudioFile (const juce::File& file);
    void filePlay();
    void fileStop();
    void setFileLoop  (bool loop);
    bool isFilePlaying()   const { return transportSource.isPlaying(); }
    bool hasFileLoaded()   const { return readerSource != nullptr; }
    bool isFileLooping()   const { return fileLoop; }
    juce::String getLoadedFileName() const { return loadedFileName; }
    double getPlaybackPosition() const;
    void   setPlaybackPosition(double normPos);

    //── Offline export (renders through OfflineRenderer = same path as real time) ─
    void  startExport   (const juce::File& outFile);
    void  cancelExport  () { exportCancelled.store(true); }
    bool  isExporting   () const { return exportRunning.load(); }
    float getExportProgress() const { return exportProgress.load(); }
    bool  lastExportSucceeded() const { return exportSuccess.load(); }

    static constexpr double kModelSampleRate = 48000.0;
    static constexpr int    kModelIRLength   = 120000;

private:
    //── Logging: one log file per process, refcounted across instances ────────
    struct SharedLogger
    {
        SharedLogger();
        ~SharedLogger();
        juce::FileLogger logger;
    };
    juce::SharedResourcePointer<SharedLogger> sharedLogger;

    //── Parameters ────────────────────────────────────────────────────────────
    juce::AudioProcessorValueTreeState parameters;

    std::atomic<float>* decayParam    {nullptr};
    std::atomic<float>* dampingParam  {nullptr};
    std::atomic<float>* mixParam      {nullptr};
    std::atomic<float>* srcXParam     {nullptr};
    std::atomic<float>* srcYParam     {nullptr};
    std::atomic<float>* micXParam     {nullptr};
    std::atomic<float>* micYParam     {nullptr};
    std::atomic<float>* predelayParam {nullptr};
    std::atomic<float>* widthParam    {nullptr};
    std::atomic<float>* sizeParam     {nullptr};
    std::atomic<float>* wetTrimParam  {nullptr};
    std::atomic<float>* lowCutParam   {nullptr};
    std::atomic<float>* highCutParam  {nullptr};
    std::atomic<float>* eqPostParam   {nullptr};
    std::atomic<float>* modRateParam  {nullptr};
    std::atomic<float>* modDepthParam {nullptr};
    std::atomic<float>* shimmerParam  {nullptr};
    std::atomic<float>* focusParam    {nullptr};
    std::atomic<float>* duckingParam  {nullptr};
    std::atomic<float>* reverseParam  {nullptr};

    //── Neural engine ─────────────────────────────────────────────────────────
    std::unique_ptr<ONNXEngine> onnxEngine;
    // The convolver (RoomConvolver.h): zero-latency partitioned convolution, tail on a worker thread,
    // room changes as a 150 ms equal-power crossfade over a shared input history. The producer builds
    // a Room (partition spectra) off the audio thread and queues it; the audio thread takes it
    // wait-free inside process(). A new room is only accepted once the previous fade has finished,
    // so a fast pad drag becomes a chain of smooth fades.
    RoomConvolver convolver;

    std::atomic<bool> neuralIRLoaded  {false};   // a neural room has been queued for the convolver
    std::atomic<bool> neuralIRActive  {false};   // a neural room is playing (mirrors convolver.hasRoom())
    std::atomic<int>  irGeneration    {0};
    float             fallbackGain    {1.0f};    // 1 = fallback reverb, 0 = neural; ramps on the audio thread
    float             fallbackFadeStep {0.0f};

    //── Regeneration control ──────────────────────────────────────────────────
    struct RegenTimer : public juce::HighResolutionTimer
    {
        std::function<void()> onTimer;
        void hiResTimerCallback() override { if (onTimer) onTimer(); }
    };
    RegenTimer          regenTimer;
    std::atomic<bool>   regenPending {false};
    std::atomic<bool>   regenForce   {false};    // ignore the "same features" shortcut once
    std::atomic<bool>   regenBusy    {false};
    int64_t             lastGenerationMs {0};
    static constexpr int kRegenTimerMs   = 50;
    static constexpr int kMinRegenGapMs  = 100;

    struct ConditioningKey { float damping {-1.f}; bool reverse {false}; double hostRate {0.0}; };
    std::optional<std::array<float, 16>> lastGeneratedFeatures;   // regen-timer thread only
    ConditioningKey                      lastConditioning;        // regen-timer thread only

    // Raw model output cache (48 kHz, unconditioned) so damping/reverse changes skip inference.
    std::mutex                                cacheMutex;
    std::optional<juce::AudioBuffer<float>>   cachedRawIR;
    std::array<float, 16>                     cachedRawFeatures {};

    void requestRegeneration(bool force = false);
    void regenTimerTick();
    void conditionAndHandOff(juce::AudioBuffer<float> raw48k, const ir::Room& room,
                             float damping, bool reverse, double hostRate);
    ir::Knobs readKnobs() const;

    // Parameter change detection (audio thread)
    bool  parametersChanged();
    float lastDecay {-1.f}, lastDamping {-1.f}, lastSize {-1.f};
    float lastSrcX {-1.f}, lastSrcY {-1.f}, lastMicX {-1.f}, lastMicY {-1.f};
    bool  lastReverse {false};

    //── Fallback reverb (until the first neural IR is active) ─────────────────
    juce::dsp::Reverb        fallbackReverb;
    juce::AudioBuffer<float> fallbackBuffer;

    //── Post DSP ──────────────────────────────────────────────────────────────
    float dcBlockerX1[2] {0.f, 0.f};
    float dcBlockerY1[2] {0.f, 0.f};
    float dcBlockerCoeff {0.995f};
    juce::dsp::StateVariableTPTFilter<float> lowCutFilter[2];
    juce::dsp::StateVariableTPTFilter<float> highCutFilter[2];
    TailModulator                            tailMod;            // Rate / Depth: movement of the tail
    // Shimmer: the wet signal, shifted up an octave, filtered and soft-limited, goes back into the
    // room one block later (a feedback loop through the convolver) and is also heard directly.
    juce::AudioBuffer<float>                 shimmerFeedback;    // last block's voice, added to the room input
    juce::AudioBuffer<float>                 shimmerVoice;       // scratch
    juce::SmoothedValue<float>               shimmerSm;
    float                                    shimmerHpX[2] {}, shimmerHpY[2] {};
    bool                                     shimmerWasActive {false};
    ShimmerEngine shimmerEngine;
    HarmonicGate  harmonicGate;
    std::array<std::vector<float>, 2> predelayLine;
    int   predelayWritePos {0};
    int   predelayCurrent {0}, predelayTarget {0};   // samples; changes crossfade over 30 ms
    float predelayFade {1.0f}, predelayFadeStep {0.0f};
    float duckingEnv {0.0001f};

    // Per-sample parameter smoothing (20 ms) and per-block gain scratch
    juce::SmoothedValue<float> mixSm, wetTrimSm, widthSm, duckSm, lowCutSm, highCutSm;
    std::vector<float> smMix, smWet, smDuck;

    juce::AudioBuffer<float> dryBuffer;
    juce::AudioBuffer<float> wetBuffer;

    //── State ─────────────────────────────────────────────────────────────────
    std::atomic<double> currentSampleRate {48000.0};   // written in prepareToPlay, read by audio + regen threads
    std::atomic<int>    currentBufferSize {512};
    double lastPreparedSampleRate {0.0};

    //── Room / IR info for UI ─────────────────────────────────────────────────
    mutable juce::SpinLock roomLock;
    ir::Room               lastRoom;
    std::atomic<float>     lastRoomW {6.0f};
    std::atomic<float>     lastRoomL {8.0f};
    std::atomic<float>     measuredT60 {0.f};
    std::atomic<int>       irOnsetSamples {0};
    std::atomic<float>     tailStartSeconds {0.f};
    std::atomic<float>     cpuLoadPercent {0.f};
    float                  cpuLoadSmoothed {0.f};   // audio thread only

    //── Visual meters state (audio thread) ────────────────────────────────────
    VisualMeters           meters;
    std::atomic<int64_t>   streamSamples {0};
    float                  onsetEnvFast {0.f}, onsetEnvSlow {0.f};   // transient detector envelopes
    int                    onsetHoldSamples {0};
    float                  bandLpState[2][3] {};   // one-pole crossovers per channel at 250 Hz, 1 kHz, 4 kHz
    float                  bandRmsAcc[4] {};       // per-block accumulators
    juce::File             autoplayFile;           // INFINITE_ROOM_AUTOPLAY (standalone), loaded at first prepare

    //── Debug ─────────────────────────────────────────────────────────────────
    std::atomic<float> dbgDryDb  {-100.f};
    std::atomic<float> dbgWetDb  {-100.f};
    std::atomic<float> dbgOutDb  {-100.f};
    std::atomic<bool>  dbgBypassConvolver {false};

    //── Async model load ──────────────────────────────────────────────────────
    std::thread              modelLoadThread;
    std::atomic<bool>        modelLoading {false};
    mutable juce::SpinLock   statusLock;
    juce::String             modelStatusMsg;
    juce::File               modelFileOverride;
    juce::File               resolvedModelFile;
    void startAsyncModelLoad();

    //── Preset morph (message thread) ─────────────────────────────────────────
    struct PresetMorph : public juce::Timer
    {
        InfiniteRoomProcessor& owner;
        explicit PresetMorph(InfiniteRoomProcessor& o) : owner(o) {}
        void start(int targetPreset, double seconds);
        void timerCallback() override;
        std::array<float, 7> from {}, to {};   // decay, damping, size, srcX, srcY, micX, micY
        double startMs {0}, durationMs {2000};
    };
    PresetMorph presetMorph { *this };
    void setRoomParams(float decay, float damping, float size, float srcX, float srcY, float micX, float micY);

    //── Export ────────────────────────────────────────────────────────────────
    std::thread              exportThread;
    std::atomic<bool>        exportRunning    {false};
    std::atomic<bool>        exportCancelled  {false};
    std::atomic<float>       exportProgress   {0.f};
    std::atomic<bool>        exportSuccess    {false};
    juce::File               loadedSourceFile;

    //── File player ───────────────────────────────────────────────────────────
    juce::AudioFormatManager formatManager;
    juce::AudioTransportSource transportSource;
    std::unique_ptr<juce::AudioFormatReaderSource> readerSource;
    juce::String loadedFileName;
    bool fileLoop {true};
    std::atomic<bool> userStopped {false};

    //── IR display buffer ─────────────────────────────────────────────────────
    mutable std::atomic<bool>                   newIRAvailable {false};
    mutable juce::SpinLock                      irDisplayLock;
    std::unique_ptr<juce::AudioBuffer<float>>   latestIRForDisplay;   // conditioned, 48 kHz
    std::vector<float>                          decayCurveDb;         // envelope of latestIRForDisplay, dB

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(InfiniteRoomProcessor)
};
