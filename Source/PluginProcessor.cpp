/**
 * PluginProcessor.cpp — Infinite Room Neural Reverb
 *
 * See PluginProcessor.h for the thread map. The important invariants:
 *   • the audio thread never locks or allocates in steady state; the one call it
 *     makes into the convolver's loader (loadImpulseResponse) is wait-free and must
 *     be interleaved with process() per JUCE's docs, which is why it lives here;
 *   • IR generation is throttled (≥100 ms apart, latest change always lands) and
 *     never repeated for an identical feature vector;
 *   • every IR goes through ir::conditionIR() before the convolver: notches for the
 *     generator's upsampler tones, damping as a filter, unit-energy normalisation.
 */

#include "PluginProcessor.h"
#include "PluginEditor.h"
#include "Presets.h"
#include "IRResampler.h"
#include "OfflineRenderer.h"
#include <algorithm>
#include <cmath>

//==============================================================================
static const juce::String kParamDecay     = "decay";
static const juce::String kParamDamping   = "damping";
static const juce::String kParamMix       = "mix";
static const juce::String kParamSrcX      = "src_x";
static const juce::String kParamSrcY      = "src_y";
static const juce::String kParamMicX      = "mic_x";
static const juce::String kParamMicY      = "mic_y";
static const juce::String kParamPredelay  = "predelay";
static const juce::String kParamWidth     = "width";
static const juce::String kParamSize      = "size";
static const juce::String kParamPreset    = "preset";
static const juce::String kParamWetTrim   = "wettrim";
static const juce::String kParamLowCut    = "lowcut";
static const juce::String kParamHighCut   = "highcut";
static const juce::String kParamEqPost    = "eqpost";
static const juce::String kParamModRate   = "modrate";
static const juce::String kParamModDepth  = "moddepth";
static const juce::String kParamShimmer   = "shimmer";
static const juce::String kParamFocus     = "focus";
static const juce::String kParamDucking   = "ducking";
static const juce::String kParamReverse   = "reverse";

static const char* const kModelFileName = "reverb_model_v7.onnx";

// Diagnostic: when INFINITE_ROOM_DUMP_IR names a directory, every generated IR is written there
// as 32-bit float WAV (raw model output and conditioned), so the in-plugin path can be analysed.
static juce::File dumpIRDirectory()
{
    const auto env = juce::SystemStats::getEnvironmentVariable("INFINITE_ROOM_DUMP_IR", {});
    if (env.isEmpty()) return {};
    juce::File dir(env);
    dir.createDirectory();
    return dir.isDirectory() ? dir : juce::File();
}

static void writeFloatWav(const juce::File& f, const juce::AudioBuffer<float>& b, double sr)
{
    f.deleteFile();
    juce::WavAudioFormat fmt;
    std::unique_ptr<juce::FileOutputStream> os(f.createOutputStream());
    if (os == nullptr) return;
    std::unique_ptr<juce::AudioFormatWriter> w(fmt.createWriterFor(os.get(), sr, (unsigned) b.getNumChannels(), 32, {}, 0));
    if (w == nullptr) return;
    os.release();
    w->writeFromAudioSampleBuffer(b, 0, b.getNumSamples());
}

//==============================================================================
static juce::AudioProcessorValueTreeState::ParameterLayout createLayout()
{
    juce::AudioProcessorValueTreeState::ParameterLayout layout;

    layout.add(std::make_unique<juce::AudioParameterFloat>(kParamDecay, "Decay Time",
        juce::NormalisableRange<float>(0.3f, 4.0f, 0.01f, 0.6f), 2.0f, " s"));
    layout.add(std::make_unique<juce::AudioParameterFloat>(kParamDamping, "Damping",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.4f, ""));
    layout.add(std::make_unique<juce::AudioParameterFloat>(kParamMix, "Wet/Dry",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.35f, ""));
    layout.add(std::make_unique<juce::AudioParameterFloat>(kParamSrcX, "Source X",
        juce::NormalisableRange<float>(0.05f, 0.95f, 0.01f), 0.3f));
    layout.add(std::make_unique<juce::AudioParameterFloat>(kParamSrcY, "Source Y",
        juce::NormalisableRange<float>(0.05f, 0.95f, 0.01f), 0.7f));
    layout.add(std::make_unique<juce::AudioParameterFloat>(kParamMicX, "Mic X",
        juce::NormalisableRange<float>(0.05f, 0.95f, 0.01f), 0.7f));
    layout.add(std::make_unique<juce::AudioParameterFloat>(kParamMicY, "Mic Y",
        juce::NormalisableRange<float>(0.05f, 0.95f, 0.01f), 0.3f));
    layout.add(std::make_unique<juce::AudioParameterFloat>(kParamPredelay, "Pre-Delay",
        juce::NormalisableRange<float>(0.0f, 100.0f, 0.1f, 0.5f), 0.0f, " ms"));
    layout.add(std::make_unique<juce::AudioParameterFloat>(kParamWidth, "Stereo Width",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.5f, ""));
    layout.add(std::make_unique<juce::AudioParameterFloat>(kParamSize, "Room Size",
        juce::NormalisableRange<float>(0.5f, 2.0f, 0.01f), 1.0f, "x"));
    // Display-only: records the last applied preset for the UI; never re-applied on state load.
    layout.add(std::make_unique<juce::AudioParameterInt>(kParamPreset, "Preset", 0, kNumPresets - 1, 3,
        juce::AudioParameterIntAttributes().withAutomatable(false)));
    layout.add(std::make_unique<juce::AudioParameterFloat>(kParamWetTrim, "Wet Level",
        juce::NormalisableRange<float>(-24.0f, 12.0f, 0.1f), -6.0f, " dB"));
    layout.add(std::make_unique<juce::AudioParameterFloat>(kParamLowCut, "Low Cut",
        juce::NormalisableRange<float>(20.0f, 2000.0f, 1.0f, 0.3f), 20.0f, " Hz"));
    layout.add(std::make_unique<juce::AudioParameterFloat>(kParamHighCut, "High Cut",
        juce::NormalisableRange<float>(1000.0f, 20000.0f, 10.0f, 0.5f), 20000.0f, " Hz"));
    layout.add(std::make_unique<juce::AudioParameterBool>(kParamEqPost, "EQ Post-Reverb", true));
    layout.add(std::make_unique<juce::AudioParameterFloat>(kParamModRate, "Mod Rate",
        juce::NormalisableRange<float>(0.1f, 5.0f, 0.01f), 1.5f, " Hz"));
    layout.add(std::make_unique<juce::AudioParameterFloat>(kParamModDepth, "Mod Depth",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.0f, ""));
    layout.add(std::make_unique<juce::AudioParameterFloat>(kParamShimmer, "Shimmer",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.0f, ""));
    layout.add(std::make_unique<juce::AudioParameterFloat>(kParamFocus, "Focus",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.0f, ""));
    layout.add(std::make_unique<juce::AudioParameterFloat>(kParamDucking, "Ducking",
        juce::NormalisableRange<float>(0.0f, 1.0f, 0.01f), 0.0f, ""));
    layout.add(std::make_unique<juce::AudioParameterBool>(kParamReverse, "Reverse", false));
    // UI preference stored with the session: animation on/off (reduced motion).
    layout.add(std::make_unique<juce::AudioParameterBool>("uimotion", "UI Motion", true,
        juce::AudioParameterBoolAttributes().withAutomatable(false)));

    return layout;
}

//==============================================================================
InfiniteRoomProcessor::InfiniteRoomProcessor()
    : AudioProcessor(BusesProperties()
          .withInput ("Input",  juce::AudioChannelSet::stereo(), true)
          .withOutput("Output", juce::AudioChannelSet::stereo(), true)),
      parameters(*this, nullptr, "InfiniteRoom", createLayout())
{
    decayParam    = parameters.getRawParameterValue(kParamDecay);
    dampingParam  = parameters.getRawParameterValue(kParamDamping);
    mixParam      = parameters.getRawParameterValue(kParamMix);
    srcXParam     = parameters.getRawParameterValue(kParamSrcX);
    srcYParam     = parameters.getRawParameterValue(kParamSrcY);
    micXParam     = parameters.getRawParameterValue(kParamMicX);
    micYParam     = parameters.getRawParameterValue(kParamMicY);
    predelayParam = parameters.getRawParameterValue(kParamPredelay);
    widthParam    = parameters.getRawParameterValue(kParamWidth);
    sizeParam     = parameters.getRawParameterValue(kParamSize);
    wetTrimParam  = parameters.getRawParameterValue(kParamWetTrim);
    lowCutParam   = parameters.getRawParameterValue(kParamLowCut);
    highCutParam  = parameters.getRawParameterValue(kParamHighCut);
    eqPostParam   = parameters.getRawParameterValue(kParamEqPost);
    modRateParam  = parameters.getRawParameterValue(kParamModRate);
    modDepthParam = parameters.getRawParameterValue(kParamModDepth);
    shimmerParam  = parameters.getRawParameterValue(kParamShimmer);
    focusParam    = parameters.getRawParameterValue(kParamFocus);
    duckingParam  = parameters.getRawParameterValue(kParamDucking);
    reverseParam  = parameters.getRawParameterValue(kParamReverse);

    formatManager.registerBasicFormats();

    try   { onnxEngine = std::make_unique<ONNXEngine>(); }
    catch (...) { onnxEngine = nullptr; }

    resolvedModelFile = findModelFile();
    {
        const auto env = juce::SystemStats::getEnvironmentVariable("INFINITE_ROOM_AUTOPLAY", {});
        if (env.isNotEmpty() && juce::File(env).existsAsFile()) autoplayFile = juce::File(env);
    }
    juce::Logger::writeToLog("InfiniteRoom: model file "
        + (resolvedModelFile.existsAsFile() ? resolvedModelFile.getFullPathName() : juce::String("NOT FOUND")));

    regenTimer.onTimer = [this] { regenTimerTick(); };
    regenTimer.startTimer(kRegenTimerMs);
}

InfiniteRoomProcessor::~InfiniteRoomProcessor()
{
    regenTimer.stopTimer();
    presetMorph.stopTimer();

    exportCancelled.store(true);
    if (exportThread.joinable())    exportThread.join();
    if (modelLoadThread.joinable()) modelLoadThread.join();

    onnxEngine.reset();   // joins the inference thread; no callbacks after this
    // sharedLogger (declared first, destroyed last) uninstalls the global logger only
    // when the last instance in the process goes away.
}

//==============================================================================
InfiniteRoomProcessor::SharedLogger::SharedLogger()
    : logger(juce::File::getSpecialLocation(juce::File::tempDirectory).getChildFile("InfiniteRoom_debug.log"),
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
// Model file lookup
//==============================================================================
juce::File InfiniteRoomProcessor::findModelFile()
{
    auto check = [](const juce::File& dir) -> juce::File
    {
        const auto f = dir.getChildFile(kModelFileName);
        return f.existsAsFile() ? f : juce::File();
    };

    const auto env = juce::SystemStats::getEnvironmentVariable("INFINITE_ROOM_MODEL", {});
    if (env.isNotEmpty())
    {
        const juce::File f(env);
        if (f.existsAsFile()) return f;
    }

    // currentExecutableFile is the plugin DLL when hosted, the exe for standalone/tools.
    const auto exeDir = juce::File::getSpecialLocation(juce::File::currentExecutableFile).getParentDirectory();
    const juce::File candidates[] = {
        exeDir,                                                    // standalone / render tool
        exeDir.getSiblingFile("Resources"),                        // VST3: Contents/x86_64-win → Contents/Resources
        exeDir.getParentDirectory().getSiblingFile("Resources"),   // VST3: legacy <bundle>/Resources
        juce::File(INFINITE_ROOM_SOURCE_DIR).getChildFile("Resources"),   // developer checkout
    };
    for (const auto& dir : candidates)
        if (auto f = check(dir); f != juce::File())
            return f;

    return {};
}

void InfiniteRoomProcessor::setModelFile(const juce::File& f)
{
    modelFileOverride = f;
    resolvedModelFile = f.existsAsFile() ? f : findModelFile();
}

juce::File InfiniteRoomProcessor::getModelFile() const
{
    return resolvedModelFile;
}

//==============================================================================
void InfiniteRoomProcessor::prepareToPlay(double sampleRate, int samplesPerBlock)
{
    currentSampleRate = sampleRate;
    currentBufferSize = samplesPerBlock;

    transportSource.prepareToPlay(samplesPerBlock, sampleRate);

    const bool rateChanged = std::abs(sampleRate - lastPreparedSampleRate) > 0.5;
    if (!neuralIRLoaded.load() || rateChanged)
    {
        // prepare() drops the rooms: the producer regenerates for the new rate (requestRegeneration below).
        convolver.setSynchronous(isNonRealtime());
        convolver.prepare(sampleRate, static_cast<int>(std::ceil(kIRLengthSeconds * sampleRate)) + 256);
        convolver.setFadeSeconds(0.15);
        neuralIRLoaded.store(false);
        neuralIRActive.store(false);
        fallbackGain = 1.0f;
    }
    else
        convolver.reset();   // same rate, rooms kept: only the input history is stale
    setLatencySamples(0);
    lastPreparedSampleRate = sampleRate;
    fallbackFadeStep = 1.0f / static_cast<float>(0.1 * sampleRate);    // 100 ms

    for (auto* s : { &mixSm, &wetTrimSm, &widthSm, &duckSm, &lowCutSm, &highCutSm })
        s->reset(sampleRate, 0.02);
    mixSm.setCurrentAndTargetValue(mixParam->load());
    wetTrimSm.setCurrentAndTargetValue(juce::Decibels::decibelsToGain(wetTrimParam->load()));
    widthSm.setCurrentAndTargetValue(widthParam->load());
    duckSm.setCurrentAndTargetValue(duckingParam->load());
    lowCutSm.setCurrentAndTargetValue(lowCutParam->load());
    highCutSm.setCurrentAndTargetValue(highCutParam->load());

    dcBlockerCoeff = 1.0f - 2.0f * juce::MathConstants<float>::pi * 40.0f / static_cast<float>(sampleRate);
    dcBlockerX1[0] = dcBlockerX1[1] = 0.f;
    dcBlockerY1[0] = dcBlockerY1[1] = 0.f;

    juce::dsp::ProcessSpec spec    { sampleRate, (juce::uint32) samplesPerBlock, 2 };
    juce::dsp::ProcessSpec spec1ch { sampleRate, (juce::uint32) samplesPerBlock, 1 };
    for (int ch = 0; ch < 2; ++ch)
    {
        lowCutFilter[ch].prepare(spec1ch);
        lowCutFilter[ch].setType(juce::dsp::StateVariableTPTFilterType::highpass);
        highCutFilter[ch].prepare(spec1ch);
        highCutFilter[ch].setType(juce::dsp::StateVariableTPTFilterType::lowpass);
    }
    tailMod.prepare(sampleRate, samplesPerBlock);
    shimmerEngine.prepare(sampleRate, samplesPerBlock, 2);
    shimmerSm.reset(sampleRate, 0.05);
    shimmerSm.setCurrentAndTargetValue(shimmerParam->load());
    shimmerHpX[0] = shimmerHpX[1] = shimmerHpY[0] = shimmerHpY[1] = 0.0f;
    harmonicGate.prepare(sampleRate, samplesPerBlock, 2);

    fallbackReverb.prepare(spec);
    fallbackReverb.reset();
    {
        juce::dsp::Reverb::Parameters rp;
        rp.roomSize = 0.5f; rp.damping = 0.5f; rp.wetLevel = 1.0f; rp.dryLevel = 0.0f;
        fallbackReverb.setParameters(rp);
    }

    // Pre-size generously so the oversized-block guard in processBlock never allocates in practice.
    const int bufferCapacity = std::max(2048, 2 * samplesPerBlock);
    dryBuffer.setSize(2, bufferCapacity);
    wetBuffer.setSize(2, bufferCapacity);
    shimmerFeedback.setSize(2, bufferCapacity);
    shimmerFeedback.clear();
    shimmerVoice.setSize(2, bufferCapacity);
    fallbackBuffer.setSize(2, bufferCapacity);
    smMix.assign((size_t) bufferCapacity, 0.0f);
    smWet.assign((size_t) bufferCapacity, 0.0f);
    smDuck.assign((size_t) bufferCapacity, 0.0f);

    const int maxDelay = static_cast<int>(0.1 * sampleRate) + samplesPerBlock + 1;
    for (int ch = 0; ch < 2; ++ch)
        predelayLine[ch].assign(static_cast<size_t>(maxDelay), 0.f);
    predelayWritePos = 0;
    predelayCurrent = predelayTarget = std::min(static_cast<int>(predelayParam->load() * 0.001f * sampleRate), maxDelay - 1);
    predelayFade = 1.0f;
    predelayFadeStep = 1.0f / static_cast<float>(0.03 * sampleRate);   // 30 ms
    duckingEnv = 0.0001f;
    cpuLoadSmoothed = 0.0f;

    // Force the first block to register a parameter change.
    lastDecay = lastDamping = lastSize = -1.f;
    lastSrcX = lastSrcY = lastMicX = lastMicY = -1.f;

    if (onnxEngine && !onnxEngine->isLoaded() && !modelLoading.load())
        startAsyncModelLoad();
    else
        requestRegeneration(true);

    streamSamples.store(0);
    onsetEnvFast = onsetEnvSlow = 0.0f; onsetHoldSamples = 0;
    for (auto& ch : bandLpState) for (auto& v : ch) v = 0.0f;

    if (autoplayFile.existsAsFile() && readerSource == nullptr)
    {
        loadAudioFile(autoplayFile);
        setFileLoop(true);
        filePlay();
    }
}

void InfiniteRoomProcessor::releaseResources()
{
    transportSource.stop();
    transportSource.releaseResources();
}

//==============================================================================
bool InfiniteRoomProcessor::isBusesLayoutSupported(const BusesLayout& layouts) const
{
    if (layouts.getMainOutputChannelSet() != juce::AudioChannelSet::mono()
     && layouts.getMainOutputChannelSet() != juce::AudioChannelSet::stereo())
        return false;

    return layouts.getMainOutputChannelSet() == layouts.getMainInputChannelSet();
}

//==============================================================================
void InfiniteRoomProcessor::processBlock(juce::AudioBuffer<float>& buffer, juce::MidiBuffer& /*midi*/)
{
    juce::ScopedNoDenormals noDenormals;

    const int numSamples = buffer.getNumSamples();
    const int numCh      = std::min(buffer.getNumChannels(), 2);
    if (numSamples == 0 || numCh == 0) return;
    const auto blockStartTicks = juce::Time::getHighResolutionTicks();

    // ── File player: replace input with file audio (standalone use) ──────────
    if (readerSource != nullptr)
    {
        buffer.clear();
        const bool wasPlaying = transportSource.isPlaying();
        juce::AudioSourceChannelInfo info(&buffer, 0, numSamples);
        transportSource.getNextAudioBlock(info);

        if (wasPlaying && !transportSource.isPlaying() && !userStopped.load() && fileLoop)
        {
            transportSource.setPosition(0.0);
            transportSource.start();
        }
        if (!transportSource.isPlaying())
            buffer.clear();
    }

    if (parametersChanged())
        requestRegeneration(false);

    // Offline renders (export, tools, a host's bounce) compute the convolver's tail inline so a
    // faster-than-real-time run stays exact; real time leaves it to the worker thread.
    convolver.setSynchronous(isNonRealtime());

    // Guard against hosts that exceed the block size they announced (allocates once, then never again).
    if (dryBuffer.getNumSamples() < numSamples)
    {
        dryBuffer.setSize(2, numSamples, false, false, true);
        wetBuffer.setSize(2, numSamples, false, false, true);
        fallbackBuffer.setSize(2, numSamples, false, false, true);
        smMix.resize((size_t) numSamples); smWet.resize((size_t) numSamples); smDuck.resize((size_t) numSamples);
    }

    for (int ch = 0; ch < numCh; ++ch)
    {
        dryBuffer.copyFrom(ch, 0, buffer, ch, 0, numSamples);
        wetBuffer.copyFrom(ch, 0, buffer, ch, 0, numSamples);
    }
    dbgDryDb.store(juce::Decibels::gainToDecibels(dryBuffer.getMagnitude(0, numSamples), -100.f));

    // ── Visual meters: dry RMS and transient detection (fast/slow envelope ratio) ─
    {
        const double sr = currentSampleRate.load();
        const float aFast = std::exp(-1.0f / (0.002f * (float) sr));   // 2 ms
        const float aSlow = std::exp(-1.0f / (0.080f * (float) sr));   // 80 ms
        double sumSq = 0.0;
        const int64_t blockStart = streamSamples.load();
        for (int n = 0; n < numSamples; ++n)
        {
            float x = 0.0f;
            for (int ch = 0; ch < numCh; ++ch) x += std::abs(dryBuffer.getSample(ch, n));
            x /= (float) numCh;
            sumSq += (double) x * x;
            onsetEnvFast = std::max(x, onsetEnvFast * aFast);
            onsetEnvSlow = onsetEnvSlow * aSlow + (1.0f - aSlow) * x;
            if (onsetHoldSamples > 0) --onsetHoldSamples;
            else if (onsetEnvFast > 0.02f && onsetEnvFast > 2.5f * onsetEnvSlow)
            {
                const uint32_t i = meters.transientCount.load(std::memory_order_relaxed);
                const int slot = (int) (i % (uint32_t) VisualMeters::kRingSize);
                meters.transientTime[slot].store((double) (blockStart + n) / sr, std::memory_order_relaxed);
                meters.transientLevel[slot].store(onsetEnvFast, std::memory_order_relaxed);
                meters.transientCount.store(i + 1, std::memory_order_release);
                onsetHoldSamples = (int) (0.05 * sr);   // 50 ms refractory
            }
        }
        meters.dryRms.store((float) std::sqrt(sumSq / std::max(1, numSamples)));
    }

    // ── Harmonic gate (Focus): pre-convolver transient suppression ───────────
    const float focusAmt = focusParam->load();
    if (focusAmt > 0.001f)
    {
        juce::AudioBuffer<float> wetView(wetBuffer.getArrayOfWritePointers(), numCh, numSamples);
        harmonicGate.process(wetView, focusAmt);
    }

    // ── Shimmer feedback: the previous block's octave-up wet goes back into the room ────────
    shimmerSm.setTargetValue(shimmerParam->load());
    const bool shimmerActive = shimmerSm.getTargetValue() > 0.001f || shimmerSm.getCurrentValue() > 0.001f;
    if (shimmerActive)
    {
        if (shimmerFeedback.getNumSamples() < numSamples) shimmerFeedback.setSize(2, numSamples, false, true, true);
        if (shimmerVoice.getNumSamples() < numSamples)    shimmerVoice.setSize(2, numSamples, false, false, true);
        // loop gain: the room is unit-energy, the voice near unity, so 0.6 leaves headroom; the
        // soft limiter below bounds the loop for resonant material.
        for (int ch = 0; ch < numCh; ++ch)
        {
            float* w = wetBuffer.getWritePointer(ch);
            const float* fb = shimmerFeedback.getReadPointer(ch);
            for (int n = 0; n < numSamples; ++n)
                w[n] += fb[n] * (0.6f * (ch == 0 ? shimmerSm.getNextValue() : shimmerSm.getCurrentValue()));
        }
        if (numCh == 1) shimmerSm.skip(0);
    }
    else if (shimmerWasActive)
    {
        shimmerFeedback.clear();
        shimmerSm.skip(numSamples);
    }
    else
        shimmerSm.skip(numSamples);

    // ── Reverb core: fallback until the first neural IR is active, then convolver ─
    juce::dsp::AudioBlock<float> wetBlock(wetBuffer.getArrayOfWritePointers(), (size_t) numCh, (size_t) numSamples);
    if (dbgBypassConvolver.load())
    {
        wetBlock.clear();
    }
    else
    {
        const bool neural       = neuralIRLoaded.load();
        const bool wantFallback = fallbackGain > 0.0f;

        if (wantFallback)
        {
            for (int ch = 0; ch < numCh; ++ch)
                fallbackBuffer.copyFrom(ch, 0, wetBuffer, ch, 0, numSamples);
            juce::dsp::AudioBlock<float> fb(fallbackBuffer.getArrayOfWritePointers(), (size_t) numCh, (size_t) numSamples);
            juce::dsp::ProcessContextReplacing<float> ctx(fb);
            fallbackReverb.process(ctx);
        }

        if (neural)
        {
            // Takes a queued room wait-free, plays the current room, crossfades to the next one.
            convolver.process(wetBuffer.getArrayOfWritePointers(), numCh, numSamples);
            if (convolver.hasRoom()) neuralIRActive.store(true);
            else                     wetBlock.clear();
        }
        else
        {
            wetBlock.clear();
        }

        if (wantFallback)
        {
            const float target = neuralIRActive.load() ? 0.0f : 1.0f;
            float g = fallbackGain;
            for (int n = 0; n < numSamples; ++n)
            {
                if (target < g) g = std::max(0.0f, g - fallbackFadeStep);
                for (int ch = 0; ch < numCh; ++ch)
                {
                    float* w = wetBuffer.getWritePointer(ch);
                    w[n] = w[n] * (1.0f - g) + fallbackBuffer.getSample(ch, n) * g;
                }
            }
            fallbackGain = g;
        }
    }

    // ── Shimmer voice: octave-up of the wet; high-passed, soft-limited; heard and fed back ─────
    if (shimmerActive)
    {
        shimmerEngine.renderVoice(wetBuffer.getArrayOfReadPointers(), shimmerVoice.getArrayOfWritePointers(), numCh, numSamples);
        const float R = 1.0f - 2.0f * juce::MathConstants<float>::pi * 180.0f / static_cast<float>(currentSampleRate.load());   // ~180 Hz HP
        const float amt = shimmerSm.getCurrentValue();
        for (int ch = 0; ch < numCh; ++ch)
        {
            float* v  = shimmerVoice.getWritePointer(ch);
            float* fb = shimmerFeedback.getWritePointer(ch);
            float* w  = wetBuffer.getWritePointer(ch);
            float x1 = shimmerHpX[ch], y1 = shimmerHpY[ch];
            for (int n = 0; n < numSamples; ++n)
            {
                const float x = v[n];
                const float y = x - x1 + R * y1;          // one-pole high-pass keeps the loop out of the mud
                x1 = x; y1 = y;
                const float lim = std::tanh(y * 1.4f) * (1.0f / 1.4f);   // soft limiter bounds the loop
                fb[n] = lim;
                w[n] += lim * 0.35f * amt;                 // the voice itself, so the effect is immediate
            }
            shimmerHpX[ch] = x1; shimmerHpY[ch] = y1;
        }
    }
    shimmerWasActive = shimmerActive;

    // ── Visual meters: wet RMS and four bands (one-pole crossovers 250 Hz / 1 kHz / 4 kHz) ─
    {
        const double sr = currentSampleRate.load();
        const float k[3] = { 1.0f - std::exp(-2.0f * juce::MathConstants<float>::pi * 250.0f   / (float) sr),
                             1.0f - std::exp(-2.0f * juce::MathConstants<float>::pi * 1000.0f  / (float) sr),
                             1.0f - std::exp(-2.0f * juce::MathConstants<float>::pi * 4000.0f  / (float) sr) };
        double acc[4] = { 0.0, 0.0, 0.0, 0.0 }, total = 0.0;
        for (int ch = 0; ch < numCh; ++ch)
        {
            const float* w = wetBuffer.getReadPointer(ch);
            float* lp = bandLpState[ch];
            for (int n = 0; n < numSamples; ++n)
            {
                const float x = w[n];
                lp[0] += k[0] * (x - lp[0]);
                lp[1] += k[1] * (x - lp[1]);
                lp[2] += k[2] * (x - lp[2]);
                const float b0 = lp[0], b1 = lp[1] - lp[0], b2 = lp[2] - lp[1], b3 = x - lp[2];
                acc[0] += (double) b0 * b0; acc[1] += (double) b1 * b1; acc[2] += (double) b2 * b2; acc[3] += (double) b3 * b3;
                total += (double) x * x;
            }
        }
        const double norm = 1.0 / std::max(1, numSamples * numCh);
        for (int b = 0; b < 4; ++b) meters.wetBand[b].store((float) std::sqrt(acc[b] * norm));
        meters.wetRms.store((float) std::sqrt(total * norm));
    }

    // ── DC blocker (~40 Hz one-pole highpass) ────────────────────────────────
    for (int ch = 0; ch < numCh; ++ch)
    {
        float* data = wetBuffer.getWritePointer(ch);
        float x1 = dcBlockerX1[ch], y1 = dcBlockerY1[ch];
        const float R = dcBlockerCoeff;
        for (int n = 0; n < numSamples; ++n)
        {
            const float x0 = data[n];
            data[n] = x0 - x1 + R * y1;
            x1 = x0; y1 = data[n];
        }
        dcBlockerX1[ch] = x1; dcBlockerY1[ch] = y1;
    }

    // ── Low / high cut ───────────────────────────────────────────────────────
    if (eqPostParam->load() > 0.5f)
    {
        const float maxHc = static_cast<float>(currentSampleRate.load() * 0.45);
        lowCutSm.setTargetValue(lowCutParam->load());
        highCutSm.setTargetValue(std::min(highCutParam->load(), maxHc));
        for (int start = 0; start < numSamples; start += 16)
        {
            const int len = std::min(16, numSamples - start);
            const float lc = lowCutSm.skip(len);
            const float hc = std::min(highCutSm.skip(len), maxHc);
            for (int ch = 0; ch < numCh; ++ch)
            {
                lowCutFilter[ch].setCutoffFrequency(lc);
                highCutFilter[ch].setCutoffFrequency(hc);
                float* data = wetBuffer.getWritePointer(ch);
                for (int n = start; n < start + len; ++n)
                {
                    data[n] = lowCutFilter[ch].processSample(0, data[n]);
                    data[n] = highCutFilter[ch].processSample(0, data[n]);
                }
            }
        }
    }

    // ── Movement (Rate / Depth): two opposed moving taps on the tail, no dry copy ─────────
    // Always runs (a near-identity at depth 0) so engaging it never switches a delay in or out.
    tailMod.setRate(modRateParam->load());
    tailMod.setDepth(modDepthParam->load());
    tailMod.process(wetBuffer.getArrayOfWritePointers(), numCh, numSamples);

    // ── Pre-delay (extra, on top of the room's own propagation delay) ────────
    // A change of pre-delay crossfades between the old and the new read head over 30 ms.
    {
        const int delayBufSize = static_cast<int>(predelayLine[0].size());
        const int wanted = std::min(static_cast<int>(predelayParam->load() * 0.001f * currentSampleRate.load()), delayBufSize - 1);
        if (wanted != predelayTarget && predelayFade >= 1.0f)
        {
            predelayCurrent = predelayTarget;
            predelayTarget  = wanted;
            predelayFade    = 0.0f;
        }
        {   // always run so the line stays written while pre-delay sits at zero
            int wp = predelayWritePos;
            for (int n = 0; n < numSamples; ++n)
            {
                const float f = predelayFade;
                int rc = wp - predelayCurrent; if (rc < 0) rc += delayBufSize;
                int rt = wp - predelayTarget;  if (rt < 0) rt += delayBufSize;
                for (int ch = 0; ch < numCh; ++ch)
                {
                    float* data = wetBuffer.getWritePointer(ch);
                    const float in = data[n];
                    const float a  = predelayCurrent == 0 ? in : predelayLine[ch][(size_t) rc];
                    const float b  = predelayTarget  == 0 ? in : predelayLine[ch][(size_t) rt];
                    data[n] = a + (b - a) * f;
                    predelayLine[ch][(size_t) wp] = in;
                }
                wp = (wp + 1) % delayBufSize;
                if (predelayFade < 1.0f) predelayFade = std::min(1.0f, predelayFade + predelayFadeStep);
            }
            predelayWritePos = wp;
            if (predelayFade >= 1.0f) predelayCurrent = predelayTarget;
        }
    }

    // ── Stereo width (mid/side on the wet signal; 0.5 = as generated) ────────
    widthSm.setTargetValue(widthParam->load());
    if (numCh == 2)
    {
        float* L = wetBuffer.getWritePointer(0);
        float* R = wetBuffer.getWritePointer(1);
        for (int n = 0; n < numSamples; ++n)
        {
            const float sGain = widthSm.getNextValue() * 2.0f;
            const float m = 0.5f * (L[n] + R[n]);
            const float s = 0.5f * (L[n] - R[n]);
            L[n] = m + s * sGain;
            R[n] = m - s * sGain;
        }
    }
    else
    {
        widthSm.skip(numSamples);
    }

    dbgWetDb.store(juce::Decibels::gainToDecibels(wetBuffer.getMagnitude(0, numSamples), -100.f));

    // ── Mix, ducking, safety clip ────────────────────────────────────────────
    mixSm.setTargetValue(mixParam->load());
    wetTrimSm.setTargetValue(juce::Decibels::decibelsToGain(wetTrimParam->load()));
    duckSm.setTargetValue(duckingParam->load());
    // Per-sample gains, computed once (not once per channel): smoothed mix / wet, and the ducking
    // envelope followed on the channel-mean dry level.
    for (int n = 0; n < numSamples; ++n)
    {
        float absDry = 0.0f;
        for (int ch = 0; ch < numCh; ++ch) absDry += std::abs(dryBuffer.getSample(ch, n));
        absDry /= (float) numCh;
        if (absDry > duckingEnv) duckingEnv += 0.1f    * (absDry - duckingEnv);
        else                     duckingEnv += 0.0005f * (absDry - duckingEnv);
        const float mix  = mixSm.getNextValue();
        const float duck = 1.0f - (duckSm.getNextValue() * std::min(1.0f, duckingEnv * 4.0f));
        smMix[(size_t) n]  = 1.0f - mix;
        smWet[(size_t) n]  = mix * wetTrimSm.getNextValue();
        smDuck[(size_t) n] = duck;
    }

    float outPeak = 0.f;
    for (int ch = 0; ch < numCh; ++ch)
    {
        float* out       = buffer.getWritePointer(ch);
        const float* dry = dryBuffer.getReadPointer(ch);
        const float* wet = wetBuffer.getReadPointer(ch);

        for (int n = 0; n < numSamples; ++n)
        {
            float y = smMix[(size_t) n] * dry[n] + smWet[(size_t) n] * wet[n] * smDuck[(size_t) n];

            // Knee soft clip: bit-exact below |x| = 0.8, tanh-shaped above, ceiling < 1.0.
            const float ay = std::abs(y);
            if (ay > 0.8f)
                y = std::copysign(0.8f + 0.2f * std::tanh((ay - 0.8f) / 0.2f), y);

            out[n] = y;
            outPeak = std::max(outPeak, std::abs(y));
        }
    }
    dbgOutDb.store(outPeak > 1e-7f ? 20.f * std::log10(outPeak) : -100.f);

    streamSamples.fetch_add(numSamples, std::memory_order_relaxed);

    // Audio-thread load: exponential average of block time / block duration.
    {
        const double elapsed  = juce::Time::highResolutionTicksToSeconds(juce::Time::getHighResolutionTicks() - blockStartTicks);
        const double duration = numSamples / std::max(1.0, currentSampleRate.load());
        const float  pct      = static_cast<float>(100.0 * elapsed / duration);
        cpuLoadSmoothed += 0.05f * (pct - cpuLoadSmoothed);
        cpuLoadPercent.store(cpuLoadSmoothed);
    }
}

//==============================================================================
// Parameter change detection (audio thread) and regeneration control
//==============================================================================
bool InfiniteRoomProcessor::parametersChanged()
{
    const float decay   = decayParam->load();
    const float damping = dampingParam->load();
    const float size    = sizeParam->load();
    const float srcX    = srcXParam->load();
    const float srcY    = srcYParam->load();
    const float micX    = micXParam->load();
    const float micY    = micYParam->load();
    const bool  reverse = reverseParam->load() > 0.5f;

    constexpr float kT = 0.005f, kPos = 0.02f;
    const bool changed = std::abs(decay   - lastDecay)   > kT
                      || std::abs(damping - lastDamping) > kT
                      || std::abs(size    - lastSize)    > kT
                      || std::abs(srcX - lastSrcX) > kPos || std::abs(srcY - lastSrcY) > kPos
                      || std::abs(micX - lastMicX) > kPos || std::abs(micY - lastMicY) > kPos
                      || reverse != lastReverse;
    if (changed)
    {
        lastDecay = decay; lastDamping = damping; lastSize = size;
        lastSrcX = srcX; lastSrcY = srcY; lastMicX = micX; lastMicY = micY;
        lastReverse = reverse;
    }
    return changed;
}

void InfiniteRoomProcessor::requestRegeneration(bool force)
{
    if (force) regenForce.store(true);
    regenPending.store(true);
}

ir::Knobs InfiniteRoomProcessor::readKnobs() const
{
    ir::Knobs k;
    k.decaySeconds = decayParam->load();
    k.size         = sizeParam->load();
    k.srcX = srcXParam->load(); k.srcY = srcYParam->load();
    k.micX = micXParam->load(); k.micY = micYParam->load();
    return k;
}

void InfiniteRoomProcessor::regenTimerTick()
{
    convolver.collectGarbage();   // rooms the audio thread has retired
    if (!regenPending.load()) return;
    // Stay pending until the load thread has fully finished (session, warm-up, worker) — otherwise the
    // first block's parameter change and the load thread's forced request both generate the same IR,
    // and the second swap installs a fresh engine that cuts the tail.
    if (onnxEngine == nullptr || !onnxEngine->isLoaded() || modelLoading.load()) return;
    if (regenBusy.load()) return;                                     // one generation in flight at a time

    const auto now = juce::Time::currentTimeMillis();
    if (now - lastGenerationMs < kMinRegenGapMs) return;

    regenPending.store(false);
    const bool force = regenForce.exchange(false);
    lastGenerationMs = now;

    const auto  knobs    = readKnobs();
    const auto  room     = ir::mapKnobsToRoom(knobs);
    const auto  features = ir::roomToFeatures(room);
    const float damping  = dampingParam->load();
    const bool  reverse  = reverseParam->load() > 0.5f;
    const double hostRate = currentSampleRate;

    {
        juce::SpinLock::ScopedLockType sl(roomLock);
        lastRoom = room;
    }
    lastRoomW.store(room.width);
    lastRoomL.store(room.length);

    const bool sameFeatures = !force && lastGeneratedFeatures.has_value()
                           && ir::featuresEqual(*lastGeneratedFeatures, features);
    const bool sameCond = !force
                       && std::abs(lastConditioning.hostRate - hostRate) < 0.5
                       && std::abs(lastConditioning.damping - damping) < 1.0e-4f
                       && lastConditioning.reverse == reverse;
    if (sameFeatures && sameCond) return;

    lastGeneratedFeatures = features;
    lastConditioning = { damping, reverse, hostRate };
    {
        juce::String fv;
        for (float v : features) fv << juce::String(v, 3) << ' ';
        juce::Logger::writeToLog("InfiniteRoom: generate  features [" + fv.trim() + "]  damping " + juce::String(damping, 2)
                                 + (reverse ? "  reverse" : "") + (sameFeatures ? "  (re-condition from cache)" : ""));
    }

    if (sameFeatures)
    {
        // Only damping / reverse / host rate changed: re-condition the cached model output.
        // This runs synchronously on the timer thread (a few tens of ms); acceptable, it is not the audio thread.
        std::optional<juce::AudioBuffer<float>> raw;
        {
            std::lock_guard<std::mutex> lk(cacheMutex);
            if (cachedRawIR.has_value() && ir::featuresEqual(cachedRawFeatures, features))
                raw = *cachedRawIR;
        }
        if (raw.has_value())
        {
            conditionAndHandOff(std::move(*raw), room, damping, reverse, hostRate);
            return;
        }
    }

    regenBusy.store(true);
    onnxEngine->generateIR(features,
        [this, features, room, damping, reverse, hostRate](juce::AudioBuffer<float> raw)
        {
            if (raw.getNumSamples() > 0)
            {
                {
                    std::lock_guard<std::mutex> lk(cacheMutex);
                    cachedRawIR = raw;
                    cachedRawFeatures = features;
                }
                conditionAndHandOff(std::move(raw), room, damping, reverse, hostRate);
            }
            else
            {
                juce::Logger::writeToLog("InfiniteRoom: inference returned no data");
            }
            regenBusy.store(false);
        });
}

void InfiniteRoomProcessor::conditionAndHandOff(juce::AudioBuffer<float> raw48k, const ir::Room& room,
                                                float damping, bool reverse, double hostRate)
{
    if (raw48k.getNumSamples() == 0 || raw48k.getNumChannels() == 0) return;

    const auto dumpDir = dumpIRDirectory();
    const int  dumpIndex = irGeneration.load() + 1;
    if (dumpDir != juce::File())
        writeFloatWav(dumpDir.getChildFile(juce::String::formatted("ir_%03d_raw.wav", dumpIndex)), raw48k, kModelSampleRate);

    ir::ConditionerSettings s;
    s.damping    = damping;
    s.t60Seconds = room.t60;
    s.roomVolume = room.width * room.length * room.height;
    const auto info = ir::conditionIR(raw48k, kModelSampleRate, s);

    if (reverse)
        for (int ch = 0; ch < raw48k.getNumChannels(); ++ch)
        {
            auto* p = raw48k.getWritePointer(ch);
            std::reverse(p, p + raw48k.getNumSamples());
        }

    measuredT60.store(info.t60Estimate);
    irOnsetSamples.store(reverse ? ir::detectOnset(raw48k) : info.onsetSample);

    if (dumpDir != juce::File())
        writeFloatWav(dumpDir.getChildFile(juce::String::formatted("ir_%03d_conditioned.wav", dumpIndex)), raw48k, kModelSampleRate);

    tailStartSeconds.store(info.tailStartSeconds);

    // Envelope for the UI: RMS in 10 ms windows across both channels, dB relative to the peak.
    std::vector<float> curve;
    {
        constexpr int kPoints = 400;
        const int n = raw48k.getNumSamples(), nCh = raw48k.getNumChannels();
        const int win = std::max(1, static_cast<int>(0.010 * kModelSampleRate));
        curve.resize(kPoints);
        double peakE = 1.0e-20;
        for (int i = 0; i < kPoints; ++i)
        {
            const int c = static_cast<int>((i + 0.5) * n / kPoints);
            const int a = std::max(0, c - win / 2), b = std::min(n, c + win / 2);
            double e = 0.0;
            for (int ch = 0; ch < nCh; ++ch)
            {
                const float* d = raw48k.getReadPointer(ch);
                for (int k = a; k < b; ++k) e += static_cast<double>(d[k]) * d[k];
            }
            e /= std::max(1, (b - a) * nCh);
            curve[(size_t) i] = static_cast<float>(e);
            peakE = std::max(peakE, e);
        }
        for (auto& v : curve) v = static_cast<float>(10.0 * std::log10(v / peakE + 1.0e-12));
    }
    {
        juce::SpinLock::ScopedLockType sl(irDisplayLock);
        latestIRForDisplay = std::make_unique<juce::AudioBuffer<float>>(raw48k);
        decayCurveDb = std::move(curve);
        newIRAvailable.store(true);
    }

    IRResampler resampler;
    juce::AudioBuffer<float> hostIR = resampler.resample(raw48k, hostRate);
    if (hostIR.getNumChannels() == 1)
    {
        juce::AudioBuffer<float> stereo(2, hostIR.getNumSamples());
        stereo.copyFrom(0, 0, hostIR, 0, 0, hostIR.getNumSamples());
        stereo.copyFrom(1, 0, hostIR, 0, 0, hostIR.getNumSamples());
        hostIR = std::move(stereo);
    }

    // Partition spectra are computed here, off the audio thread; the convolver takes the finished
    // room wait-free inside process() and fades to it.
    convolver.queueRoom(convolver.buildRoom(hostIR));
    neuralIRLoaded.store(true);
    irGeneration.fetch_add(1);

    juce::Logger::writeToLog(juce::String::formatted(
        "InfiniteRoom: IR ready  room %.1fx%.1fx%.1f m  T60 asked %.2f s  measured %.2f s  onset %d smp  raw peak %.3f  gain %+.1f dB",
        room.width, room.length, room.height, room.t60, info.t60Estimate, info.onsetSample, info.rawPeak, info.appliedGainDb));
}

//==============================================================================
// Presets / morphing (message thread)
//==============================================================================
void InfiniteRoomProcessor::setRoomParams(float decay, float damping, float size,
                                          float srcX, float srcY, float micX, float micY)
{
    auto setParam = [&](const juce::String& id, float val)
    {
        if (auto* p = parameters.getParameter(id))
            p->setValueNotifyingHost(parameters.getParameterRange(id).convertTo0to1(val));
    };
    setParam(kParamDecay,   decay);
    setParam(kParamDamping, damping);
    setParam(kParamSize,    size);
    setParam(kParamSrcX,    srcX);
    setParam(kParamSrcY,    srcY);
    setParam(kParamMicX,    micX);
    setParam(kParamMicY,    micY);
}

void InfiniteRoomProcessor::setPresetParameter(int presetIndex)
{
    if (auto* p = parameters.getParameter(kParamPreset))
        p->setValueNotifyingHost(parameters.getParameterRange(kParamPreset).convertTo0to1((float) presetIndex));
}

int InfiniteRoomProcessor::getPresetParameter() const
{
    if (auto* p = parameters.getRawParameterValue(kParamPreset))
        return juce::jlimit(0, kNumPresets - 1, juce::roundToInt(p->load()));
    return 0;
}

void InfiniteRoomProcessor::applyPresetRoomOnly(int presetIndex)
{
    if (presetIndex < 0 || presetIndex >= kNumPresets) return;
    presetMorph.stopTimer();
    const auto& p = kFactoryPresets[presetIndex];
    setRoomParams(p.decayTime, p.damping, p.size, p.srcX, p.srcY, p.micX, p.micY);
    setPresetParameter(presetIndex);
}

void InfiniteRoomProcessor::applyPreset(int presetIndex)
{
    if (presetIndex < 0 || presetIndex >= kNumPresets) return;
    applyPresetRoomOnly(presetIndex);
    const auto& p = kFactoryPresets[presetIndex];
    auto setParam = [&](const juce::String& id, float val)
    {
        if (auto* param = parameters.getParameter(id))
            param->setValueNotifyingHost(parameters.getParameterRange(id).convertTo0to1(val));
    };
    setParam(kParamMix,      p.mix);
    setParam(kParamPredelay, p.predelay);
    setParam(kParamWidth,    p.width);
}

void InfiniteRoomProcessor::morphToPreset(int targetPresetIndex)
{
    if (targetPresetIndex < 0 || targetPresetIndex >= kNumPresets) return;
    setPresetParameter(targetPresetIndex);
    presetMorph.start(targetPresetIndex, 2.0);
}

void InfiniteRoomProcessor::PresetMorph::start(int targetPreset, double seconds)
{
    const auto& p = kFactoryPresets[targetPreset];
    from = { owner.decayParam->load(), owner.dampingParam->load(), owner.sizeParam->load(),
             owner.srcXParam->load(), owner.srcYParam->load(), owner.micXParam->load(), owner.micYParam->load() };
    to   = { p.decayTime, p.damping, p.size, p.srcX, p.srcY, p.micX, p.micY };
    startMs    = static_cast<double>(juce::Time::currentTimeMillis());
    durationMs = std::max(0.1, seconds) * 1000.0;
    startTimerHz(25);
}

void InfiniteRoomProcessor::PresetMorph::timerCallback()
{
    const double t = (static_cast<double>(juce::Time::currentTimeMillis()) - startMs) / durationMs;
    if (t >= 1.0)
    {
        stopTimer();
        owner.setRoomParams(to[0], to[1], to[2], to[3], to[4], to[5], to[6]);
        return;
    }
    const float a = static_cast<float>(t * t * (3.0 - 2.0 * t));   // smoothstep
    std::array<float, 7> v {};
    for (size_t i = 0; i < v.size(); ++i) v[i] = from[i] + a * (to[i] - from[i]);
    owner.setRoomParams(v[0], v[1], v[2], v[3], v[4], v[5], v[6]);
}

void InfiniteRoomProcessor::updateMorphPad(int pTL, int pTR, int pBL, int pBR, float x, float y)
{
    for (int i : { pTL, pTR, pBL, pBR })
        if (i < 0 || i >= kNumPresets) return;
    presetMorph.stopTimer();

    const auto& TL = kFactoryPresets[pTL];
    const auto& TR = kFactoryPresets[pTR];
    const auto& BL = kFactoryPresets[pBL];
    const auto& BR = kFactoryPresets[pBR];
    auto bilerp = [x, y](float tl, float tr, float bl, float br)
    {
        const float top = tl + x * (tr - tl);
        const float bot = bl + x * (br - bl);
        return top + y * (bot - top);
    };
    setRoomParams(bilerp(TL.decayTime, TR.decayTime, BL.decayTime, BR.decayTime),
                  bilerp(TL.damping,   TR.damping,   BL.damping,   BR.damping),
                  bilerp(TL.size,      TR.size,      BL.size,      BR.size),
                  bilerp(TL.srcX, TR.srcX, BL.srcX, BR.srcX),
                  bilerp(TL.srcY, TR.srcY, BL.srcY, BR.srcY),
                  bilerp(TL.micX, TR.micX, BL.micX, BR.micX),
                  bilerp(TL.micY, TR.micY, BL.micY, BR.micY));
}

//==============================================================================
// Status / info
//==============================================================================
ir::Room InfiniteRoomProcessor::getCurrentRoom() const
{
    juce::SpinLock::ScopedLockType sl(roomLock);
    return lastRoom;
}

juce::String InfiniteRoomProcessor::getModelStatus() const
{
    juce::SpinLock::ScopedTryLockType sl(statusLock);
    if (sl.isLocked()) return modelStatusMsg;
    return {};
}

juce::String InfiniteRoomProcessor::getExecutionProviderName() const
{
    if (onnxEngine == nullptr || !onnxEngine->isLoaded()) return "none";
    switch (onnxEngine->getActiveEP())
    {
        case ONNXEngine::ExecutionProvider::DirectML: return "DirectML";
        case ONNXEngine::ExecutionProvider::CUDA:     return "CUDA";
        case ONNXEngine::ExecutionProvider::CoreML:   return "CoreML";
        default:                                      return "CPU";
    }
}

bool InfiniteRoomProcessor::copyDecayCurveForDisplay(std::vector<float>& dbPoints, int numPoints) const
{
    juce::SpinLock::ScopedTryLockType sl(irDisplayLock);
    if (!sl.isLocked() || decayCurveDb.empty()) return false;
    const int src = static_cast<int>(decayCurveDb.size());
    dbPoints.resize((size_t) std::max(1, numPoints));
    for (int i = 0; i < numPoints; ++i)
    {
        const float pos = (i + 0.5f) * src / numPoints;
        const int j = std::clamp(static_cast<int>(pos), 0, src - 1);
        dbPoints[(size_t) i] = decayCurveDb[(size_t) j];
    }
    return true;
}

bool InfiniteRoomProcessor::copyIRForDisplay(std::vector<float>& outL, std::vector<float>& outR,
                                              int numDisplayPoints) const
{
    juce::SpinLock::ScopedTryLockType sl(irDisplayLock);
    if (!sl.isLocked() || !latestIRForDisplay) return false;

    const int totalSamples = latestIRForDisplay->getNumSamples();
    if (totalSamples == 0 || numDisplayPoints <= 0) return false;

    const int nCh = latestIRForDisplay->getNumChannels();
    outL.resize((size_t) numDisplayPoints);
    outR.resize((size_t) numDisplayPoints);

    const int windowSize = std::max(1, totalSamples / numDisplayPoints);
    const float* srcL = nCh > 0 ? latestIRForDisplay->getReadPointer(0) : nullptr;
    const float* srcR = nCh > 1 ? latestIRForDisplay->getReadPointer(1) : srcL;

    for (int i = 0; i < numDisplayPoints; ++i)
    {
        const int start = i * windowSize;
        const int end   = std::min(start + windowSize, totalSamples);
        float maxL = 0.f, maxR = 0.f;
        for (int j = start; j < end; ++j)
        {
            if (srcL) maxL = std::max(maxL, std::abs(srcL[j]));
            if (srcR) maxR = std::max(maxR, std::abs(srcR[j]));
        }
        outL[(size_t) i] = (srcL && start < totalSamples) ? (srcL[start] >= 0 ? maxL : -maxL) : 0.f;
        outR[(size_t) i] = (srcR && start < totalSamples) ? (srcR[start] >= 0 ? maxR : -maxR) : 0.f;
    }
    return true;
}

//==============================================================================
juce::AudioProcessorEditor* InfiniteRoomProcessor::createEditor()
{
    return new InfiniteRoomEditor(*this);
}

//==============================================================================
void InfiniteRoomProcessor::getStateInformation(juce::MemoryBlock& destData)
{
    auto state = parameters.copyState();
    std::unique_ptr<juce::XmlElement> xml(state.createXml());
    // Display-only diagnostics for hosts and the host test tool; stripped on restore.
    xml->setAttribute("engine", isNeuralIRActive() ? "neural-" + getExecutionProviderName()
                                : (modelLoading.load() ? "loading" : "fallback"));
    xml->setAttribute("runtime", ONNXEngine::getRuntimeInfo().isNotEmpty() ? ONNXEngine::getRuntimeInfo()
                                                                            : ONNXEngine::getRuntimeError());
    copyXmlToBinary(*xml, destData);
}

void InfiniteRoomProcessor::setStateInformation(const void* data, int sizeInBytes)
{
    std::unique_ptr<juce::XmlElement> xml(getXmlFromBinary(data, sizeInBytes));
    if (xml && xml->hasTagName(parameters.state.getType()))
    {
        xml->removeAttribute("engine");
        xml->removeAttribute("runtime");
        parameters.replaceState(juce::ValueTree::fromXml(*xml));
        requestRegeneration(true);
    }
}

//==============================================================================
// Offline export — renders through OfflineRenderer, i.e. the real-time path
//==============================================================================
void InfiniteRoomProcessor::startExport(const juce::File& outFile)
{
    if (!hasFileLoaded() || !loadedSourceFile.existsAsFile()) return;
    if (exportRunning.exchange(true)) return;

    exportCancelled.store(false);
    exportProgress.store(0.f);
    exportSuccess.store(false);

    juce::MemoryBlock state;
    getStateInformation(state);
    const juce::File srcFile = loadedSourceFile;
    const juce::File model   = resolvedModelFile;

    if (exportThread.joinable()) exportThread.join();

    exportThread = std::thread([this, outFile, srcFile, state, model]()
    {
        OfflineRenderer::Options o;
        o.modelFile      = model;
        o.processorState = state;
        o.tailSeconds    = 2.6;
        o.blockSize      = 512;
        {
            juce::AudioFormatManager fm;
            fm.registerBasicFormats();
            std::unique_ptr<juce::AudioFormatReader> reader(fm.createReaderFor(srcFile));
            o.sampleRate = reader ? reader->sampleRate : 48000.0;
        }

        auto res = OfflineRenderer::renderFile(srcFile, o, &exportProgress, &exportCancelled);
        if (res.ok && !exportCancelled.load())
        {
            const float peak = res.audio.getMagnitude(0, res.audio.getNumSamples());
            if (peak > 0.99f) res.audio.applyGain(0.99f / peak);   // safety only; the mix is already sane
            exportSuccess.store(OfflineRenderer::writeWav(outFile, res.audio, res.sampleRate, 24));
        }
        else
        {
            juce::Logger::writeToLog("InfiniteRoom: export failed: " + res.error);
        }
        exportProgress.store(1.f);
        exportRunning.store(false);
    });
}

//==============================================================================
// File player
//==============================================================================
void InfiniteRoomProcessor::loadAudioFile(const juce::File& file)
{
    transportSource.stop();
    transportSource.setSource(nullptr);
    readerSource.reset();

    if (auto* reader = formatManager.createReaderFor(file))
    {
        readerSource = std::make_unique<juce::AudioFormatReaderSource>(reader, true);
        transportSource.setSource(readerSource.get(), 0, nullptr, reader->sampleRate);
        transportSource.prepareToPlay(currentBufferSize, currentSampleRate);
        loadedFileName   = file.getFileName();
        loadedSourceFile = file;
    }
}

void InfiniteRoomProcessor::filePlay()
{
    if (readerSource != nullptr)
    {
        userStopped.store(false);
        transportSource.setPosition(0.0);
        transportSource.start();
    }
}

void InfiniteRoomProcessor::fileStop()
{
    userStopped.store(true);
    transportSource.stop();
    transportSource.setPosition(0.0);
}

void InfiniteRoomProcessor::setFileLoop(bool loop) { fileLoop = loop; }

double InfiniteRoomProcessor::getPlaybackPosition() const
{
    const double len = transportSource.getLengthInSeconds();
    return len <= 0.0 ? 0.0 : transportSource.getCurrentPosition() / len;
}

void InfiniteRoomProcessor::setPlaybackPosition(double normPos)
{
    const double len = transportSource.getLengthInSeconds();
    if (len > 0.0)
        transportSource.setPosition(juce::jlimit(0.0, len, normPos * len));
}

//==============================================================================
// Async model loading
//==============================================================================
void InfiniteRoomProcessor::startAsyncModelLoad()
{
    if (modelLoading.exchange(true)) return;

    const juce::File f = resolvedModelFile;
    auto setStatus = [this](const juce::String& s)
    {
        juce::SpinLock::ScopedLockType sl(statusLock);
        modelStatusMsg = s;
    };
    setStatus(f.existsAsFile() ? "Loading " + f.getFileName() + "..."
                               : "Fallback reverb — model file not found (" + juce::String(kModelFileName) + ")");

    if (modelLoadThread.joinable()) modelLoadThread.join();

    modelLoadThread = std::thread([this, f, setStatus]()
    {
        bool loaded = false;
        juce::String err;
        if (onnxEngine == nullptr)          err = ONNXEngine::getRuntimeError().isNotEmpty() ? ONNXEngine::getRuntimeError()
                                                                                 : juce::String("ONNX Runtime failed to initialise");
        else if (!f.existsAsFile())         err = juce::String("model file not found: ") + kModelFileName;
        else
        {
            loaded = onnxEngine->loadModel(f);
            if (!loaded) err = onnxEngine->getLastLoadError();
        }

        setStatus(loaded ? juce::String() : "Fallback reverb — " + err);
        modelLoading.store(false);
        if (loaded) requestRegeneration(true);
    });
}

//==============================================================================
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new InfiniteRoomProcessor();
}
