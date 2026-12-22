/**
 * RenderMain.cpp — InfiniteRoomRender command-line tool.
 *
 * Renders audio through the real InfiniteRoomProcessor (via OfflineRenderer, the
 * same path the plugin's export uses) and runs a pass/fail acceptance sweep over
 * the twelve factory presets. Analysis (Schroeder T20*3 decay, tail-tone
 * prominence) mirrors tools/analysis/irmetrics.py.
 *
 *   InfiniteRoomRender --help
 *   InfiniteRoomRender --preset <index|name> [--room k=v,...] (--in wav | --signal burst|click|pink [--seconds N]) --out wav [--model onnx] [--sr N] [--block N] [--wav-bits N]
 *   InfiniteRoomRender --sweep --out-dir <dir> [--json <file>] [--model onnx] [--sr N] [--block N]
 *   InfiniteRoomRender --ui-snapshot <out.png> [--preset <index|name>] [--model onnx] [--wait-ir] [--scale 1|2]
 *   InfiniteRoomRender --morph-test --out <wav> [--json <file>] [--model onnx] [--seconds 6] [--rate 10]
 */

#include <JuceHeader.h>
#include "OfflineRenderer.h"
#include "PluginProcessor.h"
#include "ConvTest.h"
#include "Presets.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

namespace
{
constexpr double kPi = 3.14159265358979323846;

// Synchronously dispatch queued messages (timer callbacks included) for the given duration.
// The tool is built with JUCE_MODAL_LOOPS_PERMITTED=1 so the public call is available on every
// platform (the private per-platform queue pump it used before does not exist on macOS).
void pumpMessagesFor (int millisecondsToRunFor)
{
    juce::MessageManager::getInstance()->runDispatchLoopUntil (millisecondsToRunFor);
}

//==============================================================================
// Parameter ids (must match PluginProcessor.cpp)
const juce::String kIdDecay    = "decay";
const juce::String kIdDamping  = "damping";
const juce::String kIdSize     = "size";
const juce::String kIdSrcX     = "src_x";
const juce::String kIdSrcY     = "src_y";
const juce::String kIdMicX     = "mic_x";
const juce::String kIdMicY     = "mic_y";
const juce::String kIdMix      = "mix";
const juce::String kIdWetTrim  = "wettrim";
const juce::String kIdWidth    = "width";
const juce::String kIdPredelay = "predelay";
const juce::String kIdLowCut   = "lowcut";
const juce::String kIdHighCut  = "highcut";
const juce::String kIdReverse  = "reverse";

const juce::StringArray kRoundTripIds {
    kIdDecay, kIdDamping, kIdSize, kIdSrcX, kIdSrcY, kIdMicX, kIdMicY,
    kIdMix, kIdWetTrim, kIdWidth, kIdPredelay, kIdLowCut, kIdHighCut, kIdReverse
};

// --room key -> parameter id
juce::String roomKeyToId (const juce::String& key)
{
    const auto k = key.trim().toLowerCase();
    if (k == "decay")    return kIdDecay;
    if (k == "damping")  return kIdDamping;
    if (k == "size")     return kIdSize;
    if (k == "srcx")     return kIdSrcX;
    if (k == "srcy")     return kIdSrcY;
    if (k == "micx")     return kIdMicX;
    if (k == "micy")     return kIdMicY;
    if (k == "mix")      return kIdMix;
    if (k == "wettrim")  return kIdWetTrim;
    if (k == "width")    return kIdWidth;
    if (k == "predelay") return kIdPredelay;
    if (k == "lowcut")   return kIdLowCut;
    if (k == "highcut")  return kIdHighCut;
    if (k == "reverse")  return kIdReverse;
    return {};
}

//==============================================================================
// Signal generation
//==============================================================================
juce::AudioBuffer<float> makeBurst (double sr, double seconds = 3.5, double burstAt = 0.3,
                                    double burstMs = 20.0, float amp = 0.5f, int seed = 12345)
{
    const int len = juce::jmax (1, (int) std::round (seconds * sr));
    juce::AudioBuffer<float> b (1, len);
    b.clear();

    const int start   = (int) std::round (burstAt * sr);
    const int burstN  = juce::jmax (2, (int) std::round (burstMs * 0.001 * sr));
    juce::Random rng (seed);
    for (int i = 0; i < burstN && (start + i) < len; ++i)
    {
        const float w     = 0.5f * (1.0f - std::cos (2.0f * (float) kPi * (float) i / (float) (burstN - 1)));
        const float noise = rng.nextFloat() * 2.0f - 1.0f;
        b.setSample (0, start + i, amp * w * noise);
    }
    return b;
}

juce::AudioBuffer<float> makeClick (double sr, double seconds = 2.0, double clickAt = 0.05)
{
    const int len = juce::jmax (1, (int) std::round (seconds * sr));
    juce::AudioBuffer<float> b (1, len);
    b.clear();
    const int pos = juce::jlimit (0, len - 1, (int) std::round (clickAt * sr));
    b.setSample (0, pos, 1.0f);
    return b;
}

juce::AudioBuffer<float> makePink (double sr, double seconds = 3.0, float targetRmsDb = -12.0f, int seed = 1305)
{
    const int len = juce::jmax (1, (int) std::round (seconds * sr));
    juce::AudioBuffer<float> b (1, len);
    juce::Random rng (seed);

    // Paul Kellet's refined pink-noise filter.
    float b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
    for (int i = 0; i < len; ++i)
    {
        const float white = rng.nextFloat() * 2.0f - 1.0f;
        b0 = 0.99886f * b0 + white * 0.0555179f;
        b1 = 0.99332f * b1 + white * 0.0750759f;
        b2 = 0.96900f * b2 + white * 0.1538520f;
        b3 = 0.86650f * b3 + white * 0.3104856f;
        b4 = 0.55000f * b4 + white * 0.5329522f;
        b5 = -0.7616f * b5 - white * 0.0168980f;
        const float pink = b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362f;
        b6 = white * 0.115926f;
        b.setSample (0, i, pink * 0.11f);
    }

    double sumsq = 0.0;
    const float* p = b.getReadPointer (0);
    for (int i = 0; i < len; ++i) sumsq += (double) p[i] * (double) p[i];
    const double rms = std::sqrt (sumsq / (double) len);
    const float target = std::pow (10.0f, targetRmsDb / 20.0f);
    if (rms > 1.0e-12) b.applyGain ((float) (target / rms));
    return b;
}

//==============================================================================
// Analysis (mirrors tools/analysis/irmetrics.py)
//==============================================================================
void extractMid (const juce::AudioBuffer<float>& buf, std::vector<float>& out)
{
    const int n = buf.getNumSamples();
    out.resize ((size_t) n);
    const float* L = buf.getReadPointer (0);
    const float* R = buf.getNumChannels() > 1 ? buf.getReadPointer (1) : L;
    for (int i = 0; i < n; ++i) out[(size_t) i] = 0.5f * (L[i] + R[i]);
}

double rmsWindow (const float* x, int n, int start, int len)
{
    double s = 0.0; int cnt = 0;
    for (int i = juce::jmax (0, start); i < start + len && i < n; ++i)
    {
        s += (double) x[i] * (double) x[i];
        ++cnt;
    }
    return cnt > 0 ? std::sqrt (s / (double) cnt) : 0.0;
}

double rmsWindowStereo (const juce::AudioBuffer<float>& buf, int start, int len)
{
    const int n = buf.getNumSamples();
    double s = 0.0; long long cnt = 0;
    for (int ch = 0; ch < buf.getNumChannels(); ++ch)
    {
        const float* x = buf.getReadPointer (ch);
        for (int i = juce::jmax (0, start); i < start + len && i < n; ++i)
        {
            s += (double) x[i] * (double) x[i];
            ++cnt;
        }
    }
    return cnt > 0 ? std::sqrt (s / (double) cnt) : 0.0;
}

// Schroeder T20*3 decay time. NaN if the curve never crosses -25 dB after -5 dB.
double schroederT60 (const float* h, int n, double sr)
{
    if (n < 2) return std::numeric_limits<double>::quiet_NaN();

    std::vector<double> e ((size_t) n);
    double acc = 0.0;
    for (int i = n - 1; i >= 0; --i) { acc += (double) h[i] * (double) h[i]; e[(size_t) i] = acc; }
    const double e0 = e[0] + 1.0e-20;

    int i5 = 0, i25 = 0;
    for (int i = 0; i < n; ++i)
        { if (10.0 * std::log10 (e[(size_t) i] / e0 + 1.0e-20) <= -5.0)  { i5  = i; break; } }
    for (int i = 0; i < n; ++i)
        { if (10.0 * std::log10 (e[(size_t) i] / e0 + 1.0e-20) <= -25.0) { i25 = i; break; } }

    return (i25 > i5) ? (double) (i25 - i5) / sr * 3.0 : std::numeric_limits<double>::quiet_NaN();
}

struct TailTones
{
    double prom6 { 0 }, prom12 { 0 }, prom18 { 0 };
    bool   na { false };
    double rmsDb { -200.0 };
};

// Hann-windowed order-16 FFT of a tail segment; prominence of the 6/12/18 kHz
// bins vs the median of a +-300 Hz neighbourhood. Below -70 dBFS RMS -> n/a.
TailTones tailTones (const std::vector<float>& mid, int segStart, int segLen, double sr)
{
    TailTones r;
    const int n = (int) mid.size();

    double s = 0.0; int cnt = 0;
    for (int i = juce::jmax (0, segStart); i < segStart + segLen && i < n; ++i)
        { s += (double) mid[(size_t) i] * (double) mid[(size_t) i]; ++cnt; }
    const double rms = cnt > 0 ? std::sqrt (s / (double) cnt) : 0.0;
    r.rmsDb = 20.0 * std::log10 (rms + 1.0e-20);
    if (r.rmsDb < -70.0) { r.na = true; return r; }

    const int order   = 16;
    const int fftSize = 1 << order;
    juce::dsp::FFT fft (order);

    std::vector<float> data ((size_t) fftSize * 2, 0.0f);
    int useLen = std::min (segLen, fftSize);
    useLen = std::min (useLen, n - juce::jmax (0, segStart));
    for (int i = 0; i < useLen; ++i)
    {
        const float w = useLen > 1 ? 0.5f * (1.0f - std::cos (2.0f * (float) kPi * (float) i / (float) (useLen - 1))) : 1.0f;
        data[(size_t) i] = mid[(size_t) (segStart + i)] * w;
    }
    fft.performRealOnlyForwardTransform (data.data());

    const int nbins = fftSize / 2 + 1;
    std::vector<float> spec ((size_t) nbins);
    for (int k = 0; k < nbins; ++k)
    {
        const float re = data[(size_t) (2 * k)], im = data[(size_t) (2 * k + 1)];
        spec[(size_t) k] = 20.0f * std::log10 (std::sqrt (re * re + im * im) + 1.0e-12f);
    }

    const double binHz = sr / (double) fftSize;
    const int    kN    = juce::jmax (1, (int) (300.0 / binHz));

    auto prom = [&] (double f) -> double
    {
        const int bin = (int) std::lround (f / binHz);
        if (bin < 0 || bin >= nbins) return -std::numeric_limits<double>::infinity();
        const int lo = juce::jmax (0, bin - kN), hi = juce::jmin (nbins, bin + kN);
        std::vector<float> nb (spec.begin() + lo, spec.begin() + hi);
        if (nb.empty()) return 0.0;
        std::sort (nb.begin(), nb.end());
        const size_t m = nb.size();
        const double med = (m % 2 != 0) ? (double) nb[m / 2]
                                        : 0.5 * ((double) nb[m / 2 - 1] + (double) nb[m / 2]);
        return (double) spec[(size_t) bin] - med;
    };

    r.prom6  = prom (6000.0);
    r.prom12 = prom (12000.0);
    r.prom18 = prom (18000.0);
    return r;
}

double peakDb (const juce::AudioBuffer<float>& buf)
{
    const float peak = buf.getMagnitude (0, buf.getNumSamples());
    return peak > 1.0e-9f ? 20.0 * std::log10 ((double) peak) : -200.0;
}

//==============================================================================
// State building
//==============================================================================
juce::MemoryBlock buildState (int presetIndex,
                              const std::vector<std::pair<juce::String, float>>& overrides)
{
    InfiniteRoomProcessor p;
    p.getPresets().apply (presetIndex);
    for (const auto& ov : overrides)
    {
        if (auto* param = p.getParameters().getParameter (ov.first))
            param->setValueNotifyingHost (p.getParameters().getParameterRange (ov.first).convertTo0to1 (ov.second));
    }
    juce::MemoryBlock mb;
    p.getStateInformation (mb);
    return mb;
}

bool stateRoundTrips (int presetIndex)
{
    InfiniteRoomProcessor a, b;
    a.getPresets().apply (presetIndex);
    juce::MemoryBlock mb;
    a.getStateInformation (mb);
    b.setStateInformation (mb.getData(), (int) mb.getSize());

    for (const auto& id : kRoundTripIds)
    {
        auto* pa = a.getParameters().getRawParameterValue (id);
        auto* pb = b.getParameters().getRawParameterValue (id);
        if (pa == nullptr || pb == nullptr) return false;
        if (std::abs (pa->load() - pb->load()) > 1.0e-4f) return false;
    }
    return true;
}

//==============================================================================
// Argument helpers
//==============================================================================
bool hasFlag (const juce::StringArray& a, const juce::String& f) { return a.contains (f); }

juce::String optValue (const juce::StringArray& a, const juce::String& f, const juce::String& def = {})
{
    const int i = a.indexOf (f);
    return (i >= 0 && i + 1 < a.size()) ? a[i + 1] : def;
}

juce::var jnum (double v)   // valid-JSON number, or null for non-finite
{
    return std::isfinite (v) ? juce::var (v) : juce::var();
}

juce::String fmt (double v, int dp = 2)
{
    return std::isfinite (v) ? juce::String (v, dp) : juce::String ("nan");
}

//==============================================================================
void printHelp()
{
    std::cout <<
        "InfiniteRoomRender — offline render / acceptance sweep for Infinite Room\n\n"
        "Usage:\n"
        "  --help\n"
        "  --preset <index|name> [--room k=v,...] (--in <wav> | --signal burst|click|pink [--seconds N])\n"
        "           --out <wav> [--model <onnx>] [--sr 48000] [--block 512] [--wav-bits 24]\n"
        "  --sweep --out-dir <dir> [--json <file>] [--model <onnx>] [--sr 48000] [--block 512]\n"
        "  --ui-snapshot <out.png> [--preset <index|name>] [--model <onnx>] [--wait-ir] [--scale 1|2]\n"
        "  --morph-test --out <wav> [--json <file>] [--model <onnx>] [--seconds 6] [--rate 10]\n\n"
        "Presets (index name):\n";
    for (int i = 0; i < kNumPresets; ++i)
        std::cout << "  " << i << "  " << kFactoryPresets[i].name << "\n";
    std::cout << "\n--room keys: decay,damping,size,srcx,srcy,micx,micy,mix,wettrim,width,predelay,lowcut,highcut,reverse\n";
    std::cout.flush();
}

//==============================================================================
// --preset
//==============================================================================
int resolvePreset (const juce::String& s)
{
    if (s.containsOnly ("0123456789"))
    {
        const int idx = s.getIntValue();
        return (idx >= 0 && idx < kNumPresets) ? idx : -1;
    }
    return findPresetByName (s.toStdString());
}

int runPreset (const juce::StringArray& args)
{
    const juce::String presetArg = optValue (args, "--preset");
    const int preset = resolvePreset (presetArg);
    if (preset < 0)
    {
        std::cout << "error: unknown preset '" << presetArg << "'\n";
        return 2;
    }

    const juce::String outPath = optValue (args, "--out");
    if (outPath.isEmpty())
    {
        std::cout << "error: --out <wav> is required\n";
        return 2;
    }

    const double sr    = optValue (args, "--sr",    "48000").getDoubleValue();
    const int    block = optValue (args, "--block", "512").getIntValue();
    const int    bits  = optValue (args, "--wav-bits", "24").getIntValue();
    const juce::String modelArg = optValue (args, "--model");

    // Overrides from --room decay=..,damping=..
    std::vector<std::pair<juce::String, float>> overrides;
    const juce::String room = optValue (args, "--room");
    if (room.isNotEmpty())
    {
        juce::StringArray pairs;
        pairs.addTokens (room, ",", "");
        for (auto& kv : pairs)
        {
            const int eq = kv.indexOfChar ('=');
            if (eq <= 0) continue;
            const juce::String id = roomKeyToId (kv.substring (0, eq));
            if (id.isEmpty()) { std::cout << "warning: unknown --room key '" << kv.substring (0, eq) << "'\n"; continue; }
            overrides.emplace_back (id, kv.substring (eq + 1).getFloatValue());
        }
    }

    OfflineRenderer::Options o;
    o.sampleRate      = sr;
    o.blockSize       = block;
    o.tailSeconds     = 2.5;
    o.requireNeuralIR = true;
    if (modelArg.isNotEmpty()) o.modelFile = juce::File (modelArg);
    o.processorState  = buildState (preset, overrides);

    OfflineRenderer::Result res;
    const juce::String inPath = optValue (args, "--in");
    if (inPath.isNotEmpty())
    {
        std::cout << "Rendering " << inPath << " through preset " << preset
                  << " (" << kFactoryPresets[preset].name << ")...\n" << std::flush;
        res = OfflineRenderer::renderFile (juce::File (inPath), o);
    }
    else
    {
        const juce::String signal = optValue (args, "--signal", "burst");
        const double seconds = optValue (args, "--seconds", "0").getDoubleValue();
        juce::AudioBuffer<float> dry;
        if (signal == "click")      dry = makeClick (sr, seconds > 0 ? seconds : 2.0);
        else if (signal == "pink")  dry = makePink  (sr, seconds > 0 ? seconds : 3.0);
        else                        dry = makeBurst (sr, seconds > 0 ? seconds : 3.5);

        std::cout << "Rendering " << signal << " (" << (dry.getNumSamples() / sr)
                  << " s) through preset " << preset << " (" << kFactoryPresets[preset].name << ")...\n" << std::flush;
        res = OfflineRenderer::render (dry, o);
    }

    if (! res.ok)
    {
        std::cout << "error: render failed: " << res.error << "\n";
        return 1;
    }

    if (! OfflineRenderer::writeWav (juce::File (outPath), res.audio, res.sampleRate, bits))
    {
        std::cout << "error: could not write " << outPath << "\n";
        return 1;
    }

    std::cout << "Wrote " << outPath << "\n"
              << "  EP=" << res.executionProvider
              << "  wait=" << fmt (res.secondsWaitedForIR, 2) << "s"
              << "  irGen=" << res.irGeneration
              << "  targetT60=" << fmt (res.targetT60, 2) << "s"
              << "  measT60=" << fmt (res.measuredT60, 2) << "s"
              << "  latency=" << res.reportedLatency
              << "  peak=" << fmt (peakDb (res.audio), 1) << "dB\n" << std::flush;
    return 0;
}

//==============================================================================
// --sweep
//==============================================================================
struct PresetResult
{
    int    index { 0 };
    juce::String name;
    juce::String ep;
    double waited { 0 };
    int    irGen { 0 };
    int    latency { 0 };

    double targetT60 { 0 }, measT60 { 0 }, schroeder { 0 };
    double g1Db { 0 };            bool g1Applicable { false };
    double g3Db { 0 };
    TailTones tail;

    bool ok { false };
    juce::String error;

    bool g1Pass { false }, g2Pass { false }, g3Pass { false };
    bool g4Pass { false }, g5Pass { false }, g6Pass { false };
};

int runSweep (const juce::StringArray& args)
{
    const juce::String outDir = optValue (args, "--out-dir");
    if (outDir.isEmpty())
    {
        std::cout << "error: --sweep requires --out-dir <dir>\n";
        return 2;
    }
    const juce::File dir (outDir);
    dir.createDirectory();

    const double sr    = optValue (args, "--sr",    "48000").getDoubleValue();
    const int    block = optValue (args, "--block", "512").getIntValue();
    const juce::String modelArg = optValue (args, "--model");
    const juce::String jsonPath = optValue (args, "--json");

    const juce::File modelFile = modelArg.isNotEmpty() ? juce::File (modelArg) : juce::File();

    const auto burst = makeBurst (sr, 3.5);
    const auto pink  = makePink  (sr, 3.0, -12.0f);

    const std::vector<std::pair<juce::String, float>> gateOverrides {
        { kIdDamping, 0.0f }, { kIdMix, 1.0f }, { kIdWetTrim, 0.0f },
        { kIdWidth, 0.5f }, { kIdPredelay, 0.0f }
    };

    const int burstSample = (int) std::lround (0.3 * sr);
    const int win20        = juce::jmax (2, (int) std::lround (0.02 * sr));

    std::vector<PresetResult> results;
    const int totalSteps = kNumPresets * 3;
    int step = 0;

    auto mkOpts = [&] (const juce::MemoryBlock& state, double tail)
    {
        OfflineRenderer::Options o;
        o.sampleRate      = sr;
        o.blockSize       = block;
        o.tailSeconds     = tail;
        o.requireNeuralIR = true;
        o.modelFile       = modelFile;
        o.processorState  = state;
        return o;
    };

    for (int i = 0; i < kNumPresets; ++i)
    {
        PresetResult pr;
        pr.index = i;
        pr.name  = kFactoryPresets[i].name;
        pr.g1Applicable = (i == 6 || i == 7);   // Cathedral, Ambient Space (T60 >= 3.5 s)

        // (a) listen render — preset as-is, written to disk
        std::cout << "[" << (++step) << "/" << totalSteps << "] preset " << i
                  << " " << pr.name << " — listen render...\n" << std::flush;
        auto resListen = OfflineRenderer::render (burst, mkOpts (buildState (i, {}), 0.5));
        if (resListen.ok)
        {
            juce::String safe = pr.name.replaceCharacter (' ', '_').retainCharacters (
                "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_");
            const juce::File wav = dir.getChildFile (juce::String (i).paddedLeft ('0', 2) + "_" + safe + ".wav");
            OfflineRenderer::writeWav (wav, resListen.audio, resListen.sampleRate, 24);
        }

        // (b) gate render — measurement overrides
        std::cout << "[" << (++step) << "/" << totalSteps << "] preset " << i
                  << " " << pr.name << " — gate render...\n" << std::flush;
        auto resGate = OfflineRenderer::render (burst, mkOpts (buildState (i, gateOverrides), 0.5));

        // (c) loudness render — pink noise, measurement overrides
        std::cout << "[" << (++step) << "/" << totalSteps << "] preset " << i
                  << " " << pr.name << " — loudness render...\n" << std::flush;
        auto resLoud = OfflineRenderer::render (pink, mkOpts (buildState (i, gateOverrides), 0.5));

        if (! resGate.ok || ! resLoud.ok)
        {
            pr.error = resGate.ok ? resLoud.error : resGate.error;
            pr.g6Pass = stateRoundTrips (i);
            results.push_back (pr);
            std::cout << "  render error: " << pr.error << "\n" << std::flush;
            continue;
        }

        pr.ok        = true;
        pr.ep        = resGate.executionProvider;
        pr.waited    = resGate.secondsWaitedForIR;
        pr.irGen     = resGate.irGeneration;
        pr.latency   = resGate.reportedLatency;
        pr.targetT60 = resGate.targetT60;
        pr.measT60   = resGate.measuredT60;

        std::vector<float> mid;
        extractMid (resGate.audio, mid);
        const int n = (int) mid.size();

        // G1 tail-alive
        const double rmsEarly = rmsWindow (mid.data(), n, (int) std::lround ((0.3 + 0.02) * sr), win20);
        const double rmsLate  = rmsWindow (mid.data(), n, (int) std::lround ((0.3 + 1.50) * sr), win20);
        pr.g1Db = 20.0 * std::log10 ((rmsLate + 1.0e-20) / (rmsEarly + 1.0e-20));
        pr.g1Pass = (! pr.g1Applicable) || (pr.g1Db > -40.0);

        // G2 decay (processor value; Schroeder cross-check)
        pr.schroeder = (burstSample < n) ? schroederT60 (mid.data() + burstSample, n - burstSample, sr)
                                         : std::numeric_limits<double>::quiet_NaN();
        pr.g2Pass = std::isfinite (pr.targetT60) && pr.targetT60 > 0.0
                 && std::abs (pr.measT60 - pr.targetT60) <= std::max (0.25 * pr.targetT60, 0.12);   // 25 %, or 0.12 s for sub-half-second rooms

        // G4 tail tones
        pr.tail = tailTones (mid, (int) std::lround ((0.3 + 0.5) * sr), (int) std::lround (1.35 * sr), sr);
        pr.g4Pass = pr.tail.na
                 || (std::max ({ pr.tail.prom6, pr.tail.prom12, pr.tail.prom18 }) < 15.0);

        // G5 latency
        pr.g5Pass = (pr.latency == 0);

        // G3 loudness
        const int ls = (int) std::lround (1.0 * sr), le = (int) std::lround (3.0 * sr);
        const double outRms = rmsWindowStereo (resLoud.audio, ls, le - ls);
        const double dryRms = rmsWindow (pink.getReadPointer (0), pink.getNumSamples(), ls, le - ls);
        pr.g3Db = 20.0 * std::log10 ((outRms + 1.0e-20) / (dryRms + 1.0e-20));
        pr.g3Pass = std::abs (pr.g3Db) <= 3.0;

        // G6 state round-trip
        pr.g6Pass = stateRoundTrips (i);

        results.push_back (pr);
    }

    //── Table ─────────────────────────────────────────────────────────────────
    std::cout << "\n";
    std::cout << "idx name                 EP        tgtT60 measT60 schro  G1dB   G2 G3dB   G4prom(6/12/18k)      G5 G6\n";
    std::cout << "--- -------------------- --------- ------ ------- ------ ------ -- ------ --------------------- -- --\n";
    for (const auto& r : results)
    {
        auto pf = [] (bool b) { return juce::String (b ? "P " : "F "); };

        juce::String g4;
        if (r.tail.na)
            g4 = juce::String ("n/a").paddedRight (' ', 21);
        else
            g4 = (fmt (r.tail.prom6, 1) + juce::String ("/") + fmt (r.tail.prom12, 1)
                  + juce::String ("/") + fmt (r.tail.prom18, 1)).paddedRight (' ', 21);

        const juce::String g1col = r.g1Applicable
            ? fmt (r.g1Db, 1)
            : (juce::String ("(") + fmt (r.g1Db, 0) + juce::String (")"));

        juce::String row;
        row << juce::String (r.index).paddedRight (' ', 3) << " "
            << r.name.paddedRight (' ', 20)  << " "
            << r.ep.paddedRight (' ', 9)     << " "
            << fmt (r.targetT60, 2).paddedLeft (' ', 6) << " "
            << fmt (r.measT60, 2).paddedLeft (' ', 7)   << " "
            << fmt (r.schroeder, 2).paddedLeft (' ', 6) << " "
            << g1col.paddedLeft (' ', 6)     << " "
            << pf (r.g2Pass)
            << fmt (r.g3Db, 1).paddedLeft (' ', 6) << " "
            << g4 << " "
            << pf (r.g5Pass)
            << pf (r.g6Pass);
        if (! r.ok)
            row << "  ERR: " << r.error;

        std::cout << row.toStdString() << "\n";
    }
    std::cout << std::flush;

    //── Per-gate PASS/FAIL ────────────────────────────────────────────────────
    auto allPass = [&] (bool PresetResult::* member) {
        for (const auto& r : results) if (! (r.*member)) return false;
        return true;
    };
    const bool g1 = allPass (&PresetResult::g1Pass);
    const bool g2 = allPass (&PresetResult::g2Pass);
    const bool g3 = allPass (&PresetResult::g3Pass);
    const bool g4 = allPass (&PresetResult::g4Pass);
    const bool g5 = allPass (&PresetResult::g5Pass);
    const bool g6 = allPass (&PresetResult::g6Pass);

    auto line = [] (const char* name, bool ok) {
        std::cout << (ok ? "PASS" : "FAIL") << "  " << name << "\n";
    };
    std::cout << "\n";
    line ("G1 tail-alive (Cathedral & Ambient Space wet RMS ratio > -40 dB)", g1);
    line ("G2 decay      (|measuredT60 - targetT60| <= max(0.25*targetT60, 0.12 s))", g2);
    line ("G3 loudness   (pink RMS within +-3 dB of dry)",                     g3);
    line ("G4 tail tones (6/12/18 kHz prominence < +15 dB, or n/a)",          g4);
    line ("G5 latency    (reportedLatency == 0)",                              g5);
    line ("G6 state      (14 params round-trip within 1e-4)",                  g6);

    const bool allOk = g1 && g2 && g3 && g4 && g5 && g6;
    std::cout << "\n" << (allOk ? "SWEEP PASS" : "SWEEP FAIL") << "\n" << std::flush;

    //── JSON ──────────────────────────────────────────────────────────────────
    if (jsonPath.isNotEmpty())
    {
        juce::var root (new juce::DynamicObject());
        auto* ro = root.getDynamicObject();
        ro->setProperty ("sampleRate", sr);
        ro->setProperty ("blockSize", block);

        juce::Array<juce::var> arr;
        for (const auto& r : results)
        {
            juce::var pv (new juce::DynamicObject());
            auto* o = pv.getDynamicObject();
            o->setProperty ("index", r.index);
            o->setProperty ("name", r.name);
            o->setProperty ("ok", r.ok);
            o->setProperty ("error", r.error);
            o->setProperty ("executionProvider", r.ep);
            o->setProperty ("secondsWaitedForIR", jnum (r.waited));
            o->setProperty ("irGeneration", r.irGen);
            o->setProperty ("reportedLatency", r.latency);
            o->setProperty ("targetT60", jnum (r.targetT60));
            o->setProperty ("measuredT60", jnum (r.measT60));
            o->setProperty ("schroederT60_crosscheck", jnum (r.schroeder));
            o->setProperty ("g1_tail_db", jnum (r.g1Db));
            o->setProperty ("g1_applicable", r.g1Applicable);
            o->setProperty ("g1_pass", r.g1Pass);
            o->setProperty ("g2_pass", r.g2Pass);
            o->setProperty ("g3_loudness_db", jnum (r.g3Db));
            o->setProperty ("g3_pass", r.g3Pass);
            o->setProperty ("g4_prom_6k", jnum (r.tail.prom6));
            o->setProperty ("g4_prom_12k", jnum (r.tail.prom12));
            o->setProperty ("g4_prom_18k", jnum (r.tail.prom18));
            o->setProperty ("g4_tail_rms_db", jnum (r.tail.rmsDb));
            o->setProperty ("g4_na", r.tail.na);
            o->setProperty ("g4_pass", r.g4Pass);
            o->setProperty ("g5_pass", r.g5Pass);
            o->setProperty ("g6_pass", r.g6Pass);
            arr.add (pv);
        }
        ro->setProperty ("presets", arr);

        juce::var gates (new juce::DynamicObject());
        auto* go = gates.getDynamicObject();
        go->setProperty ("G1", g1); go->setProperty ("G2", g2); go->setProperty ("G3", g3);
        go->setProperty ("G4", g4); go->setProperty ("G5", g5); go->setProperty ("G6", g6);
        ro->setProperty ("gates", gates);
        ro->setProperty ("pass", allOk);

        juce::File jf (jsonPath);
        jf.getParentDirectory().createDirectory();
        jf.replaceWithText (juce::JSON::toString (root));
        std::cout << "wrote " << jsonPath << "\n" << std::flush;
    }

    return allOk ? 0 : 1;
}

//==============================================================================
// --ui-snapshot
//==============================================================================
int runUiSnapshot (const juce::StringArray& args)
{
    const juce::String outPath = optValue (args, "--ui-snapshot");
    if (outPath.isEmpty())
    {
        std::cout << "error: --ui-snapshot <out.png> is required\n";
        return 2;
    }

    const double sr    = 48000.0;
    const int    block = 512;

    int scale = optValue (args, "--scale", "1").getIntValue();
    if (scale != 1 && scale != 2) scale = 1;

    // --as-standalone: make the editor show its standalone footer (file player bar).
    if (args.contains ("--as-standalone"))
        juce::AudioProcessor::setTypeOfNextNewPlugin (juce::AudioProcessor::wrapperType_Standalone);
    auto processor = std::make_unique<InfiniteRoomProcessor>();

    const juce::String modelArg = optValue (args, "--model");
    if (modelArg.isNotEmpty())
        processor->getRooms().setModelFile (juce::File (modelArg));

    const juce::String presetArg = optValue (args, "--preset");
    if (presetArg.isNotEmpty())
    {
        const int preset = resolvePreset (presetArg);
        if (preset < 0)
        {
            std::cout << "error: unknown preset '" << presetArg << "'\n";
            return 2;
        }
        processor->getPresets().apply (preset);
        std::cout << "Applied preset " << preset << " (" << kFactoryPresets[preset].name << ")\n" << std::flush;
    }

    processor->setPlayConfigDetails (2, 2, sr, block);
    processor->setNonRealtime (true);
    processor->prepareToPlay (sr, block);

    if (hasFlag (args, "--wait-ir"))
    {
        std::cout << "Waiting for neural IR..." << std::flush;
        juce::AudioBuffer<float> buf (2, block);
        juce::MidiBuffer midi;
        const double timeoutSec = 30.0;
        const auto startMs = juce::Time::getMillisecondCounterHiRes();
        double waited = 0.0;
        while (! processor->isNeuralRoomPlaying())
        {
            buf.clear();
            midi.clear();
            processor->processBlock (buf, midi);
            pumpMessagesFor (5);
            waited = (juce::Time::getMillisecondCounterHiRes() - startMs) / 1000.0;
            if (waited >= timeoutSec) break;
        }
        std::cout << " " << (processor->isNeuralRoomPlaying() ? "active" : "TIMEOUT")
                  << " after " << fmt (waited, 2) << "s\n" << std::flush;
    }

    std::unique_ptr<juce::AudioProcessorEditor> editor (processor->createEditor());
    if (editor == nullptr)
    {
        std::cout << "error: processor->createEditor() returned null\n";
        return 1;
    }

    editor->setVisible (true);

    // Pump the message loop so the editor's timers run (>=15 ticks at 30 Hz).
    for (int i = 0; i < 16; ++i)
        pumpMessagesFor (33);

    const auto bounds = editor->getLocalBounds();
    std::cout << "Editor size: " << bounds.getWidth() << " x " << bounds.getHeight()
              << " (scale " << scale << ")\n" << std::flush;

    juce::Image snapshot = editor->createComponentSnapshot (bounds, false, (float) scale);

    if (! snapshot.isValid() || snapshot.getWidth() == 0 || snapshot.getHeight() == 0)
    {
        std::cout << "createComponentSnapshot produced an empty image; falling back to paintEntireComponent\n" << std::flush;
        snapshot = juce::Image (juce::Image::ARGB,
                                juce::jmax (1, bounds.getWidth()  * scale),
                                juce::jmax (1, bounds.getHeight() * scale),
                                true);
        juce::Graphics g (snapshot);
        if (scale != 1)
            g.addTransform (juce::AffineTransform::scale ((float) scale));
        editor->paintEntireComponent (g, true);
    }

    const juce::File outFile (outPath);
    outFile.getParentDirectory().createDirectory();
    outFile.deleteFile();

    juce::PNGImageFormat png;
    juce::FileOutputStream stream (outFile);
    if (! stream.openedOk())
    {
        std::cout << "error: could not open " << outPath << " for writing\n";
        editor = nullptr;
        return 1;
    }
    const bool wrote = png.writeImageToStream (snapshot, stream);
    stream.flush();

    // Destroy the editor before the processor goes out of scope.
    editor = nullptr;

    if (! wrote)
    {
        std::cout << "error: failed to write PNG to " << outPath << "\n";
        return 1;
    }

    std::cout << "Wrote " << outFile.getFullPathName()
              << " (" << snapshot.getWidth() << " x " << snapshot.getHeight()
              << ", " << outFile.getSize() << " bytes)\n" << std::flush;
    return 0;
}

//==============================================================================
// --morph-test
//==============================================================================
// Measures wet-level smoothness while the morph pad is dragged. The room
// generator and its crossfades are wall-clock processes (a HighResolutionTimer
// on its own thread throttles regeneration to ~10 Hz and the convolver fades
// over 150 ms), so the run is paced near real time: one 512-sample block
// (~10.7 ms of stream time) followed by a ~10 ms sleep, so wall time advances
// roughly with stream time.
int runMorphTest (const juce::StringArray& args)
{
    const juce::String outPath = optValue (args, "--out");
    if (outPath.isEmpty())
    {
        std::cout << "error: --morph-test requires --out <wav>\n";
        return 2;
    }

    const juce::String jsonPath = optValue (args, "--json");
    const juce::String modelArg = optValue (args, "--model");
    const double seconds = juce::jmax (1.0, optValue (args, "--seconds", "6").getDoubleValue());
    const double rate    = juce::jlimit (0.5, 100.0, optValue (args, "--rate", "10").getDoubleValue());

    const double sr    = 48000.0;
    const int    block = 512;

    // Four corners of the pad drag (Presets.h indices): TL=0, TR=2, BL=6, BR=11.
    constexpr int kTL = 0, kTR = 2, kBL = 6, kBR = 11;

    InfiniteRoomProcessor processor;
    if (modelArg.isNotEmpty())
        processor.getRooms().setModelFile (juce::File (modelArg));

    processor.getPresets().apply (6);
    auto setParam = [&] (const juce::String& id, float v)
    {
        if (auto* p = processor.getParameters().getParameter (id))
            p->setValueNotifyingHost (processor.getParameters().getParameterRange (id).convertTo0to1 (v));
    };
    setParam (kIdMix,     1.0f);
    setParam (kIdWetTrim, 0.0f);
    setParam (kIdDamping, 0.0f);

    processor.setPlayConfigDetails (2, 2, sr, block);
    processor.setNonRealtime (true);
    processor.prepareToPlay (sr, block);

    juce::MidiBuffer         midi;
    juce::AudioBuffer<float> blk (2, block);

    //── Wait for the neural IR (pump blocks, as OfflineRenderer does) ──────────
    std::cout << "Waiting for neural IR..." << std::flush;
    const double waitStartMs = juce::Time::getMillisecondCounterHiRes();
    const double maxWaitSeconds = 30.0;
    bool haveNeural = false;
    while (true)
    {
        blk.clear();
        midi.clear();
        processor.processBlock (blk, midi);
        if (processor.isNeuralRoomPlaying()) { haveNeural = true; break; }

        const bool modelFailed = ! processor.getRooms().isModelLoading()
                              && ! processor.getRooms().isModelLoaded()
                              &&   processor.getRooms().getStatus().isNotEmpty();
        if (modelFailed) break;

        if ((juce::Time::getMillisecondCounterHiRes() - waitStartMs) / 1000.0 > maxWaitSeconds)
            break;
        juce::Thread::sleep (5);
    }
    const double waited = (juce::Time::getMillisecondCounterHiRes() - waitStartMs) / 1000.0;
    std::cout << " " << (haveNeural ? "active" : "UNAVAILABLE")
              << " after " << fmt (waited, 2) << "s\n" << std::flush;
    if (! haveNeural)
    {
        std::cout << "error: neural IR unavailable (status: " << processor.getRooms().getStatus() << ")\n";
        processor.releaseResources();
        return 1;
    }

    //── Settle 0.5 s so the silent→neural crossfade finishes (paced near real time)
    const int settleBlocks = (int) std::ceil (0.5 * sr / block);
    for (int i = 0; i < settleBlocks; ++i)
    {
        blk.clear();
        midi.clear();
        processor.processBlock (blk, midi);
        juce::Thread::sleep (10);
    }

    const int startGen = processor.getRooms().getGeneration();

    //── Run: pink noise block by block while dragging the pad ──────────────────
    const int totalSamples = juce::jmax (block, (int) std::round (seconds * sr));
    const auto pink = makePink (sr, (double) totalSamples / sr, -12.0f);

    juce::AudioBuffer<float> out (2, totalSamples);
    out.clear();

    const double padPeriodSamples = sr / rate;   // stream samples between pad updates
    double nextPadSample = 0.0;
    int    padUpdates = 0;

    for (int start = 0; start < totalSamples; start += block)
    {
        // Pad updates keyed to stream time: x sweeps 0→1→0 over the run, y=0.5.
        while (nextPadSample <= start && nextPadSample < totalSamples)
        {
            const double phase = nextPadSample / (double) totalSamples;   // 0..1
            const float  x = (float) (phase < 0.5 ? phase * 2.0 : 2.0 * (1.0 - phase));
            processor.getPresets().blend (kTL, kTR, kBL, kBR, x, 0.5f);
            ++padUpdates;
            nextPadSample += padPeriodSamples;
        }

        const int n = juce::jmin (block, totalSamples - start);
        blk.clear();
        midi.clear();
        // pink is mono; feed to both input channels.
        blk.copyFrom (0, 0, pink, 0, start, n);
        blk.copyFrom (1, 0, pink, 0, start, n);
        processor.processBlock (blk, midi);

        for (int ch = 0; ch < 2; ++ch)
            out.copyFrom (ch, start, blk, ch, 0, n);

        juce::Thread::sleep (10);   // pace wall time to stream time
    }

    const int endGen = processor.getRooms().getGeneration();
    const int generations = endGen - startGen;

    processor.releaseResources();

    //── Analysis (mid channel) ─────────────────────────────────────────────────
    std::vector<float> mid;
    extractMid (out, mid);
    const int n = (int) mid.size();

    const int winLen   = juce::jmax (2, (int) std::lround (0.020 * sr));   // 20 ms
    const int numWins  = n / winLen;
    std::vector<double> winRms   ((size_t) juce::jmax (0, numWins));
    std::vector<double> winTime  ((size_t) juce::jmax (0, numWins));       // window centre (s)
    for (int w = 0; w < numWins; ++w)
    {
        winRms[(size_t) w]  = rmsWindow (mid.data(), n, w * winLen, winLen);
        winTime[(size_t) w] = (w * winLen + winLen * 0.5) / sr;
    }

    // Slow reference: 500 ms centred moving median of the window RMS values.
    const int medHalf = juce::jmax (1, (int) std::lround (0.5 * sr / winLen) / 2);   // ~12 windows each side
    std::vector<double> ref ((size_t) numWins);
    for (int w = 0; w < numWins; ++w)
    {
        const int lo = juce::jmax (0, w - medHalf);
        const int hi = juce::jmin (numWins, w + medHalf + 1);
        std::vector<double> nb (winRms.begin() + lo, winRms.begin() + hi);
        std::sort (nb.begin(), nb.end());
        const size_t m = nb.size();
        ref[(size_t) w] = (m % 2 != 0) ? nb[m / 2] : 0.5 * (nb[m / 2 - 1] + nb[m / 2]);
    }

    // Deviation in dB vs the slow reference; ignore the first 1 s (fade-in / settle).
    const double startTime = 1.0;
    double ripple = 0.0;
    int    windowsOver = 0;
    struct Dev { double t, db; };
    std::vector<Dev> devs;
    for (int w = 0; w < numWins; ++w)
    {
        if (winTime[(size_t) w] < startTime) continue;
        const double db = std::abs (20.0 * std::log10 ((winRms[(size_t) w] + 1.0e-20) / (ref[(size_t) w] + 1.0e-20)));
        devs.push_back ({ winTime[(size_t) w], db });
        ripple = std::max (ripple, db);
        if (db > 1.5) ++windowsOver;
    }

    const bool pass = ripple <= 4.0;   // pink noise alone shows ~1.6 dB std and up to 9 dB max in 20 ms windows

    //── Worst three windows (for diagnosis) ────────────────────────────────────
    std::vector<Dev> worst = devs;
    std::sort (worst.begin(), worst.end(), [] (const Dev& a, const Dev& b) { return a.db > b.db; });
    if (worst.size() > 3) worst.resize (3);

    //── WAV (24-bit) ───────────────────────────────────────────────────────────
    if (! OfflineRenderer::writeWav (juce::File (outPath), out, sr, 24))
    {
        std::cout << "error: could not write " << outPath << "\n";
        return 1;
    }

    //── Table ──────────────────────────────────────────────────────────────────
    std::cout << "\nMorph-pad smoothness (preset 6, mix=1, corners "
              << kTL << "/" << kTR << "/" << kBL << "/" << kBR << ", "
              << fmt (seconds, 1) << " s @ " << fmt (rate, 1) << " Hz, " << padUpdates << " pad updates)\n";
    std::cout << "  generations       " << generations << "\n";
    std::cout << "  ripple dB         " << fmt (ripple, 2) << "\n";
    std::cout << "  windows > 1.5 dB  " << windowsOver << " / " << (int) devs.size() << "\n";
    std::cout << "  " << (pass ? "PASS" : "FAIL") << "  (ripple <= 4.0 dB; pink noise alone varies ~1.6 dB std per 20 ms window)\n";
    if (! pass && ! worst.empty())
    {
        std::cout << "  worst windows:";
        for (const auto& d : worst)
            std::cout << " " << fmt (d.t, 2) << "s=" << fmt (d.db, 2) << "dB";
        std::cout << "\n";
    }
    std::cout << "Wrote " << outPath << "\n" << std::flush;

    //── JSON ───────────────────────────────────────────────────────────────────
    if (jsonPath.isNotEmpty())
    {
        juce::var root (new juce::DynamicObject());
        auto* ro = root.getDynamicObject();
        ro->setProperty ("sampleRate", sr);
        ro->setProperty ("blockSize", block);
        ro->setProperty ("seconds", seconds);
        ro->setProperty ("rate", rate);
        ro->setProperty ("padUpdates", padUpdates);
        ro->setProperty ("cornersTL_TR_BL_BR", juce::String (kTL) + "/" + juce::String (kTR)
                                             + "/" + juce::String (kBL) + "/" + juce::String (kBR));
        ro->setProperty ("generations", generations);
        ro->setProperty ("irGenerationEnd", endGen);
        ro->setProperty ("rippleDb", jnum (ripple));
        ro->setProperty ("windowsOver1_5dB", windowsOver);
        ro->setProperty ("windowsAnalysed", (int) devs.size());
        ro->setProperty ("pass", pass);

        juce::Array<juce::var> worstArr;
        for (const auto& d : worst)
        {
            juce::var wv (new juce::DynamicObject());
            wv.getDynamicObject()->setProperty ("timeSeconds", jnum (d.t));
            wv.getDynamicObject()->setProperty ("deviationDb", jnum (d.db));
            worstArr.add (wv);
        }
        ro->setProperty ("worstWindows", worstArr);

        juce::File jf (jsonPath);
        jf.getParentDirectory().createDirectory();
        jf.replaceWithText (juce::JSON::toString (root));
        std::cout << "wrote " << jsonPath << "\n" << std::flush;
    }

    return pass ? 0 : 1;
}

} // namespace

//==============================================================================
int main (int argc, char* argv[])
{
    juce::ScopedJuceInitialiser_GUI init;   // Timers / MessageManager

    juce::StringArray args;
    for (int i = 1; i < argc; ++i)
        args.add (juce::String::fromUTF8 (argv[i]));

    if (args.isEmpty() || hasFlag (args, "--help") || hasFlag (args, "-h"))
    {
        printHelp();
        return args.isEmpty() ? 1 : 0;
    }

    if (hasFlag (args, "--ui-snapshot"))
        return runUiSnapshot (args);

    if (hasFlag (args, "--sweep"))
        return runSweep (args);

    if (hasFlag (args, "--conv-test"))
        return runConvTest();

    if (hasFlag (args, "--morph-test"))
        return runMorphTest (args);

    return runPreset (args);
}
