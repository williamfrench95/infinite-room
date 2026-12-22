#include "Common.h"
#include "OfflineRenderer.h"
#include "Parameters.h"
#include "PluginProcessor.h"
#include "Presets.h"
#include "model/IRAnalysis.h"
#include <iostream>

namespace
{
    using Buffer = juce::AudioBuffer<float>;

    constexpr double kSampleRate = 48000.0;
    constexpr double kBurstAt    = 0.3;      // seconds

    int samples(double seconds) { return juce::roundToInt(seconds * kSampleRate); }

    Buffer toMono(const Buffer& b)
    {
        Buffer mono(1, b.getNumSamples());
        mono.clear();
        for (int ch = 0; ch < b.getNumChannels(); ++ch)
            mono.addFrom(0, 0, b, ch, 0, b.getNumSamples(), 1.0f / (float) b.getNumChannels());
        return mono;
    }

    float levelDb(const Buffer& b, double startSeconds, double seconds)
    {
        float power = 0.0f;
        for (int ch = 0; ch < b.getNumChannels(); ++ch)
            power += juce::square(b.getRMSLevel(ch, samples(startSeconds), samples(seconds)));
        return juce::Decibels::gainToDecibels(std::sqrt(power / (float) b.getNumChannels()), -200.0f);
    }

    /** How far the strongest of 6, 12 and 18 kHz stands above the median of its 300 Hz surroundings in
        the tail. The network's upsampling layers put tones there. 0 if the tail is below -70 dB. */
    float strongestToneDb(const Buffer& mono)
    {
        constexpr int order = 16, size = 1 << order;
        const int start = samples(kBurstAt + 0.5), length = std::min(samples(1.35), size);
        if (levelDb(mono, kBurstAt + 0.5, 1.35) < -70.0f) return 0.0f;

        std::vector<float> spectrum((size_t) (2 * size), 0.0f);
        std::copy_n(mono.getReadPointer(0, start), length, spectrum.begin());
        juce::dsp::WindowingFunction<float>((size_t) length, juce::dsp::WindowingFunction<float>::hann)
            .multiplyWithWindowingTable(spectrum.data(), (size_t) length);
        juce::dsp::FFT(order).performFrequencyOnlyForwardTransform(spectrum.data());

        const int radius = juce::roundToInt(300.0 * size / kSampleRate);
        float strongest = 0.0f;
        for (double frequency : { 6000.0, 12000.0, 18000.0 })
        {
            const int bin = juce::roundToInt(frequency * size / kSampleRate);
            std::vector<float> around(spectrum.begin() + bin - radius, spectrum.begin() + bin + radius);
            std::nth_element(around.begin(), around.begin() + radius, around.end());
            strongest = std::max(strongest, juce::Decibels::gainToDecibels(spectrum[(size_t) bin] / around[(size_t) radius]));
        }
        return strongest;
    }

    bool stateSurvivesReload(int preset)
    {
        const auto state = makeState(preset);
        InfiniteRoomProcessor original, reloaded;
        original.getPresets().apply(preset);
        reloaded.setStateInformation(state.getData(), (int) state.getSize());
        for (int i = 0; i < original.AudioProcessor::getParameters().size(); ++i)
            if (std::abs(original.AudioProcessor::getParameters()[i]->getValue()
                         - reloaded.AudioProcessor::getParameters()[i]->getValue()) > 1.0e-4f) return false;
        return true;
    }

    struct Measurements
    {
        float askedT60, roomT60, audioT60;   // of the impulse response, and of the plugin's output
        float tailDb;                        // 1.5 s after the burst, against 20 ms after it
        float loudnessDb;                    // wet against dry, for pink noise
        float toneDb;
        int   latency;
        bool  stateKept;
    };

    struct Check
    {
        const char* description;
        bool (*passes)(const Measurements&);
    };

    const Check kChecks[] = {
        { "decay: the room is within 10 % of the knob, or 0.05 s",
          [](const Measurements& m) { return std::abs(m.roomT60 - m.askedT60) <= std::max(0.05f, 0.1f * m.askedT60); } },
        { "decay: the plugin's output is within 25 % of the knob",
          [](const Measurements& m) { return std::abs(m.audioT60 - m.askedT60) <= 0.25f * m.askedT60; } },
        { "tail: rooms of 3.5 s and more still sound after 1.5 s",
          [](const Measurements& m) { return m.askedT60 < 3.4f || m.tailDb > -40.0f; } },
        { "loudness: wet and dry pink noise are within 3 dB",
          [](const Measurements& m) { return std::abs(m.loudnessDb) <= 3.0f; } },
        { "tones: nothing stands out by 15 dB at 6, 12 or 18 kHz",
          [](const Measurements& m) { return m.toneDb < 15.0f; } },
        { "latency: none", [](const Measurements& m) { return m.latency == 0; } },
        { "state: every parameter survives saving and loading", [](const Measurements& m) { return m.stateKept; } },
    };

    OfflineRenderer::Result render(const Buffer& dry, const juce::MemoryBlock& state, const juce::File& model)
    {
        OfflineRenderer::Options options;
        options.sampleRate     = kSampleRate;
        options.tailSeconds    = 0.5;
        options.modelFile      = model;
        options.processorState = state;
        auto result = OfflineRenderer::render(dry, options);
        if (! result.ok) throw ToolError(result.error);
        return result;
    }

    Measurements measure(int preset, const juce::File& model)
    {
        static const auto burst = makeBurst(kSampleRate, 3.5, kBurstAt);
        static const auto pink  = makePinkNoise(kSampleRate, 3.0);

        const auto wetOnly = makeState(preset, { { param::mix, 1.0f }, { param::wetTrim, 0.0f }, { param::damping, 0.0f },
                                                 { param::width, 0.5f }, { param::preDelay, 0.0f } });
        const auto response = render(burst, wetOnly, model);
        const auto noise    = render(pink,  wetOnly, model);

        const auto mono = toMono(response.audio);
        Buffer afterBurst(1, mono.getNumSamples() - samples(kBurstAt));
        afterBurst.copyFrom(0, 0, mono, 0, samples(kBurstAt), afterBurst.getNumSamples());

        Measurements m;
        m.askedT60   = response.targetT60;
        m.roomT60    = response.measuredT60;
        m.audioT60   = ir::estimateT60(afterBurst, kSampleRate);
        m.tailDb     = levelDb(mono, kBurstAt + 1.5, 0.02) - levelDb(mono, kBurstAt + 0.02, 0.02);
        m.loudnessDb = levelDb(noise.audio, 1.0, 2.0) - levelDb(pink, 1.0, 2.0);
        m.toneDb     = strongestToneDb(mono);
        m.latency    = response.reportedLatency;
        m.stateKept  = stateSurvivesReload(preset);
        return m;
    }

    void writeListeningExample(int preset, const juce::File& folder, const juce::File& model)
    {
        const auto name = juce::String(preset).paddedLeft('0', 2) + " " + kFactoryPresets[preset].name + ".wav";
        const auto audio = render(makeBurst(kSampleRate, 3.5, kBurstAt), makeState(preset), model).audio;
        if (! OfflineRenderer::writeWav(folder.getChildFile(name), audio, kSampleRate)) throw ToolError("cannot write to " + folder.getFullPathName());
    }

    juce::String column(double value, int decimals, int width) { return juce::String(value, decimals).paddedLeft(' ', width); }
}

/** Plays test signals through every preset and checks what comes out. */
int runSweep(const Arguments& args)
{
    const auto model = args.getModel();
    juce::File folder;
    if (args.has("--out-dir"))
    {
        folder = juce::File::getCurrentWorkingDirectory().getChildFile(args.require("--out-dir"));
        folder.createDirectory();
    }

    std::cout << "preset               asked   room  audio   tail  loudness  tones\n"
                 "                         s      s      s     dB        dB     dB\n";
    std::vector<Measurements> results;
    for (int preset = 0; preset < kNumPresets; ++preset)
    {
        const auto m = measure(preset, model);
        results.push_back(m);
        std::cout << juce::String(kFactoryPresets[preset].name).paddedRight(' ', 19) << column(m.askedT60, 2, 7)
                  << column(m.roomT60, 2, 7) << column(m.audioT60, 2, 7) << column(m.tailDb, 1, 7)
                  << column(m.loudnessDb, 1, 10) << column(m.toneDb, 1, 7) << std::endl;
        if (folder != juce::File()) writeListeningExample(preset, folder, model);
    }

    std::cout << "\n";
    bool allPassed = true;
    for (const auto& check : kChecks)
    {
        const bool passed = std::all_of(results.begin(), results.end(), check.passes);
        allPassed = allPassed && passed;
        std::cout << (passed ? "PASS  " : "FAIL  ") << check.description << "\n";
    }
    std::cout << (allPassed ? "\nSWEEP PASSED" : "\nSWEEP FAILED") << std::endl;
    return allPassed ? 0 : 1;
}
