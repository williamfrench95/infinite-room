/**
 * Loads the built VST3 the way a DAW does: in another program, with none of the plugin's DLLs
 * beside it. Windows 11 has an older onnxruntime.dll in System32, which a plugin can pick up in a
 * host but never in its own standalone.
 *
 *   InfiniteRoomHostTest <Infinite Room.vst3> [--no-editor] [--timeout 30]
 *       Plays audio and opens the editor until the neural engine reports in.
 *
 *   InfiniteRoomHostTest <Infinite Room.vst3> --stress [--block 64] [--seconds 30] [--out wet.wav]
 *       Moves the room every 100 ms while playing in real time, as a drag on the morph pad does,
 *       and times every block. tools/analysis/clicks.py looks for clicks in the output.
 *
 * Exit code: 0 passed, 1 not loaded, 2 stuck on the fallback reverb, 3 too many late blocks.
 */

#include <JuceHeader.h>
#include <iostream>
#if JUCE_WINDOWS
 #include <windows.h>
#else
 #include <pthread.h>
#endif

namespace
{
    constexpr double kSampleRate = 44100.0;

    enum ExitCode { passed = 0, notLoaded = 1, fallbackOnly = 2, tooSlow = 3 };

    struct Options
    {
        juce::String plugin;
        juce::File   output;
        bool   editor {true}, stress {false};
        int    blockSize {64};
        double timeoutSeconds {30.0}, stressSeconds {30.0};
    };

    Options parse(int argc, char** argv)
    {
        Options o;
        for (int i = 1; i < argc; ++i)
        {
            const juce::String a(argv[i]);
            const juce::String next(i + 1 < argc ? argv[i + 1] : "");
            if      (a == "--no-editor") o.editor = false;
            else if (a == "--stress")    o.stress = true;
            else if (a == "--timeout")   { o.timeoutSeconds = next.getDoubleValue(); ++i; }
            else if (a == "--seconds")   { o.stressSeconds = next.getDoubleValue(); ++i; }
            else if (a == "--block")     { o.blockSize = next.getIntValue(); ++i; }
            else if (a == "--out")       { o.output = juce::File::getCurrentWorkingDirectory().getChildFile(next); ++i; }
            else                         o.plugin = a;
        }
        return o;
    }

    std::unique_ptr<juce::AudioPluginInstance> load(const Options& options)
    {
        juce::AudioPluginFormatManager formats;
        formats.addFormat(std::make_unique<juce::VST3PluginFormat>());
        juce::OwnedArray<juce::PluginDescription> found;
        juce::KnownPluginList list;
        for (auto* format : formats.getFormats()) list.scanAndAddFile(options.plugin, true, found, *format);
        if (found.isEmpty())
        {
            std::cerr << "no plugin at " << options.plugin << std::endl;
            return nullptr;
        }
        juce::String error;
        auto plugin = formats.createPluginInstance(*found[0], kSampleRate, options.blockSize, error);
        if (plugin == nullptr)
        {
            std::cerr << "not loaded: " << error << std::endl;
            return nullptr;
        }
        std::cout << found[0]->name << " " << found[0]->version << ", " << plugin->getParameters().size() << " parameters" << std::endl;
        plugin->setPlayConfigDetails(2, 2, kSampleRate, options.blockSize);
        plugin->prepareToPlay(kSampleRate, options.blockSize);
        return plugin;
    }

    /** The plugin reports its engine in its saved state, which is all a host can see of it. JUCE's
        VST3 wrapper puts that inside another XML document, as base64. */
    juce::String readState(juce::AudioPluginInstance& plugin, const char* attribute)
    {
        juce::MemoryBlock outer, inner;
        plugin.getStateInformation(outer);
        const auto wrapper = juce::AudioProcessor::getXmlFromBinary(outer.getData(), (int) outer.getSize());
        const auto* component = wrapper != nullptr ? wrapper->getChildByName("IComponent") : nullptr;
        if (component == nullptr || ! inner.fromBase64Encoding(component->getAllSubText())) return {};
        const auto state = juce::AudioProcessor::getXmlFromBinary(inner.getData(), (int) inner.getSize());
        return state != nullptr ? state->getStringAttribute(attribute) : juce::String();
    }

    bool isNeural(juce::AudioPluginInstance& plugin) { return readState(plugin, "engine").startsWith("neural"); }

    std::unique_ptr<juce::DocumentWindow> openEditor(juce::AudioPluginInstance& plugin)
    {
        auto* editor = plugin.createEditorIfNeeded();
        if (editor == nullptr) return nullptr;
        auto window = std::make_unique<juce::DocumentWindow>(plugin.getName(), juce::Colours::black, juce::DocumentWindow::allButtons);
        window->setUsingNativeTitleBar(true);
        window->setContentOwned(editor, true);
        window->setVisible(true);
        std::cout << "editor " << editor->getWidth() << " x " << editor->getHeight() << std::endl;
        return window;
    }

    /** Plays an impulse every second until the engine is neural, or time is up. */
    bool playUntilNeural(juce::AudioPluginInstance& plugin, double timeoutSeconds, double minimumSeconds)
    {
        juce::AudioBuffer<float> block(2, plugin.getBlockSize());
        juce::MidiBuffer midi;
        const auto start = juce::Time::getMillisecondCounter();
        for (int64_t position = 0;; position += block.getNumSamples())
        {
            block.clear();
            if (position % (int64_t) kSampleRate < block.getNumSamples())
                for (int ch = 0; ch < 2; ++ch) block.setSample(ch, 0, 0.5f);
            plugin.processBlock(block, midi);
            juce::MessageManager::getInstance()->runDispatchLoopUntil(1);

            const double elapsed = (juce::Time::getMillisecondCounter() - start) * 0.001;
            if (elapsed > timeoutSeconds) return isNeural(plugin);
            if (elapsed > minimumSeconds && isNeural(plugin)) return true;
        }
    }

    int runLoadTest(juce::AudioPluginInstance& plugin, const Options& options)
    {
        const auto window = options.editor ? openEditor(plugin) : nullptr;
        const bool neural = playUntilNeural(plugin, options.timeoutSeconds, options.editor ? 4.0 : 0.0);
        std::cout << "engine:  " << readState(plugin, "engine") << "\nruntime: " << readState(plugin, "runtime")
                  << "\nlatency: " << plugin.getLatencySamples() << " samples" << std::endl;
        return neural ? passed : fallbackOnly;
    }

    //==============================================================================
    /** A DAW's audio thread runs at the highest priority. Without it, the plugin's own background
        threads would show up as late blocks. */
    void makeThisThreadRealtime()
    {
       #if JUCE_WINDOWS
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
       #else
        sched_param p {};
        p.sched_priority = sched_get_priority_max(SCHED_FIFO);
        pthread_setschedparam(pthread_self(), SCHED_FIFO, &p);
       #endif
    }

    juce::AudioProcessorParameter& find(juce::AudioPluginInstance& plugin, const juce::String& name)
    {
        for (auto* p : plugin.getParameters())
            if (p->getName(64) == name) return *p;
        std::cerr << "no parameter called " << name << std::endl;
        std::exit(notLoaded);
    }

    /** Low-passed noise, so that a click stands out. */
    class NoiseSource
    {
    public:
        void fill(juce::AudioBuffer<float>& block)
        {
            for (int ch = 0; ch < 2; ++ch)
                for (int n = 0; n < block.getNumSamples(); ++n)
                {
                    last[ch] += 0.08f * (random.nextFloat() * 2.0f - 1.0f - last[ch]);
                    block.setSample(ch, n, 0.8f * last[ch]);
                }
        }

    private:
        juce::Random random { 1234 };
        float last[2] {};
    };

    void writeWav(const juce::File& file, const juce::AudioBuffer<float>& audio)
    {
        file.deleteFile();
        std::unique_ptr<juce::OutputStream> stream = std::make_unique<juce::FileOutputStream>(file);
        const auto writer = juce::WavAudioFormat().createWriterFor(stream, juce::AudioFormatWriterOptions()
            .withSampleRate(kSampleRate).withNumChannels(2).withBitsPerSample(32)
            .withSampleFormat(juce::AudioFormatWriterOptions::SampleFormat::floatingPoint));
        if (writer != nullptr) writer->writeFromAudioSampleBuffer(audio, 0, audio.getNumSamples());
    }

    int runStressTest(juce::AudioPluginInstance& plugin, const Options& options)
    {
        constexpr double moveEveryMs = 100.0;
        const int    blockSize   = options.blockSize;
        const int    totalBlocks = (int) (options.stressSeconds * kSampleRate / blockSize);
        const double blockMs     = 1000.0 * blockSize / kSampleRate;

        find(plugin, "Wet/Dry").setValueNotifyingHost(1.0f);
        find(plugin, "Shimmer").setValueNotifyingHost(1.0f);   // the most expensive effect
        if (! playUntilNeural(plugin, options.timeoutSeconds, 0.0)) return fallbackOnly;

        juce::AudioProcessorParameter* const moving[] = { &find(plugin, "Room Size"), &find(plugin, "Decay Time"),
                                                          &find(plugin, "Source X"), &find(plugin, "Source Y") };
        juce::AudioBuffer<float> block(2, blockSize), output(2, totalBlocks * blockSize);
        juce::MidiBuffer    midi;
        juce::Random        random(99);
        NoiseSource         noise;
        std::vector<double> times;
        times.reserve((size_t) totalBlocks);

        makeThisThreadRealtime();
        const double start = juce::Time::getMillisecondCounterHiRes();
        double nextMove = 0.0;
        for (int b = 0; b < totalBlocks; ++b)
        {
            const double position = b * blockMs;
            while (juce::Time::getMillisecondCounterHiRes() - start < position - blockMs) juce::Thread::sleep(1);
            if (position >= nextMove)
            {
                nextMove += moveEveryMs;
                for (auto* p : moving)
                    p->setValueNotifyingHost(juce::jlimit(0.0f, 1.0f, p->getValue() + 0.3f * (random.nextFloat() - 0.5f)));
            }
            noise.fill(block);
            const double before = juce::Time::getMillisecondCounterHiRes();
            plugin.processBlock(block, midi);
            times.push_back(juce::Time::getMillisecondCounterHiRes() - before);
            for (int ch = 0; ch < 2; ++ch) output.copyFrom(ch, b * blockSize, block, ch, 0, blockSize);
            if (b % 64 == 0) juce::MessageManager::getInstance()->runDispatchLoopUntil(0);
        }

        std::sort(times.begin(), times.end());
        const auto late = std::count_if(times.begin(), times.end(), [&](double t) { return t > blockMs; });
        const auto percentile = [&](double p) { return juce::String(times[(size_t) (p * (double) (times.size() - 1))], 3); };
        std::cout << totalBlocks << " blocks of " << juce::String(blockMs, 3) << " ms\n"
                  << "took: median " << percentile(0.5) << ", 99.9 % " << percentile(0.999) << ", longest " << percentile(1.0) << " ms\n"
                  << "late: " << late << std::endl;
        if (options.output != juce::File()) writeWav(options.output, output);
        return late * 1000 > totalBlocks ? tooSlow : passed;   // more than 0.1 %
    }
}

int main(int argc, char** argv)
{
    juce::ScopedJuceInitialiser_GUI juce;
    const auto options = parse(argc, argv);
    const auto plugin  = load(options);
    if (plugin == nullptr) return notLoaded;

    const int result = options.stress ? runStressTest(*plugin, options) : runLoadTest(*plugin, options);
    plugin->releaseResources();
    std::cout << (result == passed ? "PASSED" : "FAILED") << std::endl;
    return result;
}
