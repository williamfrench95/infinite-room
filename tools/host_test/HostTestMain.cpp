/**
 * InfiniteRoomHostTest — loads the built VST3 the way a DAW does and reports what happens.
 *
 * A plugin binary is loaded into a foreign process whose executable folder holds none of the
 * plugin's runtime DLLs, so implicit imports resolve through the host's search order (Windows 11
 * ships an older onnxruntime.dll in System32, which crashed Ableton Live 12.4).
 * This tool reproduces that situation: it links no ONNX Runtime itself, loads the bundle from
 * the path given, prepares and processes audio, opens the editor, and polls the plugin's state
 * until the neural engine reports in.
 *
 *   InfiniteRoomHostTest "<path to Infinite Room.vst3>" [--no-editor] [--timeout 30]
 *
 * Exit 0: the plugin loaded, processed audio, (opened its editor) and reached a neural engine.
 * Exit 2: loaded and ran but stayed on the fallback reverb (runtime or model not found).
 * Exit 1: could not be scanned or instantiated. A crash is, of course, a crash.
 */

#include <JuceHeader.h>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>
#if JUCE_WINDOWS
 #include <windows.h>
#else
 #include <pthread.h>
 #include <sched.h>
#endif

namespace
{
    /** Raises the calling thread to what a DAW's audio thread gets; best effort, failure ignored
        (SCHED_FIFO needs privileges on Linux; macOS grants it to ordinary processes). */
    void makeThisThreadRealtime()
    {
#if JUCE_WINDOWS
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
#else
        sched_param p {};
        p.sched_priority = sched_get_priority_max(SCHED_FIFO);
        (void) pthread_setschedparam(pthread_self(), SCHED_FIFO, &p);
#endif
    }

    juce::String stateAttribute(juce::AudioPluginInstance& inst, const juce::String& name)
    {
        juce::MemoryBlock mb;
        inst.getStateInformation(mb);
        // JUCE's VST3 host layer wraps the component state as base64 inside <IComponent>; the
        // plugin's own state is uncompressed XML text, so a substring search finds the attribute.
        auto findIn = [&name](const juce::String& text) -> juce::String
        {
            const auto key = name + "=\"";
            const int i = text.indexOf(key);
            if (i < 0) return {};
            const int start = i + key.length();
            const int end = text.indexOf(start, "\"");
            return end > start ? text.substring(start, end) : juce::String();
        };
        // copyXmlToBinary blocks are "VC2!" (int32 magic), int32 text length, then the XML text.
        // Skip the binary header: its bytes would otherwise be read as UTF-8 lead bytes.
        auto asText = [](const juce::MemoryBlock& block)
        {
            const auto* bytes = static_cast<const char*>(block.getData());
            const int size = (int) block.getSize();
            if (size > 8 && std::memcmp(bytes, "VC2!", 4) == 0)
            {
                const int len = std::min(size - 8, (int) juce::ByteOrder::littleEndianInt(bytes + 4));
                return juce::String::fromUTF8(bytes + 8, len);
            }
            return juce::String::fromUTF8(bytes, size);
        };
        const juce::String outer = asText(mb);
        if (std::getenv("HOSTTEST_DUMP_STATE") != nullptr)
            std::cout << "state (" << mb.getSize() << " bytes): " << outer.substring(0, 600) << std::endl;
        if (auto v = findIn(outer); v.isNotEmpty()) return v;
        const int a = outer.indexOf("<IComponent>"), b = outer.indexOf("</IComponent>");
        if (a >= 0 && b > a)
        {
            juce::MemoryBlock inner;
            if (inner.fromBase64Encoding(outer.substring(a + 12, b)))
                return findIn(asText(inner));
        }
        return {};
    }
}

namespace
{
    juce::AudioProcessorParameter* paramNamed(juce::AudioPluginInstance& inst, const juce::String& name)
    {
        for (auto* p : inst.getParameters())
            if (p->getName(64).equalsIgnoreCase(name)) return p;
        return nullptr;
    }

    /**
     * --stress: what a DAW does while the user drags the morph pad. Runs the plugin at the given
     * block size in (approximately) real time, moves Size / Decay / source position every
     * `moveMs` like a pad drag, times every processBlock call against the block's duration and
     * writes the wet output for click analysis (tools/analysis/clicks.py).
     */
    int runStress(juce::AudioPluginInstance& inst, double sampleRate, int blockSize, double seconds,
                  double moveMs, const juce::File& wavOut)
    {
        inst.setPlayConfigDetails(2, 2, sampleRate, blockSize);
        inst.prepareToPlay(sampleRate, blockSize);
        if (auto* mix = paramNamed(inst, "Mix")) mix->setValueNotifyingHost(1.0f);

        auto* pSize  = paramNamed(inst, "Room Size");
        auto* pDecay = paramNamed(inst, "Decay Time");
        auto* pSrcX  = paramNamed(inst, "Source X");
        auto* pSrcY  = paramNamed(inst, "Source Y");
        std::cout << "stress: " << sampleRate << " Hz, block " << blockSize << ", " << seconds << " s, move every "
                  << moveMs << " ms; params " << (pSize ? "Size " : "") << (pDecay ? "Decay " : "")
                  << (pSrcX ? "SourceX " : "") << (pSrcY ? "SourceY" : "") << "\n";

        // wait for the first neural room before stressing
        juce::AudioBuffer<float> buffer(2, blockSize);
        juce::MidiBuffer midi;
        const double t0 = juce::Time::getMillisecondCounterHiRes();
        while (juce::Time::getMillisecondCounterHiRes() - t0 < 15000.0)
        {
            buffer.clear();
            inst.processBlock(buffer, midi);
            juce::MessageManager::getInstance()->runDispatchLoopUntil(1);
            if (stateAttribute(inst, "engine").startsWith("neural")) break;
        }
        std::cout << "engine: " << stateAttribute(inst, "engine") << "\n";

        const int64_t totalBlocks = (int64_t) (seconds * sampleRate / blockSize);
        const double  blockMs     = 1000.0 * blockSize / sampleRate;
        std::vector<float> times;
        times.reserve((size_t) totalBlocks);
        juce::AudioBuffer<float> out(2, (int) (totalBlocks * blockSize));
        juce::Random rng(1234);
        float sizeV = 0.5f, decayV = 0.5f, srcX = 0.5f, srcY = 0.5f;
        double nextMove = 0.0;
        int over = 0, moves = 0;
        std::vector<std::pair<float, int64_t>> slowest;   // (ms, block index)
        double lastMoveMs = -1.0;
        std::vector<double> moveTimes;
        // A DAW's audio thread runs time-critical; measure under the same rule, or every other
        // thread in the process (tail worker, inference, conditioning) shows up as our latency.
        makeThisThreadRealtime();
        const double start = juce::Time::getMillisecondCounterHiRes();

        for (int64_t b = 0; b < totalBlocks; ++b)
        {
            const double streamMs = 1000.0 * (double) (b * blockSize) / sampleRate;
            // pace to real time (a host would): sleep until the stream clock catches up
            while (juce::Time::getMillisecondCounterHiRes() - start < streamMs - blockMs)
                juce::Thread::sleep(1);

            if (streamMs >= nextMove)
            {
                nextMove += moveMs;
                ++moves;
                auto walk = [&](float& v) { v = juce::jlimit(0.0f, 1.0f, v + (rng.nextFloat() - 0.5f) * 0.3f); };
                walk(sizeV); walk(decayV); walk(srcX); walk(srcY);
                if (pSize)  pSize->setValueNotifyingHost(sizeV);
                if (pDecay) pDecay->setValueNotifyingHost(decayV);
                if (pSrcX)  pSrcX->setValueNotifyingHost(srcX);
                if (pSrcY)  pSrcY->setValueNotifyingHost(srcY);
            }

            // pink-ish noise input: white through a one-pole
            for (int ch = 0; ch < 2; ++ch)
            {
                float* d = buffer.getWritePointer(ch);
                static float lp[2] = { 0.0f, 0.0f };
                for (int n = 0; n < blockSize; ++n)
                {
                    lp[ch] += 0.08f * ((rng.nextFloat() * 2.0f - 1.0f) - lp[ch]);
                    d[n] = lp[ch] * 0.8f;
                }
            }

            const double tb = juce::Time::getMillisecondCounterHiRes();
            inst.processBlock(buffer, midi);
            const float dt = (float) (juce::Time::getMillisecondCounterHiRes() - tb);
            times.push_back(dt);
            if (dt > blockMs) ++over;
            slowest.emplace_back(dt, b);
            if (slowest.size() > 8)
            {
                std::sort(slowest.begin(), slowest.end(), [](auto& p, auto& q) { return p.first > q.first; });
                slowest.resize(8);
            }
            if (moves > 0 && (double) moves != lastMoveMs) { lastMoveMs = (double) moves; moveTimes.push_back(streamMs); }

            for (int ch = 0; ch < 2; ++ch)
                out.copyFrom(ch, (int) (b * blockSize), buffer, ch, 0, blockSize);

            if ((b % 64) == 0) juce::MessageManager::getInstance()->runDispatchLoopUntil(0);
        }

        std::vector<float> sorted(times);
        std::sort(sorted.begin(), sorted.end());
        auto pct = [&](double p) { return sorted[(size_t) juce::jlimit<int64_t>(0, (int64_t) sorted.size() - 1, (int64_t) (p * (double) sorted.size()))]; };
        std::cout << "blocks " << totalBlocks << ", moves " << moves << ", budget " << juce::String(blockMs, 3) << " ms\n"
                  << "  processBlock ms: median " << juce::String(pct(0.5), 3) << "  p99 " << juce::String(pct(0.99), 3)
                  << "  p99.9 " << juce::String(pct(0.999), 3) << "  max " << juce::String(sorted.back(), 3) << "\n"
                  << "  blocks over budget: " << over << " (" << juce::String(100.0 * over / (double) totalBlocks, 2) << " %)\n";
        std::sort(slowest.begin(), slowest.end(), [](auto& p, auto& q) { return p.first > q.first; });
        for (auto& [ms, b] : slowest)
        {
            const double t = 1000.0 * (double) (b * blockSize) / sampleRate;
            double sinceMove = -1.0;
            for (double m : moveTimes) if (m <= t) sinceMove = t - m;
            std::cout << "    slow block " << b << "  " << juce::String(ms, 3) << " ms  at " << juce::String(t * 0.001, 3)
                      << " s  pos%4096=" << ((b * blockSize) % 4096) << "  " << juce::String(sinceMove, 0) << " ms after a move\n";
        }

        if (wavOut != juce::File())
        {
            wavOut.deleteFile();
            juce::WavAudioFormat wav;
            std::unique_ptr<juce::AudioFormatWriter> w(wav.createWriterFor(new juce::FileOutputStream(wavOut), sampleRate, 2, 32, {}, 0));
            if (w) { w->writeFromAudioSampleBuffer(out, 0, out.getNumSamples()); std::cout << "wrote " << wavOut.getFullPathName() << "\n"; }
        }
        inst.releaseResources();
        return over > totalBlocks / 1000 ? 3 : 0;   // more than 0.1 % late blocks fails
    }
}

int main(int argc, char** argv)
{
    juce::ScopedJuceInitialiser_GUI juceInit;

    juce::String path;
    bool   openEditor = true, stress = false;
    double timeoutSec = 30.0, stressSec = 30.0, moveMs = 100.0;
    int    blockSize = 64;
    juce::File wavOut;
    for (int i = 1; i < argc; ++i)
    {
        const juce::String a(argv[i]);
        if (a == "--no-editor")                 openEditor = false;
        else if (a == "--timeout" && i + 1 < argc) timeoutSec = juce::String(argv[++i]).getDoubleValue();
        else if (a == "--stress")               stress = true;
        else if (a == "--seconds" && i + 1 < argc) stressSec = juce::String(argv[++i]).getDoubleValue();
        else if (a == "--move-ms" && i + 1 < argc) moveMs = juce::String(argv[++i]).getDoubleValue();
        else if (a == "--block" && i + 1 < argc)   blockSize = juce::String(argv[++i]).getIntValue();
        else if (a == "--out" && i + 1 < argc)     wavOut = juce::File(argv[++i]);
        else                                    path = a;
    }
    if (path.isEmpty())
    {
        std::cerr << "usage: InfiniteRoomHostTest \"<path to Infinite Room.vst3>\" [--no-editor] [--timeout s]\n";
        return 1;
    }

    juce::AudioPluginFormatManager formats;
    formats.addFormat(new juce::VST3PluginFormat());

    juce::OwnedArray<juce::PluginDescription> found;
    juce::KnownPluginList list;
    for (auto* f : formats.getFormats())
        list.scanAndAddFile(path, true, found, *f);
    if (found.isEmpty())
    {
        std::cerr << "FAIL: no plugin found at " << path << "\n";
        return 1;
    }
    std::cout << "found: " << found[0]->name << " " << found[0]->version << " (" << found[0]->pluginFormatName << ")\n";

    const double sampleRate = 44100.0;   // a common live-performance setting
    // blockSize from the command line (default 64)
    juce::String error;
    auto inst = formats.createPluginInstance(*found[0], sampleRate, blockSize, error);
    if (inst == nullptr)
    {
        std::cerr << "FAIL: instantiate: " << error << "\n";
        return 1;
    }
    std::cout << "instantiated, " << inst->getParameters().size() << " parameters\n";

    if (stress)
    {
        const int rc = runStress(*inst, sampleRate, blockSize, stressSec, moveMs, wavOut);
        inst.reset();
        return rc;
    }

    inst->setPlayConfigDetails(2, 2, sampleRate, blockSize);
    inst->prepareToPlay(sampleRate, blockSize);
    std::cout << "prepared, latency " << inst->getLatencySamples() << " samples\n";

    std::unique_ptr<juce::DocumentWindow> window;
    juce::AudioBuffer<float> buffer(2, blockSize);
    juce::MidiBuffer midi;
    const auto t0 = juce::Time::getMillisecondCounterHiRes();
    double lastReport = -1.0;
    juce::String engine;
    int64_t samplesDone = 0;
    float peak = 0.0f;

    while (true)
    {
        const double elapsed = (juce::Time::getMillisecondCounterHiRes() - t0) * 0.001;
        if (elapsed > timeoutSec) break;

        // ~real-time audio: one block per 64/44100 s, an impulse every second
        buffer.clear();
        if (samplesDone % 44100 < blockSize) buffer.setSample(0, 0, 0.5f), buffer.setSample(1, 0, 0.5f);
        inst->processBlock(buffer, midi);
        peak = std::max(peak, buffer.getMagnitude(0, blockSize));
        samplesDone += blockSize;

        juce::MessageManager::getInstance()->runDispatchLoopUntil(1);

        if (openEditor && window == nullptr && elapsed > 1.0)
        {
            if (auto* ed = inst->createEditorIfNeeded())
            {
                window = std::make_unique<juce::DocumentWindow>("InfiniteRoomHostTest", juce::Colours::black, juce::DocumentWindow::allButtons);
                window->setUsingNativeTitleBar(true);
                window->setContentNonOwned(ed, true);
                window->setVisible(true);
                std::cout << "editor open: " << ed->getWidth() << "x" << ed->getHeight() << "\n";
            }
            else
                std::cout << "no editor\n";
        }

        if (elapsed - lastReport >= 0.5)
        {
            lastReport = elapsed;
            engine = stateAttribute(*inst, "engine");
            std::cout << "  t=" << juce::String(elapsed, 1) << "s engine=" << (engine.isEmpty() ? "?" : engine)
                      << " wet peak=" << juce::String(peak, 3) << "\n";
            if (engine.startsWith("neural") && elapsed > 4.0) break;
        }
    }

    if (window != nullptr)
    {
        window->clearContentComponent();
        window.reset();
        inst->editorBeingDeleted(inst->getActiveEditor());
    }
    inst->releaseResources();
    const juce::String runtime = stateAttribute(*inst, "runtime");
    inst.reset();

    std::cout << "runtime: " << (runtime.isEmpty() ? "?" : runtime) << "\n";
    if (engine.startsWith("neural"))
    {
        std::cout << "PASS: " << engine << "\n";
        return 0;
    }
    std::cout << "FALLBACK: engine=" << (engine.isEmpty() ? "?" : engine) << "\n";
    return 2;
}
