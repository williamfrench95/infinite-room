/**
 * OfflineRenderer.cpp — renders audio through a private InfiniteRoomProcessor,
 * block by block, exactly as a host would. Shared by the plugin's WAV export and
 * the InfiniteRoomRender command-line tool, so "export" and "real time" are the
 * same code path by construction. See OfflineRenderer.h for the contract.
 */

#include "OfflineRenderer.h"
#include "PluginProcessor.h"
#include <cmath>

//==============================================================================
OfflineRenderer::Result OfflineRenderer::render(const juce::AudioBuffer<float>& dry,
                                                const Options& options,
                                                std::atomic<float>* progress,
                                                std::atomic<bool>*  cancel)
{
    Result result;

    const double sampleRate = options.sampleRate;
    const int    blockSize  = juce::jmax(1, options.blockSize);

    auto cancelled = [cancel] { return cancel != nullptr && cancel->load(); };

    InfiniteRoomProcessor processor;

    if (options.modelFile != juce::File())
        processor.getRooms().setModelFile(options.modelFile);

    if (options.processorState.getSize() > 0)
        processor.setStateInformation(options.processorState.getData(),
                                      (int) options.processorState.getSize());

    processor.setPlayConfigDetails(2, 2, sampleRate, blockSize);
    processor.setNonRealtime(true);   // convolver tail computed inline: exact at any render speed
    processor.prepareToPlay(sampleRate, blockSize);

    juce::MidiBuffer          midi;
    juce::AudioBuffer<float>  block(2, blockSize);

    //── Wait for the neural IR ────────────────────────────────────────────────
    // processBlock must be pumped during the wait: the convolver only installs a
    // pending engine inside process().
    const double waitStartMs = juce::Time::getMillisecondCounterHiRes();

    while (true)
    {
        if (cancelled()) { result.error = "cancelled"; return result; }

        block.clear();
        processor.processBlock(block, midi);

        if (processor.isNeuralRoomPlaying())
            break;

        const bool modelFailed = ! processor.getRooms().isModelLoading()
                              && ! processor.getRooms().isModelLoaded()
                              &&   processor.getRooms().getStatus().isNotEmpty();
        if (modelFailed)
        {
            if (options.requireNeuralIR)
            {
                result.error = "neural IR unavailable: " + processor.getRooms().getStatus();
                processor.releaseResources();
                return result;
            }
            break;   // render through the algorithmic fallback reverb
        }

        const double waited = (juce::Time::getMillisecondCounterHiRes() - waitStartMs) / 1000.0;
        if (waited > options.maxWaitSeconds)
        {
            result.error = "timed out after " + juce::String(options.maxWaitSeconds, 1)
                         + " s waiting for the neural IR (status: "
                         + processor.getRooms().getStatus() + ")";
            processor.releaseResources();
            return result;
        }

        juce::Thread::sleep(5);
    }

    result.secondsWaitedForIR = (juce::Time::getMillisecondCounterHiRes() - waitStartMs) / 1000.0;

    //── Settle: silent blocks so the silent→neural / fallback→neural crossfades finish
    const int settleBlocks = (int) std::ceil(std::max(0.0, options.settleSeconds) * sampleRate / blockSize);
    for (int i = 0; i < settleBlocks; ++i)
    {
        if (cancelled()) { result.error = "cancelled"; return result; }
        block.clear();
        processor.processBlock(block, midi);
    }

    //── Render: dry audio block by block, then tailSeconds of silence ──────────
    const int dryLen     = dry.getNumSamples();
    const int dryNumCh   = dry.getNumChannels();
    const int tailLen    = (int) std::ceil(std::max(0.0, options.tailSeconds) * sampleRate);
    const int totalLen   = juce::jmax(1, dryLen + tailLen);
    const int totalBlocks = (totalLen + blockSize - 1) / blockSize;

    result.audio.setSize(2, totalLen);
    result.audio.clear();

    for (int b = 0; b < totalBlocks; ++b)
    {
        if (cancelled()) { result.error = "cancelled"; return result; }

        const int startSample = b * blockSize;

        block.clear();
        const int dryAvail = juce::jlimit(0, blockSize, dryLen - startSample);
        if (dryAvail > 0 && dryNumCh > 0)
        {
            const int srcR = (dryNumCh == 1) ? 0 : juce::jmin(1, dryNumCh - 1);
            block.copyFrom(0, 0, dry, 0,    startSample, dryAvail);
            block.copyFrom(1, 0, dry, srcR, startSample, dryAvail);
        }

        processor.processBlock(block, midi);

        const int outCount = juce::jmin(blockSize, totalLen - startSample);
        for (int ch = 0; ch < 2; ++ch)
            result.audio.copyFrom(ch, startSample, block, ch, 0, outCount);

        if (progress != nullptr)
            progress->store(juce::jlimit(0.0f, 1.0f, (float) (b + 1) / (float) totalBlocks));
    }

    //── Fill the result ───────────────────────────────────────────────────────
    result.ok               = true;
    result.sampleRate       = sampleRate;
    result.irGeneration     = processor.getRooms().getGeneration();
    result.measuredT60      = processor.getRooms().getInfo().t60;
    result.targetT60        = processor.getCurrentRoom().t60;
    result.reportedLatency  = processor.getLatencySamples();
    result.executionProvider = processor.getRooms().getProviderName();
    result.modelFile        = processor.getRooms().getModelFile().getFullPathName();

    if (progress != nullptr) progress->store(1.0f);

    processor.releaseResources();
    return result;
}

//==============================================================================
OfflineRenderer::Result OfflineRenderer::renderFile(const juce::File& input,
                                                    const Options& options,
                                                    std::atomic<float>* progress,
                                                    std::atomic<bool>*  cancel)
{
    Result result;

    juce::AudioFormatManager fm;
    fm.registerBasicFormats();

    std::unique_ptr<juce::AudioFormatReader> reader(fm.createReaderFor(input));
    if (reader == nullptr)
    {
        result.error = "could not read audio file: " + input.getFullPathName();
        return result;
    }

    const int fileLen  = (int) reader->lengthInSamples;
    const int fileNumCh = juce::jmax(1, (int) reader->numChannels);
    if (fileLen <= 0)
    {
        result.error = "audio file is empty: " + input.getFullPathName();
        return result;
    }

    juce::AudioBuffer<float> fileBuf(fileNumCh, fileLen);
    fileBuf.clear();
    reader->read(&fileBuf, 0, fileLen, 0, true, true);

    //── Resample to the requested rate if the file rate differs ───────────────
    if (std::abs(reader->sampleRate - options.sampleRate) > 0.5 && options.sampleRate > 0.0)
    {
        const double speedRatio = reader->sampleRate / options.sampleRate;   // in / out
        const int outLen = juce::jmax(1, (int) std::ceil((double) fileLen / speedRatio));

        juce::AudioBuffer<float> resampled(fileNumCh, outLen);
        resampled.clear();
        for (int ch = 0; ch < fileNumCh; ++ch)
        {
            juce::LagrangeInterpolator interp;
            interp.reset();
            interp.process(speedRatio, fileBuf.getReadPointer(ch), resampled.getWritePointer(ch), outLen);
        }
        fileBuf = std::move(resampled);
    }

    return render(fileBuf, options, progress, cancel);
}

//==============================================================================
bool OfflineRenderer::writeWav(const juce::File& out,
                               const juce::AudioBuffer<float>& audio,
                               double sampleRate,
                               int bitDepth)
{
    out.getParentDirectory().createDirectory();
    out.deleteFile();

    std::unique_ptr<juce::OutputStream> stream = out.createOutputStream();
    if (stream == nullptr) return false;

    using SF = juce::AudioFormatWriterOptions::SampleFormat;
    const int bits = (bitDepth == 32) ? 32 : (bitDepth == 16 ? 16 : 24);
    const auto fmt = (bitDepth == 32) ? SF::floatingPoint : SF::integral;

    juce::WavAudioFormat wav;
    const auto opts = juce::AudioFormatWriterOptions{}
                          .withSampleRate(sampleRate)
                          .withNumChannels(juce::jmax(1, audio.getNumChannels()))
                          .withBitsPerSample(bits)
                          .withSampleFormat(fmt);

    std::unique_ptr<juce::AudioFormatWriter> writer(wav.createWriterFor(stream, opts));
    if (writer == nullptr) return false;   // stream is left intact and freed here on failure

    return writer->writeFromAudioSampleBuffer(audio, 0, audio.getNumSamples());
}
