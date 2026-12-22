#include "FilePlayer.h"
#include <cmath>

FilePlayer::FilePlayer()
{
    formats.registerBasicFormats();
}

FilePlayer::~FilePlayer()
{
    transport.setSource(nullptr);
}

void FilePlayer::prepare(double newSampleRate, int maxBlockSize)
{
    sampleRate = newSampleRate;
    maxBlock   = maxBlockSize;
    transport.prepareToPlay(maxBlock, sampleRate);
}

void FilePlayer::release()
{
    transport.stop();
    transport.releaseResources();
}

void FilePlayer::process(juce::AudioBuffer<float>& buffer)
{
    if (! loaded.load()) return;
    transport.getNextAudioBlock(juce::AudioSourceChannelInfo(buffer));
}

bool FilePlayer::load(const juce::File& newFile)
{
    std::unique_ptr<juce::AudioFormatReader> reader(formats.createReaderFor(newFile));
    if (reader == nullptr) return false;

    loaded.store(false);
    transport.stop();
    transport.setSource(nullptr);

    // Disk reads happen on the reader thread, 32k samples ahead of playback.
    if (! readAhead.isThreadRunning()) readAhead.startThread();
    const double fileRate = reader->sampleRate;
    source = std::make_unique<juce::AudioFormatReaderSource>(reader.release(), true);
    source->setLooping(looping.load());
    transport.setSource(source.get(), 32768, &readAhead, fileRate);
    transport.prepareToPlay(maxBlock, sampleRate);
    file = newFile;
    loaded.store(true);
    return true;
}

void FilePlayer::play()
{
    if (! loaded.load()) return;
    transport.setPosition(0.0);
    transport.start();
}

void FilePlayer::stop()
{
    transport.stop();
    transport.setPosition(0.0);
}

void FilePlayer::setLooping(bool shouldLoop)
{
    looping.store(shouldLoop);
    if (source != nullptr) source->setLooping(shouldLoop);
}

double FilePlayer::getPosition() const
{
    const double length = transport.getLengthInSeconds();
    return length > 0.0 ? std::fmod(transport.getCurrentPosition(), length) / length : 0.0;
}

void FilePlayer::setPosition(double fraction)
{
    transport.setPosition(juce::jlimit(0.0, 1.0, fraction) * transport.getLengthInSeconds());
}
