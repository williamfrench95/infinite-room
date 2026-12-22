#pragma once

#include <JuceHeader.h>
#include <atomic>

/** Plays an audio file through the reverb. Used by the standalone app's footer. */
class FilePlayer
{
public:
    FilePlayer();
    ~FilePlayer();

    void prepare(double sampleRate, int maxBlockSize);
    void release();

    /** Replaces the buffer with file audio if a file is loaded. Audio thread. */
    void process(juce::AudioBuffer<float>& buffer);

    bool load(const juce::File&);
    void play();
    void stop();
    void setLooping(bool);

    /** Position as a fraction of the file, 0 to 1. */
    double getPosition() const;
    void   setPosition(double fraction);

    bool isLoaded()  const { return loaded.load(); }
    bool isPlaying() const { return transport.isPlaying(); }
    bool isLooping() const { return looping.load(); }
    const juce::File& getFile() const { return file; }

private:
    juce::AudioFormatManager   formats;
    juce::TimeSliceThread      readAhead { "Infinite Room file reader" };
    juce::AudioTransportSource transport;
    std::unique_ptr<juce::AudioFormatReaderSource> source;
    juce::File        file;
    double            sampleRate {48000.0};
    int               maxBlock {512};
    std::atomic<bool> loaded {false}, looping {true};
};
