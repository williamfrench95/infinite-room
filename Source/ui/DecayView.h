#pragma once
#include <JuceHeader.h>
#include "PluginProcessor.h"

/** Envelope-in-dB display of the IR in use, with target line, tail marker and a live
    energy cursor that reads the wet tail against a decaying peak. */
class DecayView : public juce::Component,
                  private juce::Timer
{
public:
    explicit DecayView(InfiniteRoomProcessor& p);

    /** New envelope (dB, 0 at the top, ~400 points over InfiniteRoomProcessor::kIRLengthSeconds). Called by the editor. */
    void setCurve(std::vector<float> dbPoints);
    /** Re-read T60 / tail start / room from the processor (cheap; called by the editor after setCurve). */
    void refreshMeta();

    void paint(juce::Graphics&) override;
    void resized() override;

private:
    void timerCallback() override;
    juce::Rectangle<float> plotRect() const;
    void rebuildPaths();
    bool motionOn() const;
    int  cursorXForLevel(float levelDb, juce::Rectangle<float> plot) const;

    InfiniteRoomProcessor& processor;
    const InfiniteRoomProcessor::VisualMeters& meters;
    std::atomic<float>* uiMotionParam { nullptr };

    std::vector<float> curve;
    juce::Path linePath, fillPath;   // built once per setCurve / resize
    float measuredT60 {0.f}, targetT60 {0.f}, tailStart {0.f};

    // Live energy cursor.
    float  peakDb {-120.0f};
    double lastTickMs {0.0};
    float  cursorLevelDb {-60.0f};
    bool   cursorVisible {false};
    int    lastCursorX {-1};

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(DecayView)
};
