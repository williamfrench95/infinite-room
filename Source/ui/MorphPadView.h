#pragma once
#include <JuceHeader.h>
#include "PluginProcessor.h"

#include <array>

/** XY morph pad with four corner preset selectors and a decay-time heat field.
    This is the instrument's focus surface. */
class MorphPadView : public juce::Component,
                     private juce::MultiTimer
{
public:
    explicit MorphPadView(InfiniteRoomProcessor& p);

    void paint(juce::Graphics&) override;
    void resized() override;
    void mouseDown(const juce::MouseEvent&) override;
    void mouseDrag(const juce::MouseEvent&) override;
    void mouseUp(const juce::MouseEvent&) override;
    void mouseEnter(const juce::MouseEvent&) override;
    void mouseExit(const juce::MouseEvent&) override;
    bool keyPressed(const juce::KeyPress&) override;

    /** Show/hide the inference-busy ring. Called by the editor timer. */
    void setBusy(bool shouldBeBusy);


private:
    enum TimerId { kMotionTimer = 0, kBreathTimer = 1 };

    void timerCallback(int timerId) override;

    juce::Rectangle<float> padRect() const;
    void updateFromMouse(juce::Point<int> p);
    void push();               // processor.updateMorphPad(...)
    void nudge(float dx, float dy);
    void rebuildHeatField();   // bilinear decay-time field into heatField
    int  cornerPreset(const juce::ComboBox& box) const;

    bool  motionOn() const;
    void  updateMotionTimer();
    void  pushTrail();
    bool  hasTrail() const;

    InfiniteRoomProcessor& processor;
    const InfiniteRoomProcessor::VisualMeters& meters;
    std::atomic<float>* uiMotionParam { nullptr };

    juce::ComboBox cornerTL, cornerTR, cornerBL, cornerBR;
    juce::Point<float> pos {0.5f, 0.5f};
    juce::Image heatField;
    bool busy {false};
    bool dragging {false};

    // Fading drag trail: the last ~400 ms of normalised dot positions.
    struct TrailPt { juce::Point<float> p; double t; };
    static constexpr int kTrailN = 24;
    std::array<TrailPt, kTrailN> trail {};
    int trailHead {0}, trailCount {0};


    // Breathing heat field.
    double breathPhase {0.0};
    double lastBreathMs {0.0};
    float  breathEnergy {0.0f};

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(MorphPadView)
};
