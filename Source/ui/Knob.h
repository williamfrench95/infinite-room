#pragma once

#include <JuceHeader.h>
#include "Theme.h"

/**
 * Knob — a labelled arc rotary: uppercase caption above, arc knob, value below.
 * No textbox, popup disabled, double-click resets to the parameter default.
 * Total 48 × 72.
 */
class Knob : public juce::Component,
             private juce::Timer
{
public:
    enum class ValueFormat { Seconds1, Hz, Hz1, Ms, Db1Signed, Percent, Times2 };

    Knob(juce::AudioProcessorValueTreeState& apvts,
         const juce::String& paramId,
         const juce::String& label,
         ValueFormat fmt);

    void paint(juce::Graphics&) override;
    void resized() override;

    // Motion (see docs/DESIGN.md §5): forwarded from the child slider.
    void mouseEnter(const juce::MouseEvent&) override;
    void mouseExit(const juce::MouseEvent&) override;
    void mouseDown(const juce::MouseEvent&) override;
    void mouseUp(const juce::MouseEvent&) override;
    void mouseDrag(const juce::MouseEvent&) override;
    void mouseDoubleClick(const juce::MouseEvent&) override;

    static constexpr int kWidth  = 48;
    static constexpr int kHeight = 72;

private:
    void timerCallback() override;
    juce::String formatValue(double v) const;
    void updateValueLabel();
    void kick();   // ensure the animation timer is running

    juce::Slider slider;
    juce::Label  nameLabel, valueLabel;
    ValueFormat  format;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> attachment;

    float hoverAmount { 0.0f };   // eased 0..1 hover glow
    float hoverTarget { 0.0f };
    float blinkAmount { 0.0f };   // 1 → 0 reset blink
    bool  dragging    { false };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(Knob)
};
