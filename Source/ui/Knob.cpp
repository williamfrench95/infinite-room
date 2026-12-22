#include "Knob.h"

Knob::Knob(juce::AudioProcessorValueTreeState& apvts,
           const juce::String& paramId,
           const juce::String& label,
           ValueFormat fmt)
    : format(fmt)
{
    nameLabel.setText(label.toUpperCase(), juce::dontSendNotification);
    nameLabel.setFont(theme::microFont());
    nameLabel.setColour(juce::Label::textColourId, theme::fog);
    nameLabel.setJustificationType(juce::Justification::centred);
    nameLabel.setInterceptsMouseClicks(false, false);
    addAndMakeVisible(nameLabel);

    slider.setSliderStyle(juce::Slider::RotaryVerticalDrag);
    slider.setRotaryParameters(juce::MathConstants<float>::pi * 1.25f,
                               juce::MathConstants<float>::pi * 2.75f, true);
    slider.setTextBoxStyle(juce::Slider::NoTextBox, false, 0, 0);
    slider.setPopupDisplayEnabled(false, false, nullptr);
    slider.addMouseListener(this, false);   // forward hover/drag/double-click for motion
    addAndMakeVisible(slider);

    valueLabel.setFont(theme::dataFont(12.0f));
    valueLabel.setColour(juce::Label::textColourId, theme::bone);
    valueLabel.setJustificationType(juce::Justification::centred);
    valueLabel.setInterceptsMouseClicks(false, false);
    addAndMakeVisible(valueLabel);

    attachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment>(
        apvts, paramId, slider);

    if (auto* param = apvts.getParameter(paramId))
        slider.setDoubleClickReturnValue(true,
            param->convertFrom0to1(param->getDefaultValue()));

    slider.onValueChange = [this] { updateValueLabel(); };
    updateValueLabel();
}

void Knob::updateValueLabel()
{
    valueLabel.setText(formatValue(slider.getValue()), juce::dontSendNotification);
}

juce::String Knob::formatValue(double v) const
{
    switch (format)
    {
        case ValueFormat::Seconds1:
            return juce::String(v, 1) + " s";
        case ValueFormat::Hz:
            return juce::String(juce::roundToInt(v)) + " Hz";
        case ValueFormat::Hz1:
            return juce::String(v, 1) + " Hz";
        case ValueFormat::Ms:
            return juce::String(juce::roundToInt(v)) + " ms";
        case ValueFormat::Db1Signed:
        {
            juce::String s = (v >= 0.0 ? "+" : "-") + juce::String(std::abs(v), 1);
            return s + " dB";
        }
        case ValueFormat::Percent:
            return juce::String(juce::roundToInt(v * 100.0)) + " %";
        case ValueFormat::Times2:
            return juce::String(v, 2) + juce::String::fromUTF8("\xC3\x97");   // ×
    }
    return juce::String(v, 1);
}

void Knob::resized()
{
    auto r = getLocalBounds();
    nameLabel.setBounds(r.removeFromTop(14));
    valueLabel.setBounds(r.removeFromBottom(14));
    slider.setBounds(r);   // 40 px knob region, centred by the LookAndFeel
}

//── Motion ────────────────────────────────────────────────────────────────────
void Knob::kick()
{
    if (! isTimerRunning())
        startTimerHz(30);
}

void Knob::mouseEnter(const juce::MouseEvent&) { hoverTarget = 1.0f; kick(); }
void Knob::mouseExit (const juce::MouseEvent&) { hoverTarget = 0.0f; kick(); }
void Knob::mouseDown (const juce::MouseEvent&) { dragging = true;  hoverTarget = 1.0f; kick(); repaint(); }
void Knob::mouseUp   (const juce::MouseEvent&) { dragging = false; kick(); repaint(); }
void Knob::mouseDrag (const juce::MouseEvent&) { if (dragging) repaint(); }

void Knob::mouseDoubleClick(const juce::MouseEvent&)
{
    blinkAmount = 1.0f;   // the LookAndFeel arc snaps to default; blink it once
    kick();
}

void Knob::timerCallback()
{
    hoverAmount += (hoverTarget - hoverAmount) * 0.25f;      // ~120 ms ease at 30 Hz
    blinkAmount *= 0.72f;                                    // ~150 ms decay

    const bool settled = std::abs(hoverAmount - hoverTarget) < 0.01f
                      && blinkAmount < 0.02f && ! dragging;
    if (settled)
    {
        hoverAmount = hoverTarget;
        blinkAmount = 0.0f;
        stopTimer();
    }
    repaint();
}

void Knob::paint(juce::Graphics& g)
{
    // Hover glow: an amber halo around the disc (the slider corners are transparent).
    const float glow = juce::jlimit(0.0f, 1.0f, hoverAmount + blinkAmount);
    if (glow > 0.01f)
    {
        const auto knobArea = juce::Rectangle<int>(getLocalBounds()).withTrimmedTop(14).withTrimmedBottom(14).toFloat();
        const auto centre = knobArea.getCentre();
        const float radius = juce::jmin(knobArea.getWidth(), knobArea.getHeight()) * 0.5f;
        theme::drawGlow(g, centre, radius + 6.0f, theme::amber, 0.30f * glow);
    }

    // While dragging: the value in a small glass chip above the disc.
    if (dragging)
    {
        nameLabel.setVisible(false);
        const juce::String txt = formatValue(slider.getValue());
        auto chip = juce::Rectangle<float>(0.0f, 0.0f, (float) getWidth(), 15.0f);
        theme::drawGlass(g, chip.reduced(1.0f), theme::Glass::Raised, theme::chipRadius);
        g.setColour(theme::bone);
        g.setFont(theme::dataFont(12.0f));
        g.drawText(txt, chip, juce::Justification::centred, false);
    }
    else if (! nameLabel.isVisible())
    {
        nameLabel.setVisible(true);
    }
}
