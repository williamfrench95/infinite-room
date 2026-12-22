#include "InfiniteRoomLookAndFeel.h"

InfiniteRoomLookAndFeel::InfiniteRoomLookAndFeel()
{
    using juce::Colour;

    setColour(juce::ResizableWindow::backgroundColourId, theme::night1);

    // Sliders
    setColour(juce::Slider::rotarySliderFillColourId,    theme::amber);
    setColour(juce::Slider::rotarySliderOutlineColourId, theme::ash);
    setColour(juce::Slider::backgroundColourId,          theme::night2);
    setColour(juce::Slider::thumbColourId,               theme::amberGlow);
    setColour(juce::Slider::textBoxTextColourId,         theme::bone);
    setColour(juce::Slider::textBoxBackgroundColourId,   Colour(0x00000000));
    setColour(juce::Slider::textBoxOutlineColourId,      Colour(0x00000000));

    // ComboBox — no flat outline; the rim is drawn as glass emboss.
    setColour(juce::ComboBox::backgroundColourId, Colour(0x00000000));
    setColour(juce::ComboBox::textColourId,       theme::fog);
    setColour(juce::ComboBox::outlineColourId,    Colour(0x00000000));
    setColour(juce::ComboBox::arrowColourId,      theme::fog);
    setColour(juce::ComboBox::buttonColourId,     Colour(0x00000000));
    setColour(juce::ComboBox::focusedOutlineColourId, Colour(0x00000000));

    // PopupMenu — glass sheet, amber highlight, night text on the highlight.
    setColour(juce::PopupMenu::backgroundColourId,            theme::night0);
    setColour(juce::PopupMenu::textColourId,                  theme::bone);
    setColour(juce::PopupMenu::headerTextColourId,            theme::fog);
    setColour(juce::PopupMenu::highlightedBackgroundColourId, theme::amber);
    setColour(juce::PopupMenu::highlightedTextColourId,       theme::night1);

    // Buttons — glass raised; the "on" state fills amber with night text.
    setColour(juce::TextButton::buttonColourId,   Colour(0x00000000));
    setColour(juce::TextButton::buttonOnColourId, theme::amber);
    setColour(juce::TextButton::textColourOffId,  theme::fog);
    setColour(juce::TextButton::textColourOnId,   theme::night1);

    setColour(juce::ToggleButton::textColourId,        theme::fog);
    setColour(juce::ToggleButton::tickColourId,        theme::amber);
    setColour(juce::ToggleButton::tickDisabledColourId, theme::ash);

    // Labels
    setColour(juce::Label::textColourId,       theme::bone);
    setColour(juce::Label::backgroundColourId, Colour(0x00000000));
    setColour(juce::Label::outlineColourId,    Colour(0x00000000));

    setColour(juce::TooltipWindow::backgroundColourId, theme::night0);
    setColour(juce::TooltipWindow::textColourId,       theme::bone);
    setColour(juce::TooltipWindow::outlineColourId,    Colour(0x00000000));
}

//==============================================================================
void InfiniteRoomLookAndFeel::drawRotarySlider(juce::Graphics& g, int x, int y, int width, int height,
                                               float sliderPos, float rotaryStartAngle,
                                               float rotaryEndAngle, juce::Slider&)
{
    const auto bounds = juce::Rectangle<int>(x, y, width, height).toFloat();
    const auto centre = bounds.getCentre();
    const float radius = juce::jmin(bounds.getWidth(), bounds.getHeight()) * 0.5f - 3.0f;

    auto pointOnArc = [centre](float r, float angle)
    {
        return juce::Point<float>(centre.x + r * std::cos(angle - juce::MathConstants<float>::halfPi),
                                  centre.y + r * std::sin(angle - juce::MathConstants<float>::halfPi));
    };

    // Recessed night2 disc; the rim follows the light (lit top-left, shadow bottom-right).
    g.setColour(theme::night2);
    g.fillEllipse(centre.x - radius, centre.y - radius, radius * 2.0f, radius * 2.0f);
    theme::strokeRim(g, { centre.x - radius, centre.y - radius, radius * 2.0f, radius * 2.0f }, radius,
                     juce::Colour(0xFFFFFAF0).withAlpha(0.16f), juce::Colours::black.withAlpha(0.45f));

    const float arcRadius = radius + 3.0f;
    const float trackThickness = 2.5f;

    // Full track: ash at 40 % over the whole 270° sweep.
    juce::Path track;
    track.addCentredArc(centre.x, centre.y, arcRadius, arcRadius, 0.0f,
                        rotaryStartAngle, rotaryEndAngle, true);
    g.setColour(theme::ash.withAlpha(0.40f));
    g.strokePath(track, juce::PathStrokeType(trackThickness, juce::PathStrokeType::curved,
                                             juce::PathStrokeType::rounded));

    // Value arc: amber → amberGlow gradient running along the swept arc.
    const float toAngle = rotaryStartAngle + sliderPos * (rotaryEndAngle - rotaryStartAngle);
    juce::Path value;
    value.addCentredArc(centre.x, centre.y, arcRadius, arcRadius, 0.0f,
                        rotaryStartAngle, toAngle, true);
    const auto arcStart = pointOnArc(arcRadius, rotaryStartAngle);
    const auto arcEnd   = pointOnArc(arcRadius, toAngle);
    g.setGradientFill(juce::ColourGradient(theme::amber,    arcStart.x, arcStart.y,
                                           theme::amberGlow, arcEnd.x,   arcEnd.y, false));
    g.strokePath(value, juce::PathStrokeType(trackThickness, juce::PathStrokeType::curved,
                                             juce::PathStrokeType::rounded));

    // Cap dot at the value end: amberGlow with a small glow.
    const auto dot = pointOnArc(arcRadius, toAngle);
    theme::drawGlow(g, dot, 6.0f, theme::amberGlow, 0.55f);
    const float dotR = 2.6f;
    g.setColour(theme::amberGlow);
    g.fillEllipse(dot.x - dotR, dot.y - dotR, dotR * 2.0f, dotR * 2.0f);
}

//==============================================================================
void InfiniteRoomLookAndFeel::drawComboBox(juce::Graphics& g, int width, int height, bool /*isButtonDown*/,
                                           int /*buttonX*/, int /*buttonY*/, int /*buttonW*/, int /*buttonH*/,
                                           juce::ComboBox& box)
{
    const auto bounds = juce::Rectangle<int>(0, 0, width, height).toFloat();

    // Glass raised surface with embossed rim (no flat outline).
    theme::drawGlass(g, bounds, theme::Glass::Raised, theme::controlRadius);
    if (box.hasKeyboardFocus(false))
        theme::strokeRim(g, bounds, theme::controlRadius,
                         theme::amber.withAlpha(0.5f), theme::amber.withAlpha(0.1f));

    // Small chevron on the right.
    const float cx = (float) width - 12.0f;
    const float cy = (float) height * 0.5f;
    const float s  = 3.0f;
    juce::Path chevron;
    chevron.startNewSubPath(cx - s, cy - s * 0.5f);
    chevron.lineTo(cx,     cy + s * 0.5f);
    chevron.lineTo(cx + s, cy - s * 0.5f);
    g.setColour(box.findColour(juce::ComboBox::arrowColourId));
    g.strokePath(chevron, juce::PathStrokeType(1.4f, juce::PathStrokeType::curved,
                                               juce::PathStrokeType::rounded));
}

juce::Font InfiniteRoomLookAndFeel::getComboBoxFont(juce::ComboBox&)
{
    return theme::textFont(12.0f);
}

void InfiniteRoomLookAndFeel::positionComboBoxText(juce::ComboBox& box, juce::Label& label)
{
    label.setBounds(8, 0, box.getWidth() - 22, box.getHeight());
    label.setFont(theme::textFont(12.0f));
    label.setColour(juce::Label::textColourId, box.findColour(juce::ComboBox::textColourId));
    label.setJustificationType(juce::Justification::centredLeft);
}

//==============================================================================
void InfiniteRoomLookAndFeel::drawPopupMenuBackground(juce::Graphics& g, int width, int height)
{
    const auto bounds = juce::Rectangle<int>(0, 0, width, height).toFloat();
    // Glass sheet: night0 at 85 % with a lit rim.
    g.setColour(theme::night0.withAlpha(0.85f));
    g.fillRoundedRectangle(bounds, theme::controlRadius);
    theme::strokeRim(g, bounds, theme::controlRadius,
                     juce::Colour(0xFFFFFAF0).withAlpha(0.14f), juce::Colours::black.withAlpha(0.40f));
}

juce::Font InfiniteRoomLookAndFeel::getPopupMenuFont()
{
    return theme::textFont(12.0f);
}

//==============================================================================
void InfiniteRoomLookAndFeel::drawButtonBackground(juce::Graphics& g, juce::Button& button,
                                                   const juce::Colour& /*backgroundColour*/,
                                                   bool shouldDrawButtonAsHighlighted,
                                                   bool shouldDrawButtonAsDown)
{
    const auto bounds = button.getLocalBounds().toFloat();
    const float r = theme::controlRadius;
    const bool on = button.getToggleState();

    if (on)
    {
        // The one filled element: amber with a lit amber rim.
        juce::Colour fill = shouldDrawButtonAsDown ? theme::amberDeep : theme::amber;
        g.setColour(fill);
        g.fillRoundedRectangle(bounds, r);
        theme::strokeRim(g, bounds, r, theme::amberGlow.withAlpha(0.9f),
                         theme::amberDeep.withAlpha(0.6f), 1.2f);
    }
    else
    {
        theme::drawGlass(g, bounds, theme::Glass::Raised, r);
        if (shouldDrawButtonAsHighlighted)
            theme::strokeRim(g, bounds, r, theme::amber.withAlpha(0.5f), theme::amber.withAlpha(0.1f));
        if (shouldDrawButtonAsDown)
        {
            g.setColour(juce::Colours::black.withAlpha(0.15f));
            g.fillRoundedRectangle(bounds, r);
        }
    }
}

juce::Font InfiniteRoomLookAndFeel::getTextButtonFont(juce::TextButton&, int /*buttonHeight*/)
{
    return theme::textFont(12.0f);
}

void InfiniteRoomLookAndFeel::drawButtonText(juce::Graphics& g, juce::TextButton& button,
                                             bool /*shouldDrawButtonAsHighlighted*/,
                                             bool /*shouldDrawButtonAsDown*/)
{
    const bool on = button.getToggleState();
    g.setColour(on ? button.findColour(juce::TextButton::textColourOnId)
                   : button.findColour(juce::TextButton::textColourOffId));
    g.setFont(theme::textFont(12.0f));
    g.drawText(button.getButtonText(), button.getLocalBounds(),
               juce::Justification::centred, false);
}

//==============================================================================
void InfiniteRoomLookAndFeel::drawToggleButton(juce::Graphics& g, juce::ToggleButton& button,
                                               bool shouldDrawButtonAsHighlighted,
                                               bool /*shouldDrawButtonAsDown*/)
{
    const auto bounds = button.getLocalBounds().toFloat();
    const bool on = button.getToggleState();

    // Glass chip; "on" gets an amber rim (glow), never an amber fill.
    theme::drawGlass(g, bounds, theme::Glass::Raised, theme::chipRadius);
    if (on)
        theme::strokeRim(g, bounds, theme::chipRadius, theme::amber, theme::amberDeep.withAlpha(0.5f), 1.3f);
    else if (shouldDrawButtonAsHighlighted)
        theme::strokeRim(g, bounds, theme::chipRadius, theme::fog.withAlpha(0.4f), theme::fog.withAlpha(0.1f));

    g.setColour(on ? theme::amber : theme::fog);
    g.setFont(theme::textFont(11.0f));
    g.drawText(button.getButtonText(), bounds, juce::Justification::centred, false);
}
