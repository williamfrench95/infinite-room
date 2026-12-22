#include "MorphPadView.h"
#include "Theme.h"
#include "../Presets.h"

#include <cmath>

namespace
{
    const juce::String kMidDot = juce::CharPointer_UTF8("\xC2\xB7");   // middle dot

    constexpr int   kCellsX = 48, kCellsY = 40;
    constexpr float kMinDecay = 0.3f, kMaxDecay = 4.0f;

    constexpr double kTrailLenMs = 400.0;
    constexpr double kBusyPeriodMs = 1200.0;   // one arc revolution
    constexpr double kBreathRateHz = 0.4;      // heat-field breathing rate

    float logNorm(float decay)
    {
        const float lo = std::log(kMinDecay), hi = std::log(kMaxDecay);
        return juce::jlimit(0.0f, 1.0f, (std::log(juce::jlimit(kMinDecay, kMaxDecay, decay)) - lo) / (hi - lo));
    }

    double nowMs() { return juce::Time::getMillisecondCounterHiRes(); }

    float energyFromRms(float rms)
    {
        if (rms <= 1.0e-7f) return 0.0f;
        return juce::jlimit(0.0f, 60.0f, 20.0f * std::log10(rms) + 60.0f) / 60.0f;
    }
}

MorphPadView::MorphPadView(InfiniteRoomProcessor& p)
    : processor(p), meters(p.getVisualMeters())
{
    setWantsKeyboardFocus(true);

    if (auto* rp = processor.getParameters().getRawParameterValue("uimotion"))
        uiMotionParam = rp;

    for (auto* box : { &cornerTL, &cornerTR, &cornerBL, &cornerBR })
    {
        for (int i = 0; i < kNumPresets; ++i)
            box->addItem(kFactoryPresets[i].name, i + 1);   // ids 1-12

        box->setColour(juce::ComboBox::backgroundColourId, juce::Colours::transparentBlack);
        box->setColour(juce::ComboBox::outlineColourId,    juce::Colours::transparentBlack);
        box->setColour(juce::ComboBox::textColourId,       theme::fog);
        box->setColour(juce::ComboBox::arrowColourId,      theme::fog);
        box->onChange = [this] { rebuildHeatField(); push(); repaint(); };
        box->addMouseListener(this, false);
        addAndMakeVisible(*box);
    }

    cornerTL.setSelectedId(1,  juce::dontSendNotification);   // Booth
    cornerTR.setSelectedId(3,  juce::dontSendNotification);   // Studio
    cornerBL.setSelectedId(7,  juce::dontSendNotification);   // Cathedral
    cornerBR.setSelectedId(12, juce::dontSendNotification);   // Underground Vault

    rebuildHeatField();

    lastBreathMs = nowMs();
    startTimer(kBreathTimer, 33);   // 30 Hz breathing poll (idles cheaply when quiet)
}

//==============================================================================
int MorphPadView::cornerPreset(const juce::ComboBox& box) const
{
    return juce::jlimit(0, kNumPresets - 1, box.getSelectedId() - 1);
}

bool MorphPadView::motionOn() const
{
    return uiMotionParam == nullptr || uiMotionParam->load() >= 0.5f;
}

void MorphPadView::rebuildHeatField()
{
    const float tl = kFactoryPresets[cornerPreset(cornerTL)].decayTime;
    const float tr = kFactoryPresets[cornerPreset(cornerTR)].decayTime;
    const float bl = kFactoryPresets[cornerPreset(cornerBL)].decayTime;
    const float br = kFactoryPresets[cornerPreset(cornerBR)].decayTime;

    heatField = juce::Image(juce::Image::ARGB, kCellsX, kCellsY, true);
    juce::Image::BitmapData data(heatField, juce::Image::BitmapData::writeOnly);

    for (int cy = 0; cy < kCellsY; ++cy)
    {
        const float v = (cy + 0.5f) / (float) kCellsY;   // 0 top .. 1 bottom
        for (int cx = 0; cx < kCellsX; ++cx)
        {
            const float u = (cx + 0.5f) / (float) kCellsX;
            const float decay = tl * (1.0f - u) * (1.0f - v) + tr * u * (1.0f - v)
                              + bl * (1.0f - u) * v         + br * u * v;
            const float alpha = 0.04f + logNorm(decay) * (0.20f - 0.04f);
            data.setPixelColour(cx, cy, theme::amber.withAlpha(alpha));
        }
    }
}

void MorphPadView::setBusy(bool shouldBeBusy)
{
    if (busy != shouldBeBusy)
    {
        busy = shouldBeBusy;
        updateMotionTimer();
        repaint();
    }
}

//==============================================================================
juce::Rectangle<float> MorphPadView::padRect() const
{
    const float w = (float) getWidth();
    const float h = (float) getHeight();
    const float top    = 12.0f + 20.0f + 8.0f;   // top row bottom + 8
    const float bottom = (h - 32.0f) - 8.0f;      // bottom row top - 8
    return { 12.0f, top, w - 24.0f, bottom - top };
}

void MorphPadView::resized()
{
    const int cw = 132, ch = 20;
    const int rightX = getWidth() - 12 - cw;
    cornerTL.setBounds(12,     12,               cw, ch);
    cornerTR.setBounds(rightX, 12,               cw, ch);
    cornerBL.setBounds(12,     getHeight() - 32, cw, ch);
    cornerBR.setBounds(rightX, getHeight() - 32, cw, ch);
}

void MorphPadView::paint(juce::Graphics& g)
{
    theme::drawGlass(g, getLocalBounds().toFloat(), theme::Glass::Card);

    const auto pr = padRect();
    if (pr.getWidth() <= 1.0f || pr.getHeight() <= 1.0f)
        return;

    // Recessed well surface.
    theme::drawWell(g, pr);

    // Heat field, clipped to the well's rounded rect, breathing with the wet level.
    if (heatField.isValid())
    {
        juce::Path clip;
        clip.addRoundedRectangle(pr, theme::controlRadius);
        g.saveState();
        g.reduceClipRegion(clip);
        float op = 1.0f;
        if (motionOn())
            op = juce::jlimit(0.0f, 1.0f, 1.0f + 0.03f * breathEnergy * (float) std::sin(breathPhase));
        g.setOpacity(op);
        g.setImageResamplingQuality(juce::Graphics::mediumResamplingQuality);
        g.drawImage(heatField, pr);
        g.restoreState();
    }

    // 4 x 4 grid, ash at 25 %.
    g.setColour(theme::ash.withAlpha(0.25f));
    for (int i = 1; i < 4; ++i)
    {
        const float x = pr.getX() + pr.getWidth()  * (i / 4.0f);
        const float y = pr.getY() + pr.getHeight() * (i / 4.0f);
        g.drawLine(x, pr.getY(), x, pr.getBottom(), 1.0f);
        g.drawLine(pr.getX(), y, pr.getRight(), y, 1.0f);
    }

    const float dx = pr.getX() + pos.x * pr.getWidth();
    const float dy = pr.getY() + pos.y * pr.getHeight();

    // Crosshair from the dot to the four edges.
    g.setColour(theme::amberDeep);
    g.drawLine(pr.getX(), dy, pr.getRight(), dy, 1.0f);
    g.drawLine(dx, pr.getY(), dx, pr.getBottom(), 1.0f);

    // Fading drag trail behind the dot.
    if (trailCount > 0)
    {
        const double t = nowMs();
        juce::Point<float> prev;
        bool havePrev = false;
        for (int k = 0; k < trailCount; ++k)
        {
            const int idx = (trailHead - 1 - k + kTrailN * 2) % kTrailN;
            const auto& tp = trail[(size_t) idx];
            const double age = t - tp.t;
            if (age > kTrailLenMs) break;
            const juce::Point<float> pt { pr.getX() + tp.p.x * pr.getWidth(),
                                          pr.getY() + tp.p.y * pr.getHeight() };
            if (havePrev)
            {
                const float a = 0.5f * (float) (1.0 - age / kTrailLenMs);
                g.setColour(theme::amber.withAlpha(juce::jlimit(0.0f, 0.5f, a)));
                g.drawLine(juce::Line<float>(prev, pt), 2.0f);
            }
            prev = pt;
            havePrev = true;
        }
    }

    // Busy: a thin amber arc (270°) sweeping around the dot.
    if (busy)
    {
        const float radius = 15.0f;
        const float start = (float) (juce::MathConstants<double>::twoPi
                                     * std::fmod(nowMs() / kBusyPeriodMs, 1.0));
        const float end = start + juce::degreesToRadians(270.0f);
        juce::Path arc;
        arc.addCentredArc(dx, dy, radius, radius, 0.0f, start, end, true);
        g.setColour(theme::amber);
        g.strokePath(arc, juce::PathStrokeType(1.5f));
    }

    // The dot: the one amber-filled element, with a soft glow halo.
    theme::drawGlow(g, { dx, dy }, 28.0f, theme::amber, 0.35f);
    g.setColour(theme::amber);
    g.fillEllipse(dx - 9.0f, dy - 9.0f, 18.0f, 18.0f);

    // Readout in the bottom left corner, clear of the crosshair at the centre.
    g.setFont(theme::dataFont(9.0f));
    g.setColour(theme::fog);
    const juce::String readout = juce::String(juce::roundToInt(pos.x * 100.0f)) + " % " + kMidDot
                               + " " + juce::String(juce::roundToInt(pos.y * 100.0f)) + " %";
    g.drawText(readout,
               juce::Rectangle<float>(pr.getX() + 10.0f, pr.getBottom() - 20.0f, 120.0f, 12.0f),
               juce::Justification::centredLeft);
}

//==============================================================================
void MorphPadView::mouseDown(const juce::MouseEvent& e)
{
    if (e.eventComponent != this) return;
    grabKeyboardFocus();
    dragging = true;
    updateFromMouse(e.getPosition());
    pushTrail();
    updateMotionTimer();
}

void MorphPadView::mouseDrag(const juce::MouseEvent& e)
{
    if (e.eventComponent != this) return;
    updateFromMouse(e.getPosition());
    pushTrail();
}

void MorphPadView::mouseUp(const juce::MouseEvent& e)
{
    if (e.eventComponent != this) return;
    dragging = false;
    updateMotionTimer();
}

void MorphPadView::mouseEnter(const juce::MouseEvent& e)
{
    for (auto* box : { &cornerTL, &cornerTR, &cornerBL, &cornerBR })
        if (e.eventComponent == box)
        {
            box->setColour(juce::ComboBox::textColourId, theme::bone);
            box->repaint();
        }
}

void MorphPadView::mouseExit(const juce::MouseEvent& e)
{
    for (auto* box : { &cornerTL, &cornerTR, &cornerBL, &cornerBR })
        if (e.eventComponent == box)
        {
            box->setColour(juce::ComboBox::textColourId, theme::fog);
            box->repaint();
        }
}

void MorphPadView::updateFromMouse(juce::Point<int> p)
{
    const auto pr = padRect();
    if (pr.getWidth() <= 1.0f || pr.getHeight() <= 1.0f) return;

    pos.x = juce::jlimit(0.0f, 1.0f, ((float) p.x - pr.getX()) / pr.getWidth());
    pos.y = juce::jlimit(0.0f, 1.0f, ((float) p.y - pr.getY()) / pr.getHeight());
    push();
    repaint();
}

bool MorphPadView::keyPressed(const juce::KeyPress& key)
{
    const float step = key.getModifiers().isShiftDown() ? 0.10f : 0.02f;
    if (key.isKeyCode(juce::KeyPress::leftKey))  { nudge(-step, 0.0f); return true; }
    if (key.isKeyCode(juce::KeyPress::rightKey)) { nudge( step, 0.0f); return true; }
    if (key.isKeyCode(juce::KeyPress::upKey))    { nudge(0.0f, -step); return true; }
    if (key.isKeyCode(juce::KeyPress::downKey))  { nudge(0.0f,  step); return true; }
    return false;
}

void MorphPadView::nudge(float dx, float dy)
{
    pos.x = juce::jlimit(0.0f, 1.0f, pos.x + dx);
    pos.y = juce::jlimit(0.0f, 1.0f, pos.y + dy);
    push();
    repaint();
}

void MorphPadView::push()
{
    processor.getPresets().blend(cornerPreset(cornerTL), cornerPreset(cornerTR),
                             cornerPreset(cornerBL), cornerPreset(cornerBR),
                             pos.x, pos.y);   // y = 0 at the top
}

//==============================================================================
void MorphPadView::pushTrail()
{
    trail[(size_t) trailHead] = { pos, nowMs() };
    trailHead = (trailHead + 1) % kTrailN;
    trailCount = juce::jmin(trailCount + 1, kTrailN);
}

bool MorphPadView::hasTrail() const
{
    if (trailCount == 0) return false;
    const int last = (trailHead - 1 + kTrailN) % kTrailN;
    return (nowMs() - trail[(size_t) last].t) <= kTrailLenMs;
}

void MorphPadView::updateMotionTimer()
{
    const bool want = dragging || busy || hasTrail();
    if (want) startTimer(kMotionTimer, 16);   // 60 Hz
    else      stopTimer(kMotionTimer);
}

void MorphPadView::timerCallback(int timerId)
{
    if (timerId == kMotionTimer)
    {
        repaint();
        updateMotionTimer();   // stop when nothing is animating
        return;
    }

    if (timerId == kBreathTimer)
    {
        if (! motionOn())
        {
            if (breathEnergy != 0.0f) { breathEnergy = 0.0f; repaint(); }
            lastBreathMs = nowMs();
            return;
        }

        const double t = nowMs();
        const double dt = juce::jlimit(0.0, 0.1, (t - lastBreathMs) / 1000.0);
        lastBreathMs = t;

        const float target = energyFromRms(meters.wetRms.load());
        breathEnergy += (target - breathEnergy) * (float) juce::jlimit(0.0, 1.0, dt * 6.0);

        if (target <= 0.02f && breathEnergy <= 0.002f)
        {
            breathEnergy = 0.0f;   // idle: read the meter but do not repaint
            return;
        }

        breathPhase += juce::MathConstants<double>::twoPi * kBreathRateHz * dt;
        if (breathPhase > juce::MathConstants<double>::twoPi)
            breathPhase -= juce::MathConstants<double>::twoPi;
        repaint();
    }
}
