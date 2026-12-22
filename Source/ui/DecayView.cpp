#include "DecayView.h"
#include "Theme.h"

#include <cmath>

namespace
{
    const juce::String kMinus    = juce::CharPointer_UTF8("\xE2\x88\x92");   // minus sign
    const juce::String kEllipsis = juce::CharPointer_UTF8("\xE2\x80\xA6");   // horizontal ellipsis

    constexpr float  kPeakDecayDbPerSec = 30.0f;   // peak-hold release (~60 dB over 2 s)
    constexpr int    kCursorStrip = 18;            // repaint band width around the cursor

    float dbToY(float db, juce::Rectangle<float> plot)
    {
        const float f = juce::jlimit(0.0f, 1.0f, (-db) / 60.0f);   // 0 dB top, -60 dB bottom
        return plot.getY() + f * plot.getHeight();
    }

    double nowMs() { return juce::Time::getMillisecondCounterHiRes(); }
}

DecayView::DecayView(InfiniteRoomProcessor& p)
    : processor(p), meters(p.getVisualMeters())
{
    if (auto* rp = processor.getParameters().getRawParameterValue("uimotion"))
        uiMotionParam = rp;
    refreshMeta();
    lastTickMs = nowMs();
    startTimer(33);   // 30 Hz energy cursor
}

bool DecayView::motionOn() const
{
    return uiMotionParam == nullptr || uiMotionParam->load() >= 0.5f;
}

void DecayView::setCurve(std::vector<float> dbPoints)
{
    curve = std::move(dbPoints);
    for (auto& v : curve)
        v = juce::jlimit(-60.0f, 0.0f, v);
    rebuildPaths();
    repaint();
}

void DecayView::refreshMeta()
{
    measuredT60 = processor.getMeasuredT60();
    targetT60   = processor.getCurrentRoom().t60;
    tailStart   = processor.getTailStartSeconds();
}

//==============================================================================
juce::Rectangle<float> DecayView::plotRect() const
{
    auto content = getLocalBounds().toFloat().reduced(12.0f);
    content.removeFromTop(22.0f);       // section label
    content.removeFromBottom(14.0f);    // x-axis labels
    content.removeFromLeft(24.0f);      // y-axis labels
    return content;
}

void DecayView::rebuildPaths()
{
    linePath.clear();
    fillPath.clear();

    const auto plot = plotRect();
    const int n = (int) curve.size();
    if (n < 2 || plot.getWidth() <= 1.0f || plot.getHeight() <= 1.0f)
        return;

    for (int i = 0; i < n; ++i)
    {
        const float x = plot.getX() + (i / (float) (n - 1)) * plot.getWidth();
        const float y = dbToY(curve[(size_t) i], plot);
        if (i == 0) linePath.startNewSubPath(x, y);
        else        linePath.lineTo(x, y);
    }

    fillPath = linePath;
    fillPath.lineTo(plot.getRight(), plot.getBottom());
    fillPath.lineTo(plot.getX(),     plot.getBottom());
    fillPath.closeSubPath();
}

int DecayView::cursorXForLevel(float levelDb, juce::Rectangle<float> plot) const
{
    const int n = (int) curve.size();
    if (n < 2) return -1;
    for (int i = 0; i < n; ++i)
        if (curve[(size_t) i] <= levelDb)
            return juce::roundToInt(plot.getX() + (i / (float) (n - 1)) * plot.getWidth());
    return juce::roundToInt(plot.getRight());
}

void DecayView::paint(juce::Graphics& g)
{
    theme::drawGlass(g, getLocalBounds().toFloat(), theme::Glass::Card);
    theme::drawSectionLabel(g, getLocalBounds().reduced(12).removeFromTop(14), "DECAY");

    const auto plot = plotRect();
    theme::drawWell(g, plot);

    if (curve.empty())
    {
        g.setFont(theme::textFont(12.0f));
        g.setColour(theme::fog);
        g.drawText(juce::String("waiting for room") + kEllipsis, plot, juce::Justification::centred);
        return;
    }

    const float length = InfiniteRoomProcessor::kIRLengthSeconds;

    // y grid: faint lines at -20 and -40 dB with labels.
    g.setFont(theme::dataFont(9.0f));
    for (int db : { -20, -40 })
    {
        const float y = dbToY((float) db, plot);
        g.setColour(theme::ash.withAlpha(0.35f));
        g.drawLine(plot.getX(), y, plot.getRight(), y, 1.0f);
        g.setColour(theme::fog);
        g.drawText(kMinus + juce::String(-db),
                   juce::Rectangle<float>(plot.getX() - 24.0f, y - 6.0f, 20.0f, 12.0f),
                   juce::Justification::centredRight);
    }

    // x axis: ticks every 0.5 s.
    for (float t = 0.5f; t <= length + 1.0e-3f; t += 0.5f)
    {
        const float x = plot.getX() + (t / length) * plot.getWidth();
        g.setColour(theme::fog);
        g.drawText(juce::String(t, 1) + " s",
                   juce::Rectangle<float>(x - 20.0f, plot.getBottom() + 1.0f, 40.0f, 12.0f),
                   juce::Justification::centred);
    }

    // Curve fill + line.
    g.setColour(theme::amber.withAlpha(0.18f));
    g.fillPath(fillPath);
    g.setColour(theme::amberGlow);
    g.strokePath(linePath, juce::PathStrokeType(1.5f));

    // Dashed target line: falls 60 dB per targetT60 from the curve's value at 50 ms.
    const int n = (int) curve.size();
    if (targetT60 > 1.0e-3f)
    {
        const int idx = juce::jlimit(0, n - 1, (int) std::round((0.05f / length) * (n - 1)));
        const float startDb = juce::jlimit(-60.0f, 0.0f, curve[(size_t) idx]);
        const float tEnd = juce::jmin(length, 0.05f + targetT60 * (startDb + 60.0f) / 60.0f);

        const float x1 = plot.getX() + (0.05f / length) * plot.getWidth();
        const float y1 = dbToY(startDb, plot);
        const float endDb = startDb - 60.0f * (tEnd - 0.05f) / targetT60;
        const float x2 = plot.getX() + (tEnd / length) * plot.getWidth();
        const float y2 = dbToY(endDb, plot);

        juce::Path tgt;
        tgt.startNewSubPath(x1, y1);
        tgt.lineTo(x2, y2);
        juce::Path dashed;
        const float dashes[] = { 4.0f, 3.0f };
        juce::PathStrokeType(1.0f).createDashedStroke(dashed, tgt, dashes, 2);
        g.setColour(theme::fog);
        g.fillPath(dashed);
    }

    // Tail-start hairline.
    if (tailStart > 1.0e-3f && tailStart < length)
    {
        const float x = plot.getX() + (tailStart / length) * plot.getWidth();
        g.setColour(theme::ash);
        g.drawLine(x, plot.getY(), x, plot.getBottom(), 1.0f);
        g.setFont(theme::microFont());
        g.setColour(theme::ash);
        g.drawText("tail", juce::Rectangle<float>(x + 3.0f, plot.getY(), 30.0f, 12.0f),
                   juce::Justification::centredLeft);
    }

    // Live energy cursor: bone dot on the curve plus a faint hairline beneath it.
    if (cursorVisible)
    {
        const int cx = cursorXForLevel(cursorLevelDb, plot);
        if (cx >= 0)
        {
            const float y = dbToY(cursorLevelDb, plot);
            g.setColour(theme::bone.withAlpha(0.22f));
            g.drawLine((float) cx, y, (float) cx, plot.getBottom(), 1.0f);
            g.setColour(theme::bone);
            g.fillEllipse((float) cx - 3.0f, y - 3.0f, 6.0f, 6.0f);
        }
    }

    // Measured T60 top-right.
    g.setFont(theme::dataFont(11.0f));
    g.setColour(theme::bone);
    g.drawText("T60 " + juce::String(measuredT60, 2) + " s",
               juce::Rectangle<float>(plot.getRight() - 90.0f, plot.getY() - 2.0f, 90.0f, 14.0f),
               juce::Justification::centredRight);
}

void DecayView::resized()
{
    rebuildPaths();
}

//==============================================================================
void DecayView::timerCallback()
{
    const double t = nowMs();
    const double dt = juce::jlimit(0.0, 0.25, (t - lastTickMs) / 1000.0);
    lastTickMs = t;

    const float rms = meters.wetRms.load();
    const float wetDb = rms > 1.0e-6f ? 20.0f * std::log10(rms) : -120.0f;

    if (wetDb > peakDb) peakDb = wetDb;
    else                peakDb = juce::jmax(-120.0f, peakDb - kPeakDecayDbPerSec * (float) dt);

    const float rel = wetDb - peakDb;
    const bool vis = wetDb > -90.0f && rel > -60.0f && ! curve.empty();
    const float level = juce::jlimit(-60.0f, 0.0f, rel);

    const auto plot = plotRect();
    const int newX = vis ? cursorXForLevel(level, plot) : -1;

    if (vis != cursorVisible || newX != lastCursorX)
    {
        // Repaint only the affected vertical band(s).
        const int y0 = (int) plot.getY() - 4;
        const int h  = (int) plot.getHeight() + 8;
        if (lastCursorX >= 0)
            repaint(lastCursorX - kCursorStrip / 2, y0, kCursorStrip, h);
        if (newX >= 0)
            repaint(newX - kCursorStrip / 2, y0, kCursorStrip, h);

        cursorVisible = vis;
        cursorLevelDb = level;
        lastCursorX   = newX;
    }
    else if (vis)
    {
        cursorLevelDb = level;   // no visible change; keep state fresh
    }

    juce::ignoreUnused(motionOn());   // cursor is information; it stays regardless of motion setting
}
