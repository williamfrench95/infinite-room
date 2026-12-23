#include "RoomStage.h"
#include "Theme.h"
#include "RoomMath.h"
#include "../model/RoomMapper.h"

#include <algorithm>
#include <cmath>

using namespace roommath;

namespace
{
    const juce::String kTimes = juce::CharPointer_UTF8("\xC3\x97");   // ×
}

//==============================================================================
RoomStage::RoomStage(InfiniteRoomProcessor& p) : processor(p)
{
    srcXParam = processor.getParameters().getParameter("src_x");
    srcYParam = processor.getParameters().getParameter("src_y");
    micXParam = processor.getParameters().getParameter("mic_x");
    micYParam = processor.getParameters().getParameter("mic_y");

    setInterceptsMouseClicks(true, true);

    context.setRenderer(this);
    context.setComponentPaintingEnabled(true);
    context.setContinuousRepainting(true);
    context.setOpenGLVersionRequired(juce::OpenGLContext::openGL3_2);
    context.attachTo(*this);

    startTimer(2000);   // one-shot probe: has the GL context produced a frame? (2 s: cold shader caches)
}

RoomStage::~RoomStage()
{
    context.detach();
    stopTimer();
}

//==============================================================================
void RoomStage::resized()
{
    areaW.store(juce::jmax(1, getWidth()));
    areaH.store(juce::jmax(1, getHeight()));
}

//==============================================================================
// Shared by both renderers
//==============================================================================
void RoomStage::publishSnapshot(const RoomMotion::Frame& f)
{
    const juce::SpinLock::ScopedLockType sl(snapshotLock);
    for (int i=0;i<16;++i) snapshot.viewProj[i] = f.viewProj.m[i];
    snapshot.w=f.w; snapshot.h=f.h; snapshot.l=f.l;
    snapshot.srcWx=f.source.x;   snapshot.srcWy=f.source.y;   snapshot.srcWz=f.source.z;
    snapshot.micWx=f.listener.x; snapshot.micWy=f.listener.y; snapshot.micWz=f.listener.z;
    snapshot.valid = true;
}

RoomStage::Snapshot RoomStage::readSnapshot() const
{
    const juce::SpinLock::ScopedLockType sl(snapshotLock);
    return snapshot;
}

// The camera drift freezes while dragging or in reduced motion.
bool RoomStage::cameraShouldDrift() const
{
    return ! reducedMotion.load() && ! dragging.load();
}

//==============================================================================
// GL thread
//==============================================================================
void RoomStage::newOpenGLContextCreated()
{
    glRenderer.create(context);
}

void RoomStage::openGLContextClosing()
{
    glRenderer.release();
}

void RoomStage::renderOpenGL()
{
    glFrames.fetch_add(1);
    if (! glRenderer.isReady()) return;

    const double scale = context.getRenderingScale();
    const int cw = areaW.load(), ch = areaH.load();
    const double now = juce::Time::getMillisecondCounterHiRes();

    const auto frame = glMotion.advance(processor.getCurrentRoom(), now, cameraShouldDrift(),
                                        (float)cw / (float)ch);
    publishSnapshot(frame);

    glRenderer.render(frame,
                      juce::jmax(1, (int) std::round(cw * scale)),
                      juce::jmax(1, (int) std::round(ch * scale)),
                      now, reducedMotion.load());
}

//==============================================================================
// Message thread
//==============================================================================
bool RoomStage::projectToScreen(float wx, float wy, float wz, juce::Point<float>& out) const
{
    const Snapshot snap = readSnapshot();
    if (! snap.valid) return false;
    const Mat4 vp = Mat4::fromArray(snap.viewProj);
    float clip[4];
    xform(vp, wx, wy, wz, clip);
    if (clip[3] <= 1e-4f) return false;
    const float nx = clip[0]/clip[3], ny = clip[1]/clip[3];
    out.x = (nx*0.5f + 0.5f) * (float)areaW.load();
    out.y = (1.0f - (ny*0.5f + 0.5f)) * (float)areaH.load();
    return true;
}

RoomStage::Marker RoomStage::markerAt(juce::Point<float> p) const
{
    const Snapshot snap = readSnapshot();
    if (! snap.valid) return Marker::None;
    juce::Point<float> s, l;
    const bool okS = projectToScreen(snap.srcWx, snap.srcWy, snap.srcWz, s);
    const bool okL = projectToScreen(snap.micWx, snap.micWy, snap.micWz, l);
    if (okS && s.getDistanceFrom(p) <= 14.0f) return Marker::Source;
    if (okL && l.getDistanceFrom(p) <= 14.0f) return Marker::Listener;
    return Marker::None;
}

void RoomStage::writeMarker(Marker m, juce::Point<float> p)
{
    if (m == Marker::None) return;
    const Snapshot snap = readSnapshot();
    if (! snap.valid) return;

    const Mat4 vp = Mat4::fromArray(snap.viewProj);
    Mat4 inv;
    if (! invert(vp, inv)) return;

    const float ndcX = (p.x / (float)areaW.load()) * 2.0f - 1.0f;
    const float ndcY = 1.0f - (p.y / (float)areaH.load()) * 2.0f;

    float nearP[4], farP[4];
    xform(inv, ndcX, ndcY, -1.0f, nearP);
    xform(inv, ndcX, ndcY,  1.0f, farP);
    if (std::abs(nearP[3]) < 1e-6f || std::abs(farP[3]) < 1e-6f) return;
    const V3 n { nearP[0]/nearP[3], nearP[1]/nearP[3], nearP[2]/nearP[3] };
    const V3 f { farP[0]/farP[3],   farP[1]/farP[3],   farP[2]/farP[3] };
    const V3 dir = f - n;
    if (std::abs(dir.y) < 1e-6f) return;
    const float t = -n.y / dir.y;              // intersect the floor plane y = 0
    const V3 hit = n + dir*t;

    const float w = snap.w, l = snap.l;
    const float xMetres = juce::jlimit(0.0f, w, hit.x);
    const float yMetres = juce::jlimit(0.0f, l, hit.z);

    // Invert ir::mapKnobsToRoom's place(): metres = 0.5 + n·(extent − 1).
    auto toNorm = [](float metres, float extent)
    {
        const float denom = std::max(0.001f, extent - 2.0f * ir::kWallMargin);
        return juce::jlimit(0.05f, 0.95f, (metres - ir::kWallMargin) / denom);
    };
    const float nx = toNorm(xMetres, w);
    const float ny = toNorm(yMetres, l);

    auto* px = (m == Marker::Source) ? srcXParam : micXParam;
    auto* py = (m == Marker::Source) ? srcYParam : micYParam;
    if (px != nullptr) px->setValueNotifyingHost(px->convertTo0to1(nx));
    if (py != nullptr) py->setValueNotifyingHost(py->convertTo0to1(ny));
}

//==============================================================================
void RoomStage::mouseMove(const juce::MouseEvent& e)
{
    const auto h = markerAt(e.position);
    if (h != hover)
    {
        hover = h;
        setMouseCursor(hover != Marker::None ? juce::MouseCursor::PointingHandCursor
                                             : juce::MouseCursor::NormalCursor);
        repaint();
    }
}

void RoomStage::mouseDown(const juce::MouseEvent& e)
{
    dragMk = markerAt(e.position);
    if (dragMk == Marker::None) return;
    dragging.store(true);
    auto* px = (dragMk == Marker::Source) ? srcXParam : micXParam;
    auto* py = (dragMk == Marker::Source) ? srcYParam : micYParam;
    if (px != nullptr) px->beginChangeGesture();
    if (py != nullptr) py->beginChangeGesture();
    writeMarker(dragMk, e.position);
}

void RoomStage::mouseDrag(const juce::MouseEvent& e)
{
    if (dragMk != Marker::None) writeMarker(dragMk, e.position);
}

void RoomStage::mouseUp(const juce::MouseEvent&)
{
    if (dragMk == Marker::None) return;
    auto* px = (dragMk == Marker::Source) ? srcXParam : micXParam;
    auto* py = (dragMk == Marker::Source) ? srcYParam : micYParam;
    if (px != nullptr) px->endChangeGesture();
    if (py != nullptr) py->endChangeGesture();
    dragMk = Marker::None;
    dragging.store(false);
}

void RoomStage::mouseExit(const juce::MouseEvent&)
{
    if (hover != Marker::None)
    {
        hover = Marker::None;
        setMouseCursor(juce::MouseCursor::NormalCursor);
        repaint();
    }
}

//==============================================================================
void RoomStage::timerCallback()
{
    if (! decided)
    {
        const bool glWorks = glFrames.load() > 0 && context.isAttached();
        decided = true;
        if (glWorks)
        {
            // Cap the scene at 60 fps from this timer: continuous repainting runs at the display
            // rate and the driver busy-waits on vsync, which cost a whole core.
            context.setContinuousRepainting(false);
            startTimerHz(60);
        }
        else
        {
            fallbackMode = true;
            context.detach();
            startTimerHz(30);
        }
        return;
    }

    if (fallbackMode)
    {
        repaint();
        return;
    }
    if (caption != dimensionsCaption())   // GL frames leave the painted overlay as it is
        repaint();
    context.triggerRepaint();
}

//==============================================================================
// paint(): 2D overlays over the GL scene (GL mode) or the whole 2.5D wireframe
// (software fallback).
//==============================================================================
void RoomStage::paint(juce::Graphics& g)
{
    const auto rf = getLocalBounds().toFloat();

    if (fallbackMode)
        paintSoftwareScene(g, rf);
    else
        paintGLOverlays(g, rf);

    paintCaption(g);
}

void RoomStage::paintSoftwareScene(juce::Graphics& g, juce::Rectangle<float> rf)
{
    const float aspect = rf.getWidth()/juce::jmax(1.0f, rf.getHeight());
    const auto frame = softwareMotion.advance(processor.getCurrentRoom(),
                                              juce::Time::getMillisecondCounterHiRes(),
                                              cameraShouldDrift(), aspect);
    publishSnapshot(frame);   // so hit-testing works in fallback too
    softwareRenderer.paint(g, rf, frame);
}

// The GL scene is under us: mask the square corners back to the card radius and
// re-draw the glass rim and the hover rim with a transparent background.
void RoomStage::paintGLOverlays(juce::Graphics& g, juce::Rectangle<float> rf)
{
    juce::Path mask;
    mask.setUsingNonZeroWinding(false);
    mask.addRectangle(rf);
    mask.addRoundedRectangle(rf, theme::cornerRadius);
    g.setColour(theme::night1);
    g.fillPath(mask);
    theme::strokeRim(g, rf, theme::cornerRadius,
                     juce::Colour(0xFFFFFAF0).withAlpha(0.14f),
                     juce::Colours::black.withAlpha(0.45f));

    if (hover == Marker::None) return;

    const Snapshot snap = readSnapshot();
    juce::Point<float> mp;
    const bool ok = (hover == Marker::Source)
        ? projectToScreen(snap.srcWx, snap.srcWy, snap.srcWz, mp)
        : projectToScreen(snap.micWx, snap.micWy, snap.micWz, mp);
    if (ok)
    {
        g.setColour(theme::amber.withAlpha(0.85f));
        g.drawEllipse(mp.x-11.0f, mp.y-11.0f, 22.0f, 22.0f, 2.0f);
    }
}

juce::String RoomStage::dimensionsCaption() const
{
    const auto room = processor.getCurrentRoom();
    return juce::String(room.width, 1) + " " + kTimes + " "
         + juce::String(room.length, 1) + " " + kTimes + " "
         + juce::String(room.height, 1) + " m";
}

// Section label and the room dimensions, common to both modes.
void RoomStage::paintCaption(juce::Graphics& g)
{
    theme::drawSectionLabel(g, getLocalBounds().reduced(12).removeFromTop(14), "ROOM");

    caption = dimensionsCaption();
    g.setFont(theme::dataFont(11.0f));
    g.setColour(theme::fog);
    auto capArea = getLocalBounds().reduced(12).removeFromBottom(14).toFloat();
    g.drawText(caption, capArea, juce::Justification::centredLeft);
}
