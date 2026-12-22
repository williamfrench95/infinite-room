#include "RoomSoftwareRenderer.h"
#include "Theme.h"

#include <cmath>
#include <utility>

using namespace roommath;

bool RoomSoftwareRenderer::Projector::operator()(V3 w, juce::Point<float>& out) const
{
    float clip[4]; xform(viewProj, w.x, w.y, w.z, clip);
    if (clip[3] <= 1e-4f) return false;
    out.x = (clip[0]/clip[3]*0.5f+0.5f)*width;
    out.y = (1.0f-(clip[1]/clip[3]*0.5f+0.5f))*height;
    return true;
}

void RoomSoftwareRenderer::paint(juce::Graphics& g, juce::Rectangle<float> bounds,
                                 const RoomMotion::Frame& f) const
{
    theme::drawPanel(g, bounds);
    const Projector proj { f.viewProj, bounds.getWidth(), bounds.getHeight() };
    drawEdges(g, f, proj);
    drawWavefronts(g, f, proj);
    drawMarkers(g, f, proj);
}

void RoomSoftwareRenderer::drawEdges(juce::Graphics& g, const RoomMotion::Frame& f,
                                     const Projector& proj) const
{
    const float W = f.w, H = f.h, L = f.l;
    const V3 c000{0,0,0}, c100{W,0,0}, c010{0,H,0}, c110{W,H,0},
             c001{0,0,L}, c101{W,0,L}, c011{0,H,L}, c111{W,H,L};
    const std::pair<V3,V3> edges[12] = {
        {c000,c100},{c001,c101},{c010,c110},{c011,c111},
        {c000,c001},{c100,c101},{c010,c011},{c110,c111},
        {c000,c010},{c100,c110},{c001,c011},{c101,c111}
    };
    g.setColour(theme::bone.withAlpha(0.5f));
    for (auto& e : edges)
    {
        juce::Point<float> a,b;
        if (proj(e.first,a) && proj(e.second,b)) g.drawLine(a.x,a.y,b.x,b.y, 1.0f);
    }
}

// Each recent dry transient as an expanding amber circle on the floor around the source.
void RoomSoftwareRenderer::drawWavefronts(juce::Graphics& g, const RoomMotion::Frame& f,
                                          const Projector& proj) const
{
    const V3 srcF = f.sourceFloor;
    const double streamT = processor.getStreamTimeSeconds();
    const auto& mtr = processor.getVisualMeters();
    for (int i=0;i<InfiniteRoomProcessor::VisualMeters::kRingSize;++i)
    {
        const double t = mtr.transientTime[i].load();
        const float lv = mtr.transientLevel[i].load();
        if (t<=0.0 || lv<=0.0f) continue;
        const float age = (float)(streamT - t);
        if (age<0.0f || age>1.0f) continue;
        const float alpha = lv*std::exp(-age/0.12f);
        if (alpha<0.02f) continue;
        const float radius = age*343.0f;
        juce::Path ring;
        bool started=false;
        for (int s=0;s<=48;++s)
        {
            const float ang = juce::MathConstants<float>::twoPi*(float)s/48.0f;
            juce::Point<float> pt;
            if (proj({srcF.x+std::cos(ang)*radius, 0.0f, srcF.z+std::sin(ang)*radius}, pt))
            {
                if (!started){ ring.startNewSubPath(pt); started=true; }
                else ring.lineTo(pt);
            }
        }
        g.setColour(theme::amber.withAlpha(juce::jlimit(0.0f,1.0f,alpha)));
        g.strokePath(ring, juce::PathStrokeType(1.0f));
    }
}

void RoomSoftwareRenderer::drawMarkers(juce::Graphics& g, const RoomMotion::Frame& f,
                                       const Projector& proj) const
{
    juce::Point<float> sTop, sBot, mTop, mBot;
    if (proj(f.source,sTop) && proj(f.sourceFloor,sBot))
    {
        g.setColour(theme::amberDeep.withAlpha(0.6f)); g.drawLine(sBot.x,sBot.y,sTop.x,sTop.y,1.0f);
        g.setColour(theme::amber); g.fillEllipse(sTop.x-5,sTop.y-5,10,10);
    }
    if (proj(f.listener,mTop) && proj(f.listenerFloor,mBot))
    {
        g.setColour(theme::fog.withAlpha(0.5f)); g.drawLine(mBot.x,mBot.y,mTop.x,mTop.y,1.0f);
        g.setColour(theme::bone); g.drawEllipse(mTop.x-5,mTop.y-5,10,10,2.0f);
    }
}
