#pragma once
#include <JuceHeader.h>
#include "PluginProcessor.h"
#include "RoomMotion.h"

/**
 * The room stage's software fallback, for when no OpenGL context can be created: the same
 * scene as a 2.5D wireframe drawn with juce::Graphics. Wavefronts become floor circles and
 * there is no haze.
 */
class RoomSoftwareRenderer
{
public:
    explicit RoomSoftwareRenderer(const InfiniteRoomProcessor& p) : processor(p) {}

    void paint(juce::Graphics&, juce::Rectangle<float> bounds, const RoomMotion::Frame&) const;

private:
    // Projects a world point into the component; false if it is behind the camera.
    struct Projector
    {
        roommath::Mat4 viewProj;
        float width, height;
        bool operator()(roommath::V3 w, juce::Point<float>& out) const;
    };

    void drawEdges(juce::Graphics&, const RoomMotion::Frame&, const Projector&) const;
    void drawWavefronts(juce::Graphics&, const RoomMotion::Frame&, const Projector&) const;
    void drawMarkers(juce::Graphics&, const RoomMotion::Frame&, const Projector&) const;

    const InfiniteRoomProcessor& processor;
};
