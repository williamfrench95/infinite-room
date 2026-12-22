#pragma once
#include <JuceHeader.h>
#include "PluginProcessor.h"
#include "RoomGLResources.h"
#include "RoomMotion.h"

/**
 * Draws the room stage with OpenGL 3.2 (GL thread only): floor grid, glass walls and lit
 * edges, transient wavefronts with their first-order reflections, the wet-signal haze,
 * and the source and listener markers.
 */
class RoomGLRenderer
{
public:
    explicit RoomGLRenderer(const InfiniteRoomProcessor& p) : processor(p) {}

    void create(juce::OpenGLContext& ctx) { gl.create(ctx); }
    void release()                        { gl.release(); }
    bool isReady() const                  { return gl.basic.shader != nullptr; }

    /** Draws one frame into a viewport of the given size in physical pixels. */
    void render(const RoomMotion::Frame&, int pixelW, int pixelH, double nowMs, bool reducedMotion);

private:
    // Camera-facing axes for billboards.
    struct Billboard { roommath::V3 right, up; };

    void beginFrame(int pixelW, int pixelH);
    void drawFloorGrid(const RoomMotion::Frame&);
    void drawWalls(const RoomMotion::Frame&);
    void drawEdges(const RoomMotion::Frame&);
    void drawWavefronts(const RoomMotion::Frame&);
    void drawHaze(const RoomMotion::Frame&, double nowMs, bool reducedMotion);
    void drawStems(const RoomMotion::Frame&);
    void drawDistanceLine(const RoomMotion::Frame&);
    void drawGlows(const RoomMotion::Frame&, const Billboard&);
    void drawMarkerRings(const RoomMotion::Frame&, const Billboard&);
    void endFrame();

    // Helpers for the basic line program.
    void useBasic(const RoomMotion::Frame&);
    void bindPositions(unsigned int vbo);
    void setModel(const roommath::Mat4&);
    void setColour(juce::Colour, float alpha);

    const InfiniteRoomProcessor& processor;
    RoomGLResources gl;
};
