#pragma once
#include <JuceHeader.h>
#include <memory>

/**
 * The room stage's GPU resources: five small shader programs and the static vertex
 * buffers they draw from. Created and released on the GL thread.
 */
struct RoomGLResources
{
    /** A linked program with every uniform and attribute location the stage uses
        (-1 where this program does not have it). */
    struct Program
    {
        std::unique_ptr<juce::OpenGLShaderProgram> shader;
        int uMvp {-1}, uModel {-1}, uColour {-1};
        int uOrigin {-1}, uEdgeU {-1}, uEdgeV {-1};
        int uDims {-1}, uTime {-1}, uDrift {-1}, uBands {-1}, uGain {-1}, uHazeCol {-1};
        int uDashCount {-1};
        int uRoomMin {-1}, uRoomMax {-1}, uClip {-1};
        int aPos {-1}, aFace {-1}, aCorner {-1}, aUnit {-1}, aPhase {-1};
    };

    static constexpr int kCircleSegs = 64;
    static constexpr int kHazeCount  = 4000;

    void create(juce::OpenGLContext&);
    void release();

    Program basic;    // world-space lines, optionally clipped to the room
    Program face;     // flat wall quads
    Program radial;   // soft round glows and floor pools
    Program dash;     // the dashed distance line
    Program haze;     // the point-sprite haze

    unsigned int vao        { 0 };
    unsigned int circleVBO  { 0 };   // 64-point unit circle (XY plane)
    unsigned int segVBO     { 0 };   // 2-point unit segment (0,0,0)->(1,0,0)
    unsigned int faceVBO    { 0 };   // unit face (0,0)-(1,1)
    unsigned int quadVBO    { 0 };   // -1..1 billboard corners
    unsigned int hazeVBO    { 0 };   // 4000 * (vec3 unit pos + float phase)

private:
    void createBuffers();
    void createPrograms(juce::OpenGLContext&);
};
