#pragma once
#include <JuceHeader.h>
#include "PluginProcessor.h"
#include <array>
#include <atomic>

/**
 * RoomStage — the live 3D room (docs/DESIGN.md §4). A glass shoebox rendered on the GPU
 * that breathes with the audio: wavefronts leave the source on every dry transient, the
 * diffuse tail is a field of haze whose brightness is the wet signal, and dragging the
 * source or listener on the floor writes the position parameters.
 *
 * Owns an OpenGLContext attached to itself with component painting enabled, so paint()
 * draws the 2D overlays (section label, dimensions caption, hover rim, corner mask) on
 * top of the GL scene. If the context cannot be created, a 30 Hz software fallback draws
 * the same scene as a 2.5D wireframe with juce::Graphics (no haze).
 */
class RoomStage : public juce::Component,
                  private juce::OpenGLRenderer,
                  private juce::Timer
{
public:
    explicit RoomStage(InfiniteRoomProcessor&);
    ~RoomStage() override;

    void setReducedMotion(bool shouldReduce) { reducedMotion.store(shouldReduce); }

    void paint(juce::Graphics&) override;
    void resized() override;
    void mouseMove(const juce::MouseEvent&) override;
    void mouseDown(const juce::MouseEvent&) override;
    void mouseDrag(const juce::MouseEvent&) override;
    void mouseUp(const juce::MouseEvent&) override;
    void mouseExit(const juce::MouseEvent&) override;

private:
    //── OpenGLRenderer (GL thread) ─────────────────────────────────────────────
    void newOpenGLContextCreated() override;
    void renderOpenGL() override;
    void openGLContextClosing() override;

    //── Probe + fallback repaint (message thread) ──────────────────────────────
    void timerCallback() override;

    enum class Marker { None, Source, Listener };

    // A render snapshot the message thread can read for hit-testing / overlays.
    struct Snapshot
    {
        float viewProj[16] {};
        float w {6.0f}, h {3.0f}, l {8.0f};
        float srcWx {2.0f}, srcWy {1.7f}, srcWz {2.0f};   // world (x, height, length)
        float micWx {4.0f}, micWy {1.5f}, micWz {5.0f};
        bool  valid {false};
    };

    Marker hitTest(juce::Point<float>) const;
    void   writeMarker(Marker, juce::Point<float>);
    bool   projectToScreen(float wx, float wy, float wz, juce::Point<float>& out) const;

    InfiniteRoomProcessor& processor;
    juce::OpenGLContext    context;

    // Drag / hover state shared with the GL thread.
    std::atomic<bool>  dragging      { false };
    std::atomic<bool>  reducedMotion { false };
    Marker             hover   { Marker::None };
    Marker             dragMk  { Marker::None };
    juce::RangedAudioParameter *srcXParam {}, *srcYParam {}, *micXParam {}, *micYParam {};

    // Component size cached for the GL thread (message thread writes it).
    std::atomic<int> areaW { 452 }, areaH { 244 };

    // GL <-> message thread snapshot.
    mutable juce::SpinLock snapshotLock;
    Snapshot snapshot;

    // Fallback / probe.
    std::atomic<int> glFrames { 0 };
    bool  decided     { false };
    bool  fallbackMode{ false };
    double lastProbeMs{ 0.0 };

    // Eased room state (GL thread owns glEased*; message thread owns fbEased* for fallback).
    struct RoomSpring { float w{6}, h{3}, l{8}, sx{2}, sy{2}, sz{1.7f}, mx{4}, my{5}, mz{1.5f};
                        float vw{}, vh{}, vl{}, vsx{}, vsy{}, vsz{}, vmx{}, vmy{}, vmz{}; };
    RoomSpring glRoom, fbRoom;
    bool       glRoomInit { false };
    bool       fbRoomInit { false };
    double     glLastMs { 0.0 }, fbLastMs { 0.0 };
    float      glPhase  { 0.0f }, fbPhase { 0.0f };

    //── GL resources (created in newOpenGLContextCreated) ──────────────────────
    struct Prog
    {
        std::unique_ptr<juce::OpenGLShaderProgram> p;
        int uMvp {-1}, uModel {-1}, uColour {-1};
        int uOrigin {-1}, uEdgeU {-1}, uEdgeV {-1};
        int uDims {-1}, uTime {-1}, uDrift {-1}, uBands {-1}, uGain {-1}, uHazeCol {-1};
        int uDashCount {-1};
        int uRoomMin {-1}, uRoomMax {-1}, uClip {-1};
        int aPos {-1}, aFace {-1}, aCorner {-1}, aUnit {-1}, aPhase {-1};
    };
    Prog basicProg, faceProg, radialProg, dashProg, hazeProg;

    unsigned int vao        { 0 };
    unsigned int circleVBO  { 0 };   // 64-point unit circle (XY plane)
    unsigned int segVBO     { 0 };   // 2-point unit segment (0,0,0)->(1,0,0)
    unsigned int faceVBO    { 0 };   // unit face (0,0)-(1,1)
    unsigned int quadVBO    { 0 };   // -1..1 billboard corners
    unsigned int hazeVBO    { 0 };   // 4000 * (vec3 unit pos + float phase)
    static constexpr int kCircleSegs = 64;
    static constexpr int kHazeCount  = 4000;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(RoomStage)
};
