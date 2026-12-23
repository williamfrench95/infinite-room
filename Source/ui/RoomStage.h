#pragma once
#include <JuceHeader.h>
#include "PluginProcessor.h"
#include "RoomGLRenderer.h"
#include "RoomMotion.h"
#include "RoomSoftwareRenderer.h"
#include <atomic>

/**
 * The live 3D room. A glass shoebox rendered on the GPU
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

    void     publishSnapshot(const RoomMotion::Frame&);
    Snapshot readSnapshot() const;
    bool     cameraShouldDrift() const;

    void paintSoftwareScene(juce::Graphics&, juce::Rectangle<float>);
    void paintGLOverlays(juce::Graphics&, juce::Rectangle<float>);
    void paintCaption(juce::Graphics&);
    juce::String dimensionsCaption() const;

    Marker markerAt(juce::Point<float>) const;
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

    juce::String caption;   // as last painted

    // Fallback / probe.
    std::atomic<int> glFrames { 0 };
    bool  decided     { false };
    bool  fallbackMode{ false };

    // The GL thread owns the gl* members, the message thread the software ones.
    RoomMotion           glMotion;
    RoomMotion           softwareMotion;
    RoomGLRenderer       glRenderer { processor };
    RoomSoftwareRenderer softwareRenderer { processor };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(RoomStage)
};
