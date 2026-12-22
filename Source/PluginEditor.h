#pragma once

#include <JuceHeader.h>
#include "PluginProcessor.h"
#include "Presets.h"
#include "ui/Theme.h"
#include "ui/InfiniteRoomLookAndFeel.h"
#include "ui/Knob.h"
#include "ui/FilePlayerBar.h"
#include "ui/RoomStage.h"
#include "ui/DecayView.h"
#include "ui/MorphPadView.h"

/**
 * InfiniteRoomEditor — the v3 window (docs/DESIGN.md). Default 1000 × 712, resizable
 * with a fixed aspect ratio: every child lives inside a fixed-size `content` component
 * that the editor scales with an AffineTransform. Night ground, frosted glass, one light.
 */
class InfiniteRoomEditor : public juce::AudioProcessorEditor,
                           private juce::Timer
{
public:
    explicit InfiniteRoomEditor(InfiniteRoomProcessor&);
    ~InfiniteRoomEditor() override;

    void paint(juce::Graphics&) override;
    void resized() override;

private:
    void timerCallback() override;

    struct EngineState { juce::Colour dot; juce::String text; };
    EngineState engineState() const;

    void gotoPreset(int index);
    void applyOrMorph(int index);
    void layoutGroup(juce::Rectangle<int> panel, const juce::Array<juce::Component*>& slots);

    /** Reads the "uimotion" parameter; a null pointer means motion is enabled. */
    bool motionEnabled() const;

    /** Draws the ground, grain, header and knob-group panels into the fixed-size content. */
    void paintContent(juce::Graphics&);

    // The fixed 1000 × 712 surface that holds every child and is scaled by the editor.
    struct Content : public juce::Component
    {
        explicit Content(InfiniteRoomEditor& o) : owner(o) {}
        void paint(juce::Graphics& g) override { owner.paintContent(g); }
        InfiniteRoomEditor& owner;
    };
    Content content { *this };

    InfiniteRoomProcessor& processor;
    InfiniteRoomLookAndFeel laf;

    // Header
    juce::TextButton prevButton  { juce::String::fromUTF8("\xE2\x80\xB9") };   // ‹
    juce::TextButton nextButton  { juce::String::fromUTF8("\xE2\x80\xBA") };   // ›
    juce::ComboBox   presetCombo;
    juce::TextButton morphButton { "Morph" };

    // Main views
    RoomStage    roomStage { processor };
    DecayView    decayView;
    MorphPadView morphPad;

    // Knob groups
    juce::OwnedArray<Knob> roomKnobs, outputKnobs, textureKnobs;
    juce::TextButton reverseButton { "Reverse" };
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> reverseAttach;

    // Footer
    std::unique_ptr<FilePlayerBar> filePlayerBar;
    juce::Label statusLabel;
    juce::ToggleButton motionToggle { "Motion" };
    std::unique_ptr<juce::AudioProcessorValueTreeState::ButtonAttachment> motionAttach;

    // Timer state
    int shownGeneration { 0 };   // of the room in the decay view
    int cpuPercent  { 0 };
    EngineState  pillState;
    juce::String pillText;
    int tickCounter { 0 };
    int currentPreset { 3 };   // display default: Garage
    float breathPhase { 0.0f };
    float pillDotAlpha { 1.0f };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(InfiniteRoomEditor)
};
