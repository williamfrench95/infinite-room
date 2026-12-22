#pragma once

#include <JuceHeader.h>
#include "Theme.h"
#include "../PluginProcessor.h"

/**
 * FilePlayerBar — the standalone footer: Load, Play/Stop, Loop, Export,
 * a filename caption and a clickable position bar.
 */
class FilePlayerBar : public juce::Component
{
public:
    explicit FilePlayerBar(InfiniteRoomProcessor& p);

    /** Polled by the editor timer: flips Play/Stop text, updates export status, filename, position. */
    void refresh();

    void paint(juce::Graphics&) override;
    void resized() override;
    void mouseDown(const juce::MouseEvent&) override;

private:
    void onLoad();
    void onExport();
    juce::Rectangle<int> positionBarBounds() const;

    InfiniteRoomProcessor& processor;
    FilePlayer& player;

    juce::TextButton loadButton  { "Load" };
    juce::TextButton playButton  { "Play" };
    juce::TextButton loopButton  { "Loop" };
    juce::TextButton exportButton{ "Export" };
    juce::Label      nameLabel;

    std::unique_ptr<juce::FileChooser> fileChooser;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR(FilePlayerBar)
};
