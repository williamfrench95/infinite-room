#include "FilePlayerBar.h"

FilePlayerBar::FilePlayerBar(InfiniteRoomProcessor& p)
    : processor(p)
{
    addAndMakeVisible(loadButton);
    addAndMakeVisible(playButton);
    addAndMakeVisible(loopButton);
    addAndMakeVisible(exportButton);

    loopButton.setClickingTogglesState(true);
    loopButton.setToggleState(processor.isFileLooping(), juce::dontSendNotification);

    loadButton.onClick   = [this] { onLoad(); };
    exportButton.onClick = [this] { onExport(); };
    playButton.onClick   = [this]
    {
        if (processor.isFilePlaying()) processor.fileStop();
        else                           processor.filePlay();
        refresh();
    };
    loopButton.onClick   = [this]
    {
        processor.setFileLoop(loopButton.getToggleState());
    };

    nameLabel.setFont(theme::textFont(11.0f));
    nameLabel.setColour(juce::Label::textColourId, theme::fog);
    nameLabel.setJustificationType(juce::Justification::centredLeft);
    nameLabel.setInterceptsMouseClicks(false, false);
    addAndMakeVisible(nameLabel);

    refresh();
}

void FilePlayerBar::refresh()
{
    playButton.setButtonText(processor.isFilePlaying() ? "Stop" : "Play");

    if (processor.isExporting())
    {
        const int pct = juce::roundToInt(processor.getExportProgress() * 100.0f);
        exportButton.setButtonText("Cancel");
        nameLabel.setText("Exporting " + juce::String(pct) + " %", juce::dontSendNotification);
    }
    else
    {
        exportButton.setButtonText("Export");
        nameLabel.setText(processor.hasFileLoaded() ? processor.getLoadedFileName()
                                                    : juce::String("No file loaded"),
                          juce::dontSendNotification);
    }

    repaint(positionBarBounds());
}

juce::Rectangle<int> FilePlayerBar::positionBarBounds() const
{
    // Right half of the bar, past the filename caption.
    const int barX = 16 + 4 * 72 + 3 * 6 + 12 + 180 + 12;
    return { barX, getHeight() / 2 - 1, getWidth() - barX - 16, 2 };
}

void FilePlayerBar::paint(juce::Graphics& g)
{
    const auto bar = positionBarBounds();

    g.setColour(theme::ash.withAlpha(0.40f));
    g.fillRect(bar);

    if (processor.hasFileLoaded())
    {
        const float pos = juce::jlimit(0.0f, 1.0f, (float) processor.getPlaybackPosition());
        g.setColour(theme::amber);
        g.fillRect(bar.getX(), bar.getY(),
                   juce::roundToInt(bar.getWidth() * pos), bar.getHeight());
    }
}

void FilePlayerBar::resized()
{
    const int y = (getHeight() - 22) / 2;
    int x = 16;
    const int w = 72, gap = 6;

    loadButton.setBounds  (x, y, w, 22); x += w + gap;
    playButton.setBounds  (x, y, w, 22); x += w + gap;
    loopButton.setBounds  (x, y, w, 22); x += w + gap;
    exportButton.setBounds(x, y, w, 22); x += w + gap + 6;

    nameLabel.setBounds(x, 0, 180, getHeight());
}

void FilePlayerBar::mouseDown(const juce::MouseEvent& e)
{
    const auto bar = positionBarBounds();
    if (bar.expanded(0, 8).contains(e.getPosition()) && processor.hasFileLoaded())
    {
        const float norm = juce::jlimit(0.0f, 1.0f,
            (float) (e.x - bar.getX()) / (float) juce::jmax(1, bar.getWidth()));
        processor.setPlaybackPosition(norm);
        repaint(bar);
    }
}

void FilePlayerBar::onLoad()
{
    fileChooser = std::make_unique<juce::FileChooser>(
        "Load audio file",
        juce::File::getSpecialLocation(juce::File::userHomeDirectory),
        "*.wav;*.aif;*.aiff;*.mp3;*.flac");

    fileChooser->launchAsync(
        juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
        [this](const juce::FileChooser& fc)
        {
            const auto result = fc.getResult();
            if (result.existsAsFile())
            {
                processor.loadAudioFile(result);
                refresh();
            }
        });
}

void FilePlayerBar::onExport()
{
    if (processor.isExporting()) { processor.cancelExport(); return; }
    if (! processor.hasFileLoaded()) return;

    const auto suggested = juce::File::getSpecialLocation(juce::File::userDesktopDirectory)
        .getChildFile(processor.getLoadedFileName()
            .upToLastOccurrenceOf(".", false, false) + "_reverb.wav");

    fileChooser = std::make_unique<juce::FileChooser>(
        "Export processed audio", suggested, "*.wav");

    fileChooser->launchAsync(
        juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles
            | juce::FileBrowserComponent::warnAboutOverwriting,
        [this](const juce::FileChooser& fc)
        {
            const auto dest = fc.getResult();
            if (dest != juce::File{})
            {
                processor.startExport(dest);
                refresh();
            }
        });
}
