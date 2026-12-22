#include "FilePlayerBar.h"

FilePlayerBar::FilePlayerBar(InfiniteRoomProcessor& p)
    : processor(p), player(p.getFilePlayer())
{
    addAndMakeVisible(loadButton);
    addAndMakeVisible(playButton);
    addAndMakeVisible(loopButton);
    addAndMakeVisible(exportButton);

    loopButton.setClickingTogglesState(true);
    loopButton.setToggleState(player.isLooping(), juce::dontSendNotification);

    loadButton.onClick   = [this] { onLoad(); };
    exportButton.onClick = [this] { onExport(); };
    playButton.onClick   = [this]
    {
        if (player.isPlaying()) player.stop();
        else                           player.play();
        refresh();
    };
    loopButton.onClick   = [this]
    {
        player.setLooping(loopButton.getToggleState());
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
    playButton.setButtonText(player.isPlaying() ? "Stop" : "Play");

    if (processor.getExporter().isRunning())
    {
        const int pct = juce::roundToInt(processor.getExporter().getProgress() * 100.0f);
        exportButton.setButtonText("Cancel");
        nameLabel.setText("Exporting " + juce::String(pct) + " %", juce::dontSendNotification);
    }
    else
    {
        exportButton.setButtonText("Export");
        nameLabel.setText(player.isLoaded() ? player.getFile().getFileName()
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

    if (player.isLoaded())
    {
        const float pos = juce::jlimit(0.0f, 1.0f, (float) player.getPosition());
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
    if (bar.expanded(0, 8).contains(e.getPosition()) && player.isLoaded())
    {
        const float norm = juce::jlimit(0.0f, 1.0f,
            (float) (e.x - bar.getX()) / (float) juce::jmax(1, bar.getWidth()));
        player.setPosition(norm);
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
                player.load(result);
                refresh();
            }
        });
}

void FilePlayerBar::onExport()
{
    if (processor.getExporter().isRunning()) { processor.cancelExport(); return; }
    if (! player.isLoaded()) return;

    const auto suggested = juce::File::getSpecialLocation(juce::File::userDesktopDirectory)
        .getChildFile(player.getFile().getFileNameWithoutExtension() + "_reverb.wav");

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
