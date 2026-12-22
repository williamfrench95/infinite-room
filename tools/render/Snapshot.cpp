#include "Common.h"
#include "PluginProcessor.h"
#include <iostream>

namespace
{
    /** Plays silence until the first generated room is in use. */
    void waitForRoom(InfiniteRoomProcessor& processor, int blockSize)
    {
        juce::AudioBuffer<float> block(2, blockSize);
        juce::MidiBuffer midi;
        const auto deadline = juce::Time::getMillisecondCounter() + 30000;
        while (! processor.isNeuralRoomPlaying())
        {
            if (juce::Time::getMillisecondCounter() > deadline) throw ToolError("no room: " + processor.getRooms().getStatus());
            block.clear();
            processor.processBlock(block, midi);
            juce::MessageManager::getInstance()->runDispatchLoopUntil(5);
        }
    }
}

/** Draws the editor to a PNG without opening a window. The room is the software renderer's, because
    OpenGL needs a window. */
int runSnapshot(const Arguments& args)
{
    constexpr int blockSize = 512;
    const auto output = juce::File::getCurrentWorkingDirectory().getChildFile(args.require("--ui-snapshot"));

    if (args.has("--as-standalone"))   // shows the file player
        juce::AudioProcessor::setTypeOfNextNewPlugin(juce::AudioProcessor::wrapperType_Standalone);
    InfiniteRoomProcessor processor;
    if (args.has("--model"))  processor.getRooms().setModelFile(args.getModel());
    if (args.has("--preset")) processor.getPresets().apply(findPreset(args.require("--preset")));
    processor.setPlayConfigDetails(2, 2, 48000.0, blockSize);
    processor.prepareToPlay(48000.0, blockSize);
    if (args.has("--wait-ir")) waitForRoom(processor, blockSize);

    const std::unique_ptr<juce::AudioProcessorEditor> editor(processor.createEditor());
    editor->setVisible(true);
    juce::MessageManager::getInstance()->runDispatchLoopUntil(2500);   // the room gives up on OpenGL after 2 s

    const auto image = editor->createComponentSnapshot(editor->getLocalBounds(), false, (float) args.getNumber("--scale", 1.0));
    output.deleteFile();
    juce::FileOutputStream stream(output);
    if (! stream.openedOk() || ! juce::PNGImageFormat().writeImageToStream(image, stream)) throw ToolError("cannot write " + output.getFullPathName());
    std::cout << output.getFullPathName() << ", " << image.getWidth() << " x " << image.getHeight() << std::endl;
    return 0;
}
