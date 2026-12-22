#include "ModelFile.h"

juce::File modelfile::find()
{
    const auto fromEnvironment = juce::SystemStats::getEnvironmentVariable("INFINITE_ROOM_MODEL", {});
    if (fromEnvironment.isNotEmpty() && juce::File(fromEnvironment).existsAsFile())
        return juce::File(fromEnvironment);

    // The plugin's own binary when hosted, the executable for the standalone app and the tools.
    const auto binaryDir = juce::File::getSpecialLocation(juce::File::currentExecutableFile).getParentDirectory();
    for (const auto& dir : { binaryDir,
                             binaryDir.getSiblingFile("Resources"),
                             juce::File(INFINITE_ROOM_SOURCE_DIR).getChildFile("Resources") })
        if (const auto file = dir.getChildFile(kFileName); file.existsAsFile())
            return file;
    return {};
}
