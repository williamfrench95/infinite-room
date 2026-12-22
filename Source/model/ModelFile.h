#pragma once

#include <JuceHeader.h>

/** Finding the exported network on disk. */
namespace modelfile
{
    inline constexpr auto kFileName = "reverb_model_v7.onnx";

    /** Looks in $INFINITE_ROOM_MODEL, next to the binary, in the bundle's Resources folder, then in the
        source checkout. Returns an empty File if there is none. */
    juce::File find();
}
