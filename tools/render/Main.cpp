/** Command-line access to the plugin's own processor, for rendering and testing without a host. */

#include "Common.h"
#include "Presets.h"
#include <iostream>

namespace
{
    void printHelp()
    {
        std::cout << R"(Render a file or a test signal:
  InfiniteRoomRender --preset <index|name> [--set <id>=<value>,...]
                     (--in <wav> | --signal burst|click|pink [--seconds 3])
                     --out <wav> [--sr 48000] [--block 512]

Check the sound of every preset:
  InfiniteRoomRender --sweep [--out-dir <folder for a listening example of each>]

Draw the editor to an image:
  InfiniteRoomRender --ui-snapshot <png> [--preset <index|name>] [--wait-ir]
                     [--as-standalone] [--scale 1]

All take --model <onnx>; without it the plugin's own search is used.
--set takes the parameter IDs in Source/Parameters.h.

Presets:
)";
        for (int i = 0; i < kNumPresets; ++i) std::cout << "  " << i << "  " << kFactoryPresets[i].name << "\n";
    }
}

int main(int argc, char* argv[])
{
    juce::ScopedJuceInitialiser_GUI juce;
    juce::StringArray list;
    for (int i = 1; i < argc; ++i) list.add(juce::String::fromUTF8(argv[i]));
    const Arguments args(list);

    try
    {
        if (args.has("--sweep"))       return runSweep(args);
        if (args.has("--ui-snapshot")) return runSnapshot(args);
        if (args.has("--preset"))      return runRender(args);
        printHelp();
        return args.has("--help") ? 0 : 2;
    }
    catch (const ToolError& e)
    {
        std::cerr << "error: " << e.what() << std::endl;
        return 2;
    }
}
