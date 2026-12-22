#include <JuceHeader.h>
#include <iostream>

/** Runs all tests, or one category given as the argument. The exit code is the number of failures. */
int main(int argc, char* argv[])
{
    struct Runner : juce::UnitTestRunner
    {
        void logMessage(const juce::String& message) override { std::cout << message << std::endl; }
    } runner;

    constexpr juce::int64 seed = 42;
    if (argc > 1) runner.runTestsInCategory(argv[1], seed);
    else          runner.runAllTests(seed);

    int failures = runner.getNumResults() == 0 ? 1 : 0;
    for (int i = 0; i < runner.getNumResults(); ++i) failures += runner.getResult(i)->failures;
    std::cout << (failures == 0 ? "All passed" : "FAILED") << std::endl;
    return failures;
}
