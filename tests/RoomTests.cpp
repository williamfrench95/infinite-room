#include <JuceHeader.h>
#include "model/IRAnalysis.h"
#include "model/IRConditioner.h"
#include "model/IRResampler.h"
#include "model/RoomMapper.h"

class RoomTests : public juce::UnitTest
{
public:
    RoomTests() : juce::UnitTest("Rooms", "Rooms") {}

    void runTest() override
    {
        beginTest("Dimensions, positions and absorption match the training rooms");
        mapsInsideTrainingRange();

        beginTest("Decay is measured correctly");
        for (float t60 : { 0.3f, 1.0f, 2.5f })
            expectWithinAbsoluteError(ir::estimateT60(decayingNoise(t60), kRate), t60, 0.05f * t60);

        beginTest("Conditioning lands on the requested decay at unit energy");
        for (float t60 : { 0.5f, 1.0f, 2.0f, 4.0f })
            conditionsToTarget(t60);

        beginTest("Conditioning removes patterns that repeat");
        removesRepetition();

        beginTest("Resampling keeps length and pitch");
        resamples();
    }

private:
    static constexpr double kRate = 48000.0;
    using Buffer = juce::AudioBuffer<float>;

    void mapsInsideTrainingRange()
    {
        auto random = getRandom();
        for (int i = 0; i < 20000; ++i)
        {
            const ir::Knobs knobs { 0.3f + 3.7f * random.nextFloat(), 0.5f + 1.5f * random.nextFloat(),
                                    random.nextFloat(), random.nextFloat(), random.nextFloat(), random.nextFloat() };
            const auto r = ir::mapKnobsToRoom(knobs);
            const bool dimensions = r.width  >= ir::kMinWidth  && r.width  <= ir::kMaxWidth
                                 && r.length >= ir::kMinLength && r.length <= ir::kMaxLength
                                 && r.height >= ir::kMinHeight && r.height <= ir::kMaxHeight;
            const auto inside = [](float v, float extent) { return v >= ir::kWallMargin - 1.0e-4f && v <= extent - ir::kWallMargin + 1.0e-4f; };
            const bool positions = inside(r.srcX, r.width) && inside(r.srcY, r.length) && inside(r.srcZ, r.height)
                                && inside(r.micX, r.width) && inside(r.micY, r.length) && inside(r.micZ, r.height);
            const bool apart  = std::hypot(r.srcX - r.micX, r.srcY - r.micY) >= ir::kMinSrcMicDistance - 1.0e-3f;
            const bool sabine = std::abs(r.absorption - ir::inverseSabine(r.t60Model, r.width, r.length, r.height)) < 1.0e-3f;
            if (! (dimensions && positions && apart && sabine))
            {
                expect(false, "decay " + juce::String(knobs.decaySeconds) + " size " + juce::String(knobs.size));
                return;
            }
        }
        expect(true);
    }

    Buffer decayingNoise(float t60, float floorLevel = 0.0f)
    {
        auto random = getRandom();
        Buffer b(2, 120000);
        for (int i = 0; i < b.getNumSamples(); ++i)
            for (int ch = 0; ch < 2; ++ch)
                b.setSample(ch, i, (random.nextFloat() - 0.5f) * (floorLevel + std::exp(-6.9078f * (float) i / (t60 * (float) kRate))));
        return b;
    }

    /** Input shaped like the network's output: the right decay on a floor that does not die away. */
    void conditionsToTarget(float t60)
    {
        auto response = decayingNoise(t60, 0.01f);
        const auto info = ir::condition(response, kRate, { 0.2f, t60, 300.0f });
        expectWithinAbsoluteError(info.t60, t60, std::max(0.1f, 0.1f * t60));
        expectWithinAbsoluteError(ir::meanChannelEnergy(response), 1.0, 1.0e-3);
        expectGreaterThan(info.tailStartSeconds, 0.0f);
    }

    /** The network's output repeats itself every 1024 samples. Here it does so exactly. */
    void removesRepetition()
    {
        constexpr int period = 1024;
        auto response = decayingNoise(2.0f);
        for (int ch = 0; ch < 2; ++ch)
            for (int i = period; i < response.getNumSamples(); ++i)
                response.setSample(ch, i, 0.95f * response.getSample(ch, i - period));

        const auto similarity = [&](const Buffer& b)   // of the first 100 ms with itself, one period later
        {
            const float* x = b.getReadPointer(0);
            double product = 0.0, energy = 0.0;
            for (int i = 0; i < 4800 - period; ++i)
            {
                product += (double) x[i] * x[i + period];
                energy  += 0.5 * ((double) x[i] * x[i] + (double) x[i + period] * x[i + period]);
            }
            return std::abs(product / energy);
        };
        expectGreaterThan(similarity(response), 0.9);
        ir::condition(response, kRate, { 0.0f, 2.0f, 2000.0f });
        expectLessThan(similarity(response), 0.1);
    }

    void resamples()
    {
        Buffer tone(1, 48000);
        for (int i = 0; i < 48000; ++i) tone.setSample(0, i, std::sin(0.1f * (float) i));
        for (double rate : { 44100.0, 48000.0, 96000.0 })
        {
            const auto out = ir::resample(tone, kRate, rate);
            expectEquals(out.getNumSamples(), (int) rate);
            const int n = (int) rate / 2;
            expectWithinAbsoluteError(out.getSample(0, n), (float) std::sin(0.1 * n * kRate / rate), 2.0e-3f);
        }
    }
};

static RoomTests roomTests;
