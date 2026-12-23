#include <JuceHeader.h>
#include "dsp/OutputStage.h"
#include "dsp/PreDelay.h"
#include "dsp/Shimmer.h"
#include "dsp/TailModulator.h"

class EffectTests : public juce::UnitTest
{
public:
    EffectTests() : juce::UnitTest("Effects", "Effects") {}

    void runTest() override
    {
        beginTest("Shimmer raises the pitch by an octave");
        for (double sampleRate : { 44100.0, 48000.0, 96000.0 })
            for (double frequency : { 98.0, 146.83, 220.0, 246.94, 369.99, 1000.0, 2093.0 })
                shiftsByAnOctave(sampleRate, frequency);

        beginTest("Shimmer does not depend on the block size");
        expectLessThan(largestDifference(shimmer(64), shimmer(500)), 1.0e-6f);

        beginTest("Shimmer dies away");
        diesAway();

        beginTest("Pre-delay delays by the time asked for");
        delaysExactly();

        beginTest("Movement at zero depth only delays");
        staysStill();

        beginTest("Output never exceeds full scale, and is exact below the soft clip");
        clipsSoftly();
    }

private:
    using Buffer = juce::AudioBuffer<float>;
    static constexpr double kRate = 48000.0;

    static Buffer sine(double sampleRate, double frequency, int length)
    {
        Buffer b(1, length);
        for (int i = 0; i < length; ++i)
            b.setSample(0, i, 0.5f * (float) std::sin(juce::MathConstants<double>::twoPi * frequency * i / sampleRate));
        return b;
    }

    /** Amplitude of one frequency, measured with a Hann window. */
    static double amplitudeAt(const Buffer& b, double sampleRate, double frequency, int from)
    {
        double re = 0.0, im = 0.0, sum = 0.0;
        const int length = b.getNumSamples() - from;
        for (int i = 0; i < length; ++i)
        {
            const double w = 0.5 - 0.5 * std::cos(juce::MathConstants<double>::twoPi * i / length);
            const double angle = juce::MathConstants<double>::twoPi * frequency * i / sampleRate;
            re  += w * b.getSample(0, from + i) * std::cos(angle);
            im  += w * b.getSample(0, from + i) * std::sin(angle);
            sum += w;
        }
        return 2.0 * std::hypot(re, im) / sum;
    }

    void shiftsByAnOctave(double sampleRate, double frequency)
    {
        auto audio = sine(sampleRate, frequency, (int) sampleRate);
        OctaveUp octave;
        octave.prepare(sampleRate);
        for (int i = 0; i < audio.getNumSamples(); ++i) audio.setSample(0, i, octave.process(audio.getSample(0, i)));
        const int settled = (int) (0.3 * sampleRate), length = audio.getNumSamples() - settled;
        const double wanted = amplitudeAt(audio, sampleRate, 2.0 * frequency, settled);
        expectWithinAbsoluteError(wanted, 0.45, 0.06);

        // Everything that is not the octave, as an amplitude
        const double rms = audio.getRMSLevel(0, settled, length);
        expectLessThan(std::sqrt(std::max(0.0, 2.0 * rms * rms - wanted * wanted)), 0.05 * wanted);
    }

    Buffer shimmer(int blockSize)
    {
        Shimmer s;
        s.prepare(kRate, blockSize, 1.0f);
        auto audio = sine(kRate, 330.0, 48000);
        for (int pos = 0; pos < audio.getNumSamples(); pos += blockSize)
        {
            float* data = audio.getWritePointer(0, pos);
            Buffer block(&data, 1, std::min(blockSize, audio.getNumSamples() - pos));
            s.addFeedback(block, 1.0f);
            s.addVoice(block);
        }
        return audio;
    }

    void diesAway()
    {
        Shimmer s;
        s.prepare(kRate, 480, 1.0f);
        juce::Random random(1);
        float level = 0.0f;
        for (int block = 0; block < 600; ++block)   // half a second of noise, then silence
        {
            Buffer b(2, 480);
            for (int ch = 0; ch < 2; ++ch)
                for (int i = 0; i < 480; ++i) b.setSample(ch, i, block < 50 ? random.nextFloat() - 0.5f : 0.0f);
            s.addFeedback(b, 1.0f);
            s.addVoice(b);
            level = b.getMagnitude(0, 480);
            expectLessThan(level, 3.0f);
        }
        expectLessThan(level, 1.0e-4f);
    }

    void delaysExactly()
    {
        PreDelay delay;
        delay.prepare(kRate, 512, 10.0f);
        Buffer b(1, 512);
        b.clear();
        b.setSample(0, 0, 1.0f);
        delay.process(b, 10.0f);
        expectEquals(b.getSample(0, 480), 1.0f);
        expectEquals(b.getSample(0, 0), 0.0f);
    }

    void staysStill()
    {
        TailModulator modulator;
        modulator.prepare(kRate, 512);
        Buffer b(1, 512);
        b.clear();
        b.setSample(0, 0, 1.0f);
        modulator.process(b, 1.0f, 0.0f);
        float sum = 0.0f;
        for (int i = 15; i < 25; ++i) sum += b.getSample(0, i);   // 0.4 ms is 19.2 samples
        expectWithinAbsoluteError(sum, 1.0f, 1.0e-4f);
        expectLessThan(b.getMagnitude(0, 25, 487), 1.0e-6f);
    }

    void clipsSoftly()
    {
        OutputStage stage;
        const OutputStage::Settings dryOnly { 0.0f, 1.0f, 0.5f, 0.0f };
        stage.prepare(kRate, 512, dryOnly);
        Buffer dry(1, 512), wet(1, 512), out(1, 512);
        wet.clear();
        for (int i = 0; i < 512; ++i) dry.setSample(0, i, (float) (i - 256) / 64.0f);   // -4 to 4
        stage.process(out, dry, wet, dryOnly);
        for (int i = 0; i < 512; ++i)
        {
            if (std::abs(dry.getSample(0, i)) <= 0.8f) expectEquals(out.getSample(0, i), dry.getSample(0, i));
            expect(std::abs(out.getSample(0, i)) <= 1.0f);
        }
    }

    static float largestDifference(const Buffer& a, const Buffer& b)
    {
        float d = 0.0f;
        for (int i = 0; i < a.getNumSamples(); ++i) d = std::max(d, std::abs(a.getSample(0, i) - b.getSample(0, i)));
        return d;
    }
};

static EffectTests effectTests;
