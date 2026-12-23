#include <JuceHeader.h>
#include "dsp/RoomConvolver.h"

/** RoomConvolver against direct convolution in double precision. */
class ConvolverTests : public juce::UnitTest
{
public:
    ConvolverTests() : juce::UnitTest("RoomConvolver", "Convolver") {}

    void runTest() override
    {
        random  = getRandom();
        input   = noise(kInputLength, 0.3f, 0.0f);
        roomA   = noise(kRoomLength, 0.05f, 3.0f);
        roomB   = noise(kRoomLength, 0.08f, 3.0f);
        exactA  = convolve(input, roomA);
        exactB  = convolve(input, roomB);

        beginTest("Matches direct convolution, tail computed inline");
        matchesDirectConvolution(true);

        beginTest("Matches direct convolution, tail on the worker thread");
        matchesDirectConvolution(false);

        beginTest("A room change is an equal-gain crossfade");
        crossfadesBetweenRooms();

        beginTest("Rooms without a tail");
        playsShortRooms();

        beginTest("A late tail drops out without a click");
        survivesLateWorker();
    }

private:
    static constexpr double kSampleRate  = 48000.0;
    static constexpr int    kInputLength = 90000, kRoomLength = 30000;
    using Buffer = juce::AudioBuffer<float>;
    using Exact  = std::vector<double>;   // left channel

    Buffer noise(int length, float level, float decay)
    {
        Buffer b(2, length);
        for (int ch = 0; ch < 2; ++ch)
            for (int i = 0; i < length; ++i)
                b.setSample(ch, i, level * (random.nextFloat() * 2.0f - 1.0f) * std::exp(-decay * (float) i / (float) length));
        return b;
    }

    static Exact convolve(const Buffer& x, const Buffer& h)
    {
        Exact y((size_t) x.getNumSamples());
        for (int m = 0; m < h.getNumSamples(); ++m)
        {
            const double tap = h.getSample(0, m);
            const float* in  = x.getReadPointer(0);
            for (int n = m; n < x.getNumSamples(); ++n) y[(size_t) n] += tap * in[n - m];
        }
        return y;
    }

    /** Plays the input in irregular blocks. `beforeBlock` receives the position of each block. */
    Buffer play(RoomConvolver& convolver, const Buffer& in, std::function<void(int)> beforeBlock = [](int) {})
    {
        Buffer out(in);
        constexpr int blocks[] = { 64, 48, 512, 1000, 7, 64, 300 };
        for (int pos = 0, i = 0; pos < in.getNumSamples(); ++i)
        {
            const int length = std::min(blocks[i % std::size(blocks)], in.getNumSamples() - pos);
            beforeBlock(pos);
            float* io[] = { out.getWritePointer(0, pos), out.getWritePointer(1, pos) };
            convolver.process(io, 2, length);
            pos += length;
        }
        return out;
    }

    static double relativeError(const Buffer& actual, const Exact& expected, int from, int to)
    {
        double error = 0.0, power = 0.0;
        for (int n = from; n < to; ++n)
        {
            error += juce::square(actual.getSample(0, n) - expected[(size_t) n]);
            power += juce::square(expected[(size_t) n]);
        }
        return std::sqrt(error / power);
    }

    void matchesDirectConvolution(bool synchronous)
    {
        RoomConvolver convolver;
        convolver.setSynchronous(synchronous);
        convolver.prepare(kSampleRate, kRoomLength);
        convolver.setRoom(roomA);
        const auto out = play(convolver, input, [&](int pos)
        {
            // Close to real time, so that the worker can keep up as it would in a host.
            if (! synchronous) juce::Thread::sleep(pos % 5 == 0 ? 12 : 8);
        });
        const double error = relativeError(out, exactA, 0, kInputLength);
        logMessage("relative RMS error " + juce::String(error));
        expectLessThan(error, 1.0e-5);
        expectEquals(convolver.getTailUnderruns(), 0);
    }

    void crossfadesBetweenRooms()
    {
        RoomConvolver convolver;
        convolver.setSynchronous(true);
        convolver.prepare(kSampleRate, kRoomLength);
        convolver.setRoom(roomA);
        bool changed = false;
        const auto out = play(convolver, input, [&](int pos)
        {
            if (pos >= 40000 && ! std::exchange(changed, true)) convolver.setRoom(roomB);
        });

        // The fade starts at the first tail partition computed for both rooms.
        constexpr int partition = convolver::kTailPartition;
        const int fadeLength = (int) (RoomConvolver::kFadeSeconds * kSampleRate);
        int start = 0;
        double best = 1.0;
        for (int candidate = 40000 / partition * partition; candidate <= 40000 + 3 * partition; candidate += partition)
            if (const double e = relativeError(out, crossfade(candidate, fadeLength), 0, kInputLength); e < best)
            {
                best  = e;
                start = candidate;
            }
        expectLessThan(best, 1.0e-3, "no crossfade found");
        expectGreaterThan(start, 40000);
        expectEquals(convolver.getRoomsStarted(), 2);
    }

    Exact crossfade(int start, int length) const
    {
        Exact y(exactA.size());
        for (int n = 0; n < (int) y.size(); ++n)
        {
            const double angle = juce::jlimit(0.0, 1.0, (n - start) / (double) length) * juce::MathConstants<double>::pi;
            const double gainB = 0.5 - 0.5 * std::cos(angle);
            y[(size_t) n] = (1.0 - gainB) * exactA[(size_t) n] + gainB * exactB[(size_t) n];
        }
        return y;
    }

    void playsShortRooms()
    {
        for (int length : { 1, 40, 64, 65, 700, 5000, 8192 })
        {
            const auto room = noise(length, 0.5f, 1.0f);
            RoomConvolver convolver;
            convolver.setSynchronous(true);
            convolver.prepare(kSampleRate, kRoomLength);
            convolver.setRoom(room);
            Buffer shortInput(2, 20000);
            for (int ch = 0; ch < 2; ++ch) shortInput.copyFrom(ch, 0, input, ch, 0, 20000);
            expectLessThan(relativeError(play(convolver, shortInput), convolve(shortInput, room), 0, 20000), 1.0e-5);
        }
    }

    /** Far faster than real time the worker cannot keep up. With a low sine through a smooth response
        any jump between samples would be a click. */
    void survivesLateWorker()
    {
        Buffer smoothRoom(2, kRoomLength), sine(2, 400000);
        for (int ch = 0; ch < 2; ++ch)
        {
            for (int i = 0; i < kRoomLength; ++i)
                smoothRoom.setSample(ch, i, 0.001f * std::sin(juce::MathConstants<float>::pi * (float) i / (float) kRoomLength));
            for (int i = 0; i < sine.getNumSamples(); ++i)
                sine.setSample(ch, i, 0.5f * std::sin(0.0004f * (float) i));
        }
        RoomConvolver convolver;
        convolver.prepare(kSampleRate, kRoomLength);
        convolver.setRoom(smoothRoom);
        const auto out = play(convolver, sine);

        expectGreaterThan(convolver.getTailUnderruns(), 0, "the worker was never late, so nothing was tested");
        float peak = out.getMagnitude(0, 0, out.getNumSamples()), jump = 0.0f;
        for (int n = 1; n < out.getNumSamples(); ++n)
            jump = std::max(jump, std::abs(out.getSample(0, n) - out.getSample(0, n - 1)));
        expectLessThan(jump, 0.05f * peak);
    }

    juce::Random random;
    Buffer input, roomA, roomB;
    Exact  exactA, exactB;
};

static ConvolverTests convolverTests;
