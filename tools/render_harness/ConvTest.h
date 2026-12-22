#pragma once

#include <JuceHeader.h>
#include "dsp/RoomConvolver.h"
#include <iostream>
#include <cstring>
#include <random>

/**
 * --conv-test: RoomConvolver against a direct (double precision) convolution.
 *
 * A random 30 000-sample stereo IR exercises the direct taps, the 127 mid partitions and the
 * tail partitions; a random 90 000-sample input is processed in irregular block sizes
 * (64, 48, 512, 1000, 7) so chunk boundaries fall everywhere. Then a second room is queued and
 * the crossfade is checked against the crossfade of the two exact convolutions.
 * PASS if the relative RMS error is below 1e-4 for the steady state and 2e-3 through the fade
 * (the fade in the reference is aligned to the block where the convolver reports it started).
 */
inline int runConvTest()
{
    constexpr int irLen = 30000, inLen = 90000;
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    auto randomIR = [&](float scale)
    {
        juce::AudioBuffer<float> ir(2, irLen);
        for (int ch = 0; ch < 2; ++ch)
            for (int i = 0; i < irLen; ++i)
                ir.setSample(ch, i, nd(rng) * scale * std::exp(-3.0f * i / irLen));
        return ir;
    };
    juce::AudioBuffer<float> irA = randomIR(0.05f), irB = randomIR(0.08f);
    juce::AudioBuffer<float> in(2, inLen);
    for (int ch = 0; ch < 2; ++ch)
        for (int i = 0; i < inLen; ++i) in.setSample(ch, i, nd(rng) * 0.3f);

    auto direct = [&](const juce::AudioBuffer<float>& ir, std::vector<double>* out)
    {
        for (int ch = 0; ch < 2; ++ch)
        {
            out[ch].assign(inLen, 0.0);
            const float* h = ir.getReadPointer(ch);
            const float* x = in.getReadPointer(ch);
            for (int n = 0; n < inLen; ++n)
            {
                double acc = 0.0;
                const int mMax = std::min(n, irLen - 1);
                for (int m = 0; m <= mMax; ++m) acc += (double) h[m] * x[n - m];
                out[ch][(size_t) n] = acc;
            }
        }
    };
    std::vector<double> refA[2], refB[2];
    direct(irA, refA);
    direct(irB, refB);

    RoomConvolver conv;
    conv.setSynchronous(true);
    conv.prepare(48000.0, irLen + 100);
    conv.setFadeSeconds(0.15);
    conv.queueRoom(conv.buildRoom(irA));

    juce::AudioBuffer<float> out(2, inLen);
    const int blocks[] = { 64, 48, 512, 1000, 7, 64, 64, 300 };
    int posIn = 0, bi = 0, fadeStartSample = -1, roomsBefore = 0;
    const int switchAt = 40000;   // queue room B once this many samples are done
    bool queuedB = false;
    while (posIn < inLen)
    {
        const int n = std::min(blocks[bi++ % 8], inLen - posIn);
        float* ptrs[2] = { out.getWritePointer(0, posIn), out.getWritePointer(1, posIn) };
        for (int ch = 0; ch < 2; ++ch) std::memcpy(ptrs[ch], in.getReadPointer(ch, posIn), sizeof(float) * (size_t) n);
        if (! queuedB && posIn >= switchAt)
        {
            conv.queueRoom(conv.buildRoom(irB));
            queuedB = true;
            roomsBefore = conv.getRoomsStarted();
        }
        conv.process(ptrs, 2, n);
        posIn += n;
        if (queuedB && fadeStartSample < 0 && conv.getRoomsStarted() > roomsBefore)
            fadeStartSample = posIn;   // the fade completed inside this block (start = end - 150 ms)
    }

    const int fadeLen = (int) (0.15 * 48000.0);
    // The fade starts at a tail-chunk boundary after the queue; locate it exactly by scanning for
    // the best-matching start within the block where the swap was reported.
    double bestErr = 1e9; int bestStart = -1;
    if (fadeStartSample > 0)
    {
        for (int s = fadeStartSample - fadeLen - 1100; s <= fadeStartSample - fadeLen; ++s)
        {
            double e = 0.0, r = 0.0;
            for (int n = std::max(0, s); n < std::min(inLen, s + fadeLen); n += 7)
            {
                const double f = (n - s) / (double) fadeLen;
                const double ga = std::cos(f * juce::MathConstants<double>::halfPi), gb = std::sin(f * juce::MathConstants<double>::halfPi);
                const double ref = ga * refA[0][(size_t) n] + gb * refB[0][(size_t) n];
                const double d = out.getSample(0, n) - ref;
                e += d * d; r += ref * ref;
            }
            if (r > 0 && e / r < bestErr) { bestErr = e / r; bestStart = s; }
        }
    }

    auto rmsErr = [&](int from, int to, auto refFor)
    {
        double e = 0.0, r = 0.0;
        for (int ch = 0; ch < 2; ++ch)
            for (int n = from; n < to; ++n)
            {
                const double ref = refFor(ch, n);
                const double d = out.getSample(ch, n) - ref;
                e += d * d; r += ref * ref;
            }
        return std::sqrt(e / std::max(r, 1e-30));
    };
    const int steadyEnd = bestStart > 0 ? bestStart : switchAt;
    const double errA = rmsErr(0, steadyEnd, [&](int ch, int n) { return refA[ch][(size_t) n]; });
    double errFade = -1.0, errB = -1.0;
    if (bestStart > 0)
    {
        errFade = rmsErr(bestStart, bestStart + fadeLen, [&](int ch, int n)
        {
            const double f = (n - bestStart) / (double) fadeLen;
            const double ga = std::cos(f * juce::MathConstants<double>::halfPi), gb = std::sin(f * juce::MathConstants<double>::halfPi);
            return ga * refA[ch][(size_t) n] + gb * refB[ch][(size_t) n];
        });
        errB = rmsErr(bestStart + fadeLen + 1, inLen, [&](int ch, int n) { return refB[ch][(size_t) n]; });
    }

    std::cout << "conv-test: IR " << irLen << " smp (direct 64 + sections 15x64, 14x512 + tail "
              << (irLen - RoomConvolver::kTailStart + RoomConvolver::kTailP - 1) / RoomConvolver::kTailP << "x4096)\n"
              << "  room A steady   rel RMS error " << juce::String(errA, 8) << "\n"
              << "  fade A->B       rel RMS error " << (errFade < 0 ? juce::String("n/a (no fade seen)") : juce::String(errFade, 8))
              << "  (start " << bestStart << ", queued at " << switchAt << ")\n"
              << "  room B steady   rel RMS error " << (errB < 0 ? juce::String("n/a") : juce::String(errB, 8)) << "\n"
              << "  tail underruns  " << conv.getTailUnderruns() << "\n";
    const bool pass = errA < 1e-4 && errFade >= 0 && errFade < 2e-3 && errB >= 0 && errB < 1e-4 && conv.getTailUnderruns() == 0;
    std::cout << (pass ? "  PASS\n" : "  FAIL\n");
    return pass ? 0 : 1;
}
