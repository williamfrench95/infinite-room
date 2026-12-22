#pragma once

#include <JuceHeader.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <vector>

/**
 * IRConditioner — everything done to a freshly generated impulse response before it
 * reaches the convolver. Runs on the inference thread at the model's sample rate
 * (48 kHz), before resampling to the host rate.
 *
 *  1. Notch the generator's upsampler tones. The V4.2 generator's stride-2
 *     ConvTranspose1d stages leave narrow lines at multiples of fs/16 (3, 6, 9 …
 *     21 kHz; which ones dominate depends on the room) in every tail, decaying far
 *     slower than the room. Seven narrow notches remove them at no audible cost.
 *  2. Damping. The model ignores its per-band absorption inputs (the dataset held
 *     six identical values), so the Damping knob is a filter here: the IR is split
 *     with a one-pole low-pass, the high band is given an extra exponential decay
 *     so highs die up to twice as fast as the broadband decay, and the
 *     split frequency itself falls from 20 kHz to 2 kHz.
 *  3. Decay enforcement. The model's late tail is a slowly decaying floor (a 10 s
 *     slope for a 1 s room) whose level rises as the mic gets closer to the source,
 *     so the audible decay depends on distance and overshoots the knob. The smoothed
 *     envelope is pulled down to the requested exponential wherever it sits above
 *     it; the early reflections and everything below the target curve are untouched.
 *  4. Energy normalisation. Peak normalisation gave a booth and a cathedral the same
 *     peak but 6 dB different loudness and up to +21 dB of gain. Unit energy per
 *     channel means unity RMS gain for noise-like input in every room.
 *
 * The direct-sound onset is left where the model put it: it is the physical
 * pre-delay of the room and the thing that makes source/mic position audible.
 */
namespace ir
{

inline int detectOnset(const juce::AudioBuffer<float>& irBuf) noexcept;

struct ConditionerSettings
{
    float damping    {0.0f};   // 0..1 (plugin "damping" knob)
    float t60Seconds {2.0f};   // decay the IR was generated for; scales the HF decay
    bool  notchUpsamplerTones {true};
    bool  enforceDecay {true};             // pull the late envelope down to t60Seconds
    bool  hybridTail {true};               // replace the diffuse tail with synthesised shaped noise
    float roomVolume {300.0f};             // m³, sets where the tail takes over
    uint32_t tailSeed {0x1B2D3C4Eu};       // fixed: identical noise across regenerations
    float targetEnergyPerChannel {1.0f};   // Σh² per channel after normalisation
};

struct IRInfo
{
    int   onsetSample     {0};      // first sample within 30 dB of the peak
    float t60Estimate     {0.0f};   // Schroeder T20 × 3, seconds (channel average)
    float rawPeak         {0.0f};   // model output peak before any processing
    float rawEnergyDb     {0.0f};   // 10·log10(Σh²/ch) before normalisation
    float appliedGainDb   {0.0f};   // normalisation gain
    float tailStartSeconds {0.0f};  // where the synthesised diffuse tail takes over (0 = model only)
};

namespace detail
{
    struct Biquad
    {
        double b0 {1}, b1 {0}, b2 {0}, a1 {0}, a2 {0};
        double z1 {0}, z2 {0};

        inline float process(float x) noexcept
        {
            const double y = b0 * x + z1;
            z1 = b1 * x - a1 * y + z2;
            z2 = b2 * x - a2 * y;
            return static_cast<float>(y);
        }
    };

    /** RBJ cookbook notch. */
    inline Biquad makeNotch(double fs, double f0, double q) noexcept
    {
        Biquad b;
        const double w0    = 2.0 * juce::MathConstants<double>::pi * f0 / fs;
        const double alpha = std::sin(w0) / (2.0 * q);
        const double cosw0 = std::cos(w0);
        const double a0    = 1.0 + alpha;
        b.b0 = 1.0 / a0;
        b.b1 = -2.0 * cosw0 / a0;
        b.b2 = 1.0 / a0;
        b.a1 = -2.0 * cosw0 / a0;
        b.a2 = (1.0 - alpha) / a0;
        return b;
    }

    inline double channelEnergy(const juce::AudioBuffer<float>& b, int ch) noexcept
    {
        const float* d = b.getReadPointer(ch);
        double e = 0.0;
        for (int i = 0; i < b.getNumSamples(); ++i) e += static_cast<double>(d[i]) * d[i];
        return e;
    }
}

/** Remove the k·fs/16 lines (k = 1…7). `fs` is the sample rate the IR is at (48 kHz from the model). */
inline void notchUpsamplerTones(juce::AudioBuffer<float>& irBuf, double fs, double q = 30.0)
{
    for (int ch = 0; ch < irBuf.getNumChannels(); ++ch)
    {
        float* d = irBuf.getWritePointer(ch);
        for (int k = 1; k <= 7; ++k)
        {
            const double f = k * fs / 16.0;
            if (f >= fs * 0.499) continue;
            auto nq = detail::makeNotch(fs, f, q);
            for (int i = 0; i < irBuf.getNumSamples(); ++i) d[i] = nq.process(d[i]);
        }
    }
}

/** Damping as described above. No-op at damping ≈ 0. */
inline void applyDamping(juce::AudioBuffer<float>& irBuf, double fs, float damping, float t60Seconds)
{
    damping = std::clamp(damping, 0.0f, 1.0f);
    if (damping < 1.0e-3f) return;

    const double fc   = 20000.0 * std::pow(0.1, static_cast<double>(damping));   // 20 kHz → 2 kHz
    const double a    = std::exp(-2.0 * juce::MathConstants<double>::pi * std::min(fc, fs * 0.45) / fs);
    // Broadband amplitude decays at ln(1000)/T60 nepers per second. Highs get up to 1× that on top
    // (highs die up to twice as fast at full damping).
    const double extraRate = 6.907755 * 1.0 * damping / std::max(0.1f, t60Seconds);
    const double envStep   = std::exp(-extraRate / fs);

    for (int ch = 0; ch < irBuf.getNumChannels(); ++ch)
    {
        float* d = irBuf.getWritePointer(ch);
        double lp = 0.0, env = 1.0;
        for (int i = 0; i < irBuf.getNumSamples(); ++i)
        {
            const double x = d[i];
            lp = (1.0 - a) * x + a * lp;
            const double hf = x - lp;
            d[i] = static_cast<float>(lp + hf * env);
            env *= envStep;
        }
    }
}

/**
 * Pull the late envelope down to the requested decay. The channel-mean RMS envelope
 * (20 ms windows, 10 ms hop, 100 ms smoothing, in dB) is compared with a target line
 * that starts at the envelope's own level 50 ms after the onset and falls 60 dB per
 * t60Target seconds; wherever the envelope is above the line a (smooth) cut is applied.
 * Nothing before the reference point, and nothing already below the line, is changed.
 */
inline void enforceDecay(juce::AudioBuffer<float>& irBuf, double fs, float t60Target,
                         float tRefSeconds = 0.05f, float windowSeconds = 0.02f,
                         float hopSeconds = 0.01f, float smoothSeconds = 0.1f, float maxCutDb = 80.0f)
{
    const int n   = irBuf.getNumSamples();
    const int nCh = irBuf.getNumChannels();
    const int win = std::max(8, static_cast<int>(windowSeconds * fs));
    const int hop = std::max(1, static_cast<int>(hopSeconds * fs));
    if (nCh == 0 || n < 2 * win || t60Target <= 0.05f) return;

    std::vector<float> t, envDb;
    for (int c = win / 2; c + win / 2 <= n; c += hop)
    {
        double e = 0.0;
        for (int ch = 0; ch < nCh; ++ch)
        {
            const float* d = irBuf.getReadPointer(ch);
            for (int i = c - win / 2; i < c + win / 2; ++i) e += static_cast<double>(d[i]) * d[i];
        }
        e /= static_cast<double>(win) * nCh;
        t.push_back(static_cast<float>(c / fs));
        envDb.push_back(static_cast<float>(10.0 * std::log10(e + 1.0e-18)));
    }
    const int m = static_cast<int>(t.size());
    if (m < 4) return;

    const int k = std::max(1, static_cast<int>(std::round(smoothSeconds / hopSeconds)));
    std::vector<float> smooth(static_cast<size_t>(m));
    for (int i = 0; i < m; ++i)
    {
        const int lo = std::max(0, i - k / 2), hi = std::min(m - 1, i + k / 2);
        float acc = 0.0f;
        for (int j = lo; j <= hi; ++j) acc += envDb[(size_t) j];
        smooth[(size_t) i] = acc / static_cast<float>(hi - lo + 1);
    }

    auto interp = [&](float x, const std::vector<float>& v)
    {
        if (x <= t[0]) return v[0];
        if (x >= t[(size_t) m - 1]) return v[(size_t) m - 1];
        int j = 0;
        while (j < m - 2 && t[(size_t) j + 1] < x) ++j;
        const float a = (x - t[(size_t) j]) / std::max(1.0e-6f, t[(size_t) j + 1] - t[(size_t) j]);
        return v[(size_t) j] + a * (v[(size_t) j + 1] - v[(size_t) j]);
    };

    const float tRef = static_cast<float>(detectOnset(irBuf) / fs) + tRefSeconds;
    const float ref  = interp(tRef, smooth);

    std::vector<float> gainLin(static_cast<size_t>(m), 1.0f);
    for (int i = 0; i < m; ++i)
    {
        if (t[(size_t) i] <= tRef) continue;
        const float target = ref - 60.0f * (t[(size_t) i] - tRef) / t60Target;
        const float cutDb  = std::clamp(std::min(0.0f, target - smooth[(size_t) i]), -maxCutDb, 0.0f);
        gainLin[(size_t) i] = std::pow(10.0f, cutDb / 20.0f);
    }

    int j = 0;
    for (int i = 0; i < n; ++i)
    {
        const float x = static_cast<float>(i / fs);
        while (j < m - 2 && t[(size_t) j + 1] < x) ++j;
        float g;
        if (x <= t[0])                       g = gainLin[0];
        else if (x >= t[(size_t) m - 1])     g = gainLin[(size_t) m - 1];
        else
        {
            const float a = (x - t[(size_t) j]) / std::max(1.0e-6f, t[(size_t) j + 1] - t[(size_t) j]);
            g = gainLin[(size_t) j] + a * (gainLin[(size_t) j + 1] - gainLin[(size_t) j]);
        }
        if (g < 1.0f)
            for (int ch = 0; ch < nCh; ++ch) irBuf.getWritePointer(ch)[i] *= g;
    }
}

/**
 * Multiplier on the enforced decay for short targets. Enforcing exactly at the target makes
 * the Schroeder T20 of a front-loaded small-room IR read about 0.6× the target (the envelope
 * cut removes the late energy the T20 window relies on), so the line is loosened below 0.6 s
 * and tapers back to exact by 1.5 s. Measured 2026-09-02 over sizes 0.5–2.0 and several
 * source/mic placements: T20 lands within about 10 % of the knob from 0.4 s upward.
 */
inline float enforcementLooseness(float t60Target) noexcept
{
    if (t60Target <= 0.6f) return 1.2f + 0.3f * std::clamp((0.6f - t60Target) / 0.3f, 0.0f, 1.0f);   // 1.5 at 0.3 s
    if (t60Target <= 1.0f) return 1.2f;
    if (t60Target <= 1.5f) return 1.2f - 0.2f * (t60Target - 1.0f) / 0.5f;
    return 1.0f;
}

/** Scale so the mean per-channel energy equals `targetPerChannel`. Returns the linear gain applied. */
inline float normaliseEnergy(juce::AudioBuffer<float>& irBuf, float targetPerChannel = 1.0f)
{
    const int nCh = irBuf.getNumChannels();
    if (nCh == 0 || irBuf.getNumSamples() == 0) return 1.0f;
    double e = 0.0;
    for (int ch = 0; ch < nCh; ++ch) e += detail::channelEnergy(irBuf, ch);
    e /= nCh;
    if (e < 1.0e-12) return 1.0f;
    const float g = static_cast<float>(std::sqrt(targetPerChannel / e));
    irBuf.applyGain(g);
    return g;
}

/** First sample within 30 dB of the peak (any channel). */
inline int detectOnset(const juce::AudioBuffer<float>& irBuf) noexcept
{
    const float peak = irBuf.getMagnitude(0, irBuf.getNumSamples());
    if (peak <= 0.0f) return 0;
    const float thr = peak * 0.0316f;   // −30 dB
    for (int i = 0; i < irBuf.getNumSamples(); ++i)
        for (int ch = 0; ch < irBuf.getNumChannels(); ++ch)
            if (std::abs(irBuf.getSample(ch, i)) >= thr) return i;
    return 0;
}

/** Schroeder backward integration, T20 × 3. Returns 0 if the curve never reaches −25 dB. */
inline float estimateT60(const juce::AudioBuffer<float>& irBuf, double fs)
{
    float sum = 0.0f; int count = 0;
    std::vector<double> edc(static_cast<size_t>(irBuf.getNumSamples()));
    for (int ch = 0; ch < irBuf.getNumChannels(); ++ch)
    {
        const float* d = irBuf.getReadPointer(ch);
        double acc = 0.0;
        for (int i = irBuf.getNumSamples() - 1; i >= 0; --i) { acc += static_cast<double>(d[i]) * d[i]; edc[(size_t) i] = acc; }
        if (acc <= 0.0) continue;
        int i5 = -1, i25 = -1;
        for (int i = 0; i < irBuf.getNumSamples(); ++i)
        {
            const double db = 10.0 * std::log10(edc[(size_t) i] / acc + 1.0e-20);
            if (i5  < 0 && db <= -5.0)  i5  = i;
            if (i25 < 0 && db <= -25.0) { i25 = i; break; }
        }
        if (i5 >= 0 && i25 > i5) { sum += static_cast<float>((i25 - i5) / fs * 3.0); ++count; }
    }
    return count > 0 ? sum / count : 0.0f;
}


//==============================================================================
// Hybrid tail: keep the model's direct sound and early reflections, synthesise the
// diffuse tail as decorrelated shaped noise with a FIXED seed.
//
// Why: after the notch comb the model's tail still carries a finer comb of tones
// (every 1.5 kHz) and a "painted" texture that reads as grain; and because each
// generated IR is a different noise realisation, crossfading between successive IRs
// while morphing flutters. A synthesised tail has neither problem: it is smooth,
// dense, exactly exponential per band, and identical noise across regenerations, so
// only the envelopes change from room to room and morphs crossfade coherently.
//
// The tail starts at a room-size-dependent mixing time (40-150 ms). Per octave band
// its level is matched to the model's own level at that time, its decay is the target
// T60 scaled by a physical per-band profile (longer lows, shorter highs; damping
// shortens the highs further), and left/right share a frequency-dependent coherence.
// A raised-cosine crossfade of 40 ms joins model and tail. One correction pass then
// scales the band decays so the broadband Schroeder T20 lands on the target.
//==============================================================================
namespace tail
{
    constexpr int   kBands = 8;
    constexpr float kCrossovers[kBands - 1] = { 125.f, 250.f, 500.f, 1000.f, 2000.f, 4000.f, 8000.f };
    constexpr float kRatio0[kBands]    = { 1.25f, 1.15f, 1.05f, 1.00f, 0.95f, 0.85f, 0.70f, 0.50f };   // T60_band / T60 at damping 0
    constexpr float kHfDrop[kBands]    = { 0.00f, 0.00f, 0.10f, 0.20f, 0.35f, 0.50f, 0.65f, 0.80f };   // extra shortening at full damping
    constexpr float kCoherence[kBands] = { 0.60f, 0.45f, 0.30f, 0.20f, 0.12f, 0.08f, 0.05f, 0.05f };   // L/R coherence per band
    constexpr float kFadeSeconds = 0.040f;
    constexpr uint32_t kDefaultSeed = 0x1B2D3C4Eu;

    /** Mixing time: where the diffuse tail takes over, from the room volume in m³. */
    inline float startSeconds(float roomVolume) noexcept
    {
        return std::clamp(0.03f + 0.0025f * std::sqrt(std::max(1.0f, roomVolume)), 0.04f, 0.15f);
    }

    inline detail::Biquad makeLowPass(double fs, double fc) noexcept
    {
        detail::Biquad b;
        const double w0 = 2.0 * juce::MathConstants<double>::pi * fc / fs;
        const double alpha = std::sin(w0) / (2.0 * 0.70710678);
        const double c = std::cos(w0), a0 = 1.0 + alpha;
        b.b0 = (1.0 - c) * 0.5 / a0; b.b1 = (1.0 - c) / a0; b.b2 = b.b0;
        b.a1 = -2.0 * c / a0;        b.a2 = (1.0 - alpha) / a0;
        return b;
    }
    inline detail::Biquad makeHighPass(double fs, double fc) noexcept
    {
        detail::Biquad b;
        const double w0 = 2.0 * juce::MathConstants<double>::pi * fc / fs;
        const double alpha = std::sin(w0) / (2.0 * 0.70710678);
        const double c = std::cos(w0), a0 = 1.0 + alpha;
        b.b0 = (1.0 + c) * 0.5 / a0; b.b1 = -(1.0 + c) / a0; b.b2 = b.b0;
        b.a1 = -2.0 * c / a0;        b.a2 = (1.0 - alpha) / a0;
        return b;
    }

    using Bands = std::array<std::vector<float>, kBands>;

    /** Linkwitz-Riley 4th-order split tree: the bands sum back to the input (flat magnitude). */
    inline void split(const std::vector<float>& in, Bands& bands, double fs, std::vector<float>& scratchRest, std::vector<float>& scratchHigh)
    {
        const size_t n = in.size();
        scratchRest = in;
        for (int k = 0; k < kBands - 1; ++k)
        {
            auto l1 = makeLowPass(fs, kCrossovers[k]),  l2 = l1;
            auto h1 = makeHighPass(fs, kCrossovers[k]), h2 = h1;
            bands[(size_t) k].resize(n);
            scratchHigh.resize(n);
            for (size_t i = 0; i < n; ++i)
            {
                const float x = scratchRest[i];
                bands[(size_t) k][i] = l2.process(l1.process(x));
                scratchHigh[i]       = h2.process(h1.process(x));
            }
            scratchRest.swap(scratchHigh);
        }
        bands[kBands - 1] = scratchRest;
    }

    inline double meanSquare(const std::vector<float>& v, int a, int b) noexcept
    {
        a = std::max(0, a); b = std::min(static_cast<int>(v.size()), b);
        if (b <= a) return 0.0;
        double e = 0.0;
        for (int i = a; i < b; ++i) e += static_cast<double>(v[(size_t) i]) * v[(size_t) i];
        return e / (b - a);
    }

    /** Band-split unit-variance noise, generated once per (fs, length, seed) and shared process-wide.
        One bank only: every instance uses the model rate, length and the default seed. If per-instance
        seeds are ever introduced, key a small map by (fs, n, seed) instead of rebuilding this one. */
    struct NoiseBank
    {
        double fs {0.0}; int n {0}; uint32_t seed {0};
        Bands left, independent;
    };

    inline std::mutex& bankMutex() { static std::mutex m; return m; }

    inline const NoiseBank& noiseBank(double fs, int n, uint32_t seed)
    {
        static NoiseBank bank;
        if (bank.fs == fs && bank.n == n && bank.seed == seed) return bank;

        uint32_t s = seed | 1u;
        auto uniform = [&s]() noexcept   // xorshift32 → (-0.5, 0.5)
        {
            s ^= s << 13; s ^= s >> 17; s ^= s << 5;
            return static_cast<float>(s) * (1.0f / 4294967296.0f) - 0.5f;
        };
        std::vector<float> a((size_t) n), b((size_t) n);
        for (int i = 0; i < n; ++i)   // sum of four uniforms, variance 1/3 → scale to unit variance
        {
            a[(size_t) i] = (uniform() + uniform() + uniform() + uniform()) * 1.7320508f;
            b[(size_t) i] = (uniform() + uniform() + uniform() + uniform()) * 1.7320508f;
        }
        std::vector<float> r1, r2;
        split(a, bank.left, fs, r1, r2);
        split(b, bank.independent, fs, r1, r2);
        bank.fs = fs; bank.n = n; bank.seed = seed;
        return bank;
    }

    /**
     * Replace the diffuse tail of a stereo IR in place. Returns the crossover time in
     * seconds (0 if the buffer was unsuitable). Runs on a non-audio thread.
     */
    inline float synthesise(juce::AudioBuffer<float>& irBuf, double fs, float t60Target, float damping,
                            float roomVolume, uint32_t seed = kDefaultSeed)
    {
        const int n = irBuf.getNumSamples();
        if (irBuf.getNumChannels() < 2 || n < static_cast<int>(0.5 * fs) || t60Target <= 0.05f) return 0.0f;

        const float tx = startSeconds(roomVolume);
        damping = std::clamp(damping, 0.0f, 1.0f);

        std::lock_guard<std::mutex> lock(bankMutex());
        const auto& bank = noiseBank(fs, n, seed);

        thread_local std::vector<float> mL, mR, r1, r2, tL, tR;
        thread_local Bands bL, bR;
        mL.assign(irBuf.getReadPointer(0), irBuf.getReadPointer(0) + n);
        mR.assign(irBuf.getReadPointer(1), irBuf.getReadPointer(1) + n);
        split(mL, bL, fs, r1, r2);
        split(mR, bR, fs, r1, r2);

        // Per-band decay and gain (gain matches the model's level around the crossover).
        const int ixA = static_cast<int>((tx - 0.010f) * fs), ixB = static_cast<int>((tx + 0.030f) * fs);
        std::array<float, kBands> T {}, g {};
        for (int b = 0; b < kBands; ++b)
        {
            T[(size_t) b] = std::max(0.05f, t60Target * kRatio0[b] * (1.0f - damping * kHfDrop[b]));
            const double lvl  = std::sqrt(0.5 * (meanSquare(bL[(size_t) b], ixA, ixB) + meanSquare(bR[(size_t) b], ixA, ixB)));
            const double nrms = std::sqrt(meanSquare(bank.left[(size_t) b], 0, n));
            g[(size_t) b] = nrms > 1.0e-9 ? static_cast<float>(lvl / nrms) : 0.0f;
        }

        const int   i0   = std::max(0, static_cast<int>((tx - 0.5f * kFadeSeconds) * fs));
        const float tOff = static_cast<float>(i0 / fs) - tx;   // ≤ 0

        auto render = [&](float tScale)
        {
            tL.assign((size_t) n, 0.0f);
            tR.assign((size_t) n, 0.0f);
            for (int b = 0; b < kBands; ++b)
            {
                const float  c    = kCoherence[b], ci = std::sqrt(1.0f - c * c), gb = g[(size_t) b];
                const double rate = 6.907755 / (T[(size_t) b] * tScale);
                const double step = std::exp(-rate / fs);
                double env = std::exp(-rate * tOff);
                const auto& nL = bank.left[(size_t) b];
                const auto& nI = bank.independent[(size_t) b];
                for (int i = i0; i < n; ++i)
                {
                    const float l = nL[(size_t) i];
                    const float r = c * l + ci * nI[(size_t) i];
                    const float e = gb * static_cast<float>(env);
                    tL[(size_t) i] += e * l;
                    tR[(size_t) i] += e * r;
                    env *= step;
                }
            }
        };
        auto blend = [&]()
        {
            float* L = irBuf.getWritePointer(0);
            float* R = irBuf.getWritePointer(1);
            for (int i = 0; i < n; ++i)
            {
                const float x = std::clamp((static_cast<float>(i / fs) - tx) / kFadeSeconds + 0.5f, 0.0f, 1.0f);
                const float f = 0.5f - 0.5f * std::cos(juce::MathConstants<float>::pi * x);
                L[i] = mL[(size_t) i] * (1.0f - f) + tL[(size_t) i] * f;
                R[i] = mR[(size_t) i] * (1.0f - f) + tR[(size_t) i] * f;
            }
        };

        render(1.0f);
        blend();

        // One correction pass: land the broadband T20 on the target.
        const float measured = estimateT60(irBuf, fs);
        if (measured > 0.05f)
        {
            const float k = std::clamp(t60Target / measured, 0.6f, 1.6f);
            if (std::abs(k - 1.0f) > 0.05f) { render(k); blend(); }
        }
        return tx;
    }
} // namespace tail

/** Run the full chain in place. `fs` must be the rate the buffer is at (the model's 48 kHz). */
inline IRInfo conditionIR(juce::AudioBuffer<float>& irBuf, double fs, const ConditionerSettings& s)
{
    IRInfo info;
    info.rawPeak = irBuf.getMagnitude(0, irBuf.getNumSamples());
    {
        double e = 0.0;
        for (int ch = 0; ch < irBuf.getNumChannels(); ++ch) e += detail::channelEnergy(irBuf, ch);
        e /= std::max(1, irBuf.getNumChannels());
        info.rawEnergyDb = static_cast<float>(10.0 * std::log10(e + 1.0e-20));
    }

    if (s.notchUpsamplerTones) notchUpsamplerTones(irBuf, fs);
    applyDamping(irBuf, fs, s.damping, s.t60Seconds);
    if (s.enforceDecay) enforceDecay(irBuf, fs, s.t60Seconds * enforcementLooseness(s.t60Seconds));
    if (s.hybridTail)   info.tailStartSeconds = tail::synthesise(irBuf, fs, s.t60Seconds, s.damping, s.roomVolume, s.tailSeed);
    const float g = normaliseEnergy(irBuf, s.targetEnergyPerChannel);
    info.appliedGainDb = 20.0f * std::log10(std::max(g, 1.0e-9f));
    info.onsetSample   = detectOnset(irBuf);
    info.t60Estimate   = estimateT60(irBuf, fs);
    return info;
}

} // namespace ir
