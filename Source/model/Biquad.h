#pragma once

#include <JuceHeader.h>
#include <cmath>

/** Second-order filter with double-precision state. Coefficients from the RBJ Audio EQ Cookbook. */
struct Biquad
{
    static Biquad notch   (double sampleRate, double frequency, double q)       { return make(Type::notch,    sampleRate, frequency, q); }
    static Biquad lowPass (double sampleRate, double frequency, double q = kButterworth) { return make(Type::lowPass,  sampleRate, frequency, q); }
    static Biquad highPass(double sampleRate, double frequency, double q = kButterworth) { return make(Type::highPass, sampleRate, frequency, q); }

    float process(float x) noexcept
    {
        const double y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        return static_cast<float>(y);
    }

private:
    static constexpr double kButterworth = 0.70710678;
    enum class Type { notch, lowPass, highPass };

    static Biquad make(Type type, double sampleRate, double frequency, double q)
    {
        const double w     = 2.0 * juce::MathConstants<double>::pi * frequency / sampleRate;
        const double alpha = std::sin(w) / (2.0 * q);
        const double c     = std::cos(w);
        const double a0    = 1.0 + alpha;

        Biquad f;
        switch (type)
        {
            case Type::notch:    f.b0 = 1.0 / a0;             f.b1 = -2.0 * c / a0;     break;
            case Type::lowPass:  f.b0 = (1.0 - c) * 0.5 / a0; f.b1 = (1.0 - c) / a0;    break;
            case Type::highPass: f.b0 = (1.0 + c) * 0.5 / a0; f.b1 = -(1.0 + c) / a0;   break;
        }
        f.b2 = f.b0;
        f.a1 = -2.0 * c / a0;
        f.a2 = (1.0 - alpha) / a0;
        return f;
    }

    double b0 {1}, b1 {0}, b2 {0}, a1 {0}, a2 {0};
    double z1 {0}, z2 {0};
};
