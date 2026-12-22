#pragma once

#include <JuceHeader.h>
#include <InfiniteRoomFonts.h>

/**
 * Theme v3 — "the room is the instrument" (docs/DESIGN.md).
 * Night, glass, one light (upper left, 24°), one hue (amber). Bundled OFL fonts.
 *
 * bg, panel, panelEdge, text, textDim, accent, accentDim and the font accessors below are
 * role names for the same tokens.
 */
namespace theme
{
    //── Colour tokens ─────────────────────────────────────────────────────────
    inline const juce::Colour night0    { 0xFF090B0F };   // window ground behind the glass
    inline const juce::Colour night1    { 0xFF0C0E13 };   // app ground
    inline const juce::Colour night2    { 0xFF12151B };   // recessed wells
    inline const juce::Colour bone      { 0xFFECE9E2 };   // primary text, listener
    inline const juce::Colour fog       { 0xFFA2A6AE };   // secondary text, labels
    inline const juce::Colour ash       { 0xFF5F636C };   // tertiary text, grid
    inline const juce::Colour amber     { 0xFFE0A33E };   // the hue
    inline const juce::Colour amberGlow { 0xFFF0BC63 };   // highlights, meter tips
    inline const juce::Colour amberDeep { 0xFFB9842F };   // pressed amber
    inline const juce::Colour ok        { 0xFF54C98A };   // engine live
    inline const juce::Colour error     { 0xFFE05C4E };   // fallback state

    // role names
    inline const juce::Colour bg        = night1;
    inline const juce::Colour panel     { 0xFF171A20 };   // glass card composited over night1
    inline const juce::Colour panelEdge { 0xFF2A2E36 };   // rim (mid value); prefer drawGlass()
    inline const juce::Colour text      = bone;
    inline const juce::Colour textDim   = fog;
    inline const juce::Colour accent    = amber;
    inline const juce::Colour accentDim = amberDeep;

    constexpr float cornerRadius   = 12.0f;   // card
    constexpr float controlRadius  = 8.0f;    // wells, buttons
    constexpr float chipRadius     = 6.0f;
    constexpr float lightAngleDeg  = 24.0f;   // the one diagonal

    //── Fonts (bundled, OFL) ──────────────────────────────────────────────────
    namespace detail
    {
        inline juce::Typeface::Ptr load(const char* data, int size)
        {
            return juce::Typeface::createSystemTypefaceFor(data, (size_t) size);
        }
        inline juce::Typeface::Ptr displayTypeface()
        {
            static juce::Typeface::Ptr t = load(irfonts::ArchivoVariable_ttf, irfonts::ArchivoVariable_ttfSize);
            return t;
        }
        inline juce::Typeface::Ptr textTypeface()
        {
            static juce::Typeface::Ptr t = load(irfonts::FamiljenGroteskVariable_ttf, irfonts::FamiljenGroteskVariable_ttfSize);
            return t;
        }
        inline juce::Typeface::Ptr dataTypeface()
        {
            static juce::Typeface::Ptr t = load(irfonts::JetBrainsMonoVariable_ttf, irfonts::JetBrainsMonoVariable_ttfSize);
            return t;
        }
        inline juce::Font make(juce::Typeface::Ptr tf, float height, float tracking = 0.0f)
        {
            if (tf == nullptr) return juce::Font(juce::FontOptions{}.withHeight(height));
            return juce::Font(juce::FontOptions(tf).withHeight(height)).withExtraKerningFactor(tracking);
        }
    }

    /** Archivo: the wordmark and panel titles ≥ 18 px, tracked +0.02 em. */
    inline juce::Font displayFont(float height) { return detail::make(detail::displayTypeface(), height, 0.02f); }
    /** Familjen Grotesk: everything read or operated. */
    inline juce::Font textFont(float height)    { return detail::make(detail::textTypeface(), height); }
    /** Live values and readouts. Familjen Grotesk: the bundled JetBrains Mono variable face
        rasterises roughly below ~14 px in JUCE, so the data role uses the text face for now. */
    inline juce::Font dataFont(float height)    { return detail::make(detail::textTypeface(), height); }
    /** Tracked micro-label: Familjen, uppercase by the caller, +0.08 em. */
    inline juce::Font microFont()               { return detail::make(detail::textTypeface(), 11.0f, 0.08f); }

    // role names
    inline juce::Font font(float height, bool = false) { return textFont(height); }
    inline juce::Font titleFont()   { return displayFont(18.0f); }
    inline juce::Font labelFont()   { return microFont(); }
    inline juce::Font valueFont()   { return dataFont(11.0f); }
    inline juce::Font statusFont()  { return textFont(12.0f); }
    inline juce::Font axisFont()    { return dataFont(9.0f); }

    //── Light and material helpers ────────────────────────────────────────────
    /** Unit vector of the light direction (from upper-left, 24° below horizontal). */
    inline juce::Point<float> lightDirection()
    {
        const float a = juce::degreesToRadians(lightAngleDeg);
        return { std::cos(a), std::sin(a) };
    }

    /** Gradient rim stroke: lit at the top-left, faint at the bottom-right, following the light. */
    inline void strokeRim(juce::Graphics& g, juce::Rectangle<float> r, float radius,
                          juce::Colour lit, juce::Colour shadow, float thickness = 1.0f)
    {
        const auto d  = lightDirection();
        const auto c  = r.getCentre();
        const float L = 0.5f * (r.getWidth() + r.getHeight());
        juce::ColourGradient grad(lit,    c.x - d.x * L, c.y - d.y * L,
                                  shadow, c.x + d.x * L, c.y + d.y * L, false);
        g.setGradientFill(grad);
        g.drawRoundedRectangle(r.reduced(thickness * 0.5f), radius, thickness);
    }

    enum class Glass { Card, Raised };

    /** Frosted glass surface: warm off-white fill, gradient rim, embossed edges. */
    inline void drawGlass(juce::Graphics& g, juce::Rectangle<float> r, Glass level = Glass::Card,
                          float radius = cornerRadius)
    {
        const float fillAlpha = level == Glass::Raised ? 0.08f : 0.05f;
        const float rimHi     = level == Glass::Raised ? 0.18f : 0.14f;
        g.setColour(juce::Colour(0xFFECE8E0).withAlpha(fillAlpha));
        g.fillRoundedRectangle(r, radius);
        // outer emboss: lit top-left, shadow bottom-right
        strokeRim(g, r, radius, juce::Colour(0xFFFFFAF0).withAlpha(rimHi), juce::Colours::black.withAlpha(0.45f));
        // inner pair, one pixel inside, fainter
        strokeRim(g, r.reduced(1.0f), radius - 1.0f, juce::Colour(0xFFFFFAF0).withAlpha(0.06f), juce::Colours::black.withAlpha(0.20f));
    }

    /** Recessed well (pad surface, decay plot, meter track): lit from below, darker fill. */
    inline void drawWell(juce::Graphics& g, juce::Rectangle<float> r, float radius = controlRadius)
    {
        g.setColour(night0.withAlpha(0.55f));
        g.fillRoundedRectangle(r, radius);
        strokeRim(g, r, radius, juce::Colours::black.withAlpha(0.45f), juce::Colour(0xFFFFFAF0).withAlpha(0.10f));
        strokeRim(g, r.reduced(1.0f), radius - 1.0f, juce::Colours::black.withAlpha(0.20f), juce::Colour(0xFFFFFAF0).withAlpha(0.04f));
    }

    /** A panel is a glass card. */
    inline void drawPanel(juce::Graphics& g, juce::Rectangle<float> r) { drawGlass(g, r, Glass::Card); }

    /** 2 % monochrome grain, tiled; generated once. Call after filling the ground. */
    inline void paintGrain(juce::Graphics& g, juce::Rectangle<int> area, float alpha = 0.02f)
    {
        static const juce::Image tile = []
        {
            juce::Image img(juce::Image::ARGB, 128, 128, true);
            juce::Random rng(0x1B2D3C4E);
            for (int y = 0; y < 128; ++y)
                for (int x = 0; x < 128; ++x)
                {
                    const float v = rng.nextFloat();   // full-range noise; the alpha below sets its strength
                    img.setPixelAt(x, y, juce::Colour::fromFloatRGBA(v, v, v, 1.0f));
                }
            return img;
        }();
        g.saveState();
        g.reduceClipRegion(area);
        g.setTiledImageFill(tile, 0, 0, 1.0f);
        g.setOpacity(alpha);   // must follow setTiledImageFill: setting a fill resets the opacity
        g.fillRect(area);
        g.restoreState();
    }

    /** Tracked micro-label in fog (Familjen 600-ish, 11 px, uppercase, +0.08 em). Returns the height used. */
    inline int drawSectionLabel(juce::Graphics& g, juce::Rectangle<int> area, const juce::String& textIn)
    {
        g.setFont(microFont());
        g.setColour(fog);
        g.drawText(textIn.toUpperCase(), area.getX(), area.getY(), area.getWidth(), 16, juce::Justification::centredLeft, false);
        return 22;
    }

    /** Soft radial glow (for markers, dots, meter tips). */
    inline void drawGlow(juce::Graphics& g, juce::Point<float> centre, float radius, juce::Colour colour, float alpha = 0.35f)
    {
        juce::ColourGradient grad(colour.withAlpha(alpha), centre.x, centre.y,
                                  colour.withAlpha(0.0f), centre.x + radius, centre.y, true);
        g.setGradientFill(grad);
        g.fillEllipse(centre.x - radius, centre.y - radius, radius * 2.0f, radius * 2.0f);
    }
}
