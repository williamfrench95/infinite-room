#include "PluginEditor.h"

//==============================================================================
InfiniteRoomEditor::InfiniteRoomEditor(InfiniteRoomProcessor& p)
    : juce::AudioProcessorEditor(&p),
      processor(p),
      decayView(p),
      morphPad(p)
{
    setLookAndFeel(&laf);
    addAndMakeVisible(content);

    auto& apvts = processor.getParameters();

    //── Header ────────────────────────────────────────────────────────────────
    content.addAndMakeVisible(prevButton);
    content.addAndMakeVisible(nextButton);
    content.addAndMakeVisible(presetCombo);
    content.addAndMakeVisible(morphButton);

    for (int i = 0; i < kNumPresets; ++i)
        presetCombo.addItem(kFactoryPresets[i].name, i + 1);
    currentPreset = processor.getPresets().getCurrent();
    presetCombo.setSelectedId(currentPreset + 1, juce::dontSendNotification);

    presetCombo.onChange = [this]
    {
        const int id = presetCombo.getSelectedId();
        if (id > 0)
        {
            currentPreset = id - 1;
            applyOrMorph(currentPreset);
        }
    };
    prevButton.onClick = [this] { gotoPreset(processor.getPresets().getCurrent() - 1); };
    nextButton.onClick = [this] { gotoPreset(processor.getPresets().getCurrent() + 1); };

    morphButton.setClickingTogglesState(true);

    //── Main views ──────────────────────────────────────────────────────────────
    content.addAndMakeVisible(roomStage);
    content.addAndMakeVisible(decayView);
    content.addAndMakeVisible(morphPad);

    //── Knob groups ─────────────────────────────────────────────────────────────
    auto addKnob = [&apvts](juce::OwnedArray<Knob>& group, const char* id,
                            const char* label, Knob::ValueFormat fmt) -> Knob*
    {
        auto* k = new Knob(apvts, id, label, fmt);
        group.add(k);
        return k;
    };

    addKnob(roomKnobs, "decay",    "Decay",     Knob::ValueFormat::Seconds1);
    addKnob(roomKnobs, "size",     "Size",      Knob::ValueFormat::Times2);
    addKnob(roomKnobs, "damping",  "Damping",   Knob::ValueFormat::Percent);
    addKnob(roomKnobs, "predelay", "Pre-delay", Knob::ValueFormat::Ms);

    addKnob(outputKnobs, "mix",     "Mix",      Knob::ValueFormat::Percent);
    addKnob(outputKnobs, "wettrim", "Wet",      Knob::ValueFormat::Db1Signed);
    addKnob(outputKnobs, "width",   "Width",    Knob::ValueFormat::Percent);
    addKnob(outputKnobs, "lowcut",  "Low cut",  Knob::ValueFormat::Hz);
    addKnob(outputKnobs, "highcut", "High cut", Knob::ValueFormat::Hz);

    addKnob(textureKnobs, "modrate",  "Rate",    Knob::ValueFormat::Hz1);
    addKnob(textureKnobs, "moddepth", "Depth",   Knob::ValueFormat::Percent);
    addKnob(textureKnobs, "shimmer",  "Shimmer", Knob::ValueFormat::Percent);
    addKnob(textureKnobs, "focus",    "Focus",   Knob::ValueFormat::Percent);
    addKnob(textureKnobs, "ducking",  "Ducking", Knob::ValueFormat::Percent);

    for (auto* k : roomKnobs)    content.addAndMakeVisible(k);
    for (auto* k : outputKnobs)  content.addAndMakeVisible(k);
    for (auto* k : textureKnobs) content.addAndMakeVisible(k);

    reverseButton.setClickingTogglesState(true);
    content.addAndMakeVisible(reverseButton);
    reverseAttach = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(
        apvts, "reverse", reverseButton);

    //── Footer ──────────────────────────────────────────────────────────────────
    if (processor.wrapperType == juce::AudioProcessor::wrapperType_Standalone)
    {
        filePlayerBar = std::make_unique<FilePlayerBar>(processor);
        content.addAndMakeVisible(*filePlayerBar);
    }
    else
    {
        statusLabel.setFont(theme::textFont(11.0f));
        statusLabel.setColour(juce::Label::textColourId, theme::fog);
        statusLabel.setJustificationType(juce::Justification::centredLeft);
        content.addAndMakeVisible(statusLabel);
    }

    // Motion toggle chip (both modes): glass chip, amber rim when on.
    content.addAndMakeVisible(motionToggle);
    if (apvts.getParameter("uimotion") != nullptr)
        motionAttach = std::make_unique<juce::AudioProcessorValueTreeState::ButtonAttachment>(
            apvts, "uimotion", motionToggle);
    else
        motionToggle.setToggleState(true, juce::dontSendNotification);

    setResizable(true, false);
    if (auto* c = getConstrainer())
    {
        c->setFixedAspectRatio(1000.0 / 712.0);
        setResizeLimits(750, 534, 2000, 1424);
    }
    setSize(1000, 712);
    startTimerHz(30);
}

InfiniteRoomEditor::~InfiniteRoomEditor()
{
    stopTimer();
    setLookAndFeel(nullptr);
}

//==============================================================================
void InfiniteRoomEditor::applyOrMorph(int index)
{
    if (morphButton.getToggleState())
        processor.getPresets().morphTo(index);
    else
        processor.getPresets().apply(index);
}

void InfiniteRoomEditor::gotoPreset(int index)
{
    currentPreset = ((index % kNumPresets) + kNumPresets) % kNumPresets;
    presetCombo.setSelectedId(currentPreset + 1, juce::dontSendNotification);
    applyOrMorph(currentPreset);
}

//==============================================================================
InfiniteRoomEditor::EngineState InfiniteRoomEditor::engineState() const
{
    EngineState s;
    if (processor.isNeuralRoomPlaying())
    {
        s.dot  = theme::ok;
        s.text = juce::String::fromUTF8("Neural \xC2\xB7 ") + processor.getRooms().getProviderName()
               + juce::String::fromUTF8(" \xC2\xB7 ") + juce::String(juce::roundToInt(processor.getRooms().getLastRunMs())) + " ms";
    }
    else if (processor.getRooms().isModelLoading())
    {
        s.dot  = theme::error;
        s.text = juce::String::fromUTF8("Loading model\xE2\x80\xA6");
    }
    else if (! processor.getRooms().isModelLoaded())
    {
        s.dot  = theme::error;
        const auto st = processor.getRooms().getStatus();
        s.text = st.isNotEmpty() ? st : juce::String("Fallback reverb");
    }
    else
    {
        s.dot  = theme::fog;
        s.text = juce::String::fromUTF8("Generating first room\xE2\x80\xA6");
    }
    return s;
}

//==============================================================================
void InfiniteRoomEditor::paint(juce::Graphics& g)
{
    // Behind the scaled content: the darkest ground, so any sub-pixel seam reads as night.
    g.fillAll(theme::night0);
}

void InfiniteRoomEditor::paintContent(juce::Graphics& g)
{
    //── Ground ────────────────────────────────────────────────────────────────
    g.fillAll(theme::night1);
    theme::paintGrain(g, { 0, 0, 1000, 712 });

    //── Wordmark (type on the ground, not a panel) ──────────────────────────────
    g.setColour(theme::bone);
    g.setFont(theme::displayFont(18.0f));
    const juce::String title = "Infinite Room";
    g.drawText(title, 16, 0, 220, 48, juce::Justification::centredLeft, false);

    const int titleW = 132;   // approximate width of the wordmark at 18 px
    g.setColour(theme::fog);
    g.setFont(theme::textFont(11.0f));
    g.drawText("v2.1", 16 + titleW + 8, 0, 60, 48, juce::Justification::centredLeft, false);

    //── Engine pill ─────────────────────────────────────────────────────────────
    {
        const auto& es  = pillState;   // cached by the timer; the header repaints only when it changes
        const auto& txt = pillText;

        const auto pf = theme::textFont(11.0f);
        juce::GlyphArrangement ga;
        ga.addLineOfText(pf, txt, 0.0f, 0.0f);
        const float textW = ga.getBoundingBox(0, -1, true).getWidth();

        const int padL = 10, dotD = 6, dotGap = 8, padR = 12;
        const int pillW = padL + dotD + dotGap + juce::roundToInt(textW) + padR;
        const int pillH = 24;
        const int pillX = 984 - pillW;
        const int pillY = (48 - pillH) / 2;
        const juce::Rectangle<float> pill((float) pillX, (float) pillY, (float) pillW, (float) pillH);

        theme::drawGlass(g, pill, theme::Glass::Raised, theme::chipRadius);

        // The status dot breathes when live (alpha handled in the timer).
        const juce::Point<float> dotC((float) (pillX + padL) + dotD * 0.5f,
                                      (float) pillY + pillH * 0.5f);
        if (es.dot == theme::ok)
            theme::drawGlow(g, dotC, 6.0f, es.dot, 0.5f * pillDotAlpha);
        g.setColour(es.dot.withMultipliedAlpha(pillDotAlpha));
        g.fillEllipse(dotC.x - dotD * 0.5f, dotC.y - dotD * 0.5f, (float) dotD, (float) dotD);

        g.setColour(theme::bone);
        g.setFont(pf);
        g.drawText(txt, pillX + padL + dotD + dotGap, pillY,
                   pillW - padL - dotD - dotGap - padR, pillH,
                   juce::Justification::centredLeft, false);
    }

    //── Knob-group panels ─────────────────────────────────────────────────────────
    struct GroupSpec { juce::Rectangle<int> rect; const char* label; };
    const GroupSpec groups[] = {
        { { 16,  572, 256, 100 }, "ROOM" },
        { { 288, 572, 308, 100 }, "OUTPUT" },
        { { 612, 572, 372, 100 }, "TEXTURE" },
    };
    for (const auto& grp : groups)
    {
        theme::drawGlass(g, grp.rect.toFloat(), theme::Glass::Card);
        theme::drawSectionLabel(g, { grp.rect.getX() + 14, grp.rect.getY() + 8,
                                     grp.rect.getWidth() - 24, 14 }, grp.label);
    }
}

//==============================================================================
void InfiniteRoomEditor::layoutGroup(juce::Rectangle<int> panel,
                                     const juce::Array<juce::Component*>& slots)
{
    const int pitch      = 52;
    const int contentTop = panel.getY() + 26;                 // below label + rule
    const int availH     = panel.getBottom() - contentTop;
    const int knobY      = contentTop + (availH - Knob::kHeight) / 2;
    const int rowW       = slots.size() * pitch;
    const int startX     = panel.getX() + (panel.getWidth() - rowW) / 2;

    for (int i = 0; i < slots.size(); ++i)
    {
        auto* c = slots[i];
        const int slotX = startX + i * pitch;
        if (auto* k = dynamic_cast<Knob*>(c))
        {
            k->setBounds(slotX + (pitch - Knob::kWidth) / 2, knobY, Knob::kWidth, Knob::kHeight);
        }
        else
        {
            // Reverse toggle: 40 × 22, vertically centred in the slot.
            c->setBounds(slotX + (pitch - 40) / 2, knobY + (Knob::kHeight - 22) / 2, 40, 22);
        }
    }
}

void InfiniteRoomEditor::resized()
{
    // Scale the fixed 1000 × 712 content to the current window (fixed aspect ratio).
    content.setBounds(0, 0, 1000, 712);
    content.setTransform(juce::AffineTransform::scale((float) getWidth() / 1000.0f));

    //── Header components ─────────────────────────────────────────────────────────
    const int hy = 10;
    int hx = (1000 - (28 + 8 + 200 + 8 + 28 + 8 + 64)) / 2;
    prevButton.setBounds  (hx, hy, 28, 28); hx += 28 + 8;
    presetCombo.setBounds (hx, hy, 200, 28); hx += 200 + 8;
    nextButton.setBounds  (hx, hy, 28, 28); hx += 28 + 8;
    morphButton.setBounds (hx, hy, 64, 28);

    //── Main views ────────────────────────────────────────────────────────────────
    roomStage.setBounds(532, 60, 452, 244);
    decayView.setBounds(532, 316, 452, 244);
    morphPad.setBounds(16, 60, 500, 500);

    //── Knob groups ─────────────────────────────────────────────────────────────
    juce::Array<juce::Component*> room, output, texture;
    for (auto* k : roomKnobs)    room.add(k);
    for (auto* k : outputKnobs)  output.add(k);
    for (auto* k : textureKnobs) texture.add(k);
    texture.add(&reverseButton);

    layoutGroup({ 16,  572, 256, 100 }, room);
    layoutGroup({ 288, 572, 308, 100 }, output);
    layoutGroup({ 612, 572, 372, 100 }, texture);

    //── Footer ──────────────────────────────────────────────────────────────────
    const int chipW = 72, chipH = 22;
    const int chipX = 1000 - 16 - chipW;
    const int chipY = 680 + (32 - chipH) / 2;
    motionToggle.setBounds(chipX, chipY, chipW, chipH);

    if (filePlayerBar)
        filePlayerBar->setBounds(0, 680, chipX - 12, 32);
    else
        statusLabel.setBounds(16, 680, chipX - 12 - 16, 32);
}

//==============================================================================
bool InfiniteRoomEditor::motionEnabled() const
{
    if (auto* v = processor.getParameters().getRawParameterValue("uimotion"))
        return v->load() > 0.5f;
    return true;   // null pointer → motion enabled
}

void InfiniteRoomEditor::timerCallback()
{
    const bool motion = motionEnabled();

    morphPad.setBusy(processor.getRooms().isGenerating());
    roomStage.setReducedMotion(! motion);

    if (const int generation = processor.getRooms().getGeneration(); generation != shownGeneration)
    {
        shownGeneration = generation;
        decayView.setRoom(processor.getRooms().getInfo());
    }

    // Keep the selector in sync if the preset changed elsewhere (XY pad, host automation).
    const int appliedPreset = processor.getPresets().getCurrent();
    if (appliedPreset != currentPreset)
    {
        currentPreset = appliedPreset;
        presetCombo.setSelectedId(currentPreset + 1, juce::dontSendNotification);
    }

    if (++tickCounter % 8 == 0)
    {
        cpuPercent = juce::roundToInt(processor.getCpuLoadPercent());
        if (filePlayerBar)
            filePlayerBar->refresh();
    }

    // Engine pill: rebuild the text once per tick; repaint the header when it changed.
    auto es = engineState();
    const juce::String txt = es.text + juce::String::fromUTF8(" \xC2\xB7 CPU ") + juce::String(cpuPercent) + " %";
    bool headerDirty = false;
    if (txt != pillText || es.dot != pillState.dot)
    {
        pillState = std::move(es);
        pillText  = txt;
        if (! filePlayerBar)
            statusLabel.setText(pillState.text, juce::dontSendNotification);
        headerDirty = true;
    }

    // Breathing status dot (alpha 0.6–1.0, 2 s sine) when live, unless reduced motion.
    const bool live = (pillState.dot == theme::ok);
    if (live && motion)
    {
        breathPhase += juce::MathConstants<float>::twoPi / (2.0f * 30.0f);   // 2 s at 30 Hz
        if (breathPhase > juce::MathConstants<float>::twoPi) breathPhase -= juce::MathConstants<float>::twoPi;
        pillDotAlpha = 0.8f + 0.2f * std::sin(breathPhase);
        headerDirty = true;
    }
    else if (pillDotAlpha != 1.0f)
    {
        pillDotAlpha = 1.0f;
        headerDirty = true;
    }

    if (headerDirty)
        content.repaint(0, 0, 1000, 48);
}
