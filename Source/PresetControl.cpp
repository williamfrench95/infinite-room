#include "PresetControl.h"
#include "Parameters.h"
#include "Presets.h"

namespace
{
    constexpr const char* kRoomParameters[] = { param::decay, param::damping, param::size,
                                                param::srcX, param::srcY, param::micX, param::micY };
    constexpr double kMorphMs = 2000.0;

    bool isPreset(int index) { return index >= 0 && index < kNumPresets; }
}

PresetControl::RoomValues PresetControl::roomOf(int preset)
{
    const auto& p = kFactoryPresets[preset];
    return { p.decayTime, p.damping, p.size, p.srcX, p.srcY, p.micX, p.micY };
}

PresetControl::RoomValues PresetControl::currentRoom() const
{
    RoomValues v {};
    for (size_t i = 0; i < v.size(); ++i) v[i] = state.getRawParameterValue(kRoomParameters[i])->load();
    return v;
}

void PresetControl::set(const char* id, float value)
{
    auto* p = state.getParameter(id);
    p->setValueNotifyingHost(p->convertTo0to1(value));
}

void PresetControl::setRoom(const RoomValues& v)
{
    for (size_t i = 0; i < v.size(); ++i) set(kRoomParameters[i], v[i]);
}

void PresetControl::setCurrent(int index) { set(param::preset, (float) index); }

int PresetControl::getCurrent() const
{
    return juce::jlimit(0, kNumPresets - 1, juce::roundToInt(state.getRawParameterValue(param::preset)->load()));
}

void PresetControl::apply(int index)
{
    if (! isPreset(index)) return;
    stopTimer();
    setRoom(roomOf(index));
    setCurrent(index);
    const auto& p = kFactoryPresets[index];
    set(param::mix,      p.mix);
    set(param::preDelay, p.predelay);
    set(param::width,    p.width);
}

void PresetControl::morphTo(int index)
{
    if (! isPreset(index)) return;
    setCurrent(index);
    from    = currentRoom();
    to      = roomOf(index);
    startMs = juce::Time::getMillisecondCounterHiRes();
    startTimerHz(25);
}

void PresetControl::timerCallback()
{
    const double t = (juce::Time::getMillisecondCounterHiRes() - startMs) / kMorphMs;
    if (t >= 1.0)
    {
        stopTimer();
        setRoom(to);
        return;
    }
    const auto a = static_cast<float>(t * t * (3.0 - 2.0 * t));   // smoothstep
    RoomValues v {};
    for (size_t i = 0; i < v.size(); ++i) v[i] = from[i] + a * (to[i] - from[i]);
    setRoom(v);
}

void PresetControl::blend(int topLeft, int topRight, int bottomLeft, int bottomRight, float x, float y)
{
    if (! (isPreset(topLeft) && isPreset(topRight) && isPreset(bottomLeft) && isPreset(bottomRight))) return;
    stopTimer();
    const auto tl = roomOf(topLeft), tr = roomOf(topRight), bl = roomOf(bottomLeft), br = roomOf(bottomRight);
    RoomValues v {};
    for (size_t i = 0; i < v.size(); ++i)
    {
        const float top    = tl[i] + x * (tr[i] - tl[i]);
        const float bottom = bl[i] + x * (br[i] - bl[i]);
        v[i] = top + y * (bottom - top);
    }
    setRoom(v);
}
