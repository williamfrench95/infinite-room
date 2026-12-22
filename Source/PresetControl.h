#pragma once

#include <JuceHeader.h>
#include <array>

/** Applies presets and blends between them by moving the room parameters. Message thread only. */
class PresetControl : private juce::Timer
{
public:
    explicit PresetControl(juce::AudioProcessorValueTreeState& s) : state(s) {}

    /** The preset last chosen. */
    int  getCurrent() const;
    /** Jumps to a preset: room, mix, width and pre-delay. */
    void apply(int index);
    /** Glides the room to a preset over two seconds. Mix, width and pre-delay stay. */
    void morphTo(int index);
    /** Sets the room to a bilinear blend of four presets, for the morph pad. x and y are 0 to 1. */
    void blend(int topLeft, int topRight, int bottomLeft, int bottomRight, float x, float y);

private:
    using RoomValues = std::array<float, 7>;   // in the order of kRoomParameters

    static RoomValues roomOf(int preset);
    RoomValues currentRoom() const;
    void setRoom(const RoomValues&);
    void setCurrent(int index);
    void set(const char* id, float value);
    void timerCallback() override;

    juce::AudioProcessorValueTreeState& state;
    RoomValues from {}, to {};
    double     startMs {0.0};
};
