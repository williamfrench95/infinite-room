#pragma once
#include "RoomMath.h"
#include "../model/RoomMapper.h"

/**
 * The animated part of the room stage: room size and marker positions eased towards the
 * processor's room with critically damped springs, and the slow camera drift. Each
 * renderer owns one and advances it once per frame on its own thread.
 */
class RoomMotion
{
public:
    /** Everything a renderer needs to draw one frame. */
    struct Frame
    {
        float w {}, h {}, l {};
        roommath::V3 source, listener;             // world (x, height, length)
        roommath::V3 sourceFloor, listenerFloor;   // the same points on the floor
        roommath::V3 eye, centre;
        roommath::Mat4 viewProj;
    };

    /** Steps the springs by the time since the last call (the first call snaps to the
        room), advances the camera drift if `drift` is set, and frames the camera. */
    Frame advance(const ir::Room& target, double nowMs, bool drift, float aspect);

private:
    struct RoomSpring { float w{6}, h{3}, l{8}, sx{2}, sy{2}, sz{1.7f}, mx{4}, my{5}, mz{1.5f};
                        float vw{}, vh{}, vl{}, vsx{}, vsy{}, vsz{}, vmx{}, vmy{}, vmz{}; };

    void ease(const ir::Room& target, float dt);

    RoomSpring room;
    bool       initialised { false };
    double     lastMs { 0.0 };
    float      phase  { 0.0f };
};
