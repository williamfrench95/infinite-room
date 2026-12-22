#include "RoomMotion.h"

using namespace roommath;

RoomMotion::Frame RoomMotion::advance(const ir::Room& target, double nowMs, bool drift, float aspect)
{
    const float dt = initialised ? (float)((nowMs - lastMs) * 0.001) : 0.0f;
    lastMs = nowMs;
    ease(target, dt);

    // Camera drift (40 s ellipse, ±2°), frozen by the caller while dragging or in reduced motion.
    if (drift)
        phase += dt * (juce::MathConstants<float>::twoPi / 40.0f);
    const float azDeg = 35.0f + 2.0f * std::sin(phase);
    const float elDeg = 28.0f + 1.5f * std::cos(phase);

    Frame f;
    f.w = room.w; f.h = room.h; f.l = room.l;
    f.source        = { room.sx, room.sz, room.sy };
    f.listener      = { room.mx, room.mz, room.my };
    f.sourceFloor   = { room.sx, 0.0f, room.sy };
    f.listenerFloor = { room.mx, 0.0f, room.my };
    f.viewProj = buildViewProj(f.w, f.h, f.l, azDeg, elDeg, aspect, f.eye, f.centre);
    return f;
}

void RoomMotion::ease(const ir::Room& target, float dt)
{
    if (! initialised)
    {
        room.w=target.width; room.h=target.height; room.l=target.length;
        room.sx=target.srcX; room.sy=target.srcY; room.sz=target.srcZ;
        room.mx=target.micX; room.my=target.micY; room.mz=target.micZ;
        initialised = true;
    }
    spring(room.w, room.vw, target.width,  dt);
    spring(room.h, room.vh, target.height, dt);
    spring(room.l, room.vl, target.length, dt);
    spring(room.sx, room.vsx, target.srcX, dt);
    spring(room.sy, room.vsy, target.srcY, dt);
    spring(room.sz, room.vsz, target.srcZ, dt);
    spring(room.mx, room.vmx, target.micX, dt);
    spring(room.my, room.vmy, target.micY, dt);
    spring(room.mz, room.vmz, target.micZ, dt);
}
