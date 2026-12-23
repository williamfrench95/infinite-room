#include "RoomGLRenderer.h"
#include "Theme.h"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <utility>

using namespace juce::gl;
using namespace roommath;

namespace
{
    const V3 kTowardLight = norm({ -0.6f, 0.8f, -0.35f });   // the upper-left light
}

void RoomGLRenderer::render(const RoomMotion::Frame& f, int pixelW, int pixelH,
                            double nowMs, bool reducedMotion)
{
    beginFrame(pixelW, pixelH);

    drawFloorGrid(f);
    drawWalls(f);
    drawEdges(f);
    drawWavefronts(f);
    drawHaze(f, nowMs, reducedMotion);
    drawStems(f);
    drawDistanceLine(f);

    const V3 fwd   = norm(f.centre - f.eye);
    const V3 right = norm(cross(fwd, { 0,1,0 }));
    const Billboard bb { right, cross(right, fwd) };
    drawGlows(f, bb);
    drawMarkerRings(f, bb);

    endFrame();
}

//==============================================================================
void RoomGLRenderer::beginFrame(int pixelW, int pixelH)
{
    glBindVertexArray(gl.vao);   // JUCE's component painting binds its own VAO between frames
    glViewport(0, 0, pixelW, pixelH);

    // Clear to the composited glass-card colour so paint() only adds the overlays.
    const juce::Colour bgCol = theme::panel;
    glClearColor(bgCol.getFloatRed(), bgCol.getFloatGreen(), bgCol.getFloatBlue(), 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_BLEND);
}

void RoomGLRenderer::endFrame()
{
    glDisableVertexAttribArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glUseProgram(0);
    // Leave a neutral state for JUCE's 2D overlay pass.
    glDisable(GL_PROGRAM_POINT_SIZE);
    glDisable(GL_BLEND);
    glDepthMask(GL_TRUE);
    glDisable(GL_DEPTH_TEST);
}

//==============================================================================
void RoomGLRenderer::useBasic(const RoomMotion::Frame& f)
{
    glUseProgram(gl.basic.shader->getProgramID());
    glUniformMatrix4fv(gl.basic.uMvp, 1, GL_FALSE, f.viewProj.m);
    glUniform3f(gl.basic.uRoomMin, -0.02f*f.w, -0.02f*f.h, -0.02f*f.l);
    glUniform3f(gl.basic.uRoomMax, f.w*1.02f, f.h*1.02f, f.l*1.02f);
    glUniform1i(gl.basic.uClip, 0);
}

void RoomGLRenderer::bindPositions(unsigned int vbo)
{
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glVertexAttribPointer((GLuint)gl.basic.aPos, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
    glEnableVertexAttribArray((GLuint)gl.basic.aPos);
}

void RoomGLRenderer::setModel(const Mat4& mm)
{
    glUniformMatrix4fv(gl.basic.uModel, 1, GL_FALSE, mm.m);
}

void RoomGLRenderer::setColour(juce::Colour c, float a)
{
    glUniform4f(gl.basic.uColour, c.getFloatRed(), c.getFloatGreen(), c.getFloatBlue(), a);
}

//==============================================================================
// Ash grid lines; the fade is faked by a low alpha.
void RoomGLRenderer::drawFloorGrid(const RoomMotion::Frame& f)
{
    glDisable(GL_DEPTH_TEST);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    useBasic(f);
    bindPositions(gl.segVBO);

    const float step = (f.w > 8.0f) ? 2.0f : 1.0f;
    setColour(theme::ash, 0.22f);
    for (float x = step; x < f.w - 1e-3f; x += step)
    {
        setModel(segModel({x,0.0f,0.0f}, {x,0.0f,f.l}));
        glDrawArrays(GL_LINES, 0, 2);
    }
    for (float z = step; z < f.l - 1e-3f; z += step)
    {
        setModel(segModel({0.0f,0.0f,z}, {f.w,0.0f,z}));
        glDrawArrays(GL_LINES, 0, 2);
    }
}

// 4% bone glass, depth-sorted back-to-front.
void RoomGLRenderer::drawWalls(const RoomMotion::Frame& f)
{
    if (gl.face.shader == nullptr) return;

    const float W = f.w, H = f.h, L = f.l;
    struct Wall { V3 o, eu, ev, n; float d {}; };
    Wall walls[6] = {
        { {0,0,0}, {W,0,0}, {0,H,0}, {0,0,-1} },   // front  (z=0)
        { {0,0,L}, {W,0,0}, {0,H,0}, {0,0, 1} },   // back   (z=L)
        { {0,0,0}, {0,0,L}, {0,H,0}, {-1,0,0} },   // left   (x=0)
        { {W,0,0}, {0,0,L}, {0,H,0}, { 1,0,0} },   // right  (x=W)
        { {0,0,0}, {W,0,0}, {0,0,L}, {0,-1,0} },   // floor  (y=0)
        { {0,H,0}, {W,0,0}, {0,0,L}, {0, 1,0} },   // ceil   (y=H)
    };
    int order[6] = {0,1,2,3,4,5};
    for (auto& w : walls)
    {
        const V3 cen = w.o + w.eu*0.5f + w.ev*0.5f;
        w.d = dot(cen - f.eye, cen - f.eye);
    }
    std::sort(std::begin(order), std::end(order),
              [&](int a, int b){ return walls[a].d > walls[b].d; });

    glUseProgram(gl.face.shader->getProgramID());
    glUniformMatrix4fv(gl.face.uMvp, 1, GL_FALSE, f.viewProj.m);
    glBindBuffer(GL_ARRAY_BUFFER, gl.faceVBO);
    glVertexAttribPointer((GLuint)gl.face.aFace, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    glEnableVertexAttribArray((GLuint)gl.face.aFace);
    glDepthMask(GL_FALSE);
    for (int oi=0; oi<6; ++oi)
    {
        const Wall& w = walls[order[oi]];
        const float lit = 0.5f + 0.5f * juce::jmax(0.0f, dot(w.n, kTowardLight));
        glUniform3f(gl.face.uOrigin, w.o.x, w.o.y, w.o.z);
        glUniform3f(gl.face.uEdgeU,  w.eu.x, w.eu.y, w.eu.z);
        glUniform3f(gl.face.uEdgeV,  w.ev.x, w.ev.y, w.ev.z);
        const juce::Colour c = theme::bone;
        glUniform4f(gl.face.uColour, c.getFloatRed(), c.getFloatGreen(),
                    c.getFloatBlue(), 0.04f * lit);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    glDepthMask(GL_TRUE);
}

// The 12 box edges, each lit by how much its outward normal faces the light.
void RoomGLRenderer::drawEdges(const RoomMotion::Frame& f)
{
    useBasic(f);
    bindPositions(gl.segVBO);

    const float W = f.w, H = f.h, L = f.l;
    const V3 c000{0,0,0}, c100{W,0,0}, c010{0,H,0}, c110{W,H,0},
             c001{0,0,L}, c101{W,0,L}, c011{0,H,L}, c111{W,H,L};
    struct Edge { V3 a,b,n; };
    const Edge edges[12] = {
        {c000,c100,{0,-1,-1}}, {c001,c101,{0,-1,1}}, {c010,c110,{0,1,-1}}, {c011,c111,{0,1,1}},
        {c000,c001,{-1,-1,0}}, {c100,c101,{1,-1,0}}, {c010,c011,{-1,1,0}}, {c110,c111,{1,1,0}},
        {c000,c010,{-1,0,-1}}, {c100,c110,{1,0,-1}}, {c001,c011,{-1,0,1}}, {c101,c111,{1,0,1}},
    };
    for (const auto& e : edges)
    {
        const float lit = juce::jlimit(0.18f, 0.9f,
                             0.35f + 0.55f * juce::jmax(0.0f, dot(norm(e.n), kTowardLight)));
        setColour(theme::bone, lit);
        setModel(segModel(e.a, e.b));
        glDrawArrays(GL_LINES, 0, 2);
    }
}

// Each recent dry transient: an amber direct sphere (three great circles) and a bone
// sphere around each of the six image sources once the wavefront has reached that wall.
void RoomGLRenderer::drawWavefronts(const RoomMotion::Frame& f)
{
    constexpr int kSegs = RoomGLResources::kCircleSegs;

    glBlendFunc(GL_SRC_ALPHA, GL_ONE);   // additive
    useBasic(f);
    glUniform1i(gl.basic.uClip, 1);   // clip wavefront spheres to the room interior (2% margin)
    bindPositions(gl.circleVBO);

    const double streamT = processor.getStreamTimeSeconds();
    const auto& mtr = processor.getVisualMeters();
    const V3 src = f.source;
    // Wall planes for mirroring as (axis 0=x 1=y 2=z, coordinate): x=0, x=W, z=0, z=L, y=0, y=H.
    const std::pair<int, float> planes[6] = { {0, 0.0f}, {0, f.w}, {2, 0.0f}, {2, f.l}, {1, 0.0f}, {1, f.h} };

    for (int i=0; i<InfiniteRoomProcessor::VisualMeters::kRingSize; ++i)
    {
        const double t = mtr.transientTime[i].load();
        const float  lv = mtr.transientLevel[i].load();
        if (t <= 0.0 || lv <= 0.0f) continue;
        const float age = (float)(streamT - t);
        if (age < 0.0f || age > 1.0f) continue;
        const float alpha = lv * std::exp(-age / 0.12f);
        if (alpha < 0.01f) continue;
        const float radius = age * 343.0f;
        if (radius < 0.02f) continue;
        const Mat4 sphereScale = scaleMat({radius,radius,radius});

        setColour(theme::amber, alpha);
        const Mat4 tc = translate(src);
        setModel(mul(tc, sphereScale));
        glDrawArrays(GL_LINE_LOOP, 0, kSegs);
        setModel(mul(tc, mul(rotX(juce::MathConstants<float>::halfPi), sphereScale)));
        glDrawArrays(GL_LINE_LOOP, 0, kSegs);
        setModel(mul(tc, mul(rotY(juce::MathConstants<float>::halfPi), sphereScale)));
        glDrawArrays(GL_LINE_LOOP, 0, kSegs);

        for (const auto& [axis, coord] : planes)
        {
            V3 img = src;
            float dist = 0.0f;
            if (axis==0){ img.x = 2.0f*coord - src.x; dist = std::abs(src.x - coord); }
            else if (axis==1){ img.y = 2.0f*coord - src.y; dist = std::abs(src.y - coord); }
            else { img.z = 2.0f*coord - src.z; dist = std::abs(src.z - coord); }
            if (radius <= dist) continue;   // wavefront hasn't reached the wall yet
            setColour(theme::bone, alpha * 0.5f);
            setModel(mul(translate(img), sphereScale));
            glDrawArrays(GL_LINE_LOOP, 0, kSegs);
        }
    }
    glUniform1i(gl.basic.uClip, 0);
}

// 4000 additive point sprites whose brightness follows the wet signal's four bands.
void RoomGLRenderer::drawHaze(const RoomMotion::Frame& f, double nowMs, bool reducedMotion)
{
    if (gl.haze.shader == nullptr) return;

    const auto& mtr = processor.getVisualMeters();
    const float wetRms = mtr.wetRms.load();
    const float b0 = mtr.wetBand[0].load(), b1 = mtr.wetBand[1].load(),
                b2 = mtr.wetBand[2].load(), b3 = mtr.wetBand[3].load();
    const float damping = juce::jlimit(0.0f, 1.0f,
                            processor.getCurrentRoom().absorption);

    glUseProgram(gl.haze.shader->getProgramID());
    glUniformMatrix4fv(gl.haze.uMvp, 1, GL_FALSE, f.viewProj.m);
    glUniform3f(gl.haze.uDims, f.w, f.h, f.l);
    glUniform1f(gl.haze.uTime, (float)(nowMs * 0.001));
    glUniform1f(gl.haze.uDrift, reducedMotion ? 0.0f : (0.15f + wetRms*4.0f));
    glUniform4f(gl.haze.uBands, b0, b1, b2, b3);
    glUniform1f(gl.haze.uGain, 8.0f);
    const juce::Colour hc = theme::amber.interpolatedWith(theme::bone, juce::jlimit(0.0f,1.0f,damping));
    glUniform3f(gl.haze.uHazeCol, hc.getFloatRed(), hc.getFloatGreen(), hc.getFloatBlue());

    glBindBuffer(GL_ARRAY_BUFFER, gl.hazeVBO);
    glVertexAttribPointer((GLuint)gl.haze.aUnit, 3, GL_FLOAT, GL_FALSE, 4*sizeof(float), nullptr);
    glEnableVertexAttribArray((GLuint)gl.haze.aUnit);
    glVertexAttribPointer((GLuint)gl.haze.aPhase, 1, GL_FLOAT, GL_FALSE, 4*sizeof(float),
                          (const void*)(3*sizeof(float)));
    glEnableVertexAttribArray((GLuint)gl.haze.aPhase);
    glEnable(GL_PROGRAM_POINT_SIZE);
    glDrawArrays(GL_POINTS, 0, RoomGLResources::kHazeCount);
}

// Vertical stems from the floor up to each marker (source amber, listener fog).
void RoomGLRenderer::drawStems(const RoomMotion::Frame& f)
{
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    useBasic(f);
    bindPositions(gl.segVBO);
    setColour(theme::amberDeep, 0.6f);
    setModel(segModel(f.sourceFloor, f.source));
    glDrawArrays(GL_LINES, 0, 2);
    setColour(theme::fog, 0.5f);
    setModel(segModel(f.listenerFloor, f.listener));
    glDrawArrays(GL_LINES, 0, 2);
}

// Dashed source-to-listener line on the floor, about two dashes per metre.
void RoomGLRenderer::drawDistanceLine(const RoomMotion::Frame& f)
{
    if (gl.dash.shader == nullptr) return;

    const V3 s = f.sourceFloor, m = f.listenerFloor;
    const float dx = m.x - s.x, dz = m.z - s.z;
    const float dist = std::sqrt(dx*dx + dz*dz);
    glUseProgram(gl.dash.shader->getProgramID());
    glUniformMatrix4fv(gl.dash.uMvp, 1, GL_FALSE, f.viewProj.m);
    const Mat4 mm = segModel({ s.x, 0.02f, s.z }, { m.x, 0.02f, m.z });
    glUniformMatrix4fv(gl.dash.uModel, 1, GL_FALSE, mm.m);
    glUniform1f(gl.dash.uDashCount, juce::jmax(2.0f, dist * 2.0f));
    const juce::Colour c = theme::fog;
    glUniform4f(gl.dash.uColour, c.getFloatRed(), c.getFloatGreen(), c.getFloatBlue(), 0.55f);
    glBindBuffer(GL_ARRAY_BUFFER, gl.segVBO);
    glVertexAttribPointer((GLuint)gl.dash.aPos, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
    glEnableVertexAttribArray((GLuint)gl.dash.aPos);
    glDrawArrays(GL_LINES, 0, 2);
}

// Additive soft discs: floor pools under both markers, and the source's camera-facing glow.
void RoomGLRenderer::drawGlows(const RoomMotion::Frame& f, const Billboard& bb)
{
    if (gl.radial.shader == nullptr) return;

    glBlendFunc(GL_SRC_ALPHA, GL_ONE);
    glUseProgram(gl.radial.shader->getProgramID());
    glUniformMatrix4fv(gl.radial.uMvp, 1, GL_FALSE, f.viewProj.m);
    glBindBuffer(GL_ARRAY_BUFFER, gl.quadVBO);
    glVertexAttribPointer((GLuint)gl.radial.aCorner, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    glEnableVertexAttribArray((GLuint)gl.radial.aCorner);

    auto drawRadial = [&](V3 origin, V3 eu, V3 ev, juce::Colour c, float a)
    {
        glUniform3f(gl.radial.uOrigin, origin.x, origin.y, origin.z);
        glUniform3f(gl.radial.uEdgeU, eu.x, eu.y, eu.z);
        glUniform3f(gl.radial.uEdgeV, ev.x, ev.y, ev.z);
        glUniform4f(gl.radial.uColour, c.getFloatRed(), c.getFloatGreen(), c.getFloatBlue(), a);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    };

    const V3 s = f.sourceFloor, m = f.listenerFloor;
    drawRadial({s.x, 0.03f, s.z}, {1.0f,0,0}, {0,0,1.0f}, theme::amber, 0.28f);
    drawRadial({m.x, 0.03f, m.z}, {0.9f,0,0}, {0,0,0.9f}, theme::bone, 0.16f);

    drawRadial(f.source, bb.right*0.7f,  bb.up*0.7f,  theme::amberGlow, 0.5f);
    drawRadial(f.source, bb.right*0.28f, bb.up*0.28f, theme::amberGlow, 0.9f);
}

// Camera-facing rings: the listener's bone ring and the source's core.
void RoomGLRenderer::drawMarkerRings(const RoomMotion::Frame& f, const Billboard& bb)
{
    useBasic(f);
    bindPositions(gl.circleVBO);

    auto billboardRing = [&](V3 c, float r, juce::Colour col, float a)
    {
        Mat4 mm = Mat4::identity();
        mm.m[0]=bb.right.x*r; mm.m[1]=bb.right.y*r; mm.m[2]=bb.right.z*r;
        mm.m[4]=bb.up.x*r;    mm.m[5]=bb.up.y*r;    mm.m[6]=bb.up.z*r;
        mm.m[12]=c.x; mm.m[13]=c.y; mm.m[14]=c.z;
        setColour(col, a);
        setModel(mm);
        glDrawArrays(GL_LINE_LOOP, 0, RoomGLResources::kCircleSegs);
    };
    billboardRing(f.listener, 0.28f, theme::bone, 0.95f);
    billboardRing(f.source,   0.12f, theme::amberGlow, 1.0f);
}
