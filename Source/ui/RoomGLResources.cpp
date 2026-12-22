#include "RoomGLResources.h"

#include <cmath>
#include <vector>

using namespace juce::gl;

namespace
{
    //── Shaders (#version 150 core) ───────────────────────────────────────────
    const char* basicV =
        "#version 150\n"
        "in vec3 aPos; uniform mat4 uMvp; uniform mat4 uModel; out vec3 vWorld;\n"
        "void main(){ vec4 wp = uModel * vec4(aPos,1.0); vWorld = wp.xyz;\n"
        "             gl_Position = uMvp * wp; }\n";
    const char* basicF =
        "#version 150\n"
        "in vec3 vWorld; uniform vec4 uColour;\n"
        "uniform vec3 uRoomMin, uRoomMax; uniform int uClip; out vec4 fragColour;\n"
        "void main(){\n"
        "  if (uClip == 1 && (any(lessThan(vWorld, uRoomMin))\n"
        "                  || any(greaterThan(vWorld, uRoomMax)))) discard;\n"
        "  fragColour = uColour; }\n";

    const char* faceV =
        "#version 150\n"
        "in vec2 aFace; uniform mat4 uMvp; uniform vec3 uOrigin, uEdgeU, uEdgeV;\n"
        "out vec3 vWorld;\n"
        "void main(){ vec3 p = uOrigin + aFace.x*uEdgeU + aFace.y*uEdgeV;\n"
        "             vWorld = p;\n"
        "             gl_Position = uMvp * vec4(p,1.0); }\n";

    const char* radialV =
        "#version 150\n"
        "in vec2 aCorner; uniform mat4 uMvp;\n"
        "uniform vec3 uOrigin, uEdgeU, uEdgeV; out vec2 vUv;\n"
        "void main(){ vUv = aCorner;\n"
        "             vec3 p = uOrigin + aCorner.x*uEdgeU + aCorner.y*uEdgeV;\n"
        "             gl_Position = uMvp * vec4(p,1.0); }\n";
    const char* radialF =
        "#version 150\n"
        "in vec2 vUv; uniform vec4 uColour; out vec4 fragColour;\n"
        "void main(){ float d = length(vUv); float a = smoothstep(1.0,0.0,d);\n"
        "             fragColour = vec4(uColour.rgb, uColour.a*a); }\n";

    const char* dashV =
        "#version 150\n"
        "in vec3 aPos; uniform mat4 uMvp; uniform mat4 uModel; out float vT;\n"
        "void main(){ vT = aPos.x; gl_Position = uMvp * uModel * vec4(aPos,1.0); }\n";
    const char* dashF =
        "#version 150\n"
        "in float vT; uniform vec4 uColour; uniform float uDashCount; out vec4 fragColour;\n"
        "void main(){ if (fract(vT*uDashCount) > 0.5) discard; fragColour = uColour; }\n";

    const char* hazeV =
        "#version 150\n"
        "in vec3 aUnit; in float aPhase;\n"
        "uniform mat4 uMvp; uniform vec3 uDims; uniform float uTime; uniform float uDrift;\n"
        "uniform vec4 uBands; uniform float uGain; out float vBright;\n"
        "void main(){\n"
        "  vec3 d = vec3(sin(uTime*uDrift + aPhase),\n"
        "                sin(uTime*uDrift*0.7 + aPhase*1.7),\n"
        "                cos(uTime*uDrift*0.9 + aPhase)) * 0.18;\n"
        "  vec3 p = aUnit*uDims + d;\n"
        "  float y = aUnit.y;\n"
        "  float lvl = uBands.x*(1.0-y)\n"
        "            + uBands.y*max(0.0, 1.0-abs(y-0.34)*2.2)\n"
        "            + uBands.z*max(0.0, 1.0-abs(y-0.66)*2.2)\n"
        "            + uBands.w*y;\n"
        "  vBright = max(0.02, lvl*uGain);\n"
        "  gl_PointSize = clamp(2.0 + vBright*3.0, 2.0, 4.0);\n"
        "  gl_Position = uMvp * vec4(p,1.0);\n"
        "}\n";
    const char* hazeF =
        "#version 150\n"
        "in float vBright; uniform vec3 uHazeCol; out vec4 fragColour;\n"
        "void main(){ vec2 c = gl_PointCoord - 0.5; float d = length(c);\n"
        "             float a = smoothstep(0.5,0.0,d) * vBright;\n"
        "             fragColour = vec4(uHazeCol, a); }\n";

    void uploadStatic(unsigned int& vbo, const void* data, size_t bytes)
    {
        glGenBuffers(1, &vbo);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr) bytes, data, GL_STATIC_DRAW);
    }

    // Compiles and links, then looks up every location; leaves `shader` null on failure.
    void build(RoomGLResources::Program& pr, juce::OpenGLContext& ctx, const char* vs, const char* fs)
    {
        auto prog = std::make_unique<juce::OpenGLShaderProgram>(ctx);
        if (! prog->addVertexShader(vs) || ! prog->addFragmentShader(fs) || ! prog->link())
        {
            DBG("RoomStage shader error: " << prog->getLastError());
            pr.shader = nullptr;
            return;
        }
        pr.shader = std::move(prog);
        const GLuint id = pr.shader->getProgramID();
        pr.uMvp    = glGetUniformLocation(id, "uMvp");
        pr.uModel  = glGetUniformLocation(id, "uModel");
        pr.uColour = glGetUniformLocation(id, "uColour");
        pr.uOrigin = glGetUniformLocation(id, "uOrigin");
        pr.uEdgeU  = glGetUniformLocation(id, "uEdgeU");
        pr.uEdgeV  = glGetUniformLocation(id, "uEdgeV");
        pr.uDims   = glGetUniformLocation(id, "uDims");
        pr.uTime   = glGetUniformLocation(id, "uTime");
        pr.uDrift  = glGetUniformLocation(id, "uDrift");
        pr.uBands  = glGetUniformLocation(id, "uBands");
        pr.uGain   = glGetUniformLocation(id, "uGain");
        pr.uHazeCol= glGetUniformLocation(id, "uHazeCol");
        pr.uDashCount = glGetUniformLocation(id, "uDashCount");
        pr.uRoomMin= glGetUniformLocation(id, "uRoomMin");
        pr.uRoomMax= glGetUniformLocation(id, "uRoomMax");
        pr.uClip   = glGetUniformLocation(id, "uClip");
        pr.aPos    = glGetAttribLocation(id, "aPos");
        pr.aFace   = glGetAttribLocation(id, "aFace");
        pr.aCorner = glGetAttribLocation(id, "aCorner");
        pr.aUnit   = glGetAttribLocation(id, "aUnit");
        pr.aPhase  = glGetAttribLocation(id, "aPhase");
    }
}

void RoomGLResources::create(juce::OpenGLContext& ctx)
{
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    createBuffers();
    createPrograms(ctx);
}

void RoomGLResources::createBuffers()
{
    // Unit circle (XY plane) as a line loop.
    std::vector<float> circle;
    circle.reserve(kCircleSegs*3);
    for (int i=0;i<kCircleSegs;++i)
    {
        const float a = juce::MathConstants<float>::twoPi * (float)i/(float)kCircleSegs;
        circle.push_back(std::cos(a)); circle.push_back(std::sin(a)); circle.push_back(0.0f);
    }
    uploadStatic(circleVBO, circle.data(), circle.size()*sizeof(float));

    const float seg[6]   = { 0,0,0, 1,0,0 };
    const float face[12] = { 0,0, 1,0, 1,1,  0,0, 1,1, 0,1 };   // two triangles
    const float quad[8]  = { -1,-1, 1,-1, -1,1, 1,1 };          // triangle strip
    uploadStatic(segVBO,  seg,  sizeof(seg));
    uploadStatic(faceVBO, face, sizeof(face));
    uploadStatic(quadVBO, quad, sizeof(quad));

    // Haze: static random positions in the unit room + a phase.
    std::vector<float> h;
    h.reserve(kHazeCount*4);
    juce::Random rng(0x51A6E);
    for (int i=0;i<kHazeCount;++i)
    {
        h.push_back(rng.nextFloat());
        h.push_back(rng.nextFloat());
        h.push_back(rng.nextFloat());
        h.push_back(rng.nextFloat() * juce::MathConstants<float>::twoPi);
    }
    uploadStatic(hazeVBO, h.data(), h.size()*sizeof(float));
}

void RoomGLResources::createPrograms(juce::OpenGLContext& ctx)
{
    build(basic,  ctx, basicV,  basicF);
    build(face,   ctx, faceV,   basicF);
    build(radial, ctx, radialV, radialF);
    build(dash,   ctx, dashV,   dashF);
    build(haze,   ctx, hazeV,   hazeF);
}

void RoomGLResources::release()
{
    auto del = [](unsigned int& b){ if (b) { glDeleteBuffers(1, &b); b = 0; } };
    del(circleVBO); del(segVBO); del(faceVBO); del(quadVBO); del(hazeVBO);
    if (vao) { glDeleteVertexArrays(1, &vao); vao = 0; }
    basic.shader.reset(); face.shader.reset(); radial.shader.reset();
    dash.shader.reset(); haze.shader.reset();
}
