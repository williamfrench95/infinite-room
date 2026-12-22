#include "RoomStage.h"
#include "Theme.h"
#include "../model/RoomMapper.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

using namespace juce::gl;

namespace
{
    const juce::String kTimes = juce::CharPointer_UTF8("\xC3\x97");   // ×

    //── Tiny column-major 4×4 matrix / vec3 helpers (used on both threads) ─────
    struct V3 { float x{}, y{}, z{}; };
    inline V3 operator-(V3 a, V3 b) { return { a.x-b.x, a.y-b.y, a.z-b.z }; }
    inline V3 operator+(V3 a, V3 b) { return { a.x+b.x, a.y+b.y, a.z+b.z }; }
    inline V3 operator*(V3 a, float s){ return { a.x*s, a.y*s, a.z*s }; }
    inline float dot(V3 a, V3 b){ return a.x*b.x + a.y*b.y + a.z*b.z; }
    inline V3 cross(V3 a, V3 b){ return { a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x }; }
    inline V3 norm(V3 a){ float m = std::sqrt(dot(a,a)); return m > 1e-9f ? a*(1.0f/m) : a; }

    struct Mat4
    {
        float m[16];   // column-major: m[col*4 + row]

        static Mat4 identity()
        {
            Mat4 r{}; for (int i=0;i<16;++i) r.m[i]=0.0f;
            r.m[0]=r.m[5]=r.m[10]=r.m[15]=1.0f; return r;
        }
        static Mat4 fromArray(const float* a){ Mat4 r{}; for(int i=0;i<16;++i) r.m[i]=a[i]; return r; }
    };

    Mat4 mul(const Mat4& a, const Mat4& b)
    {
        Mat4 r{};
        for (int c=0;c<4;++c)
            for (int row=0;row<4;++row)
            {
                float s = 0.0f;
                for (int k=0;k<4;++k) s += a.m[k*4+row] * b.m[c*4+k];
                r.m[c*4+row] = s;
            }
        return r;
    }

    Mat4 translate(V3 t)
    {
        Mat4 r = Mat4::identity();
        r.m[12]=t.x; r.m[13]=t.y; r.m[14]=t.z; return r;
    }
    Mat4 scaleMat(V3 s)
    {
        Mat4 r = Mat4::identity();
        r.m[0]=s.x; r.m[5]=s.y; r.m[10]=s.z; return r;
    }
    Mat4 rotX(float a)
    {
        Mat4 r = Mat4::identity();
        const float c=std::cos(a), s=std::sin(a);
        r.m[5]=c; r.m[6]=s; r.m[9]=-s; r.m[10]=c; return r;
    }
    Mat4 rotY(float a)
    {
        Mat4 r = Mat4::identity();
        const float c=std::cos(a), s=std::sin(a);
        r.m[0]=c; r.m[2]=-s; r.m[8]=s; r.m[10]=c; return r;
    }

    Mat4 perspective(float fovYrad, float aspect, float n, float f)
    {
        Mat4 r{}; for(int i=0;i<16;++i) r.m[i]=0.0f;
        const float t = 1.0f/std::tan(fovYrad*0.5f);
        r.m[0]  = t/std::max(0.001f,aspect);
        r.m[5]  = t;
        r.m[10] = (f+n)/(n-f);
        r.m[11] = -1.0f;
        r.m[14] = (2.0f*f*n)/(n-f);
        return r;
    }

    Mat4 lookAt(V3 eye, V3 centre, V3 up)
    {
        const V3 f = norm(centre - eye);
        const V3 s = norm(cross(f, up));
        const V3 u = cross(s, f);
        Mat4 r = Mat4::identity();
        r.m[0]=s.x; r.m[4]=s.y; r.m[8]=s.z;
        r.m[1]=u.x; r.m[5]=u.y; r.m[9]=u.z;
        r.m[2]=-f.x; r.m[6]=-f.y; r.m[10]=-f.z;
        r.m[12]=-dot(s,eye); r.m[13]=-dot(u,eye); r.m[14]=dot(f,eye);
        return r;
    }

    // Model matrix that maps the unit segment (0,0,0)->(1,0,0) onto a->b.
    Mat4 segModel(V3 a, V3 b)
    {
        Mat4 r = Mat4::identity();
        const V3 d = b - a;
        r.m[0]=d.x; r.m[1]=d.y; r.m[2]=d.z;    // column 0 = the x-axis image
        r.m[12]=a.x; r.m[13]=a.y; r.m[14]=a.z;
        return r;
    }

    // Transform a point by a column-major matrix, returns clip-space vec4.
    void xform(const Mat4& mtx, float x, float y, float z, float out[4])
    {
        const float v[4] = { x, y, z, 1.0f };
        for (int row=0; row<4; ++row)
            out[row] = mtx.m[0*4+row]*v[0] + mtx.m[1*4+row]*v[1]
                     + mtx.m[2*4+row]*v[2] + mtx.m[3*4+row]*v[3];
    }

    bool invert(const Mat4& in, Mat4& out)
    {
        const float* m = in.m;
        float inv[16];
        inv[0]  =  m[5]*m[10]*m[15]-m[5]*m[11]*m[14]-m[9]*m[6]*m[15]+m[9]*m[7]*m[14]+m[13]*m[6]*m[11]-m[13]*m[7]*m[10];
        inv[4]  = -m[4]*m[10]*m[15]+m[4]*m[11]*m[14]+m[8]*m[6]*m[15]-m[8]*m[7]*m[14]-m[12]*m[6]*m[11]+m[12]*m[7]*m[10];
        inv[8]  =  m[4]*m[9]*m[15]-m[4]*m[11]*m[13]-m[8]*m[5]*m[15]+m[8]*m[7]*m[13]+m[12]*m[5]*m[11]-m[12]*m[7]*m[9];
        inv[12] = -m[4]*m[9]*m[14]+m[4]*m[10]*m[13]+m[8]*m[5]*m[14]-m[8]*m[6]*m[13]-m[12]*m[5]*m[10]+m[12]*m[6]*m[9];
        inv[1]  = -m[1]*m[10]*m[15]+m[1]*m[11]*m[14]+m[9]*m[2]*m[15]-m[9]*m[3]*m[14]-m[13]*m[2]*m[11]+m[13]*m[3]*m[10];
        inv[5]  =  m[0]*m[10]*m[15]-m[0]*m[11]*m[14]-m[8]*m[2]*m[15]+m[8]*m[3]*m[14]+m[12]*m[2]*m[11]-m[12]*m[3]*m[10];
        inv[9]  = -m[0]*m[9]*m[15]+m[0]*m[11]*m[13]+m[8]*m[1]*m[15]-m[8]*m[3]*m[13]-m[12]*m[1]*m[11]+m[12]*m[3]*m[9];
        inv[13] =  m[0]*m[9]*m[14]-m[0]*m[10]*m[13]-m[8]*m[1]*m[14]+m[8]*m[2]*m[13]+m[12]*m[1]*m[10]-m[12]*m[2]*m[9];
        inv[2]  =  m[1]*m[6]*m[15]-m[1]*m[7]*m[14]-m[5]*m[2]*m[15]+m[5]*m[3]*m[14]+m[13]*m[2]*m[7]-m[13]*m[3]*m[6];
        inv[6]  = -m[0]*m[6]*m[15]+m[0]*m[7]*m[14]+m[4]*m[2]*m[15]-m[4]*m[3]*m[14]-m[12]*m[2]*m[7]+m[12]*m[3]*m[6];
        inv[10] =  m[0]*m[5]*m[15]-m[0]*m[7]*m[13]-m[4]*m[1]*m[15]+m[4]*m[3]*m[13]+m[12]*m[1]*m[7]-m[12]*m[3]*m[5];
        inv[14] = -m[0]*m[5]*m[14]+m[0]*m[6]*m[13]+m[4]*m[1]*m[14]-m[4]*m[2]*m[13]-m[12]*m[1]*m[6]+m[12]*m[2]*m[5];
        inv[3]  = -m[1]*m[6]*m[11]+m[1]*m[7]*m[10]+m[5]*m[2]*m[11]-m[5]*m[3]*m[10]-m[9]*m[2]*m[7]+m[9]*m[3]*m[6];
        inv[7]  =  m[0]*m[6]*m[11]-m[0]*m[7]*m[10]-m[4]*m[2]*m[11]+m[4]*m[3]*m[10]+m[8]*m[2]*m[7]-m[8]*m[3]*m[6];
        inv[11] = -m[0]*m[5]*m[11]+m[0]*m[7]*m[9]+m[4]*m[1]*m[11]-m[4]*m[3]*m[9]-m[8]*m[1]*m[7]+m[8]*m[3]*m[5];
        inv[15] =  m[0]*m[5]*m[10]-m[0]*m[6]*m[9]-m[4]*m[1]*m[10]+m[4]*m[2]*m[9]+m[8]*m[1]*m[6]-m[8]*m[2]*m[5];
        float det = m[0]*inv[0]+m[1]*inv[4]+m[2]*inv[8]+m[3]*inv[12];
        if (std::abs(det) < 1e-12f) return false;
        det = 1.0f/det;
        for (int i=0;i<16;++i) out.m[i]=inv[i]*det;
        return true;
    }

    // Critically damped spring step (stable for any dt). ω ≈ 30 s⁻¹.
    void spring(float& x, float& v, float target, float dt, float omega = 30.0f)
    {
        dt = juce::jlimit(0.0f, 0.05f, dt);
        const float od = omega*dt;
        const float ex = 1.0f/(1.0f + od + 0.48f*od*od + 0.235f*od*od*od);
        const float change = x - target;
        const float temp = (v + omega*change)*dt;
        v = (v - omega*temp)*ex;
        x = target + (change + temp)*ex;
    }

    // Camera framing the room; azimuth/elevation drift folded in by the caller.
    Mat4 buildViewProj(float w, float h, float l, float azDeg, float elDeg,
                       float aspect, V3& eyeOut, V3& centreOut)
    {
        const V3 centre { w*0.5f, h*0.38f, l*0.5f };
        const float diag = std::sqrt(w*w + l*l + h*h);
        const float fov  = juce::degreesToRadians(35.0f);
        const float radius = (diag*0.5f)/std::tan(fov*0.5f) * 1.12f;
        const float az = juce::degreesToRadians(azDeg);
        const float el = juce::degreesToRadians(elDeg);
        const V3 eye {
            centre.x + radius*std::cos(el)*std::sin(az),
            centre.y + radius*std::sin(el),
            centre.z + radius*std::cos(el)*std::cos(az)
        };
        eyeOut = eye; centreOut = centre;
        const Mat4 proj = perspective(fov, aspect, 0.1f, radius*3.0f + diag*2.0f);
        const Mat4 view = lookAt(eye, centre, { 0.0f, 1.0f, 0.0f });
        return mul(proj, view);
    }
}

//==============================================================================
RoomStage::RoomStage(InfiniteRoomProcessor& p) : processor(p)
{
    srcXParam = processor.getParameters().getParameter("src_x");
    srcYParam = processor.getParameters().getParameter("src_y");
    micXParam = processor.getParameters().getParameter("mic_x");
    micYParam = processor.getParameters().getParameter("mic_y");

    setInterceptsMouseClicks(true, true);

    context.setRenderer(this);
    context.setComponentPaintingEnabled(true);
    context.setContinuousRepainting(true);
    context.setOpenGLVersionRequired(juce::OpenGLContext::openGL3_2);
    context.attachTo(*this);

    lastProbeMs = juce::Time::getMillisecondCounterHiRes();
    startTimer(2000);   // one-shot probe: has the GL context produced a frame? (2 s: cold shader caches)
}

RoomStage::~RoomStage()
{
    context.detach();
    stopTimer();
}

//==============================================================================
void RoomStage::resized()
{
    areaW.store(juce::jmax(1, getWidth()));
    areaH.store(juce::jmax(1, getHeight()));
}

//==============================================================================
// GL thread
//==============================================================================
// Local helper to compile a program.
namespace
{
    std::unique_ptr<juce::OpenGLShaderProgram> compile(juce::OpenGLContext& ctx,
                                                       const char* vs, const char* fs)
    {
        auto prog = std::make_unique<juce::OpenGLShaderProgram>(ctx);
        if (! prog->addVertexShader(vs) || ! prog->addFragmentShader(fs) || ! prog->link())
        {
            DBG("RoomStage shader error: " << prog->getLastError());
            return nullptr;
        }
        return prog;
    }
}

void RoomStage::newOpenGLContextCreated()
{
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);

    // Unit circle (XY plane) as a line loop.
    {
        std::vector<float> pts;
        pts.reserve(kCircleSegs*3);
        for (int i=0;i<kCircleSegs;++i)
        {
            const float a = juce::MathConstants<float>::twoPi * (float)i/(float)kCircleSegs;
            pts.push_back(std::cos(a)); pts.push_back(std::sin(a)); pts.push_back(0.0f);
        }
        glGenBuffers(1, &circleVBO);
        glBindBuffer(GL_ARRAY_BUFFER, circleVBO);
        glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(pts.size()*sizeof(float)), pts.data(), GL_STATIC_DRAW);
    }
    // Unit segment.
    {
        const float seg[6] = { 0,0,0, 1,0,0 };
        glGenBuffers(1, &segVBO);
        glBindBuffer(GL_ARRAY_BUFFER, segVBO);
        glBufferData(GL_ARRAY_BUFFER, sizeof(seg), seg, GL_STATIC_DRAW);
    }
    // Unit face (two triangles, 0..1).
    {
        const float f[12] = { 0,0, 1,0, 1,1,  0,0, 1,1, 0,1 };
        glGenBuffers(1, &faceVBO);
        glBindBuffer(GL_ARRAY_BUFFER, faceVBO);
        glBufferData(GL_ARRAY_BUFFER, sizeof(f), f, GL_STATIC_DRAW);
    }
    // Billboard quad (-1..1) as a triangle strip.
    {
        const float q[8] = { -1,-1, 1,-1, -1,1, 1,1 };
        glGenBuffers(1, &quadVBO);
        glBindBuffer(GL_ARRAY_BUFFER, quadVBO);
        glBufferData(GL_ARRAY_BUFFER, sizeof(q), q, GL_STATIC_DRAW);
    }
    // Haze: static random positions in the unit room + a phase.
    {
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
        glGenBuffers(1, &hazeVBO);
        glBindBuffer(GL_ARRAY_BUFFER, hazeVBO);
        glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)(h.size()*sizeof(float)), h.data(), GL_STATIC_DRAW);
    }

    // ── Shaders (#version 150 core) ──────────────────────────────────────────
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

    auto setup = [&](Prog& pr, const char* vs, const char* fs)
    {
        pr.p = compile(context, vs, fs);
        if (pr.p == nullptr) return;
        const GLuint id = pr.p->getProgramID();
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
    };
    setup(basicProg,  basicV,  basicF);
    setup(faceProg,   faceV,   basicF);
    setup(radialProg, radialV, radialF);
    setup(dashProg,   dashV,   dashF);
    setup(hazeProg,   hazeV,   hazeF);
}

void RoomStage::openGLContextClosing()
{
    auto del = [](unsigned int& b){ if (b) { glDeleteBuffers(1, &b); b = 0; } };
    del(circleVBO); del(segVBO); del(faceVBO); del(quadVBO); del(hazeVBO);
    if (vao) { glDeleteVertexArrays(1, &vao); vao = 0; }
    basicProg.p.reset(); faceProg.p.reset(); radialProg.p.reset();
    dashProg.p.reset(); hazeProg.p.reset();
}

//==============================================================================
void RoomStage::renderOpenGL()
{
    glFrames.fetch_add(1);
    if (basicProg.p == nullptr) return;
    glBindVertexArray(vao);   // JUCE's component painting binds its own VAO between frames

    const double scale = context.getRenderingScale();
    const int cw = areaW.load(), ch = areaH.load();
    const int pw = juce::jmax(1, (int) std::round(cw * scale));
    const int ph = juce::jmax(1, (int) std::round(ch * scale));
    glViewport(0, 0, pw, ph);

    // Clear to the composited glass-card colour so paint() only adds the overlays.
    const juce::Colour bgCol = theme::panel;
    glClearColor(bgCol.getFloatRed(), bgCol.getFloatGreen(), bgCol.getFloatBlue(), 1.0f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    glEnable(GL_BLEND);

    // ── Ease the room geometry (critically damped spring on the GL clock) ─────
    const ir::Room room = processor.getCurrentRoom();
    const double now = juce::Time::getMillisecondCounterHiRes();
    float dt = glRoomInit ? (float)((now - glLastMs) * 0.001) : 0.0f;
    glLastMs = now;
    if (! glRoomInit)
    {
        glRoom.w=room.width; glRoom.h=room.height; glRoom.l=room.length;
        glRoom.sx=room.srcX; glRoom.sy=room.srcY; glRoom.sz=room.srcZ;
        glRoom.mx=room.micX; glRoom.my=room.micY; glRoom.mz=room.micZ;
        glRoomInit = true;
    }
    spring(glRoom.w, glRoom.vw, room.width,  dt);
    spring(glRoom.h, glRoom.vh, room.height, dt);
    spring(glRoom.l, glRoom.vl, room.length, dt);
    spring(glRoom.sx, glRoom.vsx, room.srcX, dt);
    spring(glRoom.sy, glRoom.vsy, room.srcY, dt);
    spring(glRoom.sz, glRoom.vsz, room.srcZ, dt);
    spring(glRoom.mx, glRoom.vmx, room.micX, dt);
    spring(glRoom.my, glRoom.vmy, room.micY, dt);
    spring(glRoom.mz, glRoom.vmz, room.micZ, dt);

    const float W = glRoom.w, H = glRoom.h, L = glRoom.l;

    // Camera drift (40 s ellipse, ±2°), frozen while dragging or reduced motion.
    if (! reducedMotion.load() && ! dragging.load())
        glPhase += dt * (juce::MathConstants<float>::twoPi / 40.0f);
    const float azDeg = 35.0f + 2.0f * std::sin(glPhase);
    const float elDeg = 28.0f + 1.5f * std::cos(glPhase);
    const float aspect = (float)cw / (float)ch;

    V3 eye, centre;
    const Mat4 vp = buildViewProj(W, H, L, azDeg, elDeg, aspect, eye, centre);
    const Mat4 I  = Mat4::identity();

    // World positions.
    const V3 srcW { glRoom.sx, glRoom.sz, glRoom.sy };
    const V3 micW { glRoom.mx, glRoom.mz, glRoom.my };
    const V3 srcFloor { glRoom.sx, 0.0f, glRoom.sy };
    const V3 micFloor { glRoom.mx, 0.0f, glRoom.my };

    // Publish the snapshot for the message thread.
    {
        const juce::SpinLock::ScopedLockType sl(snapshotLock);
        for (int i=0;i<16;++i) snapshot.viewProj[i] = vp.m[i];
        snapshot.w=W; snapshot.h=H; snapshot.l=L;
        snapshot.srcWx=srcW.x; snapshot.srcWy=srcW.y; snapshot.srcWz=srcW.z;
        snapshot.micWx=micW.x; snapshot.micWy=micW.y; snapshot.micWz=micW.z;
        snapshot.valid = true;
    }

    // Camera basis for billboards.
    const V3 fwd = norm(centre - eye);
    const V3 right = norm(cross(fwd, { 0,1,0 }));
    const V3 up    = cross(right, fwd);

    // ── Uniform-set helpers ───────────────────────────────────────────────────
    auto useBasic = [&](){ glUseProgram(basicProg.p->getProgramID());
                           glUniformMatrix4fv(basicProg.uMvp, 1, GL_FALSE, vp.m);
                           glUniform3f(basicProg.uRoomMin, -0.02f*W, -0.02f*H, -0.02f*L);
                           glUniform3f(basicProg.uRoomMax, W*1.02f, H*1.02f, L*1.02f);
                           glUniform1i(basicProg.uClip, 0); };
    auto setClip   = [&](int c){ glUniform1i(basicProg.uClip, c); };
    auto setModel  = [&](const Mat4& mm){ glUniformMatrix4fv(basicProg.uModel, 1, GL_FALSE, mm.m); };
    auto setColour = [&](juce::Colour c, float a){ glUniform4f(basicProg.uColour,
                           c.getFloatRed(), c.getFloatGreen(), c.getFloatBlue(), a); };

    auto bindPos = [&](GLuint vbo, int loc){
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glVertexAttribPointer((GLuint)loc, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
        glEnableVertexAttribArray((GLuint)loc);
    };

    // ══ Floor grid (ash, fading is faked by low alpha) ═══════════════════════
    glDisable(GL_DEPTH_TEST);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    useBasic();
    bindPos(segVBO, basicProg.aPos);
    {
        const float step = (W > 8.0f) ? 2.0f : 1.0f;
        setColour(theme::ash, 0.22f);
        for (float x = step; x < W - 1e-3f; x += step)
        {
            setModel(segModel({x,0.0f,0.0f}, {x,0.0f,L}));
            glDrawArrays(GL_LINES, 0, 2);
        }
        for (float z = step; z < L - 1e-3f; z += step)
        {
            setModel(segModel({0.0f,0.0f,z}, {W,0.0f,z}));
            glDrawArrays(GL_LINES, 0, 2);
        }
    }

    // ══ Walls: 4% bone, depth-sorted back-to-front ═══════════════════════════
    if (faceProg.p != nullptr)
    {
        struct Wall { V3 o, eu, ev, n; float d; };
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
            w.d = dot(cen - eye, cen - eye);
        }
        std::sort(std::begin(order), std::end(order),
                  [&](int a, int b){ return walls[a].d > walls[b].d; });

        glUseProgram(faceProg.p->getProgramID());
        glUniformMatrix4fv(faceProg.uMvp, 1, GL_FALSE, vp.m);
        glBindBuffer(GL_ARRAY_BUFFER, faceVBO);
        glVertexAttribPointer((GLuint)faceProg.aFace, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
        glEnableVertexAttribArray((GLuint)faceProg.aFace);
        glDepthMask(GL_FALSE);
        const V3 Ldir = norm({ -0.6f, 0.8f, -0.35f });   // toward the upper-left light
        for (int oi=0; oi<6; ++oi)
        {
            const Wall& w = walls[order[oi]];
            const float lit = 0.5f + 0.5f * juce::jmax(0.0f, dot(w.n, Ldir));
            glUniform3f(faceProg.uOrigin, w.o.x, w.o.y, w.o.z);
            glUniform3f(faceProg.uEdgeU,  w.eu.x, w.eu.y, w.eu.z);
            glUniform3f(faceProg.uEdgeV,  w.ev.x, w.ev.y, w.ev.z);
            const juce::Colour c = theme::bone;
            glUniform4f(faceProg.uColour, c.getFloatRed(), c.getFloatGreen(),
                        c.getFloatBlue(), 0.04f * lit);
            glDrawArrays(GL_TRIANGLES, 0, 6);
        }
        glDepthMask(GL_TRUE);
    }

    // ══ Edges: 12 lit lines ══════════════════════════════════════════════════
    useBasic();
    bindPos(segVBO, basicProg.aPos);
    {
        const V3 c000{0,0,0}, c100{W,0,0}, c010{0,H,0}, c110{W,H,0},
                 c001{0,0,L}, c101{W,0,L}, c011{0,H,L}, c111{W,H,L};
        struct Edge { V3 a,b,n; };
        const Edge edges[12] = {
            {c000,c100,{0,-1,-1}}, {c001,c101,{0,-1,1}}, {c010,c110,{0,1,-1}}, {c011,c111,{0,1,1}},
            {c000,c001,{-1,-1,0}}, {c100,c101,{1,-1,0}}, {c010,c011,{-1,1,0}}, {c110,c111,{1,1,0}},
            {c000,c010,{-1,0,-1}}, {c100,c110,{1,0,-1}}, {c001,c011,{-1,0,1}}, {c101,c111,{1,0,1}},
        };
        const V3 Ldir = norm({ -0.6f, 0.8f, -0.35f });
        for (const auto& e : edges)
        {
            const float lit = juce::jlimit(0.18f, 0.9f,
                                 0.35f + 0.55f * juce::jmax(0.0f, dot(norm(e.n), Ldir)));
            setColour(theme::bone, lit);
            setModel(segModel(e.a, e.b));
            glDrawArrays(GL_LINES, 0, 2);
        }
    }

    // ══ Wavefronts (amber direct sphere + 6 bone image-source reflections) ════
    glBlendFunc(GL_SRC_ALPHA, GL_ONE);   // additive
    useBasic();
    setClip(1);   // clip wavefront spheres to the room interior (2% margin)
    bindPos(circleVBO, basicProg.aPos);
    {
        const double streamT = processor.getStreamTimeSeconds();
        const auto& mtr = processor.getVisualMeters();
        const V3 srcSphere = srcW;
        // wall planes for mirroring: x=0, x=W, z=0, z=L, y=0, y=H
        const float planes[6][4] = {   // axis(0=x,1=y,2=z), coord, dir-normal-x/y/z packed below
            {0, 0.0f, 0,0}, {0, W, 0,0}, {2, 0.0f, 0,0}, {2, L, 0,0}, {1, 0.0f, 0,0}, {1, H, 0,0}
        };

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

            // Direct: three great circles.
            setColour(theme::amber, alpha);
            const Mat4 tc = translate(srcSphere);
            setModel(mul(tc, scaleMat({radius,radius,radius})));
            glDrawArrays(GL_LINE_LOOP, 0, kCircleSegs);
            setModel(mul(tc, mul(rotX(juce::MathConstants<float>::halfPi), scaleMat({radius,radius,radius}))));
            glDrawArrays(GL_LINE_LOOP, 0, kCircleSegs);
            setModel(mul(tc, mul(rotY(juce::MathConstants<float>::halfPi), scaleMat({radius,radius,radius}))));
            glDrawArrays(GL_LINE_LOOP, 0, kCircleSegs);

            // First-order reflections: mirror the source across each wall.
            for (int wl=0; wl<6; ++wl)
            {
                const int axis = (int)planes[wl][0];
                const float coord = planes[wl][1];
                V3 img = srcSphere;
                float dist = 0.0f;
                if (axis==0){ img.x = 2.0f*coord - srcSphere.x; dist = std::abs(srcSphere.x - coord); }
                else if (axis==1){ img.y = 2.0f*coord - srcSphere.y; dist = std::abs(srcSphere.y - coord); }
                else { img.z = 2.0f*coord - srcSphere.z; dist = std::abs(srcSphere.z - coord); }
                if (radius <= dist) continue;   // wavefront hasn't reached the wall yet
                setColour(theme::bone, alpha * 0.5f);
                setModel(mul(translate(img), scaleMat({radius,radius,radius})));
                glDrawArrays(GL_LINE_LOOP, 0, kCircleSegs);
            }
        }
    }
    setClip(0);

    // ══ Haze (4000 point sprites, additive, no depth) ════════════════════════
    if (hazeProg.p != nullptr)
    {
        const auto& mtr = processor.getVisualMeters();
        const float wetRms = mtr.wetRms.load();
        const float b0 = mtr.wetBand[0].load(), b1 = mtr.wetBand[1].load(),
                    b2 = mtr.wetBand[2].load(), b3 = mtr.wetBand[3].load();
        const float damping = juce::jlimit(0.0f, 1.0f,
                                processor.getCurrentRoom().absorption);

        glUseProgram(hazeProg.p->getProgramID());
        glUniformMatrix4fv(hazeProg.uMvp, 1, GL_FALSE, vp.m);
        glUniform3f(hazeProg.uDims, W, H, L);
        glUniform1f(hazeProg.uTime, (float)(now * 0.001));
        glUniform1f(hazeProg.uDrift, reducedMotion.load() ? 0.0f : (0.15f + wetRms*4.0f));
        glUniform4f(hazeProg.uBands, b0, b1, b2, b3);
        glUniform1f(hazeProg.uGain, 8.0f);
        const juce::Colour hc = theme::amber.interpolatedWith(theme::bone, juce::jlimit(0.0f,1.0f,damping));
        glUniform3f(hazeProg.uHazeCol, hc.getFloatRed(), hc.getFloatGreen(), hc.getFloatBlue());

        glBindBuffer(GL_ARRAY_BUFFER, hazeVBO);
        glVertexAttribPointer((GLuint)hazeProg.aUnit, 3, GL_FLOAT, GL_FALSE, 4*sizeof(float), nullptr);
        glEnableVertexAttribArray((GLuint)hazeProg.aUnit);
        glVertexAttribPointer((GLuint)hazeProg.aPhase, 1, GL_FLOAT, GL_FALSE, 4*sizeof(float),
                              (const void*)(3*sizeof(float)));
        glEnableVertexAttribArray((GLuint)hazeProg.aPhase);
        glEnable(GL_PROGRAM_POINT_SIZE);
        glDrawArrays(GL_POINTS, 0, kHazeCount);
    }

    // ══ Stems + markers + pools + distance line ══════════════════════════════
    // Stems (source amber, listener bone).
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    useBasic();
    bindPos(segVBO, basicProg.aPos);
    setColour(theme::amberDeep, 0.6f);
    setModel(segModel(srcFloor, srcW));
    glDrawArrays(GL_LINES, 0, 2);
    setColour(theme::fog, 0.5f);
    setModel(segModel(micFloor, micW));
    glDrawArrays(GL_LINES, 0, 2);

    // Distance line (dashed, on the floor).
    if (dashProg.p != nullptr)
    {
        const float dx = micFloor.x - srcFloor.x, dz = micFloor.z - srcFloor.z;
        const float dist = std::sqrt(dx*dx + dz*dz);
        const V3 a { srcFloor.x, 0.02f, srcFloor.z };
        const V3 b { micFloor.x, 0.02f, micFloor.z };
        glUseProgram(dashProg.p->getProgramID());
        glUniformMatrix4fv(dashProg.uMvp, 1, GL_FALSE, vp.m);
        const Mat4 mm = segModel(a, b);
        glUniformMatrix4fv(dashProg.uModel, 1, GL_FALSE, mm.m);
        glUniform1f(dashProg.uDashCount, juce::jmax(2.0f, dist * 2.0f));
        const juce::Colour c = theme::fog;
        glUniform4f(dashProg.uColour, c.getFloatRed(), c.getFloatGreen(), c.getFloatBlue(), 0.55f);
        glBindBuffer(GL_ARRAY_BUFFER, segVBO);
        glVertexAttribPointer((GLuint)dashProg.aPos, 3, GL_FLOAT, GL_FALSE, 0, nullptr);
        glEnableVertexAttribArray((GLuint)dashProg.aPos);
        glDrawArrays(GL_LINES, 0, 2);
    }

    // Floor pools + glows (additive billboards / floor quads).
    if (radialProg.p != nullptr)
    {
        glBlendFunc(GL_SRC_ALPHA, GL_ONE);
        glUseProgram(radialProg.p->getProgramID());
        glUniformMatrix4fv(radialProg.uMvp, 1, GL_FALSE, vp.m);
        glBindBuffer(GL_ARRAY_BUFFER, quadVBO);
        glVertexAttribPointer((GLuint)radialProg.aCorner, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
        glEnableVertexAttribArray((GLuint)radialProg.aCorner);

        auto drawRadial = [&](V3 origin, V3 eu, V3 ev, juce::Colour c, float a)
        {
            glUniform3f(radialProg.uOrigin, origin.x, origin.y, origin.z);
            glUniform3f(radialProg.uEdgeU, eu.x, eu.y, eu.z);
            glUniform3f(radialProg.uEdgeV, ev.x, ev.y, ev.z);
            glUniform4f(radialProg.uColour, c.getFloatRed(), c.getFloatGreen(), c.getFloatBlue(), a);
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        };

        // Floor pools (flat quads on the floor plane).
        drawRadial({srcFloor.x, 0.03f, srcFloor.z}, {1.0f,0,0}, {0,0,1.0f}, theme::amber, 0.28f);
        drawRadial({micFloor.x, 0.03f, micFloor.z}, {0.9f,0,0}, {0,0,0.9f}, theme::bone, 0.16f);

        // Source glow (camera-facing billboard).
        drawRadial(srcW, right*0.7f, up*0.7f, theme::amberGlow, 0.5f);
        drawRadial(srcW, right*0.28f, up*0.28f, theme::amberGlow, 0.9f);
    }

    // Listener bone ring (camera-facing) and source core ring.
    useBasic();
    bindPos(circleVBO, basicProg.aPos);
    {
        auto billboardRing = [&](V3 c, float r, juce::Colour col, float a)
        {
            Mat4 mm = Mat4::identity();
            mm.m[0]=right.x*r; mm.m[1]=right.y*r; mm.m[2]=right.z*r;
            mm.m[4]=up.x*r;    mm.m[5]=up.y*r;    mm.m[6]=up.z*r;
            mm.m[12]=c.x; mm.m[13]=c.y; mm.m[14]=c.z;
            setColour(col, a);
            setModel(mm);
            glDrawArrays(GL_LINE_LOOP, 0, kCircleSegs);
        };
        billboardRing(micW, 0.28f, theme::bone, 0.95f);
        billboardRing(srcW, 0.12f, theme::amberGlow, 1.0f);
    }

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
// Message thread
//==============================================================================
bool RoomStage::projectToScreen(float wx, float wy, float wz, juce::Point<float>& out) const
{
    Snapshot snap;
    {
        const juce::SpinLock::ScopedLockType sl(snapshotLock);
        snap = snapshot;
    }
    if (! snap.valid) return false;
    const Mat4 vp = Mat4::fromArray(snap.viewProj);
    float clip[4];
    xform(vp, wx, wy, wz, clip);
    if (clip[3] <= 1e-4f) return false;
    const float nx = clip[0]/clip[3], ny = clip[1]/clip[3];
    out.x = (nx*0.5f + 0.5f) * (float)areaW.load();
    out.y = (1.0f - (ny*0.5f + 0.5f)) * (float)areaH.load();
    return true;
}

RoomStage::Marker RoomStage::hitTest(juce::Point<float> p) const
{
    Snapshot snap;
    {
        const juce::SpinLock::ScopedLockType sl(snapshotLock);
        snap = snapshot;
    }
    if (! snap.valid) return Marker::None;
    juce::Point<float> s, l;
    const bool okS = projectToScreen(snap.srcWx, snap.srcWy, snap.srcWz, s);
    const bool okL = projectToScreen(snap.micWx, snap.micWy, snap.micWz, l);
    if (okS && s.getDistanceFrom(p) <= 14.0f) return Marker::Source;
    if (okL && l.getDistanceFrom(p) <= 14.0f) return Marker::Listener;
    return Marker::None;
}

void RoomStage::writeMarker(Marker m, juce::Point<float> p)
{
    if (m == Marker::None) return;
    Snapshot snap;
    {
        const juce::SpinLock::ScopedLockType sl(snapshotLock);
        snap = snapshot;
    }
    if (! snap.valid) return;

    const Mat4 vp = Mat4::fromArray(snap.viewProj);
    Mat4 inv;
    if (! invert(vp, inv)) return;

    const float ndcX = (p.x / (float)areaW.load()) * 2.0f - 1.0f;
    const float ndcY = 1.0f - (p.y / (float)areaH.load()) * 2.0f;

    float nearP[4], farP[4];
    xform(inv, ndcX, ndcY, -1.0f, nearP);
    xform(inv, ndcX, ndcY,  1.0f, farP);
    if (std::abs(nearP[3]) < 1e-6f || std::abs(farP[3]) < 1e-6f) return;
    const V3 n { nearP[0]/nearP[3], nearP[1]/nearP[3], nearP[2]/nearP[3] };
    const V3 f { farP[0]/farP[3],   farP[1]/farP[3],   farP[2]/farP[3] };
    const V3 dir = f - n;
    if (std::abs(dir.y) < 1e-6f) return;
    const float t = -n.y / dir.y;              // intersect the floor plane y = 0
    const V3 hit = n + dir*t;

    const float w = snap.w, l = snap.l;
    const float xMetres = juce::jlimit(0.0f, w, hit.x);
    const float yMetres = juce::jlimit(0.0f, l, hit.z);

    // Invert ir::mapKnobsToRoom's place(): metres = 0.5 + n·(extent − 1).
    auto toNorm = [](float metres, float extent)
    {
        const float denom = std::max(0.001f, extent - 2.0f * ir::kWallMargin);
        return juce::jlimit(0.05f, 0.95f, (metres - ir::kWallMargin) / denom);
    };
    const float nx = toNorm(xMetres, w);
    const float ny = toNorm(yMetres, l);

    auto* px = (m == Marker::Source) ? srcXParam : micXParam;
    auto* py = (m == Marker::Source) ? srcYParam : micYParam;
    if (px != nullptr) px->setValueNotifyingHost(px->convertTo0to1(nx));
    if (py != nullptr) py->setValueNotifyingHost(py->convertTo0to1(ny));
}

//==============================================================================
void RoomStage::mouseMove(const juce::MouseEvent& e)
{
    const auto h = hitTest(e.position);
    if (h != hover)
    {
        hover = h;
        setMouseCursor(hover != Marker::None ? juce::MouseCursor::PointingHandCursor
                                             : juce::MouseCursor::NormalCursor);
        repaint();
    }
}

void RoomStage::mouseDown(const juce::MouseEvent& e)
{
    dragMk = hitTest(e.position);
    if (dragMk == Marker::None) return;
    dragging.store(true);
    auto* px = (dragMk == Marker::Source) ? srcXParam : micXParam;
    auto* py = (dragMk == Marker::Source) ? srcYParam : micYParam;
    if (px != nullptr) px->beginChangeGesture();
    if (py != nullptr) py->beginChangeGesture();
    writeMarker(dragMk, e.position);
}

void RoomStage::mouseDrag(const juce::MouseEvent& e)
{
    if (dragMk != Marker::None) writeMarker(dragMk, e.position);
}

void RoomStage::mouseUp(const juce::MouseEvent&)
{
    if (dragMk == Marker::None) return;
    auto* px = (dragMk == Marker::Source) ? srcXParam : micXParam;
    auto* py = (dragMk == Marker::Source) ? srcYParam : micYParam;
    if (px != nullptr) px->endChangeGesture();
    if (py != nullptr) py->endChangeGesture();
    dragMk = Marker::None;
    dragging.store(false);
}

void RoomStage::mouseExit(const juce::MouseEvent&)
{
    if (hover != Marker::None)
    {
        hover = Marker::None;
        setMouseCursor(juce::MouseCursor::NormalCursor);
        repaint();
    }
}

//==============================================================================
void RoomStage::timerCallback()
{
    if (! decided)
    {
        const bool glWorks = glFrames.load() > 0 && context.isAttached();
        decided = true;
        if (glWorks)
        {
            // Cap the scene at 60 fps from this timer: continuous repainting runs at the display
            // rate and the driver busy-waits on vsync, which cost a whole core.
            context.setContinuousRepainting(false);
            startTimerHz(60);
        }
        else
        {
            fallbackMode = true;
            context.detach();
            fbLastMs = juce::Time::getMillisecondCounterHiRes();
            startTimerHz(30);
        }
        return;
    }

    if (fallbackMode)
        repaint();
    else
        context.triggerRepaint();
}

//==============================================================================
// paint(): 2D overlays over the GL scene (GL mode) or the whole 2.5D wireframe
// (software fallback).
//==============================================================================
void RoomStage::paint(juce::Graphics& g)
{
    const auto rf = getLocalBounds().toFloat();

    if (fallbackMode)
    {
        // Software 2.5D wireframe.
        theme::drawPanel(g, rf);

        const ir::Room room = processor.getCurrentRoom();
        const double now = juce::Time::getMillisecondCounterHiRes();
        float dt = fbRoomInit ? (float)((now - fbLastMs) * 0.001) : 0.0f;
        fbLastMs = now;
        if (! fbRoomInit)
        {
            fbRoom.w=room.width; fbRoom.h=room.height; fbRoom.l=room.length;
            fbRoom.sx=room.srcX; fbRoom.sy=room.srcY; fbRoom.sz=room.srcZ;
            fbRoom.mx=room.micX; fbRoom.my=room.micY; fbRoom.mz=room.micZ;
            fbRoomInit = true;
        }
        spring(fbRoom.w, fbRoom.vw, room.width,  dt);
        spring(fbRoom.h, fbRoom.vh, room.height, dt);
        spring(fbRoom.l, fbRoom.vl, room.length, dt);
        spring(fbRoom.sx, fbRoom.vsx, room.srcX, dt);
        spring(fbRoom.sy, fbRoom.vsy, room.srcY, dt);
        spring(fbRoom.mx, fbRoom.vmx, room.micX, dt);
        spring(fbRoom.my, fbRoom.vmy, room.micY, dt);
        if (! reducedMotion.load() && ! dragging.load())
            fbPhase += dt * (juce::MathConstants<float>::twoPi / 40.0f);

        const float W=fbRoom.w, H=fbRoom.h, L=fbRoom.l;
        const float azDeg = 35.0f + 2.0f*std::sin(fbPhase);
        const float elDeg = 28.0f + 1.5f*std::cos(fbPhase);
        const float aspect = rf.getWidth()/juce::jmax(1.0f, rf.getHeight());
        V3 eye, centre;
        const Mat4 vp = buildViewProj(W,H,L, azDeg, elDeg, aspect, eye, centre);

        // publish snapshot so hit-testing works in fallback too
        {
            const juce::SpinLock::ScopedLockType sl(snapshotLock);
            for (int i=0;i<16;++i) snapshot.viewProj[i]=vp.m[i];
            snapshot.w=W; snapshot.h=H; snapshot.l=L;
            snapshot.srcWx=fbRoom.sx; snapshot.srcWy=fbRoom.sz; snapshot.srcWz=fbRoom.sy;
            snapshot.micWx=fbRoom.mx; snapshot.micWy=fbRoom.mz; snapshot.micWz=fbRoom.my;
            snapshot.valid=true;
        }

        auto proj = [&](V3 w, juce::Point<float>& out)->bool
        {
            float clip[4]; xform(vp, w.x, w.y, w.z, clip);
            if (clip[3] <= 1e-4f) return false;
            out.x = (clip[0]/clip[3]*0.5f+0.5f)*rf.getWidth();
            out.y = (1.0f-(clip[1]/clip[3]*0.5f+0.5f))*rf.getHeight();
            return true;
        };

        // Room edges.
        const V3 c000{0,0,0}, c100{W,0,0}, c010{0,H,0}, c110{W,H,0},
                 c001{0,0,L}, c101{W,0,L}, c011{0,H,L}, c111{W,H,L};
        const std::pair<V3,V3> edges[12] = {
            {c000,c100},{c001,c101},{c010,c110},{c011,c111},
            {c000,c001},{c100,c101},{c010,c011},{c110,c111},
            {c000,c010},{c100,c110},{c001,c011},{c101,c111}
        };
        g.setColour(theme::bone.withAlpha(0.5f));
        for (auto& e : edges)
        {
            juce::Point<float> a,b;
            if (proj(e.first,a) && proj(e.second,b)) g.drawLine(a.x,a.y,b.x,b.y, 1.0f);
        }

        const V3 srcW{fbRoom.sx, fbRoom.sz, fbRoom.sy}, micW{fbRoom.mx, fbRoom.mz, fbRoom.my};
        const V3 srcF{fbRoom.sx,0,fbRoom.sy}, micF{fbRoom.mx,0,fbRoom.my};

        // Wavefronts as floor circles.
        const double streamT = processor.getStreamTimeSeconds();
        const auto& mtr = processor.getVisualMeters();
        for (int i=0;i<InfiniteRoomProcessor::VisualMeters::kRingSize;++i)
        {
            const double t = mtr.transientTime[i].load();
            const float lv = mtr.transientLevel[i].load();
            if (t<=0.0 || lv<=0.0f) continue;
            const float age = (float)(streamT - t);
            if (age<0.0f || age>1.0f) continue;
            const float alpha = lv*std::exp(-age/0.12f);
            if (alpha<0.02f) continue;
            const float radius = age*343.0f;
            juce::Path ring;
            bool started=false;
            for (int s=0;s<=48;++s)
            {
                const float ang = juce::MathConstants<float>::twoPi*(float)s/48.0f;
                juce::Point<float> pt;
                if (proj({srcF.x+std::cos(ang)*radius, 0.0f, srcF.z+std::sin(ang)*radius}, pt))
                {
                    if (!started){ ring.startNewSubPath(pt); started=true; }
                    else ring.lineTo(pt);
                }
            }
            g.setColour(theme::amber.withAlpha(juce::jlimit(0.0f,1.0f,alpha)));
            g.strokePath(ring, juce::PathStrokeType(1.0f));
        }

        // Markers + stems.
        juce::Point<float> sTop, sBot, mTop, mBot;
        if (proj(srcW,sTop) && proj(srcF,sBot))
        {
            g.setColour(theme::amberDeep.withAlpha(0.6f)); g.drawLine(sBot.x,sBot.y,sTop.x,sTop.y,1.0f);
            g.setColour(theme::amber); g.fillEllipse(sTop.x-5,sTop.y-5,10,10);
        }
        if (proj(micW,mTop) && proj(micF,mBot))
        {
            g.setColour(theme::fog.withAlpha(0.5f)); g.drawLine(mBot.x,mBot.y,mTop.x,mTop.y,1.0f);
            g.setColour(theme::bone); g.drawEllipse(mTop.x-5,mTop.y-5,10,10,2.0f);
        }
    }
    else
    {
        // GL mode: the scene is under us. Mask the square corners back to the card
        // radius and re-draw the glass rim + overlays with a transparent background.
        juce::Path mask;
        mask.setUsingNonZeroWinding(false);
        mask.addRectangle(rf);
        mask.addRoundedRectangle(rf, theme::cornerRadius);
        g.setColour(theme::night1);
        g.fillPath(mask);
        theme::strokeRim(g, rf, theme::cornerRadius,
                         juce::Colour(0xFFFFFAF0).withAlpha(0.14f),
                         juce::Colours::black.withAlpha(0.45f));

        // Hover rim on the hovered marker.
        if (hover != Marker::None)
        {
            Snapshot snap;
            { const juce::SpinLock::ScopedLockType sl(snapshotLock); snap = snapshot; }
            juce::Point<float> mp;
            const bool ok = (hover == Marker::Source)
                ? projectToScreen(snap.srcWx, snap.srcWy, snap.srcWz, mp)
                : projectToScreen(snap.micWx, snap.micWy, snap.micWz, mp);
            if (ok)
            {
                g.setColour(theme::amber.withAlpha(0.85f));
                g.drawEllipse(mp.x-11.0f, mp.y-11.0f, 22.0f, 22.0f, 2.0f);
            }
        }
    }

    // Overlays common to both modes.
    theme::drawSectionLabel(g, getLocalBounds().reduced(12).removeFromTop(14), "ROOM");

    ir::Room room;
    {
        const juce::SpinLock::ScopedLockType sl(snapshotLock);
        room.width = snapshot.w; room.length = snapshot.l; room.height = snapshot.h;
    }
    g.setFont(theme::dataFont(11.0f));
    g.setColour(theme::fog);
    const juce::String caption = juce::String(room.width, 1)  + " " + kTimes + " "
                               + juce::String(room.length, 1) + " " + kTimes + " "
                               + juce::String(room.height, 1) + " m";
    auto capArea = getLocalBounds().reduced(12).removeFromBottom(14).toFloat();
    g.drawText(caption, capArea, juce::Justification::centredLeft);
}
