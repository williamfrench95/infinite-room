#pragma once
#include <JuceHeader.h>
#include <algorithm>
#include <cmath>

/**
 * Tiny vec3 / column-major 4×4 matrix helpers for the room stage. Used on both the GL
 * thread (rendering) and the message thread (hit-testing and dragging).
 */
namespace roommath
{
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

    inline Mat4 mul(const Mat4& a, const Mat4& b)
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

    inline Mat4 translate(V3 t)
    {
        Mat4 r = Mat4::identity();
        r.m[12]=t.x; r.m[13]=t.y; r.m[14]=t.z; return r;
    }
    inline Mat4 scaleMat(V3 s)
    {
        Mat4 r = Mat4::identity();
        r.m[0]=s.x; r.m[5]=s.y; r.m[10]=s.z; return r;
    }
    inline Mat4 rotX(float a)
    {
        Mat4 r = Mat4::identity();
        const float c=std::cos(a), s=std::sin(a);
        r.m[5]=c; r.m[6]=s; r.m[9]=-s; r.m[10]=c; return r;
    }
    inline Mat4 rotY(float a)
    {
        Mat4 r = Mat4::identity();
        const float c=std::cos(a), s=std::sin(a);
        r.m[0]=c; r.m[2]=-s; r.m[8]=s; r.m[10]=c; return r;
    }

    inline Mat4 perspective(float fovYrad, float aspect, float n, float f)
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

    inline Mat4 lookAt(V3 eye, V3 centre, V3 up)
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
    inline Mat4 segModel(V3 a, V3 b)
    {
        Mat4 r = Mat4::identity();
        const V3 d = b - a;
        r.m[0]=d.x; r.m[1]=d.y; r.m[2]=d.z;    // column 0 = the x-axis image
        r.m[12]=a.x; r.m[13]=a.y; r.m[14]=a.z;
        return r;
    }

    // Transform a point by a column-major matrix, returns clip-space vec4.
    inline void xform(const Mat4& mtx, float x, float y, float z, float out[4])
    {
        const float v[4] = { x, y, z, 1.0f };
        for (int row=0; row<4; ++row)
            out[row] = mtx.m[0*4+row]*v[0] + mtx.m[1*4+row]*v[1]
                     + mtx.m[2*4+row]*v[2] + mtx.m[3*4+row]*v[3];
    }

    inline bool invert(const Mat4& in, Mat4& out)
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
    inline void spring(float& x, float& v, float target, float dt, float omega = 30.0f)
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
    inline Mat4 buildViewProj(float w, float h, float l, float azDeg, float elDeg,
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
