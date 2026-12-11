const float PI  = 3.141592653589793;
const float TAU = 6.283185307179586;
const float DEG = 0.017453292519943295;

uniform float u_pal_on;
uniform vec3  u_pal_w;
uniform vec3  u_pal_r;

#ifndef PHONE
uniform float u_xb_alive;
uniform vec2  u_xb_ls, u_xb_rs;
uniform vec2  u_xb_trig;
uniform vec4  u_xb_tap;

uniform float u_bh_auto;
uniform vec4  u_bh_cam_q;
uniform float u_bh_cam_d;
uniform float u_bh_lock;
uniform float u_bh_speed;
uniform vec4  u_bh_tset;
uniform vec2  u_bh_tset2;
uniform vec3  u_bh_ctr;

uniform sampler2D u_sunmap;
uniform sampler2D u_chromomap;
uniform sampler2D u_giantmap;
uniform sampler2D u_rockmap;
uniform sampler2D u_ringprof;
uniform sampler2D u_skymap;
uniform sampler2D u_atlasA;
uniform sampler2D u_atlasX;
#define ATLAS_TW      4096.0
#define CLOCK_NOW iTime
#define WALL_SOD  iDate.w
#else
#define CLOCK_NOW time
#define WALL_SOD  date.w
#define ATLAS_TW      1024.0
#endif

#define ATLAS_PAD     16.0
#define ATLAS_ROWS    5.0
#define N_SLOT        18
const bool ATLAS_OK[N_SLOT] = bool[](true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true, true);
int atlasSlot(int type) {
    if (type == 9)  return 0;
    if (type == 8)  return 1;
    if (type == 10) return 2;
    if (type == 2)  return 3;
    if (type == 3)  return 4;
    if (type == 15) return 5;
    if (type == 5)  return 13;
    if (type == 11) return 6;
    if (type == 12) return 7;
    if (type == 13) return 8;
    if (type == 1)  return 9;
    if (type == 4)  return 10;
    if (type == 6)  return 11;
    if (type == 14) return 12;
    if (type == 16) return 14;
    if (type == 17) return 15;
    if (type == 18) return 16;
    if (type == 19) return 17;
    return -1;
}

#define TU_S          60.0
#define STAR_PULSE    0.25
#define REAL_TU_S     5.28e6
#define SPEED_MIN     (TU_S / REAL_TU_S)
#define SPEED_MAX     20.0
#define SPEED_SWIPE_BAND 0.16
#define SPEED_SWIPE_GAIN 0.5
float speedOf(float u) {
    u = clamp(u, 0.0, 1.0);
    return u < 0.5 ? exp(mix(log(SPEED_MIN), 0.0, u * 2.0)) : exp(mix(0.0, log(SPEED_MAX), (u - 0.5) * 2.0));
}
float worldTime(vec4 clk, vec4 w10, vec4 w11) {
    return (clk.r * 60.0 + clk.g + w10.x * 3600.0 + w10.y * 60.0 + w10.z + w10.w * 1e-3 + w11.x * 1e-6) / TU_S;
}

#define FOCAL         1.0
#define CAM_D_HOME    1.7
#define CAM_D_MIN     0.08
#define CAM_LOCK_MIN_R 1.5
#define CAM_LOCK_D_R  9.0
#define N_TARGET      (1 + N_BODY)
#define CAM_D_MAX     6.0
#define HOME_ABOVE    6.0
#define SPIN_RATE     1.6
#define SPIN_ATTACK   8.0
#define SPIN_TAU      1.1
#define SPIN_TAU_DESK 0.12
#define STICK_CURVE   2.0
#define ROLL_RATE     1.2
#define XB_ROLL_SIGN  1.0
#define SPEED_TRIG_RATE 0.3
#define ZOOM_RATE     0.9
#define TRACK_GAIN    3.0
#define PINCH_GAIN    1.6
#define FLING_MAX     2.5
#define TOUCH_Y_SIGN  1.0
#define TAP_MAX_FRAMES 12.0
#define TAP_MAX_PX     30.0
#define TAP_TOL_PX     70.0

#define N_STAR 2
const float ST_GM[N_STAR]  = float[](1.00, 0.40);
const float ST_R[N_STAR]   = float[](0.011, 0.050);
const vec3  ST_COL[N_STAR] = vec3[](vec3(0.80, 0.88, 1.00), vec3(1.00, 0.17, 0.05));
const float ST_INT[N_STAR] = float[](1.30, 0.65);
const vec3  ST_CHROMO[N_STAR] = vec3[](vec3(0.55, 0.35, 1.00), vec3(1.00, 0.12, 0.04));
const float ST_A[N_STAR]     = float[](0.36, 0.91);
const float ST_E[N_STAR]     = float[](0.05, 0.04);
const float ST_TURNS[N_STAR] = float[](90.0, 45.0);
const float ST_PERI[N_STAR]  = float[](-10.0, 0.0);
const float ST_INC[N_STAR]   = float[](20.0, -20.0);
const float ST_NODE[N_STAR]  = float[](0.0, 0.0);
const float ST_PH[N_STAR]    = float[](0.0, 0.0);
#define GM_TOT  (ST_GM[0] + ST_GM[1])

const float SYS_I[N_STAR]    = float[](20.0, -20.0);
const float SYS_NODE[N_STAR] = float[](0.0, 0.0);

#ifndef BODY_SCALE
#define BODY_SCALE 0.55
#endif
#define BODY_SCALE3 (BODY_SCALE * BODY_SCALE * BODY_SCALE)
#define N_PL   10
const int   PL_HOST[N_PL] = int[](0,     0,     0,     0,     0,     0,       1,     1,     1,     1);
const float PL_A[N_PL]    = float[](0.038, 0.070, 0.106, 0.135, 0.200, 0.282,   0.165, 0.080, 0.112, 0.112);
const float PL_E[N_PL]    = float[](0.10,  0.04,  0.06,  0.04,  0.02,  0.02,    0.015, 0.02,  0.0,   0.0);
const float PL_I[N_PL]    = float[](4.0,  -3.0,   6.0,   5.0,  -5.0,  -7.0,     3.0,  -4.0,   1.5,   1.5);
const float PL_O[N_PL]    = float[](30.0, 200.0, 300.0, 40.0,  170.0, 330.0,   250.0, 80.0,  20.0,  20.0);
const float PL_W[N_PL]    = float[](80.0, 10.0,  250.0, 100.0, 200.0, 330.0,   40.0,  300.0, 0.0,   0.0);
const float PL_WDOT[N_PL] = float[](0.0,  0.0,   0.0,   0.0,   0.0,   0.0,     0.0,   0.0,   0.0,   0.0);
const float PL_PH[N_PL]   = float[](0.10, 0.60,  0.30,  0.50,  0.85,  0.60,    0.20,  0.45,  0.0,   0.0);
const float PL_TURNS[N_PL] = float[](480.0, 288.0, 120.0, 160.0, 96.0, 72.0,   80.0, 240.0, 192.0, 192.0);
const float PL_R[N_PL]    = float[](0.0048*BODY_SCALE,0.0072*BODY_SCALE,0.0060*BODY_SCALE,0.0052*BODY_SCALE,0.0128*BODY_SCALE,0.0104*BODY_SCALE,  0.0130*2.5*BODY_SCALE,0.0062*2.5*BODY_SCALE,0.0045*2.5*BODY_SCALE,0.0040*2.5*BODY_SCALE);
const float PL_GM[N_PL]   = float[](0.003*BODY_SCALE3, 0.006*BODY_SCALE3, 0.004*BODY_SCALE3, 0.004*BODY_SCALE3, 0.014*BODY_SCALE3, 0.010*BODY_SCALE3,   0.016*BODY_SCALE3, 0.005*BODY_SCALE3, 0.002*BODY_SCALE3, 0.0015*BODY_SCALE3);
const float PL_TILT[N_PL] = float[](5.0,  23.0,  25.0,  12.0,  27.0,  82.0,    3.0,   40.0,  10.0,  18.0);
const float PL_AZ[N_PL]   = float[](0.0,  60.0,  200.0, 60.0,  150.0, 240.0,   0.0,   20.0,  90.0,  200.0);
const float PL_SPIN[N_PL] = float[](0.05, 0.08,  0.07,  0.06,  0.04,  0.05,    0.035, 0.045, 0.06,  0.07);
const float PL_RIN[N_PL]  = float[](0.0*BODY_SCALE,  0.0*BODY_SCALE,   0.0*BODY_SCALE,   0.0*BODY_SCALE,   0.0165*BODY_SCALE,0.0170*BODY_SCALE,  0.0*BODY_SCALE,   0.0085*BODY_SCALE,0.0*BODY_SCALE,   0.0*BODY_SCALE);
const float PL_ROUT[N_PL] = float[](0.0*BODY_SCALE,  0.0*BODY_SCALE,   0.0*BODY_SCALE,   0.0*BODY_SCALE,   0.0280*BODY_SCALE,0.0230*BODY_SCALE,  0.0*BODY_SCALE,   0.0150*BODY_SCALE,0.0*BODY_SCALE,   0.0*BODY_SCALE);
const int   PL_TYPE[N_PL] = int[](1, 3, 4, 2, 8, 10, 9, 14, 6, 15);
const bool  PL_ON[N_PL]   = bool[](true, true, false, true, true, true,   true, false, true, true);
#define N_RING 3
const int   RING_K[N_RING] = int[](4, 5, 7);
#define PL_RING_A 4
#define PL_RING_B 5
#define PL_RING_C 7
#define HS_K1   8
#define HS_K2   9
#define HS_A    0.112
#define HS_AMP  70.0
#define HS_P    1.0
#define HS_RND  0.985
#define HS_PH   0.30

#define N_MOON 8
const int   MO_HOST[N_MOON] = int[](1,      4,      4,      4,      5,      6,      6,      6);
const float MO_D[N_MOON]    = float[](0.016*BODY_SCALE, 0.028*BODY_SCALE,  0.035*BODY_SCALE,  0.042*BODY_SCALE,  0.020*BODY_SCALE,  0.029*2.5*BODY_SCALE,  0.034*2.5*BODY_SCALE,  0.040*2.5*BODY_SCALE);
const float MO_RAD[N_MOON]  = float[](0.0018*BODY_SCALE,0.0022*BODY_SCALE, 0.0019*BODY_SCALE, 0.0026*BODY_SCALE, 0.0019*BODY_SCALE, 0.0024*2.5*BODY_SCALE, 0.0021*2.5*BODY_SCALE, 0.0027*2.5*BODY_SCALE);
const float MO_PH[N_MOON]   = float[](0.0,   0.0,    0.33,   0.66,   0.5,    0.0,    0.33,   0.66);
const float MO_TURNS[N_MOON] = float[](2880.0, 960.0, 576.0, 720.0, 1440.0, 720.0, 480.0, 960.0);
const int   MO_TYPE[N_MOON] = int[](11,     12,     17,     16,     18,     13,     19,     12);
const bool  MO_ON[N_MOON]   = bool[](true,  true,   true,   false,  true,   true,   true,   false);

#define N_TRO 3
const int   TR_HOST[N_TRO] = int[](2, 6, 6);
const float TR_SIGN[N_TRO] = float[](1.0, 1.0, -1.0);
const float TR_RAD[N_TRO]  = float[](0.0030*BODY_SCALE, 0.0036*2.5*BODY_SCALE, 0.0032*2.5*BODY_SCALE);
const bool  TR_ON[N_TRO]   = bool[](false, true, true);

const float SYS_BOUND_R[N_STAR] = float[](0.33, 0.23);

#define B_PL   N_STAR
#define B_MO   (N_STAR + N_PL)
#define B_TR   (N_STAR + N_PL + N_MOON)
#define N_BODY (N_STAR + N_PL + N_MOON + N_TRO)

#ifndef N_MET
#define N_MET          6
#endif
#define MET_ROW0       3
#define MB_ROW         (MET_ROW0 + N_MET)
#ifndef MB_V0
#define MB_V0          4.0
#endif
#ifndef MB_V1
#define MB_V1          8.0
#endif
#ifndef MB_SHUTTER
#define MB_SHUTTER     0.35
#endif
#ifndef MB_MAXR
#define MB_MAXR        24.0
#endif
#ifndef MET_HIST
#define MET_HIST       16
#endif
#define MET_HIST_EVERY 3
#define MET_EVERY_S    10.0
#define MET_JITTER     0.45
#define MET_FALL_S     16.0
#define MET_FIRST_S    3.0
#define MET_R_START    1.25
#define MET_R          (0.0035 * BODY_SCALE)
#define MET_KILL_R     2.8
#define MET_SOFT       0.004

#define SKY_GAIN      12.0
#define ATM_H         0.07
#define ATM_GLOW      1.0
#define ATM_HAZE      0.06
#define ATM_RIM       0.75
#define ATM_WRAP      0.22
#define RING_FWD      2.5
#define RING_GAP_R    3.0
#define RING_GAP_MIN  (0.0012 * BODY_SCALE)
#define RING_WAKE_AMP 0.6
#define RING_WAKE_LEN 10.0
#define RING_CLUMP    0.55
#define RING_WIND_T   3.0
#define RING_COORB    0.9
#define RING_COORB_W  3.0
#define RING_SLIP_P   0.33
#define RING_SLIP_TAU 0.5
#define RING_SLIP_V   1.5
#define RING_FINE     0.6
#define RING_GRAIN    0.5
#define RING_NEAR_PX  0.0012
#define RING_TRANS    0.3
#define AMBIENT       0.012

vec3 rotXv(vec3 v, float a) { float c = cos(a), s = sin(a); return vec3(v.x, c * v.y - s * v.z, s * v.y + c * v.z); }
vec3 rotYv(vec3 v, float a) { float c = cos(a), s = sin(a); return vec3(c * v.x + s * v.z, v.y, -s * v.x + c * v.z); }
float keplerE(float M, float e) {
    float E = M;
    for (int i = 0; i < 6; i++) E -= (E - e * sin(E) - M) / (1.0 - e * cos(E));
    return E;
}
vec3 ellipse(float a, float e, float M) {
    float E = keplerE(M, e);
    return vec3(a * (cos(E) - e), 0.0, a * sqrt(1.0 - e * e) * sin(E));
}
vec3 frameR(vec3 v, float node, float inc, float peri) { return rotYv(rotXv(rotYv(v, peri), inc), node); }

#define CYCLE_TU 24.0
float orbitTime(vec4 clk, vec4 w10, vec4 w11) {
    float s = mod(clk.r * 60.0 + clk.g + w10.x * 3600.0 + w10.y * 60.0 + w10.z, CYCLE_TU * TU_S);
    return (s + w10.w * 1e-3 + w11.x * 1e-6) / TU_S;
}
float cycN(float n) { return TAU * max(floor(CYCLE_TU * n / TAU + 0.5), 1.0) / CYCLE_TU; }

vec3 starPos(int s, float t) {
    float n = TAU * ST_TURNS[s] / CYCLE_TU;
    return frameR(ellipse(ST_A[s], ST_E[s], n * t + TAU * ST_PH[s]), ST_NODE[s] * DEG, ST_INC[s] * DEG, ST_PERI[s] * DEG);
}
vec3 sysR(int s, vec3 v) { return rotYv(rotXv(v, SYS_I[s] * DEG), SYS_NODE[s] * DEG); }
void horseshoe(int k, float t, out float r, out float lam) {
    float n0 = TAU * PL_TURNS[HS_K1] / CYCLE_TU;
    float psi = TAU * (t / HS_P + HS_PH), s = sin(psi), c = cos(psi);
    float amp = HS_AMP * DEG * (2.0 / PI);
    float phi  = amp * asin(HS_RND * s);
    float dphi = amp * HS_RND * c / sqrt(1.0 - HS_RND * HS_RND * s * s) * (TAU / HS_P);
    float sgn = (k == HS_K1) ? 1.0 : -1.0;
    r   = HS_A - (2.0 / 3.0) * HS_A * sgn * dphi / n0;
    lam = n0 * t + sgn * phi + ((k == HS_K1) ? 0.0 : PI);
}
vec3 planetRel(int k, float t, float lead) {
    float a = PL_A[k], e = PL_E[k];
    float n = TAU * PL_TURNS[k] / CYCLE_TU;
    float M = n * t + TAU * PL_PH[k];
    if (k == HS_K1 || k == HS_K2) { horseshoe(k, t, a, M); e = 0.0; }
    vec3 v = ellipse(a, e, M + lead);
    return sysR(PL_HOST[k], frameR(v, PL_O[k] * DEG, PL_I[k] * DEG, (PL_W[k] + PL_WDOT[k] * t) * DEG));
}
vec3 planetPos(int k, float t) { return starPos(PL_HOST[k], t) + planetRel(k, t, 0.0); }
vec3 orbitNormal(int k, float t) { return sysR(PL_HOST[k], frameR(vec3(0.0, 1.0, 0.0), PL_O[k] * DEG, PL_I[k] * DEG, 0.0)); }
vec3 spinAxis(int k) { return sysR(PL_HOST[k], rotYv(rotXv(vec3(0.0, 1.0, 0.0), PL_TILT[k] * DEG), PL_AZ[k] * DEG)); }
void axisBasis(vec3 ax, out vec3 u, out vec3 v) {
    u = normalize(cross(ax, abs(ax.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 0.0, 1.0)));
    v = cross(ax, u);
}
float moonAngle(int m, float t) {
    return TAU * MO_TURNS[m] / CYCLE_TU * t + TAU * MO_PH[m];
}
vec3 moonPos(int m, float t) {
    int h = MO_HOST[m];
    vec3 u, v; axisBasis(spinAxis(h), u, v);
    float th = moonAngle(m, t);
    return planetPos(h, t) + MO_D[m] * (cos(th) * u + sin(th) * v);
}
vec4 bodyCalcOn(int i, float t);
#ifndef RING_SRC
#define RING_SRC 1
#endif
#ifndef SKY_BOX
#define SKY_BOX 0
#endif
#define SBX_OUT 0.8
#define SBX_TAA 0.5
uniform sampler2D u_ringMap;
uniform vec4  u_ring;
uniform vec4  u_ringEdge;
uniform vec4  u_rm0, u_rm1, u_rm2, u_rm3;
vec3 fromHole(vec3 h);
int ringMoonSlot(int i) {
#if RING_SRC == 1
    if (i == B_MO + 3) return 0;
    if (i == B_MO + 7) return 1;
    if (i == B_TR)     return 2;
    if (i == B_PL + 2) return 3;
#endif
    return -1;
}
vec4 ringMoonBody(int s);
bool bodyOn(int i) {
    if (ringMoonSlot(i) >= 0) return ringMoonBody(ringMoonSlot(i)).w > 0.0;
    if (i < B_PL) return true;
    if (i < B_MO) return PL_ON[i - B_PL];
    if (i < B_TR) return MO_ON[i - B_MO] && PL_ON[MO_HOST[i - B_MO]];
    return TR_ON[i - B_TR] && PL_ON[TR_HOST[i - B_TR]];
}
vec4 bodyCalc(int i, float t) {
    if (ringMoonSlot(i) >= 0) return ringMoonBody(ringMoonSlot(i));
    if (!bodyOn(i)) { vec4 b = bodyCalcOn(i, t); b.w = 0.0; return b; }
    return bodyCalcOn(i, t);
}
vec4 bodyCalcOn(int i, float t) {
    if (i < B_PL) return vec4(starPos(i, t), ST_R[i]);
    if (i < B_MO) { int k = i - B_PL; return vec4(planetPos(k, t), PL_R[k]); }
    if (i < B_TR) { int m = i - B_MO; return vec4(moonPos(m, t), MO_RAD[m]); }
    int tr = i - B_TR; int k = TR_HOST[tr];
    return vec4(starPos(PL_HOST[k], t) + planetRel(k, t, TR_SIGN[tr] * TAU / 6.0), TR_RAD[tr]);
}

float bodyRadius(int i) {
    if (ringMoonSlot(i) >= 0) return ringMoonBody(ringMoonSlot(i)).w;
    if (!bodyOn(i)) return 0.0;
    if (i < B_PL) return ST_R[i];
    if (i < B_MO) return PL_R[i - B_PL];
    if (i < B_TR) return MO_RAD[i - B_MO];
    return TR_RAD[i - B_TR];
}
float discOverlap(float r1, float r2, float d) {
    if (d >= r1 + r2) return 0.0;
    float m = min(r1, r2);
    if (d <= abs(r1 - r2)) return PI * m * m;
    float a = r1 * r1, b = r2 * r2;
    float x = (d * d + a - b) / (2.0 * d);
    float y = sqrt(max(a - x * x, 0.0));
    return a * acos(clamp(x / r1, -1.0, 1.0)) + b * acos(clamp((d - x) / r2, -1.0, 1.0)) - d * y;
}
float starVisibleFrom(int s, vec3 ro, float t) {
    vec3 rs = starPos(s, t) - ro; float ds = length(rs); vec3 us = rs / ds;
    float as = ST_R[s] / ds, vis = 1.0;
    for (int i = N_STAR; i < N_BODY; i++) {
        vec4 b = bodyCalc(i, t);
        vec3 rb = b.xyz - ro; float db = length(rb);
        if (db >= ds) continue;
        float ab = b.w / db;
        float sep = acos(clamp(dot(us, rb / db), -1.0, 1.0));
        if (sep >= as + ab) continue;
        vis *= 1.0 - discOverlap(as, ab, sep) / (PI * as * as);
    }
    return vis;
}
int bodyStar(int i) {
    if (i < B_PL) return i;
    if (i < B_MO) return PL_HOST[i - B_PL];
    if (i < B_TR) return PL_HOST[MO_HOST[i - B_MO]];
    return PL_HOST[TR_HOST[i - B_TR]];
}

vec3 gravAt(vec3 p, float t) {
    vec3 g = vec3(0.0);
    for (int s = 0; s < N_STAR; s++) {
        vec3 d = starPos(s, t) - p; float r2 = dot(d, d) + MET_SOFT * MET_SOFT;
        g += d * (ST_GM[s] / (r2 * sqrt(r2)));
    }
    for (int k = 0; k < N_PL; k++) {
        vec3 d = planetPos(k, t) - p; float r2 = dot(d, d) + MET_SOFT * MET_SOFT;
        g += d * (PL_GM[k] / (r2 * sqrt(r2)));
    }
    return g;
}
int hitBody(vec3 p, float t) {
    for (int s = 0; s < N_STAR; s++) if (distance(p, starPos(s, t)) < ST_R[s]) return s;
    for (int k = 0; k < N_PL; k++) if (distance(p, planetPos(k, t)) < PL_R[k]) return B_PL + k;
    return -1;
}

vec4 qmul(vec4 a, vec4 b) { return vec4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz)); }
vec4 qaxis(vec3 ax, float a) { return vec4(ax * sin(0.5 * a), cos(0.5 * a)); }
vec3 qrot(vec4 q, vec3 v) { return v + 2.0 * cross(q.xyz, cross(q.xyz, v) + q.w * v); }
vec4 qconj(vec4 q) { return vec4(-q.xyz, q.w); }
vec4 homeQuat() { return qmul(qaxis(vec3(0.0, 0.0, 1.0), 0.5 * PI), qaxis(vec3(1.0, 0.0, 0.0), HOME_ABOVE * DEG)); }

float h21(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 34.56); return fract(p.x * p.y); }
float h31(vec3 p) { p = fract(p * vec3(0.1031, 0.1030, 0.0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
float vnoise3(vec3 p) {
    vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(h31(i), h31(i + vec3(1, 0, 0)), f.x), mix(h31(i + vec3(0, 1, 0)), h31(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(h31(i + vec3(0, 0, 1)), h31(i + vec3(1, 0, 1)), f.x), mix(h31(i + vec3(0, 1, 1)), h31(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
#ifdef PHONE
#define FBM_OCT 3
#else
#define FBM_OCT 5
#endif
float fbm3(vec3 p) { float s = 0.0, a = 0.5; for (int i = 0; i < FBM_OCT; i++) { s += a * vnoise3(p); p = p * 2.03 + 11.7; a *= 0.5; } return s; }
float wrapU(float u, float w) { return (0.5 + fract(u) * w) / (w + 1.0); }
vec3 hueRotate(vec3 c, float a) {
    const vec3 k = vec3(0.57735027); float ca = cos(a), sa = sin(a);
    return clamp(c * ca + cross(k, c) * sa + k * dot(k, c) * (1.0 - ca), 0.0, 1.0);
}

#define NO_METEORS 1
#define BLOOM_THRESH 0.7
#define BLOOM_GAIN   0.9
#define BLOOM_TAPS   12
#define BLOOM_STEP   1.5
#define BLOOM_STEP2  6.0
#define BLOOM_SIGMA  5.0
#define BLOOM_SIGMA2 7.0
#define BLOOM_WIDE   0.45
#define BLOOM_SRC_SCALE 4.0
#define RS_W        0.019
#define HOLE_ND     vec3(0.0, 1.0, 0.0)
#define HOLE_E1     vec3(1.0, 0.0, 0.0)
#define HOLE_E2     vec3(0.0, 0.0, -1.0)
#define DISK_ROUT   5.0
#define DISK_ORDERS 3
#define KL_NY       8
#define KL_COS_MIN  0.5
#define DISK_LOOK   4
#define DISK_T_RATE 120.0
#define HOLE_DISK_GAIN 3.0
#define CAM_RMIN    2.6
#define BODY_NS     32
#define BODY_NS_D   64
#define BODY_NR     8
#define BODY_RMAX   80.0
#define BODY_PRE    1.6
#define BODY_HOLE   5.0
#define SKY_EXACT_B 40.0
#define BODY_PRE2   4.0
#define N_LENSED    N_BODY
#define BODY_WALK   4
#define BODY_SEGM   0.5
#define POLE_COS    0.95
vec3 toHole(vec3 p)   { return vec3(dot(p, HOLE_E1), dot(p, HOLE_E2), dot(p, HOLE_ND)) / RS_W; }
vec3 fromHole(vec3 h) { return (HOLE_E1 * h.x + HOLE_E2 * h.y + HOLE_ND * h.z) * RS_W; }
vec4 ringMoonBody(int s) {
    vec4 m = s == 0 ? u_rm0 : s == 1 ? u_rm1 : s == 2 ? u_rm2 : u_rm3;
    float k = 1.0 / max(u_ring.x, 1e-3);
    return vec4(fromHole(m.xyz * k), u_ring.w > 0.5 ? m.w * k * RS_W : 0.0);
}

float starVisibleLensed(int s, vec3 ro, float t) {
    vec3 ps = starPos(s, t); vec3 rs = ps - ro; float ds = length(rs); vec3 us = rs / ds;
    float tch = clamp(dot(-ro, us), 0.0, ds);
    vec3 perp = -ro - us * tch; float b = length(perp);
    vec3 u1 = us, bend = ro;
    float tb = 0.0;
    if (b > 1e-6 && tch > 0.0 && tch < ds) {
        float alpha = min(2.0 * RS_W / max(b, RS_W), 0.6);
        u1 = normalize(us - (perp / b) * tan(alpha));
        bend = ro + u1 * tch; tb = tch;
    }
    vec3 rs2 = ps - bend; float ds2 = length(rs2); vec3 u2 = rs2 / max(ds2, 1e-9);
    float as1 = ST_R[s] / ds, as2 = ST_R[s] / max(ds2, 1e-9), vis = 1.0;
    for (int i = N_STAR; i < N_BODY; i++) {
        vec4 bd = bodyCalc(i, t);
        vec3 rb = bd.xyz - ro; float db = length(rb);
        if (db >= ds) continue;
        float sep, as_, ab;
        if (db < tb) {
            ab = bd.w / db; as_ = as1;
            sep = acos(clamp(dot(u1, rb / db), -1.0, 1.0));
        } else {
            vec3 rb2 = bd.xyz - bend; float db2 = max(length(rb2), 1e-9);
            if (db2 >= ds2) continue;
            ab = bd.w / db2; as_ = as2;
            sep = acos(clamp(dot(u2, rb2 / db2), -1.0, 1.0));
        }
        if (sep >= as_ + ab) continue;
        vis *= 1.0 - discOverlap(as_, ab, sep) / (PI * as_ * as_);
    }
    return vis;
}
vec3 dirToHole(vec3 d)   { return vec3(dot(d, HOLE_E1), dot(d, HOLE_E2), dot(d, HOLE_ND)); }
vec3 dirFromHole(vec3 h) { return HOLE_E1 * h.x + HOLE_E2 * h.y + HOLE_ND * h.z; }
// @lib kn_geodesic begin (generated by tools/lib_sync.py from shaders/_lib/kn_geodesic.glsl -- edit that)
#ifndef KN_M
#define KN_M   0.5
#endif
#ifndef KN_A
#define KN_A   (0.997 * 0.5)
#endif
#ifndef KN_Q
#define KN_Q   (0.07 * 0.5)
#endif
#ifndef KN_TH_MIN
#define KN_TH_MIN 0.02
#endif
#ifndef PI
#define PI     3.14159265358979
#endif
#ifndef TAU
#define TAU    6.28318530717959
#endif

float katan2(float y, float x) {
    float t = atan(y, x);
    float c = cos(t), s = sin(t);
    return t + (y * c - x * s) / (x * c + y * s);
}
float katan(float y, float x) { return katan2(y, x); }
float katan(float x) { return katan2(x, 1.0); }
float kasin(float x) { return katan2(x, sqrt(max(1.0 - x * x, 0.0))); }
float kacos(float x) { return katan2(sqrt(max(1.0 - x * x, 0.0)), x); }

float RF(float x, float y, float z) {
    for (int i = 0; i < 5; i++) {
        float sx = sqrt(x), sy = sqrt(y), sz = sqrt(z);
        float l = sx * sy + sx * sz + sy * sz;
        x = 0.25 * (x + l); y = 0.25 * (y + l); z = 0.25 * (z + l);
    }
    float A = (x + y + z) / 3.0;
    float X = 1.0 - x / A, Y = 1.0 - y / A, Z = -(X + Y);
    float E2 = X * Y - Z * Z, E3 = X * Y * Z;
    return (1.0 - E2 / 10.0 + E3 / 14.0 + E2 * E2 / 24.0 - 3.0 * E2 * E3 / 44.0) / sqrt(A);
}
float RCpos(float x, float y) {
    float d = x - y;
    if (d >= 0.0) {
        float s2 = d / x;
        if (s2 < 0.05) return (1.0 + s2 * (1.0/3.0 + s2 * (0.2 + s2 * (1.0/7.0 + s2 * (1.0/9.0 + s2 / 11.0))))) / sqrt(x);
        float s = sqrt(s2);
        return 0.5 * log((1.0 + s) / (1.0 - s)) / (s * sqrt(x));
    }
    float w2 = -d / x;
    if (w2 < 0.05) return (1.0 - w2 * (1.0/3.0 - w2 * (0.2 - w2 * (1.0/7.0 - w2 * (1.0/9.0 - w2 / 11.0))))) / sqrt(x);
    return katan2(sqrt(-d), sqrt(x)) / sqrt(-d);
}
float RC(float x, float y) {
    if (y > 0.0) return RCpos(x, y);
    return sqrt(x / (x - y)) * RCpos(x - y, -y);
}
float RJpos(float x, float y, float z, float p) {
    float sum = 0.0, fac = 1.0;
    for (int i = 0; i < 5; i++) {
        float sx = sqrt(x), sy = sqrt(y), sz = sqrt(z);
        float l = sx * (sy + sz) + sy * sz;
        float al = p * (sx + sy + sz) + sx * sy * sz; al *= al;
        float be = p * (p + l) * (p + l);
        sum += fac * RCpos(al, be);
        fac *= 0.25;
        x = 0.25 * (x + l); y = 0.25 * (y + l); z = 0.25 * (z + l); p = 0.25 * (p + l);
    }
    float ave = 0.2 * (x + y + z + p + p);
    float dx = (ave - x) / ave, dy = (ave - y) / ave, dz = (ave - z) / ave, dp = (ave - p) / ave;
    float ea = dx * (dy + dz) + dy * dz, eb = dx * dy * dz, ec = dp * dp;
    float ed = ea - 3.0 * ec, ee = eb + 2.0 * dp * (ea - ec);
    const float C1 = 3.0 / 14.0, C2 = 1.0 / 3.0, C3 = 3.0 / 22.0, C4 = 3.0 / 26.0;
    const float C5 = 0.75 * C3, C6 = 1.5 * C4, C7 = 0.5 * C2, C8 = C3 + C3;
    return 3.0 * sum + fac * (1.0 + ed * (-C1 + C5 * ed - C6 * ee) + eb * (C7 + dp * (-C8 + dp * C4))
                              + dp * ea * (C2 - dp * C3) - C2 * dp * ec) / (ave * sqrt(ave));
}
float RJ(float x, float y, float z, float p) {
    if (p > 0.0) return RJpos(x, y, z, p);
    float xt = min(x, min(y, z)), zt = max(x, max(y, z)), yt = x + y + z - xt - zt;
    float a = 1.0 / (yt - p), b = a * (zt - yt) * (yt - xt), pt = yt + b;
    float rho = xt * zt / yt, tau = p * pt / yt;
    return a * (b * RJpos(xt, yt, zt, pt) + 3.0 * (RC(rho, tau) - RF(xt, yt, zt)));
}

float ellK(float m) { return RF(0.0, 1.0 - m, 1.0); }
float ellF(float phi, float m) {
    float j = floor(phi / PI + 0.5), p = phi - j * PI;
    float s = sin(p), c = cos(p);
    float inc = s * RF(c * c, 1.0 - m * s * s, 1.0);
    return inc + 2.0 * j * ellK(m);
}
float ellPi(float n, float phi, float m) {
    float j = floor(phi / PI + 0.5), p = phi - j * PI;
    float s = sin(p), c = cos(p), d2 = 1.0 - m * s * s;
    float inc = s * RF(c * c, d2, 1.0) + n / 3.0 * s * s * s * RJ(c * c, d2, 1.0, 1.0 - n * s * s);
    float comp = (j != 0.0) ? RF(0.0, 1.0 - m, 1.0) + n / 3.0 * RJ(0.0, 1.0 - m, 1.0, 1.0 - n) : 0.0;
    return inc + 2.0 * j * comp;
}

float ellPiMF_n(float n, float phi, float m) {
    float j = floor(phi / PI + 0.5), p = phi - j * PI;
    float s = sin(p), c = cos(p), d2 = 1.0 - m * s * s;
    float inc = s * s * s / 3.0 * RJ(c * c, d2, 1.0, 1.0 - n * s * s);
    float comp = (j != 0.0) ? RJ(0.0, 1.0 - m, 1.0, 1.0 - n) / 3.0 : 0.0;
    return inc + 2.0 * j * comp;
}

vec4 jacobi01K(float u, float m, float K) {
    float nper = floor(u / (2.0 * K) + 0.5);
    float ur = u - 2.0 * nper * K;
    float a0 = 1.0, b = sqrt(max(1.0 - m, 0.0));
    float a1 = 0.5 * (a0 + b), c1 = 0.5 * (a0 - b); b = sqrt(a0 * b);
    float a2 = 0.5 * (a1 + b), c2 = 0.5 * (a1 - b); b = sqrt(a1 * b);
    float a3 = 0.5 * (a2 + b), c3 = 0.5 * (a2 - b); b = sqrt(a2 * b);
    float a4 = 0.5 * (a3 + b), c4 = 0.5 * (a3 - b); b = sqrt(a3 * b);
    float a5 = 0.5 * (a4 + b), c5 = 0.5 * (a4 - b); b = sqrt(a4 * b);
    float a6 = 0.5 * (a5 + b), c6 = 0.5 * (a5 - b);
    float ph = 64.0 * a6 * ur;
    ph = 0.5 * (ph + kasin(clamp(c6 / a6 * sin(ph), -1.0, 1.0)));
    ph = 0.5 * (ph + kasin(clamp(c5 / a5 * sin(ph), -1.0, 1.0)));
    ph = 0.5 * (ph + kasin(clamp(c4 / a4 * sin(ph), -1.0, 1.0)));
    ph = 0.5 * (ph + kasin(clamp(c3 / a3 * sin(ph), -1.0, 1.0)));
    ph = 0.5 * (ph + kasin(clamp(c2 / a2 * sin(ph), -1.0, 1.0)));
    float ph1 = ph;
    ph = 0.5 * (ph + kasin(clamp(c1 / a1 * sin(ph), -1.0, 1.0)));
    float sn = sin(ph), cn = cos(ph);
    float dn = cn / cos(ph1 - ph);
    if (mod(nper, 2.0) != 0.0) { sn = -sn; cn = -cn; }
    return vec4(sn, cn, dn, ph + nper * PI);
}
vec4 jacobi01(float u, float m) { return jacobi01K(u, m, ellK(m)); }
float knKcache(float m) { return m >= 0.0 ? ellK(m) : ellK(-m / (1.0 - m)); }
vec4 jacobiK(float u, float m, float Kc) {
    if (m >= 0.0) return jacobi01K(u, m, Kc);
    float sq = sqrt(1.0 - m), mu = -m / (1.0 - m);
    vec4 J = jacobi01K(u * sq, mu, Kc);
    float base = katan(J.x, sq * J.y);
    float am = base + TAU * floor((J.w - base) / TAU + 0.5);
    float sn = sin(am), cn = cos(am);
    return vec4(sn, cn, sqrt(1.0 - m * sn * sn), am);
}
vec4 jacobi(float u, float m) { return jacobiK(u, m, knKcache(m)); }

vec2 cmul(vec2 a, vec2 b) { return vec2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x); }
vec2 csqrt(vec2 z) {
    float r = length(z);
    float re = sqrt(max(0.5 * (r + z.x), 0.0)), im = sqrt(max(0.5 * (r - z.x), 0.0));
    return vec2(re, z.y < 0.0 ? -im : im);
}
vec2 ccbrt(vec2 z) {
    float r = pow(length(z), 1.0 / 3.0), t = katan(z.y, z.x) / 3.0;
    return r * vec2(cos(t), sin(t));
}

struct KRay {
    float lam, eta, nur, nuth;
    float rs, cths, phs;
    int   rcase;
    bool  escapes;
    float gsky;
    float send;
    float r1, r2, r3, r4, im3, im2;
    float rk, rc, rX0;
    float rA, rB, g0;
    float up, um, thw, thX0, thm; bool vort; float h;
    float rKc, thKc, thK;
};

float knHorizon() { return KN_M + sqrt(KN_M * KN_M - KN_A * KN_A - KN_Q * KN_Q); }

void knZamo(float r, float th, vec3 n, out float lam, out float eta, out float Einf) {
    float a = KN_A, Q = KN_Q, M = KN_M;
    float s = sin(th), c = cos(th);
    float Sig = r * r + a * a * c * c;
    float Del = r * r - 2.0 * M * r + a * a + Q * Q;
    float A = (r * r + a * a) * (r * r + a * a) - a * a * Del * s * s;
    float alpha = sqrt(Sig * Del / A), omega = a * (2.0 * M * r - Q * Q) / A, varpi = sqrt(A / Sig) * s;
    float pt = 1.0 / alpha, pp = omega / alpha + n.z / varpi, pth = n.y / sqrt(Sig);
    float gtt = -(1.0 - (2.0 * M * r - Q * Q) / Sig);
    float gtp = -a * (2.0 * M * r - Q * Q) * s * s / Sig;
    float gpp = A * s * s / Sig;
    float E = -(gtt * pt + gtp * pp), L = gtp * pt + gpp * pp, pth_ = Sig * pth;
    float Qc = pth_ * pth_ + c * c * (L * L / (s * s) - a * a * E * E);
    lam = L / E; eta = Qc / (E * E); Einf = E;
}

KRay knSetup(float r, float th, float ph, vec3 n) {
    th = clamp(th, KN_TH_MIN, PI - KN_TH_MIN);
    KRay R;
    float a = KN_A, Q = KN_Q, M = KN_M;
    float Einf; knZamo(r, th, n, R.lam, R.eta, Einf); R.gsky = 1.0 / max(Einf, 1e-6);
    R.nur = n.x >= 0.0 ? 1.0 : -1.0; R.nuth = n.y >= 0.0 ? 1.0 : -1.0;
    R.rs = r; R.cths = cos(th); R.phs = ph;
    float lam = R.lam, eta = R.eta;
    float rp = knHorizon(), rstop = rp * (1.0 + 1e-4);
    float zeta = eta + (lam - a) * (lam - a);
    float A = a * a - eta - lam * lam, B = 2.0 * M * zeta, C = -a * a * eta - Q * Q * zeta;
    float P = -A * A / 12.0 - C;
    float Qd = -A * A * A / 108.0 + A * C / 3.0 - B * B / 8.0;
    float disc = Qd * Qd / 4.0 + P * P * P / 27.0;
    float xi0;
    if (disc >= 0.0) {
        float sq = sqrt(disc);
        xi0 = (sign(-Qd / 2.0 + sq) * pow(abs(-Qd / 2.0 + sq), 1.0 / 3.0)
             + sign(-Qd / 2.0 - sq) * pow(abs(-Qd / 2.0 - sq), 1.0 / 3.0)) - A / 3.0;
    } else {
        vec2 w = ccbrt(vec2(-Qd / 2.0, sqrt(-disc)));
        xi0 = 2.0 * w.x - A / 3.0;
    }
    for (int i = 0; i < 2; i++) {
        float g = ((xi0 + A) * xi0 + (A * A / 4.0 - C)) * xi0 - B * B / 8.0;
        float dg = (3.0 * xi0 + 2.0 * A) * xi0 + (A * A / 4.0 - C);
        xi0 -= g / dg;
    }
    float z = sqrt(max(xi0 * 0.5, 0.0));
    vec2 s1 = csqrt(vec2(-A / 2.0 - z * z + B / (4.0 * z), 0.0));
    vec2 s2 = csqrt(vec2(-A / 2.0 - z * z - B / (4.0 * z), 0.0));
    bool r4real = s2.y == 0.0, r2real = s1.y == 0.0;
    R.r1 = -z - s1.x; R.r2 = -z + s1.x; R.im2 = s1.y;
    R.r3 = z - s2.x;  R.r4 = z + s2.x;  R.im3 = s2.y;
    for (int i = 0; i < 2; i++) {
        if (r2real) { R.r1 -= (((R.r1 * R.r1 + A) * R.r1 + B) * R.r1 + C) / ((4.0 * R.r1 * R.r1 + 2.0 * A) * R.r1 + B);
                      R.r2 -= (((R.r2 * R.r2 + A) * R.r2 + B) * R.r2 + C) / ((4.0 * R.r2 * R.r2 + 2.0 * A) * R.r2 + B); }
        if (r4real) { R.r3 -= (((R.r3 * R.r3 + A) * R.r3 + B) * R.r3 + C) / ((4.0 * R.r3 * R.r3 + 2.0 * A) * R.r3 + B);
                      R.r4 -= (((R.r4 * R.r4 + A) * R.r4 + B) * R.r4 + C) / ((4.0 * R.r4 * R.r4 + 2.0 * A) * R.r4 + B); }
    }
    R.rcase = r4real ? 2 : (r2real ? 3 : 4);
    if (r4real && R.r3 > rp && r < R.r3) R.rcase = 1;
    if (R.rcase == 2) {
        float r31 = R.r3 - R.r1, r41 = R.r4 - R.r1, r32 = R.r3 - R.r2, r42 = R.r4 - R.r2;
        R.rk = r32 * r41 / (r31 * r42);
        R.rc = 0.5 * sqrt(r31 * r42);
        float x2s = sqrt(max((r - R.r4) * r31 / ((r - R.r3) * r41), 0.0));
        float Fs = ellF(kasin(min(x2s, 1.0)), R.rk);
        R.rX0 = R.nur * Fs;
        float Finf = ellF(kasin(sqrt(r31 / r41)), R.rk);
        bool inside = R.r4 < rstop;
        float x2h = sqrt(max((max(rstop, R.r4) - R.r4) * r31 / ((max(rstop, R.r4) - R.r3) * r41), 0.0));
        float Fh = inside ? ellF(kasin(min(x2h, 1.0)), R.rk) : 0.0;
        bool cap = inside && R.nur > 0.0;
        R.send = cap ? (R.rX0 - Fh) / R.rc : (R.rX0 + Finf) / R.rc;
        R.escapes = !cap;
    } else if (R.rcase == 3) {
        float b1 = R.r4, a1 = abs(R.im3);
        R.rA = sqrt(a1 * a1 + (b1 - R.r2) * (b1 - R.r2));
        R.rB = sqrt(a1 * a1 + (b1 - R.r1) * (b1 - R.r1));
        float r21 = R.r2 - R.r1;
        R.rk = ((R.rA + R.rB) * (R.rA + R.rB) - r21 * r21) / (4.0 * R.rA * R.rB);
        R.rc = sqrt(R.rA * R.rB);
        float x3s = (R.rA * (r - R.r1) - R.rB * (r - R.r2)) / (R.rA * (r - R.r1) + R.rB * (r - R.r2));
        float x3h = (R.rA * (rstop - R.r1) - R.rB * (rstop - R.r2)) / (R.rA * (rstop - R.r1) + R.rB * (rstop - R.r2));
        float Fs = ellF(kacos(clamp(x3s, -1.0, 1.0)), R.rk);
        float Fh = ellF(kacos(clamp(x3h, -1.0, 1.0)), R.rk);
        float Finf = ellF(kacos(clamp((R.rA - R.rB) / (R.rA + R.rB), -1.0, 1.0)), R.rk);
        R.rX0 = R.nur * Fs;
        bool cap = R.nur > 0.0;
        R.send = cap ? (Fs - Fh) / R.rc : (Finf - Fs) / R.rc;
        R.escapes = !cap;
    } else if (R.rcase == 4) {
        float b1 = R.r4, a1 = abs(R.im3), b2 = R.r2, a2 = abs(R.im2);
        float Cc = sqrt((a1 - a2) * (a1 - a2) + (b1 - b2) * (b1 - b2));
        float Dd = sqrt((a1 + a2) * (a1 + a2) + (b1 - b2) * (b1 - b2));
        R.rk = 4.0 * Cc * Dd / ((Cc + Dd) * (Cc + Dd));
        R.g0 = sqrt(max((4.0 * a2 * a2 - (Cc - Dd) * (Cc - Dd)) / ((Cc + Dd) * (Cc + Dd) - 4.0 * a2 * a2), 0.0));
        R.rc = 0.5 * (Cc + Dd);
        float Fs = ellF(katan((r - b2) / a2) + katan(R.g0), R.rk);
        float Fh = ellF(katan((rstop - b2) / a2) + katan(R.g0), R.rk);
        float Finf = ellF(0.5 * PI + katan(R.g0), R.rk);
        R.rX0 = Fs;
        bool cap = R.nur > 0.0;
        R.send = cap ? (Fs - Fh) / R.rc : (Finf - Fs) / R.rc;
        R.escapes = !cap;
    } else {
        float r31 = R.r3 - R.r1, r41 = R.r4 - R.r1, r32 = R.r3 - R.r2, r42 = R.r4 - R.r2;
        R.rk = r32 * r41 / (r31 * r42);
        R.rc = 0.5 * sqrt(r31 * r42);
        float x1s = sqrt(clamp(r31 * (r - R.r2) / (r32 * (r - R.r1)), 0.0, 1.0));
        float Fs = ellF(kasin(x1s), R.rk);
        R.rX0 = Fs;
        float x1h = sqrt(clamp(r31 * (rstop - R.r2) / (r32 * (rstop - R.r1)), 0.0, 1.0));
        float Fh = (rstop > R.r2) ? ellF(kasin(x1h), R.rk) : 0.0;
        float K = ellK(R.rk);
        R.send = (R.nur > 0.0) ? (Fs - Fh) / R.rc : (2.0 * K - Fh - Fs) / R.rc;
        R.escapes = false;
    }
    float dth = 0.5 * (1.0 - (eta + lam * lam) / (a * a));
    float root = sqrt(dth * dth + eta / (a * a));
    if (dth < 0.0) { R.um = dth - root; R.up = -eta / (a * a) / R.um; }
    else           { R.up = dth + root; R.um = (R.up != 0.0) ? -eta / (a * a) / R.up : dth - root; }
    R.vort = eta < 0.0; R.h = R.cths >= 0.0 ? 1.0 : -1.0;
    if (!R.vort) {
        R.thw = sqrt(-R.um * a * a); R.thm = R.up / R.um;
        float Gs = -ellF(kasin(clamp(R.cths / sqrt(R.up), -1.0, 1.0)), R.thm) / R.thw;
        R.thX0 = R.thw * R.nuth * Gs;
    } else {
        R.thw = sqrt(R.um * a * a); R.thm = 1.0 - R.up / R.um;
        float ups = kasin(sqrt(clamp((R.cths * R.cths - R.um) / (R.up - R.um), 0.0, 1.0)));
        float Gs = -R.h * ellF(ups, R.thm) / R.thw;
        R.thX0 = R.thw * R.nuth * Gs;
    }
    R.rKc = knKcache(R.rk); R.thKc = knKcache(R.thm); R.thK = ellK(R.thm);
    return R;
}

float knR(KRay R, float tau) {
    if (R.rcase == 1) {
        float X = R.rX0 + R.rc * R.nur * tau;
        float sn = jacobiK(X, R.rk, R.rKc).x, s2 = sn * sn;
        float r31 = R.r3 - R.r1, r32 = R.r3 - R.r2;
        return (R.r2 * r31 - R.r1 * r32 * s2) / (r31 - r32 * s2);
    } else if (R.rcase == 2) {
        float X = R.rX0 + R.rc * tau;
        float sn = jacobiK(X, R.rk, R.rKc).x, s2 = sn * sn;
        float r31 = R.r3 - R.r1, r41 = R.r4 - R.r1;
        return (R.r4 * r31 - R.r3 * r41 * s2) / (r31 - r41 * s2);
    } else if (R.rcase == 3) {
        float X = R.rX0 + R.rc * tau;
        float cn = jacobiK(X, R.rk, R.rKc).y;
        return ((R.rB * R.r2 - R.rA * R.r1) + (R.rB * R.r2 + R.rA * R.r1) * cn) / ((R.rB - R.rA) + (R.rB + R.rA) * cn);
    } else {
        float X = R.rX0 + R.rc * R.nur * tau;
        vec4 J = jacobiK(X, R.rk, R.rKc);
        float sc = J.x / J.y;
        return -abs(R.im2) * (R.g0 - sc) / (1.0 + R.g0 * sc) - R.r4;
    }
}
float knCosTh(KRay R, float tau) {
    vec4 J = jacobiK(R.thX0 + R.thw * tau, R.thm, R.thKc);
    return R.vort ? R.h * sqrt(abs(R.um)) * J.z : -R.nuth * sqrt(abs(R.up)) * J.x;
}

#ifndef KN_REANCHOR
#define KN_REANCHOR 8
#endif
vec3 jAdd(vec3 a, vec3 d, float m) {
    float inv = 1.0 / (1.0 - m * a.x * a.x * d.x * d.x);
    vec3 o = vec3(a.x * d.y * d.z + d.x * a.y * a.z,
                  a.y * d.y - a.x * a.z * d.x * d.z,
                  a.z * d.z - m * a.x * a.y * d.x * d.y) * inv;
    o.xy *= inversesqrt(dot(o.xy, o.xy));
    return o;
}
float knRateXr(KRay R) { return (R.rcase == 1 || R.rcase == 4) ? R.rc * R.nur : R.rc; }
float knRfromJ(KRay R, vec3 J) {
    if (R.rcase == 1) {
        float s2 = J.x * J.x, r31 = R.r3 - R.r1, r32 = R.r3 - R.r2;
        return (R.r2 * r31 - R.r1 * r32 * s2) / (r31 - r32 * s2);
    } else if (R.rcase == 2) {
        float s2 = J.x * J.x, r31 = R.r3 - R.r1, r41 = R.r4 - R.r1;
        return (R.r4 * r31 - R.r3 * r41 * s2) / (r31 - r41 * s2);
    } else if (R.rcase == 3) {
        float cn = J.y;
        return ((R.rB * R.r2 - R.rA * R.r1) + (R.rB * R.r2 + R.rA * R.r1) * cn) / ((R.rB - R.rA) + (R.rB + R.rA) * cn);
    }
    float sc = J.x / J.y;
    return -abs(R.im2) * (R.g0 - sc) / (1.0 + R.g0 * sc) - R.r4;
}
float knCosThFromJ(KRay R, vec3 J) {
    return R.vort ? R.h * sqrt(abs(R.um)) * J.z : -R.nuth * sqrt(abs(R.up)) * J.x;
}
struct KStep { vec3 Jr, Jt, dr, dt; float tau, tau0, dtau; int n; };
KStep knStepAt(KRay R, float tau, float dtau) {
    KStep S;
    float ar = knRateXr(R);
    S.Jr = jacobiK(R.rX0 + ar * tau, R.rk, R.rKc).xyz;  S.Jt = jacobiK(R.thX0 + R.thw * tau, R.thm, R.thKc).xyz;
    S.dr = jacobiK(ar * dtau, R.rk, R.rKc).xyz;         S.dt = jacobiK(R.thw * dtau, R.thm, R.thKc).xyz;
    S.tau = tau; S.tau0 = tau; S.dtau = dtau; S.n = 0;
    return S;
}
void knStepNext(KRay R, inout KStep S) {
    S.n++; S.tau = S.tau0 + float(S.n) * S.dtau;
    if (S.n % KN_REANCHOR == 0) {
        float ar = knRateXr(R);
        S.Jr = jacobiK(R.rX0 + ar * S.tau, R.rk, R.rKc).xyz; S.Jt = jacobiK(R.thX0 + R.thw * S.tau, R.thm, R.thKc).xyz;
    } else {
        S.Jr = jAdd(S.Jr, S.dr, R.rk); S.Jt = jAdd(S.Jt, S.dt, R.thm);
    }
}
float knStepR(KRay R, KStep S) { return knRfromJ(R, S.Jr); }
float knStepCosTh(KRay R, KStep S) { return knCosThFromJ(R, S.Jt); }

float knR1(float al, float phi, float j) {
    float a2 = al * al, p1 = sqrt((a2 - 1.0) / (j + (1.0 - j) * a2));
    float s = sin(phi), dn = sqrt(1.0 - j * s * s);
    float f1 = 0.5 * p1 * log(abs((p1 * dn + s) / (p1 * dn - s)));
    return (ellPi(a2 / (a2 - 1.0), phi, j) - al * f1) / (1.0 - a2);
}
float knS1(float al, float phi, float j) {
    float a2 = al * al, p2 = sqrt((1.0 + a2) / (1.0 - j + a2));
    float dn = sqrt(1.0 - j * sin(phi) * sin(phi));
    float f2 = 0.5 * p2 * log(abs((1.0 - p2) / (1.0 + p2) * (1.0 + p2 * dn) / (1.0 - p2 * dn)));
    return (ellF(phi, j) + a2 * ellPi(1.0 + a2, phi, j) - al * f2) / (1.0 + a2);
}

vec4 gKnDbg = vec4(0.0);
float knLamPiPolar(KRay R, float phi) {
    float m = R.thm, sa = KN_A * sqrt(-R.um);
    float j = floor(phi / PI + 0.5), p = phi - j * PI;
    float D = sqrt(1.0 - m * sin(p) * sin(p));
    float psi = katan2(R.lam * sin(p), sa * D * cos(p));
    return R.lam * (ellF(phi, m) - ellPi(1.0 / R.um, phi, m)) + sa * (psi + j * PI * sign(R.lam));
}
float knDPhi(KRay R, float tau) {
    float a = KN_A, Q = KN_Q, M = KN_M;
    float rp = knHorizon(), rm = KN_M - sqrt(KN_M * KN_M - a * a - Q * Q);
    float Ap = a * (2.0 * M * rp - Q * Q - a * R.lam) / (rp - rm);
    float Am = -a * (2.0 * M * rm - Q * Q - a * R.lam) / (rp - rm);
    float X = R.thX0 + R.thw * tau;
    float LG;
    if (R.vort) {
        float n = (R.up - R.um) / (1.0 - R.um);
        LG = R.lam * (ellPi(n, jacobiK(X, R.thm, R.thKc).w, R.thm) - ellPi(n, jacobiK(R.thX0, R.thm, R.thKc).w, R.thm)) / (R.thw * (1.0 - R.um));
    } else {
        LG = (knLamPiPolar(R, jacobiK(X, R.thm, R.thKc).w) - knLamPiPolar(R, jacobiK(R.thX0, R.thm, R.thKc).w)) / R.thw;
    }
    float I[2];
    float rr[2]; rr[0] = rp; rr[1] = rm;
    if (R.rcase == 1) {
        float r31 = R.r3 - R.r1, r32 = R.r3 - R.r2, r21 = R.r2 - R.r1;
        float ph = jacobiK(R.rX0 + R.rc * R.nur * tau, R.rk, R.rKc).w, ph0 = jacobiK(R.rX0, R.rk, R.rKc).w;
        for (int i = 0; i < 2; i++) {
            float bp = R.r2 - rr[i];
            float nn = (R.r1 - rr[i]) * r32 / (bp * r31);
            float Q = ellPiMF_n(nn, ph, R.rk) - ellPiMF_n(nn, ph0, R.rk);
            I[i] = tau / bp - r32 * r21 / (r31 * bp * bp * R.nur * R.rc) * Q;
        }
    } else if (R.rcase == 2) {
        float r31 = R.r3 - R.r1, r41 = R.r4 - R.r1, r42 = R.r4 - R.r2, r43 = R.r4 - R.r3;
        float ph = jacobiK(R.rX0 + R.rc * tau, R.rk, R.rKc).w, ph0 = jacobiK(R.rX0, R.rk, R.rKc).w;
        for (int i = 0; i < 2; i++) {
            float r3_ = rr[i] - R.r3, r4_ = rr[i] - R.r4;
            float nn = r3_ * r41 / (r4_ * r31);
            float Q = ellPiMF_n(nn, ph, R.rk) - ellPiMF_n(nn, ph0, R.rk);
            I[i] = -tau / r4_ - 2.0 / sqrt(r31 * r42) * r43 * r41 / (r4_ * r4_ * r31) * Q;
        }
    } else if (R.rcase == 3) {
        float ph = jacobiK(R.rX0 + R.rc * tau, R.rk, R.rKc).w, ph0 = jacobiK(R.rX0, R.rk, R.rKc).w;
        float r21 = R.r2 - R.r1;
        for (int i = 0; i < 2; i++) {
            float ra = rr[i] - R.r2, rb = rr[i] - R.r1;
            if (abs(R.rB * ra - R.rA * rb) < 1e-3 * (R.rB * ra + R.rA * rb)) ra *= 1.0 + 2e-3;
            float al = (R.rB * ra + R.rA * rb) / (R.rB * ra - R.rA * rb);
            float Pt = 2.0 * r21 * R.rc / (R.rB * ra - R.rA * rb) * (knR1(al, ph, R.rk) - knR1(al, ph0, R.rk));
            I[i] = -((R.rB + R.rA) * tau + Pt) / (R.rB * ra + R.rA * rb);
        }
    } else {
        float a2_ = abs(R.im2), b1_ = R.r4, g0 = R.g0;
        float ph = jacobiK(R.rX0 + R.rc * R.nur * tau, R.rk, R.rKc).w, ph0 = jacobiK(R.rX0, R.rk, R.rKc).w;
        for (int i = 0; i < 2; i++) {
            float x4 = (rr[i] + b1_) / a2_;
            float gpm = (g0 * x4 - 1.0) / (g0 + x4);
            float dS = knS1(gpm, ph, R.rk) - knS1(gpm, ph0, R.rk);
            I[i] = g0 / (a2_ * (1.0 - g0 * x4)) * tau + R.nur * (1.0 + g0 * g0) * dS / (a2_ * (g0 + x4) * (g0 * x4 - 1.0) * R.rc);
        }
    }
    gKnDbg = vec4(LG, I[0], I[1], float(R.rcase) + (R.vort ? 10.0 : 0.0));
    return Ap * I[0] + Am * I[1] + LG;
}

float knCrossTau(KRay R, int i) {
    if (R.vort) return 1.0;
    float K2 = 2.0 * R.thK;
    float jf = floor(R.thX0 / K2);
    if (jf * K2 >= R.thX0) jf -= 1.0;
    float tau = ((jf - float(i)) * K2 - R.thX0) / R.thw;
    return (-tau < R.send) ? tau : 1.0;
}

float knPhiRate(KRay R, float r, float c) {
    float a = KN_A, Q = KN_Q, M = KN_M;
    float Del = r * r - 2.0 * M * r + a * a + Q * Q;
    float s2 = max(1.0 - c * c, 1e-4);
    return a * (2.0 * M * r - Q * Q - a * R.lam) / Del + R.lam / s2;
}
vec2 knTauAtR(KRay R, float r0) {
    vec2 out2 = vec2(1.0);
    if (R.rcase == 2) {
        if (r0 < R.r4) return out2;
        float r31 = R.r3 - R.r1, r41 = R.r4 - R.r1;
        float s0 = sqrt(clamp(r31 * (r0 - R.r4) / (r41 * (r0 - R.r3)), 0.0, 1.0));
        float F0 = ellF(kasin(s0), R.rk);
        out2 = vec2((F0 - R.rX0) / R.rc, (-F0 - R.rX0) / R.rc);
    } else if (R.rcase == 3) {
        float x3 = (R.rA * (r0 - R.r1) - R.rB * (r0 - R.r2)) / (R.rA * (r0 - R.r1) + R.rB * (r0 - R.r2));
        float F0 = ellF(kacos(clamp(x3, -1.0, 1.0)), R.rk);
        out2 = vec2((F0 - R.rX0) / R.rc, (-F0 - R.rX0) / R.rc);
    } else if (R.rcase == 4) {
        float X = ellF(katan((r0 - R.r2) / abs(R.im2)) + katan(R.g0), R.rk);
        out2 = vec2((X - R.rX0) / (R.rc * R.nur), 1.0);
    }
    if (!(out2.x < 0.0 && -out2.x < R.send)) out2.x = 1.0;
    if (!(out2.y < 0.0 && -out2.y < R.send)) out2.y = 1.0;
    return out2;
}
// @lib kn_geodesic end
// @lib kn_disk begin (generated by tools/lib_sync.py from shaders/_lib/kn_disk.glsl -- edit that)
uniform sampler2D u_kntable;
#ifndef DISK_ON
#define DISK_ON      1
#endif
#ifndef DISK_RIN
#define DISK_RIN     0.5726
#endif
#ifndef DISK_ROUT
#define DISK_ROUT    20.0
#endif
#ifndef DISK_ORDERS
#define DISK_ORDERS  4
#endif
#ifndef DISK_ALPHA
#define DISK_ALPHA   1.0
#endif
#ifndef DISK_TPEAK
#define DISK_TPEAK   6500.0
#endif
#ifndef DISK_GAIN
#define DISK_GAIN    3.0
#endif
#ifndef DISK_TONE_K
#define DISK_TONE_K  40.0
#endif
#ifndef DISK_TEX
#define DISK_TEX     0.35
#endif
#ifndef DISK_TIME
#define DISK_TIME    2.0
#endif
#ifndef TAB_RIN
#define TAB_RIN      0.572600
#endif
#ifndef TAB_ROUT
#define TAB_ROUT     20.0
#endif

vec3 kelvinToRgb(float k) {
    k = clamp(k, 1000.0, 40000.0) * 0.01;
    float r = (k <= 66.0) ? 255.0 : 329.698727446 * pow(max(k - 60.0, 1e-3), -0.1332047592);
    float g = (k <= 66.0) ? 99.4708025861 * log(max(k, 1.0)) - 161.1195681661
                          : 288.1221695283 * pow(max(k - 60.0, 1e-3), -0.0755148492);
    float b = (k >= 66.0) ? 255.0 : (k <= 19.0) ? 0.0 : 138.5177312231 * log(max(k - 10.0, 1e-3)) - 305.0447927307;
    return clamp(vec3(r, g, b) / 255.0, 0.0, 1.0);
}
float dHash(vec3 p) { p = fract(p * vec3(0.1031, 0.1030, 0.0973)); p += dot(p, p.yxz + 33.33); return fract((p.x + p.y) * p.z); }
float dNoise(vec3 p) {
    vec3 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(dHash(i), dHash(i + vec3(1, 0, 0)), f.x), mix(dHash(i + vec3(0, 1, 0)), dHash(i + vec3(1, 1, 0)), f.x), f.y),
               mix(mix(dHash(i + vec3(0, 0, 1)), dHash(i + vec3(1, 0, 1)), f.x), mix(dHash(i + vec3(0, 1, 1)), dHash(i + vec3(1, 1, 1)), f.x), f.y), f.z);
}
float diskTex(float r, float ph, float Om, float t) {
    float P = 6.0;
    float acc = 0.0;
    for (int k = 0; k < 2; k++) {
        float tk = mod(t + float(k) * 0.5 * P, P);
        float w = 1.0 - abs(2.0 * tk / P - 1.0);
        float pc = ph - Om * tk;
        vec3 q = vec3(cos(pc) * 3.0, sin(pc) * 3.0, log(r) * 9.0 + float(k) * 17.0);
        float n = 0.6 * dNoise(q) + 0.3 * dNoise(q * 2.1) + 0.1 * dNoise(q * 4.3);
        acc += w * n;
    }
    return acc;
}
vec3 diskEmit(float r, float ph, float lam, float t) {
    float v = (log(r) - log(TAB_RIN)) / (log(TAB_ROUT) - log(TAB_RIN));
    vec4 T = texture(u_kntable, vec2(clamp(v, 0.0, 1.0), 0.5));
    float g = 1.0 / (T.y * (1.0 - T.x * lam));
    float F = max(T.z, 0.0);
    float tex = 1.0 + DISK_TEX * 2.0 * (diskTex(r, ph, T.x, t) - 0.5);
    vec3 c = kelvinToRgb(g * DISK_TPEAK * pow(F, 0.25));
    vec3 e = c * (g * g * g * g) * F * tex * DISK_GAIN;
    float L = max(max(e.r, e.g), max(e.b, 1e-6));
    return e * (log(1.0 + DISK_TONE_K * L) / (log(1.0 + DISK_TONE_K) * L));
}

#ifndef DISK_LOOK
#define DISK_LOOK    2
#endif
#if DISK_LOOK == 4
uniform sampler3D u_diskvol;
float gVolLod = 0.0;
#ifndef VOL_ABS
#define VOL_ABS      0
#endif
#ifndef VOL_RIN
#define VOL_RIN      2.0
#endif
#ifndef VOL_ROUT
#define VOL_ROUT     12.0
#endif
#ifndef VOL_U0
#define VOL_U0       0.16
#endif
#ifndef VOL_U1
#define VOL_U1       0.90
#endif
#ifndef VOL_ZMAX
#define VOL_ZMAX     2.0
#endif
#ifndef VOL_GAIN
#define VOL_GAIN     2.5
#endif
#endif
#ifndef KL_THIN
#define KL_THIN      0.75
#endif
#ifndef KL_HOPPER
#define KL_HOPPER    0.24
#endif
#ifndef KL_DARK
#define KL_DARK      0.5
#endif
#ifndef KL_REDDEN
#define KL_REDDEN    0.3
#endif
#ifndef KL_BB_EXP
#define KL_BB_EXP    0.5
#endif
#ifndef KL_RS_COL
#define KL_RS_COL    0.75
#endif
#ifndef KL_RS_INT
#define KL_RS_INT    3.0
#endif
#ifndef KL_SHIFTMAX
#define KL_SHIFTMAX  1.0
#endif
#ifndef KL_PR_BOOST
#define KL_PR_BOOST  7.0
#endif
#ifndef KL_PR_TEMP
#define KL_PR_TEMP   2.0
#endif
#ifndef KL_PR_O1
#define KL_PR_O1     0.0
#endif
#ifndef KL_TIME
#define KL_TIME      0.6
#endif
#ifndef KL_PEAKT
#define KL_PEAKT     9000.0
#endif
#ifndef KL_DIRY
#define KL_DIRY      0.5
#endif
#ifndef KL_NY
#define KL_NY        12
#endif
#ifndef KL_DETAIL
#define KL_DETAIL    1.5
#endif
#ifndef KV_DIFF
#define KV_DIFF      1
#endif
#ifndef KV_ROT_P
#define KV_ROT_P     12.0
#endif
#ifndef SPLIT_N
#define SPLIT_N      5
#endif
#ifndef SPLIT_SIGMA
#define SPLIT_SIGMA  0.55
#endif
#ifndef SPLIT_GAIN
#define SPLIT_GAIN   0.35
#endif
#ifndef KV_SS_MIN
#define KV_SS_MIN    3
#endif
#ifndef KV_SS
#define KV_SS        2
#endif
#ifndef KL_COS_MIN
#define KL_COS_MIN   0.08
#endif
#ifndef KL_T_SLOPE
#define KL_T_SLOPE   0.6
#endif
#ifndef KL_GAIN
#define KL_GAIN      3.0
#endif
#ifndef KL_OPAQ
#define KL_OPAQ      1.0
#endif
#ifndef KL_DILUTE
#define KL_DILUTE    1.5873
#endif

float klCubic(float x) { return 3.0 * x * x - 2.0 * x * x * x; }
float klPerlin(vec3 P) {
    vec3 i = floor(P), f = fract(P);
    float Sx = klCubic(f.x), Sy = klCubic(f.y), Sz = klCubic(f.z);
    #define KLH(o) (2.0 * fract(sin(dot(i + o, vec3(12.9898, 78.233, 213.765))) * 43758.5453) - 1.0)
    float v000 = KLH(vec3(0, 0, 0)), v100 = KLH(vec3(1, 0, 0)), v010 = KLH(vec3(0, 1, 0)), v110 = KLH(vec3(1, 1, 0));
    float v001 = KLH(vec3(0, 0, 1)), v101 = KLH(vec3(1, 0, 1)), v011 = KLH(vec3(0, 1, 1)), v111 = KLH(vec3(1, 1, 1));
    #undef KLH
    return mix(mix(mix(v000, v100, Sx), mix(v010, v110, Sx), Sy), mix(mix(v001, v101, Sx), mix(v011, v111, Sx), Sy), Sz);
}
float klSoftSat(float x) { return 1.0 - 1.0 / (max(x, 0.0) + 1.0); }
float klDiskNoise(vec3 P, float s0, float s1, float con) {
    float acc = 10.0;
    int i0 = int(floor(s0)), i1 = int(ceil(s1));
    for (int d = 0; d < i1 - i0; d++) {
        float fi = float(i0 + d);
        float w = max(0.0, min(s1, fi + 1.0) - max(s0, fi));
        if (w <= 0.0) continue;
        acc *= 1.0 + 0.1 * klPerlin(pow(3.0, fi) * P) * w;
    }
    return log(1.0 + pow(0.1 * acc, con));
}
float klShape(float x, float A, float B) {
    float k = pow(A + B, A + B) / (pow(A, A) * pow(B, B));
    return k * pow(max(x, 0.0), A) * pow(max(1.0 - x, 0.0), B);
}
vec3 klKelvin(float K) {
    if (K < 400.01) return vec3(0.0);
    float Te = (K - 6500.0) / (6500.0 * K * 2.2);
    vec3 c = vec3(exp(2.05539304e4 * Te), exp(2.63463675e4 * Te), exp(3.30145739e4 * Te));
    float s = 1.0 / max(max(1.5 * c.r, c.g), c.b);
    if (K < 1000.0) s *= (K - 400.0) / 600.0;
    return c * s;
}
float klWrap(float a) { return a - TAU * floor((a + PI) / TAU); }
float klSpiral(float r) {
    float u = sqrt(max(r, 1e-6)), k3 = KN_A * 0.70710678;
    float c = sign(k3) * pow(abs(k3), 0.33333333);
    return (5.6568542 / c) * (0.5 * log(max(1e-9, (r - c * u + c * c) / max(1e-9, (u + c) * (u + c))))
            + 1.7320508 * (atan(2.0 * u - c, 1.7320508 * c) - 1.5707963));
}
vec3 kvCrossSlope(KRay R, float r) {
    float a = KN_A, Q = KN_Q, M = KN_M;
    float Del = r * r - 2.0 * M * r + a * a + Q * Q;
    float P = r * r + a * a - a * R.lam;
    float Rr = max(P * P - Del * (R.eta + (R.lam - a) * (R.lam - a)), 0.0);
    float rate = a * (2.0 * M * r - Q * Q - a * R.lam) / Del + R.lam;
    float dz = max(r * sqrt(max(R.eta, 0.0)), 1e-6);
    float cosA = dz / max(sqrt(Rr + dz * dz + r * r * rate * rate), 1e-6);
    return vec3(cosA, sqrt(Rr) / dz, rate / dz);
}
vec4 diskEmitKNs(float r, float ph, float lam, float shell, float t, vec3 slope, float jit) {
    float cosA = slope.x;
    float v = (log(r) - log(TAB_RIN)) / (log(TAB_ROUT) - log(TAB_RIN));
    vec4 T = texture(u_kntable, vec2(clamp(v, 0.0, 1.0), 0.5));
    float g = 1.0 / (T.y * (1.0 - T.x * lam));
    float F = max(T.z, 0.0);
    float Rin = DISK_RIN, Rout = DISK_ROUT;
    float et = t;
    float gthin = KL_THIN + max(0.0, (r - 3.0) * KL_HOPPER);
    float nl = max(0.0, 2.0 - 0.6 * gthin);
    float x = (r - Rin) / max(1e-6, Rout - Rin);
    float ap = max(1.0, (Rout - Rin) / 10.0);
    float er = (ap == 1.0) ? x : (-1.0 + sqrt(max(0.0, 1.0 + 4.0 * ap * ap * x - 4.0 * x * ap))) / (2.0 * ap - 2.0);
    float dens = klShape(er, 0.9, 1.5);
    float posTh = klWrap(-klSpiral(r) - ph);
    float posLog = klWrap(-2.0 * log(max(r, 1e-6)) - ph);
    float lm = 0.91 * log(1.0 + (0.06 / 0.91 * max(0.0, min(1000.0, r) - 10.0)));
    float cm = 80.0 * log(1.0 + (0.1 * 0.06 * max(0.0, r - 10.0)));
    float rk = 0.02 * pow(Rout, 0.7);
    float tk = 0.4 + 0.6 * clamp(gthin - 0.5, 0.0, 2.5) / 2.5;
    float PT = max(1e-6, gthin * dens * (tk + (1.0 - tk) * klSoftSat(klDiskNoise(vec3(1.5 * posLog, r + 0.25 / 3.0 * et, 0.0), -0.7 + nl, 1.3 + nl, 80.0))));
    float tex = 0.0, texA = 0.0;
    for (int k = 0; k < KL_NY; k++) {
        float zf = -1.0 + (2.0 * float(k) + 2.0 * jit) / float(KL_NY);
        float yf = abs(zf);
        float y = zf * PT;
        float slantK = cosA / max(cosA, KL_COS_MIN);
        float rs_ = max(r + y * slope.y * slantK, 0.3);
        float phs = ph + y * slope.z * slantK;
        float posLogS = klWrap(-2.0 * log(rs_) - phs);
        float n = 0.0;
        for (int kc = 0; kc <= KV_DIFF; kc++) {
            float tk = (KV_DIFF == 1) ? mod(et + float(kc) * 0.5 * KV_ROT_P, KV_ROT_P) : 0.0;
            float wk = (KV_DIFF == 1) ? 1.0 - abs(2.0 * tk / KV_ROT_P - 1.0) : 1.0;
#if DISK_LOOK == 4
            float phiRot = phs - T.x * tk;
            float vu = (VOL_ABS == 1) ? clamp((rs_ - VOL_RIN) / (VOL_ROUT - VOL_RIN), 0.0, 1.0)
                                      : mix(VOL_U0, VOL_U1, clamp((rs_ - Rin) / max(Rout - Rin, 1e-6), 0.0, 1.0));
            vec3 vuv = vec3(vu, fract(-phiRot / TAU), clamp(0.5 + 0.5 * (y / max(gthin, 1e-3)) / VOL_ZMAX, 0.0, 1.0));
            float nk = textureLod(u_diskvol, vuv, gVolLod).r * VOL_GAIN;
#else
            float posThS = klWrap(-klSpiral(rs_) - (phs - T.x * tk));
            float nk = klDiskNoise(vec3(0.1 * (rs_ + 0.25 / 3.0 * et), 0.1 * y, rk * posThS), nl + 2.0 - lm, nl + 4.0 - lm + KL_DETAIL, 80.0 - cm);
            if (posThS + PI < 0.1 * PI) {
                float w = (posThS + PI) / (0.1 * PI);
                nk = w * nk + (1.0 - w) * klDiskNoise(vec3(0.1 * (rs_ + 0.25 / 3.0 * et), 0.1 * y, rk * (posThS + TAU)), nl + 2.0 - lm, nl + 4.0 - lm + KL_DETAIL, 80.0 - cm);
            }
#endif
            n += wk * nk;
        }
#if DISK_LOOK != 4
        if (rs_ > max(0.15379 * Rout, 0.15379 * 64.0)) {
            float tr = rs_ * 4.65114e-6 - 0.1 / 3.0 * et;
            float sp = klDiskNoise(vec3(0.1 * (tr - 0.08 * Rout * posLogS), 0.1 * y, rk * posLogS), nl + 2.0 - lm, nl + 3.0 - lm, 80.0 - cm);
            if (posLogS + PI < 0.1 * PI) {
                float w = (posLogS + PI) / (0.1 * PI);
                sp = w * sp + (1.0 - w) * klDiskNoise(vec3(0.1 * (tr - 0.08 * Rout * (posLogS + TAU)), 0.1 * y, rk * (posLogS + TAU)), nl + 2.0 - lm, nl + 3.0 - lm, 80.0 - cm);
            }
            n *= mix(1.0, clamp(0.7 * sp * 1.5 - 0.5, 0.0, 3.0), 0.5 + 0.5 * max(-1.0, 1.0 - exp(-1.5 * 0.1 * (100.0 * rs_ / max(Rout, 64.0) - 20.0))));
        }
#endif
        float dy = 0.7 * (1.0 - yf);
        tex  += n * dy * (0.2 + 2.0 * sqrt(yf * yf + 0.001));
        texA += n * dy * dy;
    }
    float dcol = 2.0 * PT / float(KL_NY) / max(cosA, KL_COS_MIN);
    tex *= dcol; texA *= dcol;
    float Temit = KL_PEAKT * pow(F, 0.25 * KL_T_SLOPE);
    float Tvis = Temit * pow(g, KL_RS_COL) * (1.0 + KL_PR_TEMP * shell);
    float bright = (0.05 * min(Rout / 1000.0, 1000.0 / Rout) + 0.55 / exp(5.0 * er) * mix(0.2 + 0.8 * KL_DIRY, 1.0, clamp(gthin - 0.8, 0.2, 1.0)))
                 * pow(Temit / KL_PEAKT, KL_BB_EXP);
    float ib = 1.0 - clamp(6.0 * (r - Rin) / (Rout - Rin), 0.0, 1.0); ib *= ib;
    float fade = clamp(1.3 * (Rout - r) / (Rout - Rin), 0.0, 1.0);
    vec3 e = vec3(tex) * dens * 1.4 * (1.0 + KL_PR_BOOST * shell)
           * bright * klKelvin(Tvis) * min(pow(g, KL_RS_INT), KL_SHIFTMAX) * fade * KL_DILUTE * (1.0 + 3.0 * ib) * KL_GAIN;
    float a = clamp(texA * dens * dens / 0.3 * 0.125 * KL_DARK * (1.0 + 4.0 * ib) * KL_OPAQ, 0.0, 1.0);
    return vec4(e, a);
}
vec4 diskEmitKN(float r, float ph, float lam, int order, float t, vec3 slope, float jit) {
    return diskEmitKNs(r, ph, lam, order >= 2 ? 1.0 : (order == 1 ? KL_PR_O1 : 0.0), t, slope, jit);
}
#ifndef KL_PR_RAMP
#define KL_PR_RAMP 0.25
#endif
float diskShellPhase(float f) {
    return mix(KL_PR_O1 * smoothstep(1.0 - KL_PR_RAMP, 1.0 + KL_PR_RAMP, f), 1.0, smoothstep(2.0 - KL_PR_RAMP, 2.0 + KL_PR_RAMP, f));
}
// @lib kn_disk end
