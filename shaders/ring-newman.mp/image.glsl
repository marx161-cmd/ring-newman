// Ring Newman: image pass.
//
// The Ringbox world (its Rust N-body core: moons, ships and a ring of ~2 million
// grains) hosted around a Kerr-Newman black hole inside the binary-hole orrery.
// Gravity-wise the hole is the Ringbox star; the light of the ring, moons, ships
// and orrery bodies is traced along exact Kerr-Newman photon paths.

uniform float u_ckYou;
uniform float u_cockpit;
uniform vec4 u_ckVel;
uniform vec4 u_ckMode;
uniform vec4 u_ckLock;
uniform vec4 u_ckBeam;
uniform vec4 u_ckWL, u_ckWR;
uniform float u_ckNear;
uniform vec4 u_tmS0, u_tmS1;
uniform vec4 u_tmH0, u_tmH1;
uniform vec4 u_tmB0, u_tmB1;
uniform vec4 u_tmN0, u_tmN1, u_tmN2, u_tmN3;
uniform vec4 u_tmF0, u_tmF1, u_tmF2, u_tmF3;
uniform vec4 u_tmFs;
uniform float u_tmK;
#define TM_LIGHT_WD 1.25
#define TM_LIGHT_RD 0.95
#define TM_LIGHT_OWN 1.1
#define TM_LIGHT_FILL 0.14
#define TM_SHIP_DRAW 0.035
#define TMS_FUSE_NOSE    1.67
#define TMS_FUSE_TAIL    1.11
#define TMS_FUSE_W       0.205
#define TMS_FUSE_H       0.155
#define TMS_NOSE_W       0.015
#define TMS_FUSE_BULGE   1.95
#define TMS_WEDGE_LEN    0.9
#define TMS_WEDGE_W      0.205
#define TMS_WEDGE_DROOP  (-5.0)
#define TMS_WING_SPAN    1.32
#define TMS_WING_Z       0.44
#define TMS_WING_SWEEP   0.1
#define TMS_WING_ROOT    1.0
#define TMS_WING_TIP     0.26
#define TMS_WING_THICK   0.062
#define TMS_WING_DIHED   12.0
#define TMS_WING_Y       (-0.1)
#define TMS_FIN_H        0.54
#define TMS_FIN_CANT     62.0
#define TMS_FIN_SWEEP    49.0
#define TMS_FIN_X        0.0
#define TMS_FIN_Z        1.02
#define TMS_FIN_CHORD    0.5
#define TMS_KEEL_D       0.07
#define TMS_KEEL_L       0.78
#define TMS_ENG_R        0.14
#define TMS_ENG_LEN      0.34
#define TMS_ENG_APART    0.21
#define TMS_CAN_L        0.53
#define TMS_CAN_W        0.155
#define TMS_CAN_H        0.12
#define TMS_CAN_Z        (-0.62)
#define TMS_LAS_LEN      0.87
#define TMS_LAS_R        0.06
#define TMS_BLEND        0.95
#define TMS_STRIPES      0.85
#define TMS_SEAMS        0.95
const vec3 TMS_HULL = vec3(0.678, 0.710, 0.741);
#define TMS_MUZZLE vec3(TMS_WING_SPAN, TMS_WING_Y - 0.03 - sin(radians(TMS_WING_DIHED)) * 0.5 * (TMS_WING_SPAN - min(0.18, 0.6 * TMS_WING_SPAN)), TMS_WING_Z + TMS_WING_SWEEP - 0.46 - TMS_LAS_LEN)
#define TMS_TAIL_Z (TMS_FUSE_TAIL + 0.5 * TMS_ENG_LEN)
float tmBox(vec3 p, vec3 b) { vec3 q = abs(p) - b; return length(max(q, 0.0)) + min(max(q.x, max(q.y, q.z)), 0.0); }
float tmCap(vec3 p, vec3 a, vec3 b, float r) { vec3 pa = p - a, ba = b - a; float h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0); return length(pa - ba * h) - r; }
float tmSmin(float d1, float d2, float k) { float h = clamp(0.5 + 0.5 * (d2 - d1) / k, 0.0, 1.0); return mix(d2, d1, h) - k * h * (1.0 - h); }
vec2 tmUmat(vec2 a, vec2 b) { return (a.x < b.x) ? a : b; }
mat2 tmRot(float deg) { float a = radians(deg), c = cos(a), s = sin(a); return mat2(c, -s, s, c); }
vec2 tmMapShip(vec3 p) {
    vec3 s = vec3(abs(p.x), p.y, p.z);
    float zN = -TMS_FUSE_NOSE, zT = TMS_FUSE_TAIL, len = zT - zN, kB = TMS_BLEND;
    float tF = clamp((p.z - zN) / len, 0.0, 1.0);
    float hw = mix(TMS_NOSE_W, TMS_FUSE_W, smoothstep(0.0, 0.85, tF));
    float hh = mix(0.025, TMS_FUSE_H, clamp(sin(tF * TMS_FUSE_BULGE) * 0.85 + 0.15, 0.0, 1.0));
    float fuse = (tmBox(s - vec3(0.0, 0.0, 0.5 * (zN + zT)), vec3(hw, hh, 0.5 * len)) - 0.015) * 0.85;
    float hull = fuse;
    if (TMS_WEDGE_LEN > 0.01) {
        vec3 nP = s - vec3(0.0, -0.01, zN + TMS_WEDGE_LEN + 0.02);
        nP.yz = tmRot(TMS_WEDGE_DROOP) * nP.yz;
        float wedge = (tmBox(nP, vec3(mix(0.02, TMS_WEDGE_W, clamp((p.z - zN) * 1.1, 0.0, 1.0)), 0.045, TMS_WEDGE_LEN)) - 0.008) * 0.9;
        hull = tmSmin(hull, wedge, 0.04 * kB);
    }
    float root = min(0.18, 0.6 * TMS_WING_SPAN), hSpan = 0.5 * (TMS_WING_SPAN - root);
    float tW = clamp((s.x - root) / max(TMS_WING_SPAN - root, 1e-3), 0.0, 1.0);
    float tipZ = TMS_WING_Z + TMS_WING_SWEEP;
    vec3 wP = s - vec3(root + hSpan, TMS_WING_Y, mix(TMS_WING_Z, tipZ, tW));
    wP.xy = tmRot(-TMS_WING_DIHED) * wP.xy;
    float wings = (tmBox(wP, vec3(hSpan, mix(TMS_WING_THICK, 0.36 * TMS_WING_THICK, tW), mix(TMS_WING_ROOT, TMS_WING_TIP, tW))) - 0.006) * 0.8;
    hull = tmSmin(hull, wings, 0.05 * kB);
    if (TMS_FIN_H > 0.01) {
        vec3 fP = s - vec3(TMS_FIN_X, TMS_FUSE_H - 0.005, TMS_FIN_Z);
        fP.xy = tmRot(TMS_FIN_CANT) * fP.xy;
        fP.yz = tmRot(-TMS_FIN_SWEEP) * fP.yz;
        float fins = (tmBox(fP, vec3(0.012, TMS_FIN_H, mix(TMS_FIN_CHORD, 0.44 * TMS_FIN_CHORD, clamp((fP.y + TMS_FIN_H) / (2.0 * TMS_FIN_H), 0.0, 1.0)))) - 0.004) * 0.85;
        hull = tmSmin(hull, fins, 0.025 * kB);
    }
    if (TMS_KEEL_D > 0.004) hull = tmSmin(hull, tmBox(s - vec3(0.0, -0.055 - TMS_KEEL_D, 0.35), vec3(0.035, TMS_KEEL_D, TMS_KEEL_L)) - 0.005, 0.02 * kB);
    vec3 e = vec3(s.x - TMS_ENG_APART, s.y, s.z);
    float eL = TMS_ENG_LEN;
    float bell = tmCap(e, vec3(0.0, 0.0, zT - 0.48 * eL), vec3(0.0, 0.0, zT + 0.52 * eL), TMS_ENG_R);
    float lip = tmCap(e, vec3(0.0, 0.0, zT + 0.28 * eL), vec3(0.0, 0.0, zT + 0.62 * eL), TMS_ENG_R + 0.010);
    hull = min(hull, tmSmin(bell, lip, 0.015));
    float ly = TMS_WING_Y - 0.03 + (TMS_WING_SPAN - root - hSpan) * 0.0;
    vec3 tip = vec3(TMS_WING_SPAN, ly - sin(radians(TMS_WING_DIHED)) * hSpan, tipZ);
    float pod = tmCap(s, tip + vec3(0.0, 0.0, -0.43), tip + vec3(0.0, 0.0, 0.10), TMS_LAS_R);
    float z0 = tip.z - 0.42 - TMS_LAS_LEN;
    float barrel = tmCap(s, vec3(tip.xy, z0), vec3(tip.xy, tip.z - 0.42), 0.5 * TMS_LAS_R);
    hull = min(hull, pod);
    vec2 res = vec2(hull, 1.0);
    vec3 cP = s - vec3(0.0, 0.72 * TMS_FUSE_H, TMS_CAN_Z);
    cP.yz = tmRot(-7.0) * cP.yz;
    float can = (length(cP / vec3(TMS_CAN_W, TMS_CAN_H, TMS_CAN_L)) - 1.0) * min(TMS_CAN_W, min(TMS_CAN_H, TMS_CAN_L));
    can = max(can, -cP.y - 0.02);
    res = tmUmat(res, vec2(can, 3.0));
    res = tmUmat(res, vec2(tmCap(e, vec3(0.0, 0.0, zT), vec3(0.0, 0.0, zT + 0.64 * eL), TMS_ENG_R - 0.030), 2.0));
    float muzzle = tmCap(s, vec3(tip.xy, z0 - 0.04), vec3(tip.xy, z0 + 0.01), 0.57 * TMS_LAS_R);
    res = tmUmat(res, vec2(min(barrel, muzzle), 4.0));
    vec3 rF = s - vec3(0.11, 0.01, zN + 0.43);
    float fLR = tmBox(rF - vec3(0.03, 0.0, 0.0), vec3(0.035, 0.018, 0.022));
    float fUD = tmBox(vec3(s.x - 0.06, abs(s.y - 0.01) - 0.065, s.z - (zN + 0.43)), vec3(0.018, 0.028, 0.022));
    vec3 rA = s - vec3(TMS_FUSE_W - 0.01, 0.0, zT - 0.16);
    float aLR = tmBox(rA - vec3(0.03, 0.0, 0.0), vec3(0.04, 0.022, 0.026));
    float aUD = tmBox(vec3(s.x - 0.6 * TMS_FUSE_W, abs(s.y) - (TMS_FUSE_H - 0.01), s.z - (zT - 0.16)), vec3(0.022, 0.032, 0.026));
    res = tmUmat(res, vec2(min(min(fLR, fUD), min(aLR, aUD)) - 0.003, 5.0));
    return res;
}
vec4 tmShipPaint(vec3 pm, float mat, vec3 tint) {
    float ax = abs(pm.x), zN = -TMS_FUSE_NOSE, zT = TMS_FUSE_TAIL;
    if (mat < 1.5) {
        vec3 hullLight = TMS_HULL, hullDark = TMS_HULL * 0.36 + vec3(0.0, 0.01, 0.03);
        float under = smoothstep(-0.02, 0.03, pm.y), aft = smoothstep(zT - 0.37, zT - 0.20, pm.z);
        vec3 col = mix(hullDark, hullLight, under * (1.0 - 0.65 * aft));
        vec2 gA = abs(fract(pm.xz * vec2(4.5, 3.2)) - 0.5), gB = abs(fract((pm.xz + vec2(0.11, 0.17)) * vec2(9.0, 6.4)) - 0.5);
        float seam = clamp(smoothstep(0.465, 0.495, max(gA.x, gA.y)) + 0.5 * smoothstep(0.475, 0.498, max(gB.x, gB.y)), 0.0, 1.0);
        vec2 cell = floor(pm.xz * vec2(4.5, 3.2));
        col *= 0.92 + 0.14 * fract(sin(dot(cell, vec2(12.9898, 78.233))) * 43758.5453);
        float sp = TMS_WING_SPAN;
        float wStripe = smoothstep(0.32 * sp, 0.34 * sp, ax) * (1.0 - smoothstep(0.515 * sp, 0.54 * sp, ax)) * step(TMS_WING_Z - 0.25, pm.z) * step(pm.z, TMS_WING_Z + TMS_WING_SWEEP + 0.2);
        float tipTrim = smoothstep(0.895 * sp, 0.915 * sp, ax) * step(TMS_WING_Z, pm.z);
        float chevron = smoothstep(0.04, 0.02, abs((pm.z - (zN + 0.37)) - ax * 1.35)) * step(pm.z, zN + 0.60);
        float finStripe = smoothstep(TMS_FUSE_H + 0.015, TMS_FUSE_H + 0.045, pm.y) * step(TMS_FIN_Z - 0.21, pm.z);
        col = mix(col, tint * 0.85, clamp(wStripe + tipTrim + chevron + finStripe, 0.0, 1.0) * TMS_STRIPES);
        col = mix(col, vec3(0.08, 0.09, 0.11), seam * TMS_SEAMS);
        float scorch = smoothstep(zT - 0.17, zT + 0.11, pm.z) * (1.0 - smoothstep(0.12, 0.25 + TMS_ENG_APART, length(pm.xy)));
        return vec4(mix(col, vec3(0.07, 0.07, 0.08), scorch * 0.8), 0.0);
    }
    if (mat < 2.5) {
        float core = clamp(1.0 - pow(length(vec2(ax - TMS_ENG_APART, pm.y)) / max(TMS_ENG_R - 0.030, 0.01), 2.0), 0.0, 1.0);
        return vec4(mix(vec3(1.0, 0.32, 0.04), vec3(1.0, 0.92, 0.72), core), mix(0.65, 1.0, core));
    }
    if (mat < 3.5) {
        float frame = clamp(smoothstep(0.018, 0.008, abs(pm.z - (TMS_CAN_Z + 0.02))) + smoothstep(0.76 * TMS_CAN_W, 0.91 * TMS_CAN_W, ax), 0.0, 1.0);
        vec3 glass = mix(vec3(0.03, 0.05, 0.08), vec3(0.14, 0.18, 0.22), smoothstep(0.55 * TMS_FUSE_H, 1.2 * TMS_FUSE_H, pm.y)) + tint * 0.08;
        return vec4(mix(glass, vec3(0.22, 0.24, 0.27), frame), 0.04 * (1.0 - frame));
    }
    if (mat < 4.5) {
        float z0 = TMS_WING_Z + TMS_WING_SWEEP - 0.42 - TMS_LAS_LEN;
        float glow = smoothstep(z0 + 0.02, z0 - 0.03, pm.z);
        return vec4(mix(vec3(0.16, 0.17, 0.19), mix(tint, vec3(1.0, 0.95, 0.9), 0.45), glow), glow * 0.85);
    }
    return vec4(vec3(0.16, 0.17, 0.19), 0.0);
}
vec2 tmTraceShip(vec3 ro, vec3 rd, vec3 c, vec3 fwd, float sc, out mat3 B) {
    vec3 zb = -normalize(fwd);
    vec3 yb = vec3(0.0, 1.0, 0.0);
    if (abs(dot(yb, zb)) > 0.95) yb = vec3(1.0, 0.0, 0.0);
    vec3 xb = normalize(cross(yb, zb));
    yb = cross(zb, xb);
    B = mat3(xb, yb, zb);
    float R = sc * 2.1;
    vec3 oc = ro - c;
    float b = dot(oc, rd), cc = dot(oc, oc) - R * R, disc = b * b - cc;
    if (disc < 0.0) return vec2(-1.0, 0.0);
    float t0 = max(-b - sqrt(disc), 0.0), t1 = -b + sqrt(disc);
    vec3 pm = transpose(B) * (ro + rd * t0 - c) / sc;
    vec3 dm = transpose(B) * rd;
    float tm = 0.0, tmax = (t1 - t0) / sc;
    for (int k = 0; k < 64; k++) {
        vec2 d = tmMapShip(pm + dm * tm);
        if (d.x < 0.002) return vec2(t0 + tm * sc, d.y);
        tm += max(d.x * 0.7, 0.003);
        if (tm > tmax) break;
    }
    return vec2(-1.0, 0.0);
}
vec3 tmShipNormal(vec3 pm) {
    const vec2 e = vec2(0.003, -0.003);
    return normalize(e.xyy * tmMapShip(pm + e.xyy).x + e.yyx * tmMapShip(pm + e.yyx).x +
                     e.yxy * tmMapShip(pm + e.yxy).x + e.xxx * tmMapShip(pm + e.xxx).x);
}
bool tmBehindMoon(vec3 ro, vec3 p) {
    vec3 d = p - ro; float l2 = max(dot(d, d), 1e-12);
    for (int m = 0; m < 4; m++) {
        vec4 b = ringMoonBody(m);
        if (b.w <= 0.0) continue;
        float t = dot(b.xyz - ro, d) / l2;
        if (t > 0.0 && t < 1.0 && length(ro + d * t - b.xyz) < b.w) return true;
    }
    return false;
}
float tmMoonT(vec3 ro, vec3 rd) {
    float tb = 1e9;
    for (int m = 0; m < 4; m++) {
        vec4 b = ringMoonBody(m);
        if (b.w <= 0.0) continue;
        vec3 oc = ro - b.xyz; float bq = dot(oc, rd), disc = bq * bq - (dot(oc, oc) - b.w * b.w);
        if (disc > 0.0) { float t = -bq - sqrt(disc); if (t > 0.0) tb = min(tb, t); }
    }
    return tb;
}
mat3 tmShipBasis(vec3 fwd) {
    vec3 zb = -normalize(fwd);
    vec3 yb = vec3(0.0, 1.0, 0.0);
    if (abs(dot(yb, zb)) > 0.95) yb = vec3(1.0, 0.0, 0.0);
    vec3 xb = normalize(cross(yb, zb));
    return mat3(xb, cross(zb, xb), zb);
}
vec4 mmSt(int x, int y);
bool tmHidden(vec3 ro, vec3 p) {
    vec3 d = p - ro; float l2 = dot(d, d);
    float t = dot(-ro, d) / max(l2, 1e-12);
    return t > 0.0 && t < 1.0 && length(ro + d * t) < CAM_RMIN * RS_W;
}
uniform vec4 u_ckQ;
uniform vec3 u_ckCtr;
uniform float u_ckD;
uniform vec4 u_mmBox;
#define COCKPIT_HUD_CC (u_mmBox.x > 0.5 ? u_mmBox.zw + vec2(72.0 * pk, u_mmBox.y * res.x - 72.0 * pk) : 0.5 * res - vec2(0.0, 300.0 * pk))
#define COCKPIT_HUD_SCALE 2.2315
#define COCKPIT_XHAIR_COL mix(vec3(0.55, 1.0, 0.85), vec3(1.0, 0.16, 0.12), u_ckYou)
#define COCKPIT_HUD_DIGIT 11.0
// @lib cockpit_hud_fn begin (generated by tools/lib_sync.py from shaders/_lib/cockpit_hud_fn.glsl -- edit that)
float seg7(vec2 p, int d) {
    int m = d == 0 ? 0x3F : d == 1 ? 0x06 : d == 2 ? 0x5B : d == 3 ? 0x4F : d == 4 ? 0x66 :
            d == 5 ? 0x6D : d == 6 ? 0x7D : d == 7 ? 0x07 : d == 8 ? 0x7F : 0x6F;
    float r = 0.0, w = 0.12;
    vec2 a[7] = vec2[7](vec2(0.5, 2.0), vec2(1.0, 1.5), vec2(1.0, 0.5), vec2(0.5, 0.0), vec2(0.0, 0.5), vec2(0.0, 1.5), vec2(0.5, 1.0));
    for (int i = 0; i < 7; i++) {
        if ((m >> i & 1) == 0) continue;
        bool hz = (i == 0 || i == 3 || i == 6);
        vec2 q = abs(p - a[i]);
        float dd = hz ? max(q.x - 0.4, q.y) : max(q.y - 0.4, q.x);
        r = max(r, 1.0 - smoothstep(w * 0.6, w, dd));
    }
    return r;
}
#ifndef COCKPIT_HUD_DIGIT
#define COCKPIT_HUD_DIGIT 22.0
#endif
#ifndef COCKPIT_HUD_CC
#define COCKPIT_HUD_CC (0.5 * res - vec2(0.0, 300.0 * pk))
#endif
#ifndef COCKPIT_HUD_SCALE
#define COCKPIT_HUD_SCALE 1.0
#endif
// @lib cockpit_hud_fn end

float ckSeg(vec2 p, vec2 a, vec2 b) {
    vec2 pa = p - a, ba = b - a;
    float h = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0);
    return length(pa - ba * h);
}

vec3 cockpitLayer(vec3 d, vec2 fragCoord) {
    vec2 res = iResolution.xy;
    vec4 qi = qconj(normalize(u_ckQ));
    vec3 u_fw = qrot(qi, vec3(0.0, 0.0, 1.0)), u_rt = qrot(qi, vec3(1.0, 0.0, 0.0)), u_up = qrot(qi, vec3(0.0, 1.0, 0.0));
    vec3 u_ro = u_ckCtr + qrot(qi, vec3(0.0, 0.0, -clamp(u_ckD, 0.01, CAM_D_MAX)));
    { float L = length(u_ro); if (L < CAM_RMIN * RS_W) u_ro *= CAM_RMIN * RS_W / max(L, 1e-6); }
    float u_fov = 0.5 * min(res.x, res.y) / (res.y * FOCAL);
    vec4 u_star = vec4(0.0);
    vec4 u_pvel = u_ckVel, u_pmode = u_ckMode, u_plock = u_ckLock;
    vec3 dc = clamp(d, 0.0, 1.0);
    vec3 col = pow(dc, vec3(2.2));
    if (u_ckBeam.w > 0.5) {
        col = col / max(1.0 - 0.6 * col, 0.4);
        float px = min(res.x, res.y) / 2410.0 * COCKPIT_HUD_SCALE;
        vec3 rb = u_ckBeam.xyz - u_ro;
        float zb = dot(rb, u_fw);
        vec2 bp = vec2(dot(rb, u_rt), dot(rb, u_up)) / max(zb, 1e-6) * res.y * FOCAL + 0.5 * res;
        float fl = 0.85 + 0.15 * sin(iTime * 110.0);
        if (zb > u_ckNear) {
            for (int k = 0; k < 2; k++) {
                vec3 a = k == 0 ? u_ckWL.xyz : u_ckWR.xyz;
                float za = dot(a - u_ro, u_fw);
                if (za < u_ckNear) a = mix(a, u_ckBeam.xyz, (u_ckNear - za) / (zb - za));
                vec3 ra = a - u_ro;
                vec2 wp = vec2(dot(ra, u_rt), dot(ra, u_up)) / max(dot(ra, u_fw), 1e-6) * res.y * FOCAL + 0.5 * res;
                float dd = ckSeg(fragCoord, wp, bp);
                col += vec3(1.0, 0.30, 0.45) * (exp(-dd * dd / (1.8 * px * px)) * 2.2 + exp(-dd / (9.0 * px)) * 0.12) * fl;
            }
            float db = length(fragCoord - bp);
            col += vec3(1.0, 0.75, 0.5) * (exp(-db * db / (20.0 * px * px)) * 3.0 + exp(-db / (16.0 * px)) * 0.3) * fl;
        }
        col = col / (1.0 + col * 0.6);
    }
    {
        float pk = min(res.x, res.y) / 2410.0 * COCKPIT_HUD_SCALE;
        float fpx = res.y * FOCAL;
        vec3 add = vec3(0.0);
        vec3 rdv = normalize(u_rt * (fragCoord.x - 0.5 * res.x) + u_up * (fragCoord.y - 0.5 * res.y) + u_fw * fpx);
        vec3 hull = vec3(-1.0); float tHull = 1e9;
        for (int i = 0; i < 2; i++) {
            vec4 S = i == 0 ? u_tmS0 : u_tmS1, H = i == 0 ? u_tmH0 : u_tmH1, B = i == 0 ? u_tmB0 : u_tmB1;
            if (S.w < 0.5) continue;
            vec3 tint = i == 0 ? vec3(0.25, 1.0, 0.85) : vec3(1.0, 0.40, 0.30);
            vec4 ap = mmSt(16 + i, 0);
            bool hid = false;
            if (ap.w > 0.5) {
                float dS = length(S.xyz - u_ro);
                S.xyz = u_ro + normalize((S.xyz - u_ro) / max(dS, 1e-9) + ap.xyz) * dS;
            } else {
                hid = tmHidden(u_ro, S.xyz);
            }
            vec3 rs = S.xyz - u_ro; float zs = dot(rs, u_fw);
            bool hidM = tmBehindMoon(u_ro, S.xyz);
            vec2 ps = vec2(dot(rs, u_rt), dot(rs, u_up)) / max(zs, 1e-6) * fpx + 0.5 * res;
            if (zs > u_ckNear && !hid) {
                float sc = TM_SHIP_DRAW * u_tmK;
                mat3 SB;
                vec2 sh = tmTraceShip(u_ro, rdv, S.xyz, H.xyz, sc, SB);
                vec3 SBy = SB[1];
                if (sh.x > 0.0 && sh.x < tHull && sh.x < tmMoonT(u_ro, rdv)) {
                    tHull = sh.x;
                    vec3 pw = u_ro + rdv * sh.x;
                    vec3 nw = SB * tmShipNormal(transpose(SB) * (pw - S.xyz) / sc);
                    vec3 pmod = transpose(SB) * (pw - S.xyz) / sc;
                    vec4 pt = tmShipPaint(pmod, sh.y, tint);
                    bool glass = sh.y > 2.5 && sh.y < 3.5;
                    float rim = pow(1.0 - max(dot(nw, -rdv), 0.0), 3.0);
                    vec3 lit = vec3(0.05);
                    float spec = 0.0;
                    for (int sI = 0; sI < 2; sI++) {
                        vec3 sPos = mmSt(sI, 1).xyz + mmSt(sI, 2).xyz;
                        if (tmHidden(S.xyz, sPos)) continue;
                        vec3 Ls = normalize(sPos - pw);
                        vec3 sCol = u_pal_on > 0.5 ? (sI == 0 ? u_pal_w : u_pal_r) : ST_COL[sI];
                        float gain = sI == 0 ? TM_LIGHT_WD : TM_LIGHT_RD;
                        lit += sCol * gain * max(dot(nw, Ls), 0.0);
                        spec += gain * pow(max(dot(reflect(-Ls, nw), -rdv), 0.0), glass ? 60.0 : 18.0) * (glass ? 1.2 : 0.20);
                    }
                    vec3 lp = vec3(0.0, 0.30, 0.15) - pmod;
                    float ld = length(lp);
                    lit += tint * TM_LIGHT_OWN * max(dot(transpose(SB) * nw, lp / max(ld, 1e-4)), 0.0) / (1.0 + ld * ld * 2.5);
                    lit += vec3(TM_LIGHT_FILL) * max(dot(nw, normalize(u_up * 0.6 + u_rt * 0.5 - u_fw * 0.65)), 0.0);
                    float emit = sh.y > 1.5 && sh.y < 2.5 ? pt.a * (0.5 + 3.5 * min(H.w * 3.0, 1.0))
                                                          : pt.a * 2.5;
                    hull = pt.rgb * lit + tint * rim * (glass ? 0.20 : 0.40) + vec3(spec) + pt.rgb * emit;
                }
                if (!hidM) {
                    vec3 rl = S.xyz + SBy * (sc * 0.30) - u_ro; float zl = dot(rl, u_fw);
                    if (zl > u_ckNear) {
                        float dl_ = length(fragCoord - (vec2(dot(rl, u_rt), dot(rl, u_up)) / zl * fpx + 0.5 * res));
                        float rl_ = max(sc * 0.040 / zl * fpx, 1.0 * pk);
                        add += tint * (exp(-dl_ * dl_ / (rl_ * rl_)) * 1.5 + exp(-dl_ / (rl_ * 4.0)) * 0.07) * (0.8 + 0.2 * sin(iTime * 2.2 + float(i) * 1.9));
                    }
                }
                if (H.w > 0.02 && !hidM) {
                    vec3 rtl = S.xyz - normalize(H.xyz) * sc * TMS_TAIL_Z - u_ro; float ztl = dot(rtl, u_fw);
                    if (ztl > u_ckNear) {
                        vec2 ptl = vec2(dot(rtl, u_rt), dot(rtl, u_up)) / ztl * fpx + 0.5 * res;
                        float kt = min(H.w * 3.0, 1.0);
                        float flk = 0.85 + 0.15 * sin(iTime * 47.0 + float(i) * 1.7) * sin(iTime * 31.0);
                        float rc = max(sc * (0.25 + 0.35 * kt) / ztl * fpx, 1.5 * pk);
                        float df = length(fragCoord - ptl);
                        add += (vec3(1.0, 0.80, 0.55) * exp(-df * df / (rc * rc)) * 2.2 + vec3(1.0, 0.50, 0.18) * exp(-df / (rc * 3.5)) * 0.35) * kt * flk;
                    }
                }
            }
            if (B.w > 0.5 && zs > u_ckNear) {
                vec3 Bs = B.xyz;
                vec4 apB = mmSt(18 + i, 0);
                bool bLens = apB.w > 0.5;
                if (bLens) { float dB = length(B.xyz - u_ro); B.xyz = u_ro + normalize((B.xyz - u_ro) / max(dB, 1e-9) + apB.xyz) * dB; }
                vec3 rb = B.xyz - u_ro; float zb = dot(rb, u_fw);
                if (zb > u_ckNear) {
                    vec2 pb = vec2(dot(rb, u_rt), dot(rb, u_up)) / zb * fpx + 0.5 * res;
                    float fl = 0.85 + 0.15 * sin(iTime * 110.0 + float(i) * 2.0);
                    mat3 LB = tmShipBasis(H.xyz);
                    float scl = TM_SHIP_DRAW * u_tmK;
                    for (int w2 = 0; w2 < 2; w2++) {
                        vec3 mz = S.xyz + LB * ((TMS_MUZZLE * vec3(w2 == 0 ? 1.0 : -1.0, 1.0, 1.0)) * scl);
                        if (tmHidden(u_ro, mz) && !bLens && tmHidden(u_ro, Bs)) continue;
                        if (tmBehindMoon(u_ro, mz) && tmBehindMoon(u_ro, Bs)) continue;
                        vec3 rm = mz - u_ro; float zm = dot(rm, u_fw);
                        if (zm < u_ckNear) continue;
                        vec2 pm2 = vec2(dot(rm, u_rt), dot(rm, u_up)) / zm * fpx + 0.5 * res;
                        float dd = ckSeg(fragCoord, pm2, pb);
                        add += tint * (exp(-dd * dd / (1.1 * pk * pk)) * 1.7 + exp(-dd / (7.0 * pk)) * 0.07) * fl;
                        float dmz = length(fragCoord - pm2);
                        add += mix(tint, vec3(1.0), 0.5) * exp(-dmz * dmz / (6.0 * pk * pk)) * 1.6 * fl;
                    }
                    if (bLens || !tmHidden(u_ro, Bs)) {
                        float db = length(fragCoord - pb);
                        add += vec3(1.0, 0.75, 0.5) * (exp(-db * db / (20.0 * pk * pk)) * 3.0 + exp(-db / (16.0 * pk)) * 0.3) * fl;
                    }
                }
            }
        }
        for (int i = 0; i < 4; i++) {
            vec4 N = i == 0 ? u_tmN0 : i == 1 ? u_tmN1 : i == 2 ? u_tmN2 : u_tmN3;
            if (N.w < 0.5 || tmHidden(u_ro, N.xyz) || tmBehindMoon(u_ro, N.xyz)) continue;
            vec3 r = N.xyz - u_ro; float z = dot(r, u_fw);
            if (z < u_ckNear) continue;
            float d = length(fragCoord - (vec2(dot(r, u_rt), dot(r, u_up)) / z * fpx + 0.5 * res));
            float blink = 0.6 + 0.4 * step(0.5, fract(iTime * 6.0));
            add += vec3(1.0, 0.3, 0.15) * (exp(-d * d / (3.0 * pk * pk)) * 2.5 + exp(-d / (6.0 * pk)) * 0.15) * blink;
        }
        for (int i = 0; i < 4; i++) {
            vec4 F = i == 0 ? u_tmF0 : i == 1 ? u_tmF1 : i == 2 ? u_tmF2 : u_tmF3;
            if (F.w < 0.0 || tmHidden(u_ro, F.xyz)) continue;
            vec3 r = F.xyz - u_ro; float z = dot(r, u_fw);
            if (z < u_ckNear) continue;
            float age = clamp(F.w, 0.0, 1.0);
            float rP = max((0.03 + 0.20 * u_tmFs[i]) * sqrt(age) * u_tmK / z * fpx, 2.0 * pk);
            float d = length(fragCoord - (vec2(dot(r, u_rt), dot(r, u_up)) / z * fpx + 0.5 * res));
            float kf = (1.0 - age) * (1.0 - age);
            add += mix(vec3(1.0, 0.95, 0.85), vec3(1.0, 0.45, 0.12), age) * kf * (smoothstep(rP, rP * 0.6, d) * 3.0 + exp(-d / max(rP, 1.0)) * 0.8);
        }
        if (dot(add, vec3(1.0)) > 1e-5 || hull.x >= 0.0) {
            col = col / max(1.0 - 0.6 * col, 0.4);
            if (hull.x >= 0.0) col = hull;
            col += add;
            col = col / (1.0 + col * 0.6);
        }
    }
    {
// @lib cockpit_hud begin (generated by tools/lib_sync.py from shaders/_lib/cockpit_hud.glsl -- edit that)
        float pk = min(res.x, res.y) / 2410.0 * COCKPIT_HUD_SCALE;
        vec2 xc = 0.5 * res;
        if (u_plock.w > 0.5) {
            vec3 rl = u_plock.xyz - u_ro;
            float zl = dot(rl, u_fw);
            if (zl > 1e-3) xc = vec2(dot(rl, u_rt), dot(rl, u_up)) / zl * (min(res.x, res.y) / (2.0 * u_fov)) + 0.5 * res;
        }
        float dc = length(fragCoord - xc);
        float ring = exp(-pow((dc - 22.0 * pk) / (1.6 * pk), 2.0)) + exp(-dc * dc / (4.0 * pk * pk));
#ifndef COCKPIT_XHAIR_COL
#define COCKPIT_XHAIR_COL vec3(0.55, 1.0, 0.85)
#endif
        col = mix(col, COCKPIT_XHAIR_COL, 0.55 * clamp(ring, 0.0, 1.0));
        vec3 sd = normalize(u_star.xyz - u_ro);
        vec2 cc = COCKPIT_HUD_CC;
        float hs = 56.0 * pk;
        vec2 q = abs(fragCoord - cc);
        float box = exp(-pow((max(q.x, q.y) - hs) / (1.4 * pk), 2.0)) * step(min(q.x, q.y), hs);
        col = mix(col, vec3(0.55, 1.0, 0.85), 0.45 * box);
        vec2 dp = cc + vec2(dot(sd, u_rt), dot(sd, u_up)) * hs * 0.9;
        float dd = length(fragCoord - dp);
        vec3 dcol = dot(sd, u_fw) >= 0.0 ? vec3(0.35, 1.0, 0.45) : vec3(1.0, 0.25, 0.2);
        col = mix(col, dcol, clamp(exp(-dd * dd / (36.0 * pk * pk)) * 1.4, 0.0, 1.0));
        float spd = length(u_pvel.xyz);
        if (spd > 1e-5) {
            vec3 vd = u_pvel.xyz / spd;
            vec2 vp = cc + vec2(dot(vd, u_rt), dot(vd, u_up)) * hs * 0.9;
            float dv = length(fragCoord - vp);
            float mk = dot(vd, u_fw) >= 0.0 ? exp(-dv * dv / (30.0 * pk * pk)) * 1.4
                                            : exp(-pow((dv - 6.0 * pk) / (1.3 * pk), 2.0));
            col = mix(col, vec3(0.3, 0.85, 1.0), clamp(mk, 0.0, 1.0));
        }
        int fm = int(u_pmode.x + 0.5);
        if (fm > 0) {
            vec2 bq = fragCoord - (cc - vec2(0.0, hs + 16.0 * pk));
            float bar = exp(-pow(max(abs(bq.x) - hs * 0.8, 0.0) / (2.0 * pk), 2.0)) * exp(-pow(bq.y / (3.0 * pk), 2.0));
            vec3 mc = fm == 1 ? vec3(0.35, 1.0, 0.45) : fm == 2 ? vec3(1.0, 0.45, 1.0) : vec3(0.3, 0.85, 1.0);
            float lv = 0.75;
            if (u_pmode.z > 0.5) lv = 0.55 + 0.45 * sin(iTime * 9.0);
            if (u_pmode.y > 0.5) { mc = vec3(1.0, 0.25, 0.2); lv = step(0.0, sin(iTime * 12.0)); }
            col = mix(col, mc, clamp(bar * lv, 0.0, 1.0));
        }
        int kms = int(u_pvel.w + 0.5);
        float dh = COCKPIT_HUD_DIGIT * pk;
        vec2 o = cc + vec2(hs + 18.0 * pk, -dh);
        int nd = kms >= 1000 ? 4 : kms >= 100 ? 3 : kms >= 10 ? 2 : 1;
        float txt = 0.0;
        for (int i = 0; i < 4; i++) {
            if (i >= nd) break;
            int pw = nd - 1 - i;
            int dig = (kms / (pw == 3 ? 1000 : pw == 2 ? 100 : pw == 1 ? 10 : 1)) % 10;
            vec2 pp = (fragCoord - o - vec2(float(i) * 1.6 * dh, 0.0)) / dh;
            if (pp.x > -0.2 && pp.x < 1.2 && pp.y > -0.2 && pp.y < 2.2) txt = max(txt, seg7(pp, dig));
        }
        col = mix(col, vec3(0.55, 1.0, 0.85), 0.8 * txt);
// @lib cockpit_hud end
    }
    return d + (pow(max(col, 0.0), vec3(1.0 / 2.2)) - dc);
}

uniform vec4 u_mmView;
uniform vec4 u_mm0, u_mm1, u_mm2, u_mm3;
uniform vec4 u_mmId;
uniform vec4 u_mmS0, u_mmS1;
uniform vec4 u_mmP, u_mmPF;
uniform vec4 u_mmRing;
uniform vec4 u_mmRn0, u_mmRn1;
uniform vec4 u_mmRd0a, u_mmRd0b, u_mmRd1a, u_mmRd1b;
uniform vec4 u_mmGp0, u_mmGp1, u_mmGp2;
uniform vec4 u_mmGq0, u_mmGq1, u_mmGq2;
uniform vec4 u_itP0, u_itP1, u_itP2, u_itP3, u_itP4, u_itP5, u_itP6, u_itP7;
uniform vec4 u_frP0, u_frP1, u_frP2, u_frP3, u_frP4, u_frP5, u_frP6, u_frP7;
vec4 itAt(int i) {
    return i == 0 ? u_itP0 : i == 1 ? u_itP1 : i == 2 ? u_itP2 : i == 3 ? u_itP3
         : i == 4 ? u_itP4 : i == 5 ? u_itP5 : i == 6 ? u_itP6 : u_itP7;
}
vec4 frAt(int i) {
    return i == 0 ? u_frP0 : i == 1 ? u_frP1 : i == 2 ? u_frP2 : i == 3 ? u_frP3
         : i == 4 ? u_frP4 : i == 5 ? u_frP5 : i == 6 ? u_frP6 : u_frP7;
}
#define MM_NOGO 1.0
#define MM_RIN 1.0
#define MM_ROUT 2.4

vec4 mmSt(int x, int y) { return texelFetch(iChannel2, ivec2(x, y), 0); }
vec3 mmBodyCol(float id) {
    if (id < -0.5) return vec3(0.6);
    if (id < 0.5) return vec3(0.30, 0.90, 1.00);
    if (id < 1.5) return vec3(1.00, 0.62, 0.20);
    if (id < 2.5) return vec3(1.00, 0.35, 0.90);
    return vec3(0.90, 0.90, 0.75);
}
float mmGlow(float dpx) { return exp(-dpx * dpx / 1.1) + 0.22 * exp(-dpx / 2.2); }
float mmSegPx(vec2 p, vec2 a, vec2 b) { vec2 pa = p - a, ba = b - a; return length(pa - ba * clamp(dot(pa, ba) / max(dot(ba, ba), 1e-6), 0.0, 1.0)); }
float mmCurvePx(float f) { return abs(f) / max(length(vec2(dFdx(f), dFdy(f))), 1e-6); }

float mmGlowW(float dpx, float w) { return exp(-dpx * dpx / (1.1 * w * w)) + 0.22 * exp(-dpx / (2.2 * w)); }
float mmGlyph(int code, ivec2 g);
uniform vec4 u_rnTa0, u_rnTa1;
uniform vec4 u_rnTb;
uniform vec4 u_rnTc0, u_rnTc1;
uniform vec4 u_rnTn;
float rnTxt(vec2 p, float unit, vec4 a, vec4 b, float n) {
    vec2 gq = p / unit;
    int ci = int(floor(gq.x / 6.0));
    if (gq.y < 0.0 || gq.y >= 7.0 || ci < 0 || ci >= int(n + 0.5) || ci >= 32) return 0.0;
    vec4 v = ci < 16 ? a : b;
    int q = (ci / 4) & 3;
    highp int iv = int(q == 0 ? v.x : q == 1 ? v.y : q == 2 ? v.z : v.w);
    return mmGlyph(((iv >> (6 * (ci & 3))) & 63) + 32, ivec2(int(floor(gq.x)) - ci * 6, 6 - int(floor(gq.y))));
}
float mmEdgeText(vec2 l, float side) {
    float uT = min(2.8, (side - 150.0) / (6.0 * max(u_rnTn.x, 1.0)));
    float uB = min(2.8, (side - 24.0) / (6.0 * max(u_rnTn.z, 1.0)));
    return rnTxt(l - vec2(140.0, side - 14.0 - 7.0 * uT), uT, u_rnTa0, u_rnTa1, u_rnTn.x)
         + rnTxt(l - vec2(232.0, side - 72.0 - 3.5 * 2.8), 2.8, u_rnTb, vec4(0.0), u_rnTn.y)
         + rnTxt(l - vec2(0.5 * (side - 6.0 * uB * u_rnTn.z), 16.0), uB, u_rnTc0, u_rnTc1, u_rnTn.z);
}
uniform vec4 u_itT0, u_itT1;
uniform vec4 u_itN;
vec3 intentHud(vec3 col, vec2 fc, vec2 res) {
    if (u_itN.w < 0.5) return col;
    const vec3 IC = vec3(0.55, 0.86, 1.0);
    float u = max(2.2, min(res.x, res.y) / 1050.0);
    float wid = 6.0 * u * max(u_itN.x, 1.0);
    vec2 o = vec2(0.5 * res.x - 0.5 * wid, 0.5 * res.y - 52.0 * u);
    float t = rnTxt(fc - o, u, u_itT0, u_itT1, u_itN.x);
    col = mix(col, IC, 0.85 * clamp(t, 0.0, 1.0));
    vec2 bq = fc - (o + vec2(0.0, -7.0 * u));
    float bar = exp(-pow(bq.y / (1.2 * u), 2.0));
    col = mix(col, IC, 0.75 * bar * step(0.0, bq.x) * step(bq.x, wid * u_itN.y));
    col = mix(col, vec3(1.0, 0.72, 0.35), 0.55 * bar * step(0.0, bq.x - wid) * step(bq.x - wid, wid * u_itN.z));
    return col;
}
#define MM_GLASS 0.5
vec3 mmGlass(vec3 c) { c *= 1.0 - MM_GLASS; return c / (1.0 + 3.0 * max(c.r, max(c.g, c.b))); }
vec3 miniMap(vec3 col, vec2 fc, vec2 res) {
    float side = u_mmBox.y * res.x;
    vec2 l = fc - u_mmBox.zw;
    if (l.x < -2.0 || l.y < -2.0 || l.x > side + 2.0 || l.y > side + 2.0) return col;
    vec2 s = l / side * 2.0 - 1.0;
    vec4 qi = qconj(normalize(mmSt(0, 0)));
    vec3 F = qrot(qi, vec3(0.0, 0.0, 1.0)), U = qrot(qi, vec3(0.0, 1.0, 0.0));
    float th = u_mmView.z, K = u_mmView.w;
    vec3 eye = normalize(-F + U * u_mmView.y) * u_mmView.x * sqrt(1.0 + 1.0 / (th * th));
    vec3 cf = normalize(-eye), cr = normalize(cross(U, cf)), cu = cross(cf, cr);
    vec3 rd = normalize(cf + (s.x * cr + s.y * cu) * th);
    vec3 add = vec3(0.0);
    const vec3 HOLO = vec3(0.35, 0.85, 1.0);
    {
        float dn = rd.y, t = -eye.y / (abs(dn) > 1e-5 ? dn : 1e-5);
        float e = u_mmView.x;
        float r = t > 0.0 ? length((eye + rd * t).xz) : 1e3;
        float ok = step(0.0, t) * step(r, 1.3 * e);
        add += HOLO * 0.09 * ok * (mmGlow(mmCurvePx(r - e)) + mmGlow(mmCurvePx(r - 0.6 * e)));
    }
    for (int k = 0; k < 2; k++) {
        vec4 n = k == 0 ? u_mmRn0 : u_mmRn1;
        float dn = dot(rd, n.xyz), t = -dot(eye, n.xyz) / (abs(dn) > 1e-5 ? dn : 1e-5);
        float r = t > 0.0 ? length(eye + rd * t) : 1e3;
        float ok = step(0.0, t) * step(r, 2.0 * MM_ROUT);
        if (n.w < 0.5) continue;
        vec3 rc = k == 0 ? vec3(1.0, 0.72, 0.35) : vec3(0.80, 0.78, 1.00);
        add += rc * 0.40 * ok * (mmGlow(mmCurvePx(r - MM_RIN)) + mmGlow(mmCurvePx(r - MM_ROUT)));
        float f = (r - u_mmRing.x) / max(u_mmRing.y - u_mmRing.x, 1e-6) * 8.0;
        vec4 da = k == 0 ? u_mmRd0a : u_mmRd1a, db = k == 0 ? u_mmRd0b : u_mmRd1b;
        float dens = dot(da, max(vec4(0.0), 1.0 - abs(vec4(f) - vec4(0.5, 1.5, 2.5, 3.5))))
                   + dot(db, max(vec4(0.0), 1.0 - abs(vec4(f) - vec4(4.5, 5.5, 6.5, 7.5))));
        add += rc * 0.22 * ok * clamp(dens, 0.0, 1.5);
    }
    for (int k = 0; k < 3; k++) {
        vec4 A = k == 0 ? u_mmGp0 : k == 1 ? u_mmGp1 : u_mmGp2;
        vec4 B = k == 0 ? u_mmGq0 : k == 1 ? u_mmGq1 : u_mmGq2;
        vec3 n = cross(A.xyz, B.xyz);
        n /= max(length(n), 1e-9);
        vec3 c0 = -A.w * A.xyz;
        float dn = dot(rd, n), t = dot(c0 - eye, n) / (abs(dn) > 1e-5 ? dn : 1e-5);
        vec3 h = eye + rd * t - c0;
        float f = t > 0.0 ? length(vec2(dot(h, A.xyz) / max(dot(A.xyz, A.xyz), 1e-9), dot(h, B.xyz) / max(dot(B.xyz, B.xyz), 1e-9))) - 1.0 : 1e3;
        float ok = step(0.0, t) * step(f, 1.0);
        if (B.w < 0.5) continue;
        float ang = atan(dot(h, B.xyz) / max(dot(B.xyz, B.xyz), 1e-9), dot(h, A.xyz) / max(dot(A.xyz, A.xyz), 1e-9));
        add += mmBodyCol(float(k)) * 0.40 * ok * mmGlow(mmCurvePx(f)) * step(0.45, fract(ang * 14.0 / 3.14159265));
    }
    if (l.x < 0.0 || l.y < 0.0 || l.x > side || l.y > side) return col;
    float pxs = 0.5 * side / th;
    #define MM_PROJ(X) (vec2(dot((X) - eye, cr), dot((X) - eye, cu)) / max(dot((X) - eye, cf), 1e-3) * pxs + 0.5 * side)
    vec3 pn = u_mmRn0.w > 0.5 ? u_mmRn0.xyz : vec3(0.0, 1.0, 0.0);
    #define MM_FOOT(X) ((X) - pn * dot((X), pn))
    float holeM;
    {
        float d = length(eye);
        float rp = tan(asin(min(MM_NOGO / d, 0.99))) * pxs;
        float dh = length(l - MM_PROJ(vec3(0.0)));
        holeM = 1.0 - smoothstep(rp - 1.5, rp, dh);
        add *= 1.0 - 0.7 * holeM;
        add += vec3(1.0, 0.45, 0.35) * 0.9 * mmGlowW(abs(dh - rp), 1.4);
    }
    for (int j = 0; j < 4; j++) {
        vec4 m = j == 0 ? u_mm0 : j == 1 ? u_mm1 : j == 2 ? u_mm2 : u_mm3;
        if (m.w <= 0.0) continue;
        float z = max(dot(m.xyz - eye, cf), 1e-3);
        float rp = max(m.w / z * pxs, 4.0);
        vec2 mp = MM_PROJ(m.xyz), fp = MM_PROJ(MM_FOOT(m.xyz));
        float d = length(l - mp);
        float id = j == 0 ? u_mmId.x : j == 1 ? u_mmId.y : j == 2 ? u_mmId.z : u_mmId.w;
        vec3 mc = mmBodyCol(id);
        add += mc * (0.30 * mmGlow(mmSegPx(l, mp, fp)) + 0.5 * mmGlow(max(length(l - fp) - 1.0, 0.0)));
        add += mc * (1.0 * mmGlow(abs(d - rp)) + 0.55 * step(d, rp));
        if (id > -0.5 && id < 2.5) {
            vec2 gq = (l - (mp + vec2(rp + 4.0, rp + 1.0))) / 2.0;
            add += mc * 1.1 * mmGlyph(65 + int(id + 0.5), ivec2(int(floor(gq.x)), 6 - int(floor(gq.y))));
        }
    }
    for (int i = 0; i < 2; i++) {
        vec4 sp = i == 0 ? u_mmS0 : u_mmS1;
        if (sp.w < 0.5) continue;
        vec2 a = MM_PROJ(sp.xyz), fp = MM_PROJ(MM_FOOT(sp.xyz));
        vec2 q = abs(l - a);
        add += vec3(0.95) * (0.25 * mmGlow(mmSegPx(l, a, fp)) + 0.4 * mmGlow(max(length(l - fp) - 1.0, 0.0))
                             + 1.0 * mmGlow(abs(q.x + q.y - 6.0) * 0.7071) + 0.45 * step(q.x + q.y, 6.0));
    }
    {
        for (int i = 0; i < 7; i++) {
            vec4 a = itAt(i), b = itAt(i + 1);
            if (a.w < 0.5 || b.w < 0.5) continue;
            add += vec3(0.55, 0.78, 1.0) * 0.22 * mmGlowW(mmSegPx(l, MM_PROJ(a.xyz), MM_PROJ(b.xyz)), 1.1);
        }
        for (int i = 0; i < 7; i++) {
            vec4 a = frAt(i), b = frAt(i + 1);
            if (a.w < 0.5 || b.w < 0.5) continue;
            add += vec3(0.95, 1.0, 0.70) * 0.55 * mmGlowW(mmSegPx(l, MM_PROJ(a.xyz), MM_PROJ(b.xyz)), 1.5);
        }
        vec4 fe = frAt(7);
        if (fe.w > 0.5) add += vec3(0.95, 1.0, 0.70) * 0.9 * mmGlow(max(length(l - MM_PROJ(fe.xyz)) - 2.0, 0.0));
    }
    if (u_mmP.w > 0.5) {
        vec3 P = u_mmP.xyz, f = u_mmPF.xyz;
        float L = 0.16 * u_mmView.x;
        vec3 tip = P + f * L;
        vec3 sd = cross(f, P - eye);
        sd = length(sd) > 1e-6 ? normalize(sd) : cu;
        vec2 a = MM_PROJ(P), b = MM_PROJ(tip), w1 = MM_PROJ(tip - f * 0.4 * L + sd * 0.25 * L), w2 = MM_PROJ(tip - f * 0.4 * L - sd * 0.25 * L);
        vec2 fp = MM_PROJ(MM_FOOT(P));
        float d = min(min(mmSegPx(l, a, b), mmSegPx(l, b, w1)), mmSegPx(l, b, w2));
        const vec3 PC = vec3(0.40, 1.0, 0.91);
        add += PC * (0.30 * mmGlow(mmSegPx(l, a, fp)) + 0.5 * mmGlow(max(length(l - fp) - 1.0, 0.0)));
        add += PC * (1.3 * mmGlowW(d, 1.6) + 1.3 * mmGlow(max(length(l - a) - 3.5, 0.0)));
    }
    {
        vec3 X[2];
        X[0] = (mmSt(0, 1).xyz + mmSt(0, 2).xyz) * K;
        X[1] = (mmSt(1, 1).xyz + mmSt(1, 2).xyz) * K;
        for (int i = 0; i < 2; i++) {
            vec3 mc = i == 0 ? ST_COL[0] : vec3(1.0, 0.35, 0.25);
            vec3 rel = X[i] - eye;
            float z = dot(rel, cf);
            vec2 q = vec2(dot(rel, cr), dot(rel, cu)) / (abs(z) > 1e-3 ? z : 1e-3) / th;
            if (z > 0.0 && max(abs(q.x), abs(q.y)) < 0.95) {
                vec2 c = (q * 0.5 + 0.5) * side, e = abs(l - c);
                float ray = min(max(e.x - 10.0, 0.0) + e.y, max(e.y - 10.0, 0.0) + e.x);
                add += mc * (1.2 * mmGlow(max(length(l - c) - 3.0, 0.0)) + 0.7 * mmGlow(ray));
            } else {
                vec2 dv = z > 0.0 ? q : -q;
                dv = length(dv) > 1e-6 ? normalize(dv) : vec2(0.0, 1.0);
                vec2 tp = (dv / max(abs(dv.x), abs(dv.y)) * 0.93 * 0.5 + 0.5) * side;
                vec2 pv = vec2(-dv.y, dv.x);
                float d = min(mmSegPx(l, tp, tp - dv * 9.0 + pv * 6.0), mmSegPx(l, tp, tp - dv * 9.0 - pv * 6.0));
                add += mc * 1.1 * mmGlowW(d, 1.4);
            }
        }
    }
    float edge = min(min(l.x, l.y), min(side - l.x, side - l.y));
    add += HOLO * 0.18 * mmGlow(edge);
    add += vec3(0.62, 0.92, 1.0) * 0.85 * mmEdgeText(l, side);
    return mmGlass(col) * (1.0 - 0.6 * holeM) + add;
}

uniform vec3 u_ro, u_fw;
uniform vec4 u_star;
uniform vec4 u_m0, u_m1, u_m2, u_m3;
uniform vec4 u_sp0, u_sp1, u_sp2;
uniform vec4 u_shv0, u_shv1, u_shv2;
// @lib minimap_hud begin (generated by tools/lib_sync.py from shaders/_lib/minimap_hud.glsl -- edit that)
uniform vec4 u_hud;
uniform vec4 u_hpad;
uniform vec4 u_hring;
uniform vec4 u_hrn0, u_hrn1;
uniform vec4 u_hrd0a, u_hrd0b, u_hrd1a, u_hrd1b;
uniform vec4 u_hmenu;
uniform vec4 u_hchip;
uniform vec4 u_hmid;
uniform vec4 u_hgp0, u_hgp1, u_hgp2;
uniform vec4 u_hgq0, u_hgq1, u_hgq2;
uniform vec4 u_ht0, u_ht1, u_ht2, u_ht3, u_ht4, u_ht5, u_ht6, u_ht7, u_ht8, u_ht9, u_ht10, u_ht11, u_ht12, u_ht13, u_ht14;
uniform vec4 u_ht15, u_ht16, u_ht17, u_ht18, u_ht19, u_ht20, u_ht21, u_ht22, u_ht23, u_ht24, u_ht25, u_ht26;
const uint MM_F0[64] = uint[64](0u, 0u, 0u, 0u, 0u, 139875u, 0u, 0u, 0u, 0u, 0u, 1020032u, 0u, 1015808u, 0u, 139792u, 714286u, 135364u, 279086u, 266527u, 305544u, 539711u, 492620u, 139807u, 476718u, 1001006u, 6336u, 0u, 34952u, 0u, 532610u, 0u, 0u, 1033774u, 509487u, 34350u, 574759u, 492607u, 492607u, 951854u, 1033777u, 135310u, 270620u, 103729u, 33825u, 710513u, 708145u, 575022u, 509487u, 575022u, 509487u, 459838u, 135327u, 575025u, 575025u, 706097u, 141873u, 141873u, 139807u, 0u, 0u, 0u, 0u, 0u);
const uint MM_F1[64] = uint[64](0u, 0u, 0u, 0u, 0u, 25378u, 0u, 0u, 0u, 0u, 0u, 132u, 0u, 0u, 6336u, 1058u, 14899u, 14468u, 31812u, 14896u, 8479u, 14896u, 14897u, 2114u, 14897u, 6416u, 198u, 0u, 8322u, 0u, 2184u, 0u, 0u, 17969u, 15921u, 14881u, 7473u, 31777u, 1057u, 31281u, 17969u, 14468u, 6440u, 17701u, 31777u, 17969u, 17977u, 14897u, 1057u, 22837u, 17701u, 15888u, 4228u, 14897u, 4433u, 10933u, 17962u, 4228u, 31778u, 0u, 0u, 0u, 0u, 0u);

vec3 mmCol(float id) {
    if (id < -0.5) return vec3(0.6);
    if (id < 0.5) return vec3(0.30, 0.90, 1.00);
    if (id < 1.5) return vec3(1.00, 0.62, 0.20);
    if (id < 2.5) return vec3(1.00, 0.35, 0.90);
    return vec3(0.90, 0.90, 0.75);
}

float mmGlyph(int code, ivec2 g) {
    if (code < 32 || code > 95 || g.x < 0 || g.x > 4 || g.y < 0 || g.y > 6) return 0.0;
    int b = g.y * 5 + g.x;
    uint w = b < 20 ? MM_F0[code - 32] : MM_F1[code - 32];
    int s = b < 20 ? b : b - 20;
    return float((w >> uint(s)) & 1u);
}

float mmSeg(vec2 p, vec2 a, vec2 b) {
    vec2 ab = b - a;
    float t = clamp(dot(p - a, ab) / max(dot(ab, ab), 1e-12), 0.0, 1.0);
    return length(p - a - ab * t);
}

float mmEll(vec2 p, vec2 c, vec2 A, vec2 B) {
    vec2 q = p - c;
    float det = A.x * B.y - A.y * B.x;
    float s2 = dot(A, A) + dot(B, B);
    if (abs(det) > 0.03 * s2) {
        mat2 Mi = inverse(mat2(A, B));
        vec2 u = Mi * q;
        float L = max(length(u), 1e-6);
        vec2 g = transpose(Mi) * (u / L);
        return abs(L - 1.0) / max(length(g), 1e-6);
    }
    vec2 dn = normalize(dot(A, A) > dot(B, B) ? A : B);
    float ext = sqrt(s2);
    return mmSeg(q, -dn * ext, dn * ext);
}

vec2 mmProj(vec3 p, int v) { return v == 0 ? p.xy : p.xz; }

float mmRingD(vec2 p, vec3 n, int v, float tau, vec4 da, vec4 db) {
    vec2 nv = v == 0 ? n.xy : n.xz;
    float nd = v == 0 ? n.z : n.y;
    float ln = length(nv);
    float hh = max(abs(dot(nv, p)) / max(ln, 1e-6) - tau, 0.0);
    float r = sqrt(dot(p, p) + hh * hh * ln * ln / max(nd * nd, 1e-8));
    float f = (r - u_hring.x) / max(u_hring.y - u_hring.x, 1e-6) * 8.0;
    vec4 w0 = max(vec4(0.0), 1.0 - abs(vec4(f) - vec4(0.5, 1.5, 2.5, 3.5)));
    vec4 w1 = max(vec4(0.0), 1.0 - abs(vec4(f) - vec4(4.5, 5.5, 6.5, 7.5)));
    return dot(da, w0) + dot(db, w1);
}

vec3 mmHud(vec3 col, vec2 fc, vec2 res) {
    if (u_hud.x < 0.5) return col;
    float S = u_hud.w * min(res.x, res.y);
    float gap = 0.04 * S;
    float W = 2.0 * S + gap;
    float un = W / 120.0;
    float tH = 28.0 * un;
    float H = S + gap + tH;
    vec2 o = vec2(u_hud.y > 0.5 ? res.x - u_hpad.x - W : u_hpad.x, u_hud.z > 0.5 ? res.y - u_hpad.y - H : u_hpad.y);
    vec2 l = fc - o;
    vec3 ink = vec3(0.80, 0.95, 1.00);
    if (u_hmenu.w > 0.5) {
        vec2 m = vec2(fc.x - u_hmenu.x, u_hmenu.y - fc.y);
        if (m.x >= 0.0 && m.x <= W && m.y >= 0.0 && m.y < u_hmenu.w * u_hmenu.z) {
            int row = int(floor(m.y / u_hmenu.z));
            float ry = m.y - float(row) * u_hmenu.z;
            col = mix(col, vec3(0.01, 0.015, 0.03), 0.8);
            if (ry < 1.0 && row > 0) col = mix(col, vec3(0.25, 0.55, 0.70), 0.45);
            if (m.x < 1.5 || m.x > W - 1.5) col = mix(col, vec3(0.25, 0.55, 0.70), 0.8);
            float mu = u_hmenu.z / 9.0;
            float gx = m.x / mu - 1.0, gy = ry / mu - 1.0;
            int ci = int(floor(gx / 6.0));
            if (gy >= 0.0 && gy < 7.0 && ci >= 0 && ci < 16) {
                vec4 L[12] = vec4[12](u_ht15, u_ht16, u_ht17, u_ht18, u_ht19, u_ht20, u_ht21, u_ht22, u_ht23, u_ht24,
                                      u_ht25, u_ht26);
                vec4 r4 = L[row];
                int q = ci / 4;
                float fv = q == 0 ? r4.x : q == 1 ? r4.y : q == 2 ? r4.z : r4.w;
                highp int iv = int(fv);
                int code = ((iv >> (6 * (ci - q * 4))) & 63) + 32;
                col = mix(col, ink, mmGlyph(code, ivec2(int(floor(gx)) - ci * 6, int(floor(gy)))));
            }
            return col;
        }
    }
    if (u_hchip.x > 0.5 && l.x >= 0.0 && l.x <= W && l.y > H && l.y < H + un + 16.0 * un) {
        float cw = W / 7.0;
        int ci = int(floor(l.x / cw));
        float cx = l.x - float(ci) * cw, cy = l.y - H - un;
        if (cy < 0.0 || cx < 0.6 * un || cx > cw - 0.6 * un) return col;
        int sel = int(u_hchip.y + 0.5);
        bool lit = ci == sel || (sel == 3 && ci < 2) || (ci == 6 && u_hchip.w > 0.5);
        bool dead = ci == 3 && u_hchip.z < 0.5;
        vec3 cc = ci < 3 ? mmCol(float(ci)) : (ci == 3 ? vec3(0.85, 0.85, 0.85) : (ci == 6 ? vec3(1.0, 0.72, 0.35) : vec3(0.40, 1.0, 0.91)));
        col = mix(col, vec3(0.01, 0.015, 0.03), 0.8);
        col = mix(col, cc, lit ? 0.55 : (dead ? 0.06 : 0.16));
        float ed = min(min(cx - 0.6 * un, cw - 0.6 * un - cx), min(cy, 16.0 * un - cy));
        if (ed < 1.5) col = mix(col, cc, lit ? 1.0 : 0.6);
        int n = ci == 3 ? 3 : (ci == 4 ? 5 : (ci == 5 ? 3 : (ci == 6 ? 4 : 1)));
        float u2 = min(1.4 * un, (cw - 2.6 * un) / (float(n) * 6.0));
        vec2 t = vec2(cx - 0.5 * (cw - float(n) * 6.0 * u2), (16.0 * un - cy) - 0.5 * (16.0 * un - 7.0 * u2)) / u2;
        int k = int(floor(t.x / 6.0));
        if (t.y >= 0.0 && t.y < 7.0 && k >= 0 && k < n) {
            int code = ci == 0 ? 65 : ci == 1 ? 66 : ci == 2 ? 67 :
                       ci == 3 ? (k == 0 ? 65 : k == 1 ? 43 : 66) :
                       ci == 4 ? (k == 0 ? 82 : k == 1 ? 79 : k == 2 ? 85 : k == 3 ? 78 : 68) :
                       ci == 5 ? (k == 0 ? 82 : k == 1 ? 69 : 83) :
                                 (k == 0 ? 77 : k == 1 ? 69 : k == 2 ? 78 : 85);
            col = mix(col, lit ? vec3(1.0) : (dead ? vec3(0.35) : vec3(0.85)), mmGlyph(code, ivec2(int(t.x) - k * 6, int(t.y))));
        }
        return col;
    }
    if (l.x < 0.0 || l.y < 0.0 || l.x > W || l.y > H) return col;
    if (l.y < tH) {
        col = mix(col, vec3(0.01, 0.015, 0.03), 0.75);
        float ty = tH - l.y - 0.5 * un;
        int row = int(floor(ty / (9.0 * un)));
        int gy = int(floor(ty / un)) - row * 9 - 1;
        int ci = int(floor(l.x / (6.0 * un)));
        int gx = int(floor(l.x / un)) - ci * 6;
        if (row >= 0 && row < 3 && ci >= 0 && ci < 20) {
            vec4 T[15] = vec4[15](u_ht0, u_ht1, u_ht2, u_ht3, u_ht4, u_ht5, u_ht6, u_ht7, u_ht8, u_ht9,
                                  u_ht10, u_ht11, u_ht12, u_ht13, u_ht14);
            int idx = row * 20 + ci;
            vec4 t4 = T[idx / 4];
            int k = idx - (idx / 4) * 4;
            int code = int(k == 0 ? t4.x : k == 1 ? t4.y : k == 2 ? t4.z : t4.w);
            col = mix(col, ink, mmGlyph(code, ivec2(gx, gy)));
        }
        return col;
    }
    if (l.y < tH + gap) return col;
    int v = l.x < S ? 0 : (l.x > S + gap ? 1 : -1);
    if (v < 0) return col;
    vec2 q = vec2(l.x - float(v) * (S + gap), l.y - tH - gap) / S;
    float R = u_hring.w;
    vec2 p = (q * 2.0 - 1.0) * R;
    float pw = 2.0 * R / S;
    col = mix(col, vec3(0.01, 0.015, 0.03), 0.72);
    float edge = min(min(q.x, q.y), min(1.0 - q.x, 1.0 - q.y)) * S;
    if (edge < 1.2) col = mix(col, vec3(0.25, 0.55, 0.70), 0.8);
    {
        float nd0 = abs(v == 0 ? u_hrn0.z : u_hrn0.y), nd1 = abs(v == 0 ? u_hrn1.z : u_hrn1.y);
        float d0 = mmRingD(p, u_hrn0.xyz, v, 1.2 * pw, u_hrd0a, u_hrd0b);
        float d1 = mmRingD(p, u_hrn1.xyz, v, 1.2 * pw, u_hrd1a, u_hrd1b);
        col = mix(col, vec3(1.0, 0.72, 0.35), step(0.5, u_hrn0.w) * clamp(d0 * mix(0.75, 0.3, nd0), 0.0, 0.85));
        col = mix(col, vec3(0.80, 0.78, 1.00), step(0.5, u_hrn1.w) * clamp(d1 * mix(0.75, 0.3, nd1), 0.0, 0.85));
    }
    vec4 GP[3] = vec4[3](u_hgp0, u_hgp1, u_hgp2);
    vec4 GQ[3] = vec4[3](u_hgq0, u_hgq1, u_hgq2);
    for (int k = 0; k < 3; k++) {
        if (GQ[k].w < 0.5) continue;
        vec3 aP = GP[k].xyz, bQ = GQ[k].xyz;
        vec3 c = -GP[k].w * aP;
        float d = mmEll(p, mmProj(c, v), mmProj(aP, v), mmProj(bQ, v));
        float sk = u_hchip.x > 0.5 ? ((int(u_hchip.y + 0.5) == k || (int(u_hchip.y + 0.5) == 3 && k < 2)) ? 1.0 : 0.0) : 0.5;
        float wd = mix(1.0, 1.8, sk);
        col = mix(col, mmCol(float(k)) * mix(0.75, 1.1, sk), mix(0.85, 0.35, step(sk, 0.0) * u_hchip.x)
                  * (1.0 - smoothstep(0.6 * pw * wd, 1.4 * pw * wd, d)));
    }
    vec3 sx = u_star.xyz;
    float ds = length(p - mmProj(vec3(0.0), v));
    col = mix(col, vec3(1.0, 0.92, 0.65), 1.0 - smoothstep(max(u_star.w, 2.5 * pw) - pw, max(u_star.w, 2.5 * pw), ds));
    vec4 M[4] = vec4[4](u_m0, u_m1, u_m2, u_m3);
    for (int j = 0; j < 4; j++) {
        if (M[j].w <= 0.0) continue;
        vec2 mp = mmProj(M[j].xyz - sx, v);
        float r = max(M[j].w, 2.0 * pw);
        float d = length(p - mp);
        float id = j == 0 ? u_hmid.x : j == 1 ? u_hmid.y : j == 2 ? u_hmid.z : u_hmid.w;
        col = mix(col, mmCol(id), 1.0 - smoothstep(r - pw, r, d));
    }
    for (int i = 0; i < 2; i++) {
        vec4 sp = i == 0 ? u_sp0 : u_sp1;
        if (sp.w < 0.5) continue;
        vec2 a = mmProj(sp.xyz - sx, v);
        vec2 hd = mmProj((i == 0 ? u_shv0 : u_shv1).xyz, v);
        float d = min(length(p - a) - 1.6 * pw, mmSeg(p, a, a + (length(hd) > 1e-4 ? normalize(hd) : vec2(0.0)) * 6.0 * pw) - 0.5 * pw);
        col = mix(col, vec3(1.0), 1.0 - smoothstep(0.0, pw, d));
    }
    {
        vec4 pp = u_cockpit > 0.5 ? vec4(u_ro, 1.0) : u_sp2;
        vec3 ph = u_cockpit > 0.5 ? u_fw : u_shv2.xyz;
        if (pp.w > 0.5) {
            vec2 a = mmProj(pp.xyz - sx, v);
            vec2 hd = mmProj(ph, v);
            float d = min(length(p - a) - 2.4 * pw, mmSeg(p, a, a + (length(hd) > 1e-4 ? normalize(hd) : vec2(0.0)) * 9.0 * pw) - 0.7 * pw);
            col = mix(col, vec3(0.40, 1.0, 0.91), 1.0 - smoothstep(0.0, pw, d));
        }
    }
    float lu = S / 70.0;
    vec2 lp = vec2(q.x * S - 2.0 * lu, (1.0 - q.y) * S - 2.0 * lu) / lu;
    int lc = int(floor(lp.x / 6.0));
    if (lp.y >= 0.0 && lp.y < 7.0 && lc >= 0 && lc < 4) {
        int code = v == 0 ? (lc == 0 ? 84 : lc == 1 ? 79 : lc == 2 ? 80 : 32) : (lc == 0 ? 83 : lc == 1 ? 73 : lc == 2 ? 68 : 69);
        col = mix(col, vec3(0.45, 0.70, 0.80), mmGlyph(code, ivec2(int(lp.x) - lc * 6, int(lp.y))));
    }
    return col;
}
// @lib minimap_hud end

uniform vec4 u_rnMenu;
uniform vec4 u_rnPtr;
vec3 rnMenu(vec3 col, vec2 fc) {
    float rh = u_rnMenu.z, n = u_rnMenu.w, W = rh * 98.0 / 9.0;
    vec2 m = vec2(fc.x - u_rnMenu.x, u_rnMenu.y - fc.y);
    if (m.x < -2.0 || m.x > W + 2.0 || m.y < -2.0 || m.y > n * rh + 2.0) return col;
    const vec3 HOLO = vec3(0.35, 0.85, 1.0);
    float edge = max(max(-m.x, m.x - W), max(-m.y, m.y - n * rh));
    vec3 add = HOLO * 0.18 * mmGlow(abs(edge));
    if (edge > 0.0) return col + add;
    int row = min(int(floor(m.y / rh)), int(n) - 1);
    float ry = m.y - float(row) * rh;
    vec4 L[12] = vec4[12](u_ht15, u_ht16, u_ht17, u_ht18, u_ht19, u_ht20, u_ht21, u_ht22, u_ht23, u_ht24, u_ht25, u_ht26);
    vec4 r4 = L[row];
    int c0 = (int(r4.x) & 63) + 32;
    vec3 ink = c0 == 62 ? vec3(1.0, 0.72, 0.35) : c0 == 60 ? vec3(0.30, 0.62, 0.75) : vec3(0.70, 0.95, 1.0);
    if (row > 0) add += HOLO * 0.07 * mmGlow(ry);
    vec2 pm = vec2(u_rnPtr.x - u_rnMenu.x, u_rnMenu.y - u_rnPtr.y);
    bool hov = u_rnPtr.z > 0.5 && pm.x >= 0.0 && pm.x <= W && pm.y >= 0.0 && pm.y < n * rh && int(floor(pm.y / rh)) == row;
    if (hov) add += ink * 0.10;
    if (c0 == 62) add += ink * 0.05 + ink * 0.5 * step(m.x, 3.0);
    float mu = rh / 9.0;
    vec2 gp = vec2(m.x / mu - 1.0, ry / mu - 1.0);
    float gl = 0.0, halo = 0.0;
    for (int k = 0; k < 5; k++) {
        vec2 o = k == 0 ? vec2(0.0) : k == 1 ? vec2(0.6, 0.0) : k == 2 ? vec2(-0.6, 0.0) : k == 3 ? vec2(0.0, 0.6) : vec2(0.0, -0.6);
        vec2 gq = gp + o;
        int ci = int(floor(gq.x / 6.0));
        float v = 0.0;
        if (gq.y >= 0.0 && gq.y < 7.0 && ci >= 0 && ci < 16) {
            int q = ci / 4;
            float fv = q == 0 ? r4.x : q == 1 ? r4.y : q == 2 ? r4.z : r4.w;
            highp int iv = int(fv);
            v = mmGlyph(((iv >> (6 * (ci - q * 4))) & 63) + 32, ivec2(int(floor(gq.x)) - ci * 6, int(floor(gq.y))));
        }
        if (k == 0) gl = v; else halo += 0.25 * v;
    }
    add += ink * (1.0 * gl + 0.30 * halo);
    return mmGlass(col) + add;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = fragCoord / iResolution.xy;
    vec3 col = texture(iChannel0, uv).rgb + BLOOM_GAIN * texture(iChannel1, uv).rgb;
    col = col / (1.0 + col * 0.32);
    if (u_mmBox.x > 0.5) col = miniMap(col, fragCoord, iResolution.xy);
    if (u_cockpit > 0.5) col = cockpitLayer(col, fragCoord);
    col = intentHud(col, fragCoord, iResolution.xy);
    if (u_hchip.x > 0.5) col = mmHud(col, fragCoord, iResolution.xy);
    else if (u_rnMenu.w > 0.5) col = rnMenu(col, fragCoord);
    fragColor = vec4(col, 1.0);
}
