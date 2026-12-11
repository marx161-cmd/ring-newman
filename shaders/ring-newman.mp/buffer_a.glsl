#ifndef KN_STEP
#define KN_STEP 1
#endif
float gT;
float gFx;
vec3  gRo;
float gPxA;

vec4  st(int x, int y) { return texelFetch(iChannel0, ivec2(x, y), 0); }
vec4  Bf(int i) { vec4 b = st(i, 1); b.xyz += st(i, 2).xyz; return b; }
vec3  mbH(int i) { return dirToHole(st(i, MB_ROW).xyz) / RS_W; }
vec4  Bc(int i) { return Bf(i); }

float sphereT(vec3 ro, vec3 rd, vec3 c, float r) {
    vec3 oc = ro - c; float b = dot(oc, rd); float h = b * b - dot(oc, oc) + r * r;
    if (h < 0.0) return -1.0;
    float t = -b - sqrt(h);
    return t > 0.0 ? t : -1.0;
}
bool rayHitsBound(vec3 ro, vec3 rd, vec3 c, float r) {
    vec3 oc = ro - c; float b = dot(oc, rd), cc = dot(oc, oc) - r * r;
    return cc < 0.0 || (b < 0.0 && b * b - cc >= 0.0);
}
float raySeg(vec3 ro, vec3 rd, vec3 a, vec3 b, out float t) {
    vec3 v = b - a, w = ro - a;
    float bb = dot(rd, v), c = dot(v, v), d = dot(rd, w), e = dot(v, w);
    float s = clamp((e - d * bb) / max(c - bb * bb, 1e-9), 0.0, 1.0);
    t = max(s * bb - d, 0.0);
    return length(w + rd * t - v * s);
}

#define SKIN_RED_DEF   vec3(1.0, 0.0, 0.20)
#define SKIN_TEAL_DEF  vec3(0.16, 1.0, 0.70)
vec3 gPalW = SKIN_TEAL_DEF, gPalR = SKIN_RED_DEF;
#define SKIN_RED   gPalR
#define SKIN_TEAL  gPalW
float gSkin = 0.0;
vec3 starCol(int s) { return gSkin > 0.5 ? (s == 0 ? SKIN_TEAL : SKIN_RED) : ST_COL[s]; }
vec3 starLight(int s, vec3 p) { return starCol(s) * ST_INT[s] * pow(0.40 / max(distance(p, Bf(s).xyz), 0.05), 0.7); }

float ringBase(int k, float u) {
    if (k == PL_RING_A) {
        float d = texture(u_ringprof, vec2(clamp(u, 0.002, 0.998), 0.5)).r;
        return clamp(d * 1.1, 0.0, 1.0) * smoothstep(0.0, 0.04, u) * smoothstep(1.0, 0.93, u);
    }
    if (k == PL_RING_C) {
        float gap = 1.0 - 0.9 * exp(-pow((u - 0.55) / 0.06, 2.0));
        return 0.7 * gap * smoothstep(0.0, 0.08, u) * smoothstep(1.0, 0.85, u) * (0.8 + 0.2 * sin(u * 60.0));
    }
    float s = 0.0;
    for (int j = 0; j < 5; j++) {
        float c = (float(j) + 0.5) / 5.0 + 0.05 * sin(float(j) * 3.7);
        float x = (u - c) / 0.02;
        s += exp(-x * x);
    }
    return clamp(s * 0.8, 0.0, 1.0);
}
float shepherd(int k, float rr, float phi, out float add) {
    float d = 1.0; add = 0.0;
    for (int m = 0; m < N_MOON; m++) {
        if (MO_HOST[m] != k || !MO_ON[m]) continue;
        float dm = MO_D[m], gw = min(max(RING_GAP_R * MO_RAD[m], RING_GAP_MIN), 0.2 * (PL_ROUT[k] - PL_RIN[k]));
        if (dm < PL_RIN[k] - 2.0 * gw || dm > PL_ROUT[k] + 2.0 * gw) continue;
        bool edgeMoon = dm > PL_ROUT[k] - gw || dm < PL_RIN[k] + gw;
        float dr = rr - dm;
        float dphi = mod(phi - moonAngle(m, gT) + PI, TAU) - PI;
        float along = dr < 0.0 ? dphi : -dphi;
        float arc = along * dm / gw;
        float wake = along > 0.0 ? exp(-arc / RING_WAKE_LEN) : 0.0;
        float edge = gw * (1.0 + RING_WAKE_AMP * wake * sin(arc / 1.5));
        d *= smoothstep(0.6 * edge, edge, abs(dr));
        if (edgeMoon) {
            float band = smoothstep(0.5 * gw, 0.9 * gw, abs(dr)) * smoothstep(2.2 * gw, 1.2 * gw, abs(dr));
            float ride = exp(-0.5 * pow(dphi * dm / (RING_COORB_W * gw), 2.0));
            add += RING_COORB * band * ride;
            for (int j = 0; j < 2; j++) {
                float kk = floor(gFx / RING_SLIP_P) - float(j) + 0.37 * float(m);
                float age = gFx - kk * RING_SLIP_P;
                if (age < 0.0) continue;
                float pos = RING_SLIP_V * age * (2.0 + 1.5 * h21(vec2(kk, float(m))));
                float blob = exp(-0.5 * pow((arc - pos) / 1.2, 2.0)) * exp(-age / RING_SLIP_TAU);
                add += RING_COORB * 0.8 * band * blob * step(0.0, arc);
            }
        }
    }
    return d;
}
float ringDens(int k, vec3 p, bool detail) {
    vec3 c = Bf(B_PL + k).xyz, ax = spinAxis(k);
    vec3 d = p - c; float rr = length(d);
    float u = (rr - PL_RIN[k]) / (PL_ROUT[k] - PL_RIN[k]);
    if (u < -0.08 || u > 1.08) return 0.0;
    vec3 bu, bv; axisBasis(ax, bu, bv);
    float phi = atan(dot(d, bv), dot(d, bu));
    float dens = ringBase(k, clamp(u, 0.0, 1.0)) * smoothstep(-0.08, 0.0, u) * smoothstep(1.08, 1.0, u);
#ifdef PHONE
    if (!detail) return clamp(dens, 0.0, 1.0);
#endif
    float coorb;
    dens = dens * shepherd(k, rr, phi, coorb) + coorb * ringBase(k, clamp(u, 0.0, 1.0) * 0.98 + 0.01);
    if (detail && dens > 0.0) {
        float w = sqrt(PL_GM[k] / (rr * rr * rr));
        float gen = gFx / RING_WIND_T;
        float cl = 0.0, wsum = 0.0;
#ifdef PHONE
        const int NGEN = 1;
#else
        const int NGEN = 2;
#endif
        for (int g = 0; g < NGEN; g++) {
            float gi = floor(gen - 0.5 * float(g)) + 0.5 * float(g);
            float age = (gen - gi) * RING_WIND_T;
            float wt = sin(PI * age / RING_WIND_T);
            float a = phi - w * age + gi * 7.31;
            cl += wt * fbm3(vec3(cos(a), sin(a), 0.0) * 5.0 + vec3(0.0, 0.0, u * 36.0 + gi * 3.7));
            wsum += wt;
        }
        cl /= max(wsum, 1e-3);
        dens *= 1.0 + RING_CLUMP * (cl - 0.5);
        float px = gPxA * distance(gRo, p);
        float near = smoothstep(RING_NEAR_PX, RING_NEAR_PX * 0.15, px);
        if (near > 0.0) {
            float fine = fbm3(vec3(u * 220.0, 0.37, 0.11));
            dens *= 1.0 + near * RING_FINE * (fine - 0.5);
#ifndef PHONE
            float grain = h21(vec2(fract(rr * 900.0), fract((phi - w * mod(gFx, 64.0)) * 40.0)));
            dens *= 1.0 + near * near * RING_GRAIN * (grain - 0.5);
#endif
        }
    }
    return clamp(dens, 0.0, 1.0);
}
vec3 ringCol(int k) { return k == PL_RING_A ? vec3(0.95, 0.84, 0.64) : k == PL_RING_B ? vec3(0.62, 0.78, 0.84) : vec3(0.60, 0.46, 0.40); }
int ringK(int n) { return RING_K[n]; }

float shadowAt(vec3 p, int self, int ls) {
    vec3 tl = Bf(ls).xyz - p; float r = length(tl); vec3 L = tl / r;
    float sunAng = ST_R[ls] / r, sh = 1.0;
    bool sA = rayHitsBound(p, L, Bc(0).xyz, SYS_BOUND_R[0]), sB = rayHitsBound(p, L, Bc(1).xyz, SYS_BOUND_R[1]);
    for (int j = 0; j < N_BODY; j++) {
        if (j == self || j == ls) continue;
        if (ringMoonSlot(j) < 0 && (bodyStar(j) == 0 ? !sA : !sB)) continue;
        vec4 bj = Bc(j);
        vec3 rel = bj.xyz - p; float tt = dot(rel, L);
        if (tt <= 0.0 || tt >= r) continue;
        float d = length(rel - L * tt), w = tt * sunAng + 1e-5;
        sh *= smoothstep(bj.w - w, bj.w + w, d);
        if (sh < 0.01) return 0.0;
    }
    for (int n = 0; n < N_RING; n++) {
        int k = ringK(n);
        if (!PL_ON[k]) continue;
        if (bodyStar(B_PL + k) == 0 ? !sA : !sB) continue;
        vec3 ax = spinAxis(k), c = Bc(B_PL + k).xyz;
        float dn = dot(L, ax);
        if (abs(dn) < 1e-5) continue;
        float s = dot(c - p, ax) / dn;
        if (s <= 1e-6 || s >= r) continue;
        sh *= 1.0 - 0.85 * ringDens(k, p + L * s, false);
    }
    return sh;
}

vec2 lonLat(vec3 n, vec3 ax, float spin) {
    vec3 ref = abs(ax.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0);
    vec3 e1 = normalize(ref - ax * dot(ref, ax)), e2 = cross(ax, e1);
    float lon = atan(dot(n, e2), dot(n, e1)) - spin;
    return vec2(lon, asin(clamp(dot(n, ax), -1.0, 1.0)));
}
vec3 spunN(vec3 n, vec3 ax, float spin) {
    float c = cos(-spin), s = sin(-spin);
    return n * c + cross(ax, n) * s + ax * dot(ax, n) * (1.0 - c);
}
vec3 rockTex(vec2 ll, float seed) {
    vec2 uv = vec2(ll.x / TAU + seed, clamp(0.5 + ll.y / PI * 0.85 + (seed - 0.5) * 0.3, 0.004, 0.996));
    return texture(u_rockmap, vec2(wrapU(uv.x, 1024.0), uv.y)).rgb;
}
vec3 giantTex(vec2 ll, vec3 sn, float hue, float bandScale, float warp) {
    float w = fbm3(sn * 3.0) - 0.5;
    vec2 uv = vec2(ll.x / TAU + w * warp, clamp(0.5 + ll.y / PI * bandScale + w * warp * 0.3, 0.004, 0.996));
    return hueRotate(texture(u_giantmap, vec2(wrapU(uv.x, 1024.0), uv.y)).rgb, hue);
}

vec2 atlasUV(int slot, vec2 uv) {
    float tw = ATLAS_TW, th = 0.5 * ATLAS_TW;
    vec2 tile = vec2(float(slot - 4 * (slot / 4)), ATLAS_ROWS - 1.0 - float(slot / 4));
    vec2 px = tile * vec2(tw, th) + ATLAS_PAD + vec2(fract(uv.x) * (tw - 2.0 * ATLAS_PAD), clamp(uv.y, 0.0, 1.0) * (th - 2.0 * ATLAS_PAD));
    vec2 auv = px / (vec2(4.0, ATLAS_ROWS) * vec2(tw, th));
#ifdef PHONE
    auv.y = 1.0 - auv.y;
#endif
    return auv;
}
float gLod = 0.0;
vec3 atlasAlb(int slot, vec2 uv) { return textureLod(u_atlasA, atlasUV(slot, uv), gLod).rgb; }
vec4 atlasAux(int slot, vec2 uv) { return textureLod(u_atlasX, atlasUV(slot, uv), gLod); }
vec3 bumpN(vec3 n, vec3 ax, vec2 nm) {
    vec2 t = nm * 2.0 - 1.0;
    vec3 east = normalize(cross(ax, n)), north = cross(n, east);
    return normalize(east * t.x + north * t.y + n * sqrt(max(1.0 - dot(t, t), 0.0)));
}

vec3 atmCol(int type) {
    if (type == 3)  return vec3(0.30, 0.55, 1.00);
    if (type == 6)  return vec3(0.55, 0.45, 1.00) * 0.8;
    if (type == 15) return vec3(0.90, 0.40, 0.90) * 0.5;
    if (type == 4)  return vec3(0.85, 0.55, 0.35) * 0.6;
    if (type == 2)  return vec3(0.90, 0.60, 0.40) * 0.3;
    if (type == 1)  return vec3(0.70, 0.30, 0.12) * 0.35;
    if (type == 9)  return vec3(1.00, 0.80, 0.60) * 0.5;
    if (type == 8)  return vec3(0.90, 0.80, 0.55) * 0.55;
    if (type == 10) return vec3(0.45, 0.90, 1.00) * 0.9;
    if (type == 14) return vec3(0.75, 0.55, 1.00) * 0.6;
    return vec3(0.0);
}
int bodyType(int i) { return (i >= B_PL && i < B_MO) ? PL_TYPE[i - B_PL] : 0; }

void surface(int i, vec3 n, out vec3 alb, out vec3 emi, out vec3 atm, out float wet, out vec3 nn) {
    emi = vec3(0.0); atm = vec3(0.0); wet = 0.0; nn = n;
    int type; vec3 ax; float spin; float seed = float(i) * 0.137;
    if (i < B_MO) { int k = i - B_PL; type = PL_TYPE[k]; ax = spinAxis(k); spin = TAU * fract(gFx / PL_SPIN[k]); }
    else if (i < B_TR) {
        int m = i - B_MO; type = MO_TYPE[m]; ax = spinAxis(MO_HOST[m]);
        spin = moonAngle(m, gT);
    } else { type = 5; ax = vec3(0.0, 1.0, 0.0); spin = TAU * fract(gFx / 0.3); }
    vec2 ll = lonLat(n, ax, spin);
    vec3 sn = spunN(n, ax, spin) + seed * 7.0;
    float lat = abs(ll.y) / (0.5 * PI);

    int slot = atlasSlot(type);
    bool mapped = slot >= 0 && ATLAS_OK[slot];
    vec4 aux = vec4(0.5, 0.5, 0.5, 0.0);
    if (mapped) {
        vec2 uv = vec2(ll.x / TAU, 0.5 + ll.y / PI);
        alb = atlasAlb(slot, uv);
        aux = atlasAux(slot, uv);
        nn  = bumpN(n, ax, aux.gb);
        atm = atmCol(type);
        if (type == 9)       { atm = vec3(1.00, 0.80, 0.60) * 0.4; }
        else if (type == 1)  { emi = vec3(1.6, 0.45, 0.08) * aux.r * 1.2; }
        else if (type == 14) { atm = vec3(0.75, 0.55, 1.00) * 0.5; }
        else if (type == 8)  { atm = vec3(0.90, 0.80, 0.55) * 0.5; }
        else if (type == 10) { atm = vec3(0.45, 0.90, 1.00); }
        else if (type == 3)  {
            wet = smoothstep(0.08, 0.25, alb.b - alb.r);
            float cl = aux.a;
            alb = mix(alb, vec3(0.96), cl * 0.92); wet *= 1.0 - cl; nn = mix(nn, n, cl);
            atm = vec3(0.30, 0.55, 1.00);
        }
        else if (type == 4)  { atm = vec3(0.70, 0.45, 0.30) * 0.5; }
        else if (type == 6)  {
            wet = smoothstep(0.06, 0.22, alb.b - alb.r) * smoothstep(0.5, 0.3, alb.r);
            emi = vec3(0.25, 1.0, 0.9) * aux.r * 0.9;
            float cl = aux.a;
            alb = mix(alb, vec3(0.94, 0.92, 1.0), cl * 0.9); wet *= 1.0 - cl; emi *= 1.0 - cl; nn = mix(nn, n, cl);
            atm = vec3(0.55, 0.45, 1.00) * 0.8;
        }
        else if (type == 12) { alb *= vec3(0.90, 0.95, 1.05); }
        else if (type == 15) { wet = smoothstep(0.05, 0.20, alb.b - alb.g) * smoothstep(0.55, 0.35, alb.r); atm = vec3(0.90, 0.40, 0.90) * 0.5; }
        else if (type == 13 || type == 19) {
            float v = smoothstep(0.72, 0.80, fbm3(sn * 9.0));
            emi = vec3(1.2, 0.30, 0.05) * v * 0.6 * smoothstep(0.35, 0.15, dot(alb, vec3(0.33)));
        }
        return;
    }

    if (type == 1) {
        float f = fbm3(sn * 6.0);
        float crack = 1.0 - smoothstep(0.0, 0.045, abs(f - 0.5));
        alb = vec3(0.10, 0.08, 0.07) * (0.6 + 0.8 * fbm3(sn * 14.0));
        emi = vec3(1.6, 0.35, 0.05) * crack * (0.7 + 0.5 * fbm3(sn * 3.0 + gFx * 3.0));
    } else if (type == 2) {
        alb = rockTex(ll, seed) * vec3(0.95, 0.55, 0.38);
    } else if (type == 3) {
        float land = smoothstep(0.52, 0.56, fbm3(sn * 2.2));
        vec3 sea = vec3(0.02, 0.10, 0.30), ground = mix(vec3(0.20, 0.32, 0.12), vec3(0.50, 0.42, 0.28), fbm3(sn * 7.0));
        alb = mix(sea, ground, land); wet = 1.0 - land;
        alb = mix(alb, vec3(0.92), smoothstep(0.80, 0.86, lat));
        float cl = smoothstep(0.50, 0.70, fbm3(spunN(n, ax, spin * 0.8) * 3.0 + 3.1));
        alb = mix(alb, vec3(0.95), cl * 0.85); wet *= 1.0 - cl;
        atm = vec3(0.30, 0.55, 1.00);
    } else if (type == 4) {
        alb = rockTex(ll, seed) * vec3(1.10, 0.62, 0.30) * (0.8 + 0.4 * fbm3(sn * 10.0));
        alb = mix(alb, vec3(0.90, 0.88, 0.85), smoothstep(0.88, 0.92, lat));
        atm = vec3(0.70, 0.45, 0.30) * 0.5;
    } else if (type == 5) {
        alb = rockTex(ll, seed) * 0.75;
    } else if (type == 6) {
        float land = smoothstep(0.48, 0.53, fbm3(sn * 2.6));
        alb = mix(vec3(0.02, 0.12, 0.16), mix(vec3(0.08, 0.40, 0.32), vec3(0.30, 0.45, 0.30), fbm3(sn * 8.0)), land);
        wet = 1.0 - land;
        float cl = smoothstep(0.55, 0.72, fbm3(spunN(n, ax, spin * 0.85) * 3.5 + 5.0));
        alb = mix(alb, vec3(0.92), cl * 0.8); wet *= 1.0 - cl;
        atm = vec3(0.30, 1.00, 0.85);
    } else if (type == 8) {
        alb = giantTex(ll, sn, 0.0, 1.0, 0.04);
        atm = vec3(0.90, 0.80, 0.55) * 0.5;
    } else if (type == 9) {
        alb = giantTex(ll, sn, -0.25, 1.7, 0.10) * vec3(1.05, 0.92, 0.80);
        vec2 sp = vec2(mod(ll.x + 1.2, TAU) - PI, ll.y + 0.35) * vec2(1.0, 2.2);
        float spot = smoothstep(0.32, 0.18, length(sp));
        alb = mix(alb, vec3(0.75, 0.30, 0.18), spot * 0.85);
        atm = vec3(1.00, 0.80, 0.60) * 0.4;
    } else if (type == 10) {
        float l = dot(giantTex(ll, sn, 0.0, 0.8, 0.02), vec3(0.33));
        alb = vec3(0.42, 0.80, 0.86) * (0.75 + 0.45 * l);
        atm = vec3(0.45, 0.90, 1.00);
    } else if (type == 14) {
        alb = giantTex(ll, sn, 0.55, 1.3, 0.06) * vec3(0.80, 0.70, 0.95);
        atm = vec3(0.75, 0.55, 1.00) * 0.5;
    } else if (type == 11) {
        alb = rockTex(ll, seed);
    } else if (type == 12) {
        float l = dot(rockTex(ll, seed), vec3(0.33));
        float crack = 1.0 - smoothstep(0.0, 0.03, abs(fbm3(sn * 5.0) - 0.5));
        alb = vec3(0.85, 0.90, 1.00) * (0.6 + 0.6 * l) - vec3(0.25, 0.35, 0.35) * crack;
    } else {
        alb = vec3(0.95, 0.80, 0.35) * (0.7 + 0.5 * fbm3(sn * 6.0));
        float v = smoothstep(0.72, 0.80, fbm3(sn * 9.0));
        alb = mix(alb, vec3(0.15, 0.05, 0.02), v);
        emi = vec3(1.2, 0.30, 0.05) * v * 0.6;
    }
}

vec3 litBy(vec3 p, vec3 n, vec3 rd, vec3 alb, vec3 atm, float wet, int self) {
    vec3 col = vec3(0.0);
    float mu = max(dot(n, -rd), 0.0);
    float a = clamp(length(atm), 0.0, 1.0);
    float rim = pow(1.0 - mu, 2.2);
    float w = ATM_WRAP * a;
    for (int li = 0; li < N_STAR; li++) {
        vec3 L = normalize(Bf(li).xyz - p);
        float ndl = dot(n, L);
        float sh = ndl > -0.3 ? shadowAt(p, self, li) : 0.0;
        vec3 Ls = starLight(li, p) * sh;
        float diff = clamp((ndl + w) / (1.0 + w), 0.0, 1.0);
        col += alb * Ls * diff;
        if (wet > 0.0) col += Ls * wet * 0.5 * pow(max(dot(reflect(-L, n), -rd), 0.0), 60.0) * step(0.0, ndl);
        float lit = clamp(ndl * 0.7 + 0.35, 0.0, 1.0);
        col += atm * Ls * (ATM_HAZE * diff + ATM_RIM * rim * lit);
    }
    return col;
}
vec3 shadeBody(int i, vec3 p, vec3 rd) {
    vec3 n = normalize(p - Bf(i).xyz);
    float R = max(Bf(i).w, 1e-4), mu = max(dot(n, -rd), 0.15);
    float texPerPx = gPxA * distance(gRo, p) / R * (ATLAS_TW / TAU) / mu;
    gLod = log2(max(texPerPx, 1e-3));
    vec3 alb, emi, atm, nn; float wet;
    surface(i, n, alb, emi, atm, wet, nn);
    return alb * AMBIENT + emi + litBy(p, nn, rd, alb, atm, wet, i);
}
#define MAX_SHELL 6

#define RED_CORE_COL vec3(1.0, 0.16, 0.045)
#define RED_DIM      0.6
#define GLARE_R      8.0
vec3 shadeStar(int s, vec3 p, vec3 rd, float pulse) {
    vec3 n = (p - Bf(s).xyz) / ST_R[s];
    float mu = max(dot(n, -rd), 0.0);
    float limb = 1.0 - 0.55 * (1.0 - mu) - 0.25 * (1.0 - mu) * (1.0 - mu);
    if (s == 0) {
        vec3 core = vec3(1.0), rim = vec3(0.70, 0.82, 1.0);
        vec3 c = mix(core, rim, pow(1.0 - mu, 1.4)) * 3.4 * max(limb, 0.05);
        if (gSkin > 0.5) c *= SKIN_TEAL;
        return c * (1.0 + 0.3 * pulse);
    }
    return vec3(0.0);
}
vec3 atmoShellOne(int i, vec3 nX, float b, vec3 c, float R) {
    vec3 ac = atmCol(bodyType(i));
    if (dot(ac, ac) < 1e-6) return vec3(0.0);
    float h = (b - R) / (R * ATM_H);
    if (h < 0.0 || h > 4.0) return vec3(0.0);
    vec3 n = normalize(nX - c);
    float dens = exp(-h) * (1.0 - exp(-h * 6.0 - 0.3));
    float path = sqrt(max(1.0 - pow(b / (R * (1.0 + 4.0 * ATM_H)), 2.0), 0.0)) + 0.3;
    vec3 g = vec3(0.0);
    for (int li = 0; li < N_STAR; li++) {
        vec3 L = normalize(Bf(li).xyz - c);
        float lit = clamp(dot(n, L) * 0.75 + 0.3, 0.0, 1.0);
        g += ac * starLight(li, c) * lit * dens * path * ATM_GLOW;
    }
    return g;
}
void shadeRing(int k, vec3 pq, vec3 rd, out vec3 rc, out float alpha) {
    rc = vec3(0.0); alpha = 0.0;
    float dens = ringDens(k, pq, true);
    if (dens <= 0.0) return;
    vec3 ax = spinAxis(k), rcen = Bf(B_PL + k).xyz;
    float camSide = sign(dot((pq - rd * 1e-3) - rcen, ax));
    rc = ringCol(k) * AMBIENT;
    float back = 0.0;
    for (int li = 0; li < N_STAR; li++) {
        vec3 L = normalize(Bf(li).xyz - pq);
        float fwd = pow(max(dot(rd, L), 0.0), 6.0);
        back = max(back, fwd);
        vec3 Ls = starLight(li, pq) * shadowAt(pq, -1, li);
        float tilt = abs(dot(ax, L));
        if (camSide * sign(dot(Bf(li).xyz - rcen, ax)) > 0.0) {
            rc += ringCol(k) * Ls * ((0.35 + 0.65 * tilt) * (1.0 - 0.6 * fwd) + RING_FWD * fwd);
        } else {
            float trans = 4.0 * dens * (1.0 - dens);
            rc += ringCol(k) * Ls * (RING_TRANS * trans * (0.4 + 0.6 * tilt) + RING_FWD * fwd * (1.0 - 0.5 * dens));
        }
    }
    alpha = dens * (0.85 - 0.35 * back);
}
int ringOf(int i) { for (int n = 0; n < N_RING; n++) if (B_PL + RING_K[n] == i) return n; return -1; }
#if SKY_BOX == 1
uniform samplerCube u_skycube;
float gNebLod = 0.0;
uniform sampler2D u_nebula;
#define SBX_ALIGN   1
#define SBX_NEB_A   vec2(-167.0, -2.0)
#define SBX_NEB_B   vec2(-21.0, -22.0)
vec3 sbxDirLL(vec2 ll) { float lo = radians(ll.x), la = radians(ll.y); return vec3(cos(la) * cos(lo), sin(la), cos(la) * sin(lo)); }
mat3 sbxQ() { vec3 A = sbxDirLL(SBX_NEB_A), B = sbxDirLL(SBX_NEB_B); vec3 P = normalize(cross(A, B)); return mat3(A, cross(P, A), P); }
#define SBX_ALIGNED 2
#define SBX_TILT 0.35
mat3 sbxTilt() { vec3 k = vec3(0.7071, 0.7071, 0.0); float c = cos(SBX_TILT), s = sin(SBX_TILT);
    return mat3(c + k.x * k.x * (1.0 - c), k.x * k.y * (1.0 - c), -k.y * s,
                k.x * k.y * (1.0 - c), c + k.y * k.y * (1.0 - c), k.x * s,
                k.y * s, -k.x * s, c); }
#if SBX_ALIGNED == 1
#define SBX_Q sbxQ()
#elif SBX_ALIGNED == 2
#define SBX_Q (sbxQ() * sbxTilt())
#else
#define SBX_Q mat3(-0.3044324, 0.9028025, -0.3808417, 0.4184483, -0.1482536, -0.8665041, -0.8435236, -0.4137036, -0.3302147)
#endif
#define SKY64_GAIN      6.0
#define SKY64_SHARP     0.5
#define SKY64_MAXGRAD   0.026
#define SKY_LOD_OPEN    2.0
#define SKY_LOD_RING    0.5
#define SKY_MEAN_DISP   0.086
#define SKY_MEAN_OCT    4.0
#define SKY_STREAK_GAIN 2.0
#define SKY_STREAK_RATIO 8.0
#define SKY_STREAK_TAPS 5
#define SKY_STAR_GCUT   8.5
#define SBX_GAIN        3.20
#define SBX_CAPTURE     2.6
#define NEB_W           16383.0
#define NEB_GAIN        1.0
#define NEB_DUST        1.0
#define SBX_CONTRAST  1.4
#define SBX_SATURATION 1.45
#define SBX_BLACK     -0.02
vec3 skyGrade(vec3 c) {
    c = max(c, 0.0);
    c = 0.18 * pow(c / 0.18 + 1e-6, vec3(SBX_CONTRAST));
    float l = dot(c, vec3(0.2126, 0.7152, 0.0722));
    c = max(mix(vec3(l), c, SBX_SATURATION), 0.0);
    return max(c + SBX_BLACK, 0.0);
}
#define SBX_COARSE_DIM 0.0
#define SBX_MEAN_FADE  0.0
vec3 skyRead(vec3 d, float L) { return textureLod(u_skycube, d, L).rgb * SKY64_GAIN * exp2(-SBX_COARSE_DIM * max(L - 2.0, 0.0)); }
vec3 skyTuned(vec3 dir, float b, vec3 dStraight, float disp, float lodIn, out float lodOut, out float meanW) {
    vec3 d = SBX_Q * dir;
    meanW = 0.0;
    float L = lodIn; float prox = 1.0 - smoothstep(SBX_CAPTURE * 1.05, SBX_CAPTURE * 3.0, b);
    vec3 gx = vec3(0.0), gy = vec3(0.0);
    if (lodIn < 0.0) {
        gx = dFdx(d) * SKY64_SHARP; gy = dFdy(d) * SKY64_SHARP;
        float ga = dot(gx, gx), gb = dot(gx, gy), gc = dot(gy, gy), gtr = 0.5 * (ga + gc);
        float gMajor = sqrt(gtr + sqrt(max(gtr * gtr - (ga * gc - gb * gb), 0.0)));
        if (gMajor > SKY64_MAXGRAD) { float k = SKY64_MAXGRAD / gMajor; gx *= k; gy *= k; gMajor = SKY64_MAXGRAD; }
        float texel = 1.5708 / 16384.0;
        float Lt = log2(max(gMajor / SKY64_SHARP, 1e-9) / texel);
        float Lmax = SKY_LOD_OPEN + SKY_LOD_RING * prox;
        L = clamp(Lt, 0.0, Lmax);
        meanW = SBX_MEAN_FADE * clamp((Lt - Lmax) / SKY_MEAN_OCT, 0.0, 1.0);
    }
    lodOut = L;
    vec3 c;
    if (disp < 1e-3) {
        c = skyRead(d, L);
    } else {
        vec3 bend = dir - dStraight;
        vec3 acc = vec3(0.0), wsum = vec3(0.0);
        for (int k = 0; k < SPLIT_N; k++) {
            float tt = 1.0 - 2.0 * float(k) / float(SPLIT_N - 1);
            vec3 w = vec3(exp(-pow((tt - 0.75) / SPLIT_SIGMA, 2.0)), exp(-pow(tt / SPLIT_SIGMA, 2.0)), exp(-pow((tt + 0.75) / SPLIT_SIGMA, 2.0)));
            acc += w * skyRead(SBX_Q * normalize(dStraight + bend * (1.0 + tt * disp)), L);
            wsum += w;
        }
        c = acc / wsum;
    }
    if (lodIn < 0.0 && prox > 0.001) {
        float texel = 1.5708 / 16384.0;
        vec3 jx = gx / SKY64_SHARP, jy = gy / SKY64_SHARP;
        float a = dot(jx, jx), bb = dot(jx, jy), cc = dot(jy, jy);
        float tr = 0.5 * (a + cc), dt = sqrt(max(tr * tr - (a * cc - bb * bb), 0.0));
        float l1 = tr + dt;
        vec2 v1 = (abs(bb) > 1e-20) ? normalize(vec2(bb, l1 - a)) : ((a >= cc) ? vec2(1, 0) : vec2(0, 1));
        vec3 ax = jx * v1.x + jy * v1.y;
        float axl = length(ax);
        if (axl > 1e-12) {
            ax /= axl;
            float half_ = 0.5 * min(sqrt(l1), texel * exp2(L) * SKY_STREAK_RATIO);
            vec3 acc = vec3(0.0); float wt = 0.0;
            for (int i = -SKY_STREAK_TAPS; i <= SKY_STREAK_TAPS; i++) {
                float f = float(i) / float(SKY_STREAK_TAPS);
                float w = exp(-2.5 * f * f);
                acc += w * skyRead(normalize(d + ax * (f * half_)), L);
                wt += w;
            }
            c = mix(c, acc / wt * SKY_STREAK_GAIN, smoothstep(0.05, 0.9, prox));
        }
    }
    float pk = max(c.r, max(c.g, c.b)) / SKY64_GAIN;
    float thr = 0.5 * 0.13 * pow(10.0, 0.148 * (11.7 - SKY_STAR_GCUT));
    c *= smoothstep(thr * 0.5, thr * 1.5, pk);
    c *= SBX_GAIN;
    float lensStress = smoothstep(SBX_CAPTURE * 1.05, SBX_CAPTURE * 2.5, b);
    c = mix(vec3(dot(c, vec3(0.299, 0.587, 0.114))), c, clamp(lensStress, 0.35, 1.0));
    vec2 nuv = vec2(atan(d.z, d.x) / TAU + 0.5, 1.0 - acos(clamp(d.y, -1.0, 1.0)) / PI);
    vec4 neb = texture(u_nebula, vec2(wrapU(nuv.x, NEB_W), nuv.y));
    float ext = clamp(neb.a * NEB_DUST, 0.0, 1.0);
    return mix(skyGrade(c * (1.0 - ext) + neb.rgb * NEB_GAIN), vec3(SKY_MEAN_DISP), meanW);
}
#endif
#if RING_SRC == 1
#define RBX_TAU     1.0
#define RBX_ALBEDO  0.9
#define RBX_DUST    0.22
#define RBX_GLOW    2.2
#define RBX_GLOW_W  2.0
#define RBX_GLOW_T  7500.0
#define RBX_FWD     0.55
float ringDensAt(float rc, float pc, float lod) {
    vec2 xy = rc * u_ring.x * vec2(cos(pc), sin(pc));
    vec2 uv = xy / (2.0 * u_ring.y) + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) || rc < 0.52) return 0.0;
    return textureLod(u_ringMap, uv, lod).r / max(u_ring.z, 1e-3);
}
float ringRedshift(float r, float lam) {
    float a = KN_A, Q = KN_Q, M = KN_M;
    float wq = sqrt(max(M * r - Q * Q, 1e-6));
    float Om = wq / (r * r + a * wq);
    float V = (2.0 * M * r - Q * Q) / (r * r);
    float gtt = -(1.0 - V), gtp = -a * V, gpp = r * r + a * a + a * a * V;
    float ut = inversesqrt(max(-(gtt + 2.0 * Om * gtp + Om * Om * gpp), 0.02));
    return 1.0 / max(ut * (1.0 - Om * lam), 0.05);
}
float ringPhase(float c) {
    float g = RBX_FWD, d = 1.0 + g * g - 2.0 * g * c;
    return (1.0 - g * g) / (d * sqrt(d)) * pow(1.0 + g * g, 1.5) / (1.0 - g * g);
}
vec4 ringCross(float rc, float pc, float lam, vec3 Xw) {
    if (u_ring.w < 0.5) return vec4(0.0);
    float texRs = 2.0 * u_ring.y / float(textureSize(u_ringMap, 0).x) / max(u_ring.x, 1e-3);
    float lod = max(0.0, log2(gPxA * length(Xw - gRo) / RS_W / texRs));
    float dens = ringDensAt(rc, pc, lod);
    if (dens <= 0.002) return vec4(0.0);
    float alpha = 1.0 - exp(-RBX_TAU * dens);
    vec3 toCam = normalize(gRo - Xw);
    vec3 dust = vec3(0.0);
    for (int s = 0; s < N_STAR; s++) {
        vec3 fromStar = normalize(Xw - Bf(s).xyz);
        dust += starLight(s, Xw) * ringPhase(dot(fromStar, -toCam));
    }
    dust *= RBX_ALBEDO * RBX_DUST;
    float rin = u_ringEdge.x / max(u_ring.x, 1e-3);
    float gw = 1.0 - smoothstep(rin, rin + RBX_GLOW_W, rc);
    vec3 glow = vec3(0.0);
    if (gw > 0.0) {
        float g = ringRedshift(max(rc, 0.58), lam);
        vec3 c = kelvinToRgb(g * RBX_GLOW_T * pow(max(rin / max(rc, 0.58), 0.3), 0.75));
        float g2 = g * g;
        glow = c * c * g2 * g2 * gw * RBX_GLOW;
    }
    return vec4((dust + glow) * alpha, alpha);
}
#endif
struct Layer { float tau; vec3 e; float a; };

vec3  gP[BODY_NS + 1];   float gTau[BODY_NS + 1];
float gR[BODY_NS + 1];
#define BAND_SAG 1.0
vec3  gPD[BODY_NS_D + 1]; float gTauD[BODY_NS_D + 1];

#ifndef SAG_PX
#define SAG_PX 0.5
#endif
#ifndef SAG_EPS
#define SAG_EPS 0.0002
#endif
int refineNR(int i0, int i1) {
    float sag = 0.0;
    for (int i = 0; i < BODY_NS; i++) {
        if (i < i0 || i > i1 + 1) continue;
        int a = max(i - 1, 0), b = min(i + 1, BODY_NS);
        if (a == i || b == i) continue;
        vec3 d = gP[b] - gP[a]; float L2 = max(dot(d, d), 1e-12);
        vec3 e = gP[i] - gP[a]; sag = max(sag, length(e - d * (dot(e, d) / L2)));
    }
    float eps = max(SAG_EPS, SAG_PX * gPxA * length(gP[min(i1 + 1, BODY_NS)] - gP[0]));
    if (sag < 4.0 * eps) return 2;
    if (sag < 16.0 * eps) return 4;
    return BODY_NR;
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    gT = orbitTime(st(2, 0), st(10, 0), st(11, 0));
    gFx = worldTime(st(2, 0), st(10, 0), st(11, 0));
    gSkin = st(13, 0).r;
    if (u_pal_on > 0.5) { gSkin = 1.0; gPalW = u_pal_w; gPalR = u_pal_r; }
    vec4  q    = normalize(st(0, 0));
    float camD = exp(st(1, 0).w);
    float pulse = STAR_PULSE;

    vec2 uv = (fragCoord - 0.5 * iResolution.xy) / iResolution.y;
    vec4 qi = qconj(q);
    float tgt = st(7, 0).r;
    vec3 ctr = tgt > 0.5 ? Bf(int(tgt) - 1).xyz : vec3(0.0);
    { vec4 c14 = st(14, 0); if (c14.w > 0.5) ctr = c14.xyz; }
    vec3 ro = ctr + qrot(qi, vec3(0.0, 0.0, -camD));
    vec3 rd = qrot(qi, normalize(vec3(uv, FOCAL)));
    {
        float L = length(ro);
        if (L < CAM_RMIN * RS_W) ro = ro * (CAM_RMIN * RS_W / max(L, 1e-6));
    }
    float pxA = 1.0 / (iResolution.y * FOCAL);
    gRo = ro; gPxA = pxA;

    vec3 relR = toHole(ro), rdh = dirToHole(rd);
    float r = length(relR);
    float th = kacos(clamp(relR.z / r, -1.0, 1.0));
    float ph = katan2(relR.y, relR.x);
    vec3 er = relR / r;
    vec3 eph = vec3(-sin(ph), cos(ph), 0.0);
    vec3 eth = vec3(cos(th) * cos(ph), cos(th) * sin(ph), -sin(th));
    vec3 n = -rdh;
    KRay R = knSetup(r, th, ph, vec3(dot(n, er), dot(n, eth), dot(n, eph)));

    bool want[N_BODY]; bool any = false;
    float bImp = 1e9;
    {
        float tch = max(dot(-relR, rdh), 0.0);
        vec3 perp = -relR - rdh * tch;
        float b = length(perp); bImp = b;
        float alphaB = 2.0 / max(b, 1.0) + 2.945 / max(b * b, 1.0);
        vec3 rd2 = normalize(rdh * cos(alphaB) + (perp / max(b, 1e-6)) * sin(alphaB));
        vec3 o2 = relR + rdh * tch;
        float x1 = dot(relR, rdh);
        vec3 perpT = -relR + rdh * x1;
        float bt = length(perpT);
        float fracB = 0.5 * (1.0 - x1 / sqrt(x1 * x1 + bt * bt + 1e-9));
        float alphaT = (2.0 / max(bt, 1.0) + 2.945 / max(bt * bt, 1.0)) * fracB;
        vec3 rd3 = normalize(rdh * cos(alphaT) + (perpT / max(bt, 1e-6)) * sin(alphaT));
        vec3 o3 = relR + rdh * tch;
        for (int k = 0; k < N_BODY; k++) {
            want[k] = false;
            if (k >= N_LENSED || !bodyOn(k)) continue;
            vec4 bk = Bf(k);
            vec3 cb = toHole(bk.xyz);
            float rsh = bk.w * (1.0 + 4.0 * ATM_H);
            int rn = ringOf(k); if (rn >= 0) rsh = max(rsh, PL_ROUT[RING_K[rn]] * 1.1);
            rsh /= RS_W;
            rsh += length(mbH(k));
            vec3 oc = cb - relR;
            float tcl = max(dot(oc, rdh), 0.0);
            float dStraight = length(oc - rdh * tcl), dBent = 1e9;
            if (tch > 0.0) { vec3 oc2 = cb - o2; float t2 = max(dot(oc2, rd2), 0.0); dBent = length(oc2 - rd2 * t2); }
            vec3 pS = relR + rdh * tcl;
            vec3 oc3 = cb - o3;
            vec3 pB = o3 + rd3 * max(dot(oc3, rd3), 0.0);
            vec3 sb = pB - pS;
            float dSpan = length(cb - (pS + sb * clamp(dot(cb - pS, sb) / max(dot(sb, sb), 1e-9), 0.0, 1.0)));
            bool ok = dStraight < rsh + BODY_PRE || b < BODY_HOLE || dBent < rsh + BODY_PRE2 || dSpan < rsh + BODY_PRE;
            want[k] = ok; any = any || ok;
            if (k < N_STAR && !ok) {
                float rg = bk.w * GLARE_R / RS_W;
                any = any || dStraight < rg + BODY_PRE || dBent < rg + BODY_PRE2 || dSpan < rg + BODY_PRE;
            }
        }
    }
#ifdef NO_BODIES
    for (int k = 0; k < N_BODY; k++) want[k] = false; any = false;
#endif
#ifndef DISK_SCAN
#define DISK_SCAN (DISK_ORDERS + 2)
#endif
    float tcs[DISK_ORDERS], rcs[DISK_ORDERS], pcs[DISK_ORDERS];
    float fph[DISK_ORDERS];
    float ph0 = 0.0;
    if (R.rcase != 1 && !R.vort) { float K2 = 2.0 * R.thK, jf = floor(R.thX0 / K2); if (jf * K2 >= R.thX0) jf -= 1.0; ph0 = R.thX0 / K2 - jf; }
    int ncross = 0; float tLast = 0.0;
    for (int i = 0; i < DISK_ORDERS; i++) { tcs[i] = 1.0; rcs[i] = 0.0; pcs[i] = 0.0; fph[i] = 0.0; }
#ifndef NO_DISK
    if (R.rcase != 1) for (int i = 0; i < DISK_SCAN; i++) {
        if (ncross >= DISK_ORDERS) break;
        float tc = knCrossTau(R, i);
        if (tc > 0.0) break;
        float rc = knR(R, tc);
#if RING_SRC == 1
        if (rc < 0.52 || rc > 1.42 * u_ring.y / max(u_ring.x, 1e-3)) continue;
#else
        if (rc < DISK_RIN || rc > DISK_ROUT) continue;
#endif
        tcs[ncross] = tc; rcs[ncross] = rc; fph[ncross] = float(i) + ph0; ncross++; tLast = min(tLast, tc);
    }
#endif

    int   nCoarse = 0, nDense = 0;
    float tPole = 1.0; bool wedge = false;
    if (R.rcase != 1 && (any || ncross > 0)) {
        vec2 tf = knTauAtR(R, BODY_RMAX);
        float ta = 0.0;
        float tb = any ? ((tf.y < 0.0) ? tf.y : -R.send * 0.999) : 0.0;
        tb = min(tb, tLast - 1e-4);
        tb = max(tb, -R.send * 0.999);
        if (tb < ta) {
            float phi = ph;
            float r0 = r, c0 = clamp(cos(th), -1.0, 1.0);
            float rate0 = knPhiRate(R, r0, c0);
            if (!R.vort && R.up > POLE_COS * POLE_COS) {
                float K = R.thK;
                float s0 = POLE_COS / sqrt(R.up);
                float F0 = ellF(kasin(min(s0, 1.0)), R.thm);
                float X0 = R.thX0, Xb = R.thX0 + R.thw * tb;
                float j = floor((X0 - F0) / (2.0 * K));
                float Xe = 2.0 * j * K + F0;
                if (Xe > Xb) tPole = (Xe - X0) / R.thw;
            } else if (R.vort) {
                float rq0 = rate0, tq = ta; bool npq = abs(c0) > POLE_COS;
                for (int i = 1; i <= BODY_NS; i++) {
                    float t = mix(ta, tb, float(i) / float(BODY_NS));
                    float ci = clamp(knCosTh(R, t), -1.0, 1.0);
                    bool np_ = abs(ci) > POLE_COS;
                    if (tPole == 1.0 && ((npq && !np_) || (np_ && i == BODY_NS))) tPole = t;
                    tq = t; npq = np_;
                }
            }
            bool wedgeC = tPole < 1.0;
            wedge = wedgeC && any;
            if (wedgeC) for (int j = 0; j < DISK_ORDERS; j++) if (tcs[j] < 0.0) pcs[j] = ph + knDPhi(R, tcs[j]);
            gP[0] = relR; gTau[0] = ta; gR[0] = r;
            vec3 prev = relR; float tprev = ta;
#if KN_STEP
            KStep S = knStepAt(R, ta, (tb - ta) / float(BODY_NS));
#endif
            for (int i = 1; i <= BODY_NS; i++) {
                float t = mix(ta, tb, float(i) / float(BODY_NS));
#if KN_STEP
                knStepNext(R, S);
                float ri = knStepR(R, S), ci = clamp(knStepCosTh(R, S), -1.0, 1.0);
#else
                float ri = knR(R, t), ci = clamp(knCosTh(R, t), -1.0, 1.0);
#endif
                float rate1 = knPhiRate(R, ri, ci);
                if (!wedgeC) for (int j = 0; j < DISK_ORDERS; j++) {
                    if (tcs[j] <= tprev && tcs[j] > t) {
                        float ratec = knPhiRate(R, rcs[j], 0.0);
                        pcs[j] = phi + 0.5 * (rate0 + ratec) * (tcs[j] - tprev);
                    }
                }
                phi = phi + 0.5 * (rate0 + rate1) * (t - tprev);
                rate0 = rate1;
                float si = sqrt(1.0 - ci * ci);
                vec3 pi_ = vec3(ri * si * cos(phi), ri * si * sin(phi), ri * ci);
                gP[i] = pi_; gTau[i] = t; gR[i] = ri;
                prev = pi_; tprev = t;
            }
            nCoarse = BODY_NS + 1;
            if (wedge) {
                float phE = ph + knDPhi(R, tPole);
                float rE = knR(R, tPole), cE = clamp(knCosTh(R, tPole), -1.0, 1.0);
                float sE = sqrt(1.0 - cE * cE);
                gPD[0] = vec3(rE * sE * cos(phE), rE * sE * sin(phE), rE * cE); gTauD[0] = tPole;
                float rateE = knPhiRate(R, rE, cE), tprevE = tPole;
#if KN_STEP
                KStep S = knStepAt(R, tPole, (tb - tPole) / float(BODY_NS_D));
#endif
                for (int i = 1; i <= BODY_NS_D; i++) {
                    float t = mix(tPole, tb, float(i) / float(BODY_NS_D));
#if KN_STEP
                    knStepNext(R, S);
                    float ri = knStepR(R, S), ci = clamp(knStepCosTh(R, S), -1.0, 1.0);
#else
                    float ri = knR(R, t), ci = clamp(knCosTh(R, t), -1.0, 1.0);
#endif
                    float rate1 = knPhiRate(R, ri, ci);
                    phE += 0.5 * (rateE + rate1) * (t - tprevE);
                    rateE = rate1;
                    float si = sqrt(1.0 - ci * ci);
                    gPD[i] = vec3(ri * si * cos(phE), ri * si * sin(phE), ri * ci); gTauD[i] = t;
                    tprevE = t;
                }
                nDense = BODY_NS_D + 1;
            }
        }
    }

    float tauBody = -1e9; int hit = -1; vec3 hitP = vec3(0.0), hitD = vec3(0.0, 0.0, 1.0); float hitB = 0.0;
    float hitCovM = 1.0; vec3 hitShift = vec3(0.0);
    Layer rings[N_RING]; vec3 ringD[N_RING];
    for (int nr = 0; nr < N_RING; nr++) { rings[nr].tau = 1.0; rings[nr].e = vec3(0.0); rings[nr].a = 0.0; ringD[nr] = vec3(0.0); }

    vec3 shell[MAX_SHELL]; float shellTau[MAX_SHELL]; int shellId[MAX_SHELL]; int ns = 0;
    float sysNear[N_STAR], sysTau[N_STAR];
    for (int sidx = 0; sidx < N_STAR; sidx++) {
        vec3 cs = toHole(Bf(sidx).xyz); float dn = 1e9, tn = 0.0;
        if (nCoarse > 0) for (int i = 0; i < BODY_NS; i++) {
            if (wedge && gTau[i] <= tPole) break;
            vec3 a = gP[i], d = gP[i + 1] - a; float L2 = max(dot(d, d), 1e-9);
            float h = clamp(dot(cs - a, d) / L2, 0.0, 1.0); float dd = length(cs - (a + d * h));
            if (dd < dn) { dn = dd; tn = mix(gTau[i], gTau[i + 1], h); }
        }
        if (wedge) for (int i = 0; i < BODY_NS_D; i++) {
            vec3 a = gPD[i], d = gPD[i + 1] - a; float L2 = max(dot(d, d), 1e-9);
            float h = clamp(dot(cs - a, d) / L2, 0.0, 1.0); float dd = length(cs - (a + d * h));
            if (dd < dn) { dn = dd; tn = mix(gTauD[i], gTauD[i + 1], h); }
        }
        if (nCoarse == 0) {
            vec3 oc = cs - relR; float tc = max(dot(oc, rdh), 0.0); dn = length(oc - rdh * tc); tn = -tc;
        }
        sysNear[sidx] = dn; sysTau[sidx] = tn;
    }
#ifdef NO_BODYLOOP
    nCoarse = 0;
#endif
    if (nCoarse > 0) for (int k = 0; k < N_LENSED; k++) {
        if (!want[k]) continue;
        if (ringMoonSlot(k) < 0 && sysNear[bodyStar(k)] > SYS_BOUND_R[bodyStar(k)] / RS_W + BODY_SEGM + 1.0) continue;
        vec4 bk = Bf(k);
        vec3 cb = toHole(bk.xyz);
        float rho = bk.w / RS_W;
        float rsh = bk.w * (1.0 + 4.0 * ATM_H);
        int rn = ringOf(k); if (rn >= 0) rsh = max(rsh, PL_ROUT[RING_K[rn]] * 1.1);
        rsh /= RS_W;
        vec3 mH = mbH(k); float mL = length(mH);
        rsh += mL;
        float bD = 1e9; int segC = -1, segD = -1;
        float rb = length(cb), reach = rsh + BODY_SEGM + BAND_SAG;
        for (int i = 0; i < BODY_NS; i++) {
            if (wedge && gTau[i] <= tPole) break;
            float r0 = gR[i], r1 = gR[i + 1];
            if (max(r0, r1) < rb - reach || min(r0, r1) > rb + reach) continue;
            vec3 a = gP[i], d = gP[i + 1] - a;
            float L2 = max(dot(d, d), 1e-9);
            float h = clamp(dot(cb - a, d) / L2, 0.0, 1.0);
            float dd = length(cb - (a + d * h));
            if (dd < bD) { bD = dd; segC = i; }
        }
        if (wedge) for (int i = 0; i < BODY_NS_D; i++) {
            vec3 a = gPD[i], d = gPD[i + 1] - a;
            float L2 = max(dot(d, d), 1e-9);
            float h = clamp(dot(cb - a, d) / L2, 0.0, 1.0);
            float dd = length(cb - (a + d * h));
            if (dd < bD) { bD = dd; segC = -1; segD = i; }
        }
        if (bD > rsh + BODY_SEGM) continue;
        if (rn >= 0 && segD < 0 && bD > bk.w * (1.0 + 4.0 * ATM_H) / RS_W + mL + BODY_SEGM) {
            int kk = RING_K[rn]; vec3 ax = dirToHole(spinAxis(kk));
            float rIn = PL_RIN[kk] * 0.9 / RS_W - BODY_SEGM, rOut = PL_ROUT[kk] * 1.1 / RS_W + BODY_SEGM;
            for (int i = 0; i < BODY_NS; i++) {
                if (wedge && gTau[i] <= tPole) break;
                float sa = dot(gP[i] - cb, ax), sb = dot(gP[i + 1] - cb, ax);
                if (sa * sb > 0.0) continue;
                float f0 = (sa != sb) ? sa / (sa - sb) : 0.5;
                float rr0 = length(mix(gP[i], gP[i + 1], f0) - cb);
                if (rr0 < rIn || rr0 > rOut) continue;
                int i0 = (f0 < 0.15) ? max(i - 1, 0) : i, i1 = (f0 > 0.85) ? min(i + 1, BODY_NS - 1) : i;
                int nS = refineNR(i0, i1) * (i1 + 1 - i0);
                float tA = gTau[i0], tB = gTau[i1 + 1]; vec3 pa = gP[i0];
                float phr = katan2(pa.y, pa.x);
                float ra = length(pa), ca = clamp(pa.z / max(ra, 1e-6), -1.0, 1.0);
                float rateA = knPhiRate(R, ra, ca);
                vec3 pr2 = pa; float tp2 = tA;
#if KN_STEP
                KStep S = knStepAt(R, tA, (tB - tA) / float(nS));
#endif
                for (int j = 1; j <= BODY_NR * 2; j++) {
                    if (j > nS) break;
                    float t = mix(tA, tB, float(j) / float(nS));
#if KN_STEP
                    knStepNext(R, S);
                    float rj = knStepR(R, S), cj = clamp(knStepCosTh(R, S), -1.0, 1.0);
#else
                    float rj = knR(R, t), cj = clamp(knCosTh(R, t), -1.0, 1.0);
#endif
                    float rateJ = knPhiRate(R, rj, cj);
                    phr = phr + 0.5 * (rateA + rateJ) * (t - tp2);
                    rateA = rateJ;
                    float sj = sqrt(1.0 - cj * cj);
                    vec3 pj = vec3(rj * sj * cos(phr), rj * sj * sin(phr), rj * cj);
                    vec3 dsg = pj - pr2;
                    float qa = dot(pr2 - cb, ax), qb = dot(pj - cb, ax);
                    if (qa * qb < 0.0 && rings[rn].tau > 0.5) {
                        float f = qa / (qa - qb); vec3 X = pr2 + dsg * f;
                        float rr = length(X - cb) * RS_W;
                        if (rr > PL_RIN[kk] * 0.9 && rr < PL_ROUT[kk] * 1.1) {
                            rings[rn].tau = mix(tp2, t, f); rings[rn].e = fromHole(X); rings[rn].a = 1.0;
                            ringD[rn] = normalize(dirFromHole(dsg / max(length(dsg), 1e-9)));
                        }
                    }
                    pr2 = pj; tp2 = t;
                }
                break;
            }
            continue;
        }
        float tA, tB; vec3 pa; int nSeg, nrB = BODY_NR;
        if (segD >= 0) {
            int i0 = max(segD - 1, 0), i1 = min(segD + 1, BODY_NS_D - 1);
            for (int w = 0; w < BODY_WALK; w++) { if (i0 == 0 || length(gPD[i0] - cb) >= rho + mL) break; i0--; }
            tA = gTauD[i0]; tB = gTauD[i1 + 1]; pa = gPD[i0]; nSeg = i1 + 1 - i0;
        } else {
            int i0 = max(segC - 1, 0), i1 = min(segC + 1, BODY_NS - 1);
            for (int w = 0; w < BODY_WALK; w++) { if (i0 == 0 || length(gP[i0] - cb) >= rho + mL) break; i0--; }
            tA = gTau[i0]; tB = gTau[i1 + 1]; pa = gP[i0]; nSeg = i1 + 1 - i0; nrB = refineNR(i0, i1);
        }
        int NR3 = nrB * nSeg;
        float phr = katan2(pa.y, pa.x);
        float ra = length(pa), ca = clamp(pa.z / max(ra, 1e-6), -1.0, 1.0);
        float rateA = knPhiRate(R, ra, ca);
        vec3 pr2 = pa; float tp2 = tA;
        float dmin = 1e9; vec3 nX = pa; float tauN = tA;
        bool hitK = false;
#if KN_STEP
        KStep S = knStepAt(R, tA, (tB - tA) / float(NR3));
#endif
        for (int j = 1; j <= BODY_NR * (3 + BODY_WALK); j++) {
            if (j > NR3) break;
            float t = mix(tA, tB, float(j) / float(NR3));
#if KN_STEP
            knStepNext(R, S);
            float rj = knStepR(R, S), cj = clamp(knStepCosTh(R, S), -1.0, 1.0);
#else
            float rj = knR(R, t), cj = clamp(knCosTh(R, t), -1.0, 1.0);
#endif
            float rateJ = knPhiRate(R, rj, cj);
            phr = phr + 0.5 * (rateA + rateJ) * (t - tp2);
            rateA = rateJ;
            float sj = sqrt(1.0 - cj * cj);
            vec3 pj = vec3(rj * sj * cos(phr), rj * sj * sin(phr), rj * cj);
            vec3 dsg = pj - pr2;
            float Ls = max(length(dsg), 1e-9); vec3 u = dsg / Ls;
            float h = clamp(dot(cb - pr2, u), 0.0, Ls);
            float d = length(cb - (pr2 + u * h));
            if (d < dmin) { dmin = d; nX = pr2 + u * h; tauN = mix(tp2, t, h / Ls); }
            if (!hitK) {
                vec3 cbs = cb; float covM = 1.0, sMid = 0.0; bool cand = true;
                if (mL > 1e-6) {
                    vec3 oc0 = pr2 - cb;
                    vec3 w0 = oc0 - u * dot(oc0, u), wm = mH - u * dot(mH, u);
                    float qA = dot(wm, wm), qB = dot(w0, wm), qC = dot(w0, w0) - rho * rho;
                    if (qA < 1e-12) cand = qC <= 0.0;
                    else {
                        float dq = qB * qB - qA * qC;
                        cand = dq >= 0.0;
                        if (cand) {
                            float sq = sqrt(dq), s0 = max((-qB - sq) / qA, 0.0), s1 = min((-qB + sq) / qA, 1.0);
                            cand = s1 > s0;
                            covM = s1 - s0; sMid = 0.5 * (s0 + s1); cbs = cb - mH * sMid;
                        }
                    }
                }
                vec3 oc = pr2 - cbs;
                float bq = dot(oc, u), cq = dot(oc, oc) - rho * rho, disc = bq * bq - cq;
                if (cand && disc >= 0.0) {
                    float te = -bq - sqrt(disc);
                    if (te >= 0.0 && te <= Ls) {
                        float thit = mix(tp2, t, te / Ls);
                        hitK = true;
                        if (thit > tauBody) {
                            tauBody = thit; hit = k;
                            hitP = fromHole(pr2 + u * te); hitD = normalize(dirFromHole(u));
                            hitB = sqrt(max(dot(oc, oc) - bq * bq, 0.0)) * RS_W;
                            hitCovM = covM; hitShift = dirFromHole(mH * sMid) * RS_W;
                        }
                    }
                }
            }
            if (rn >= 0 && rings[rn].tau > 0.5) {
                int kk = RING_K[rn]; vec3 ax = dirToHole(spinAxis(kk));
                float sa = dot(pr2 - cb, ax), sb = dot(pj - cb, ax);
                if (sa * sb < 0.0) {
                    float f = sa / (sa - sb); vec3 X = pr2 + dsg * f;
                    float rr = length(X - cb) * RS_W;
                    if (rr > PL_RIN[kk] * 0.9 && rr < PL_ROUT[kk] * 1.1) {
                        rings[rn].tau = mix(tp2, t, f); rings[rn].e = fromHole(X); rings[rn].a = 1.0; ringD[rn] = normalize(dirFromHole(u));
                    }
                }
            }
            pr2 = pj; tp2 = t;
        }
        if (k >= B_PL && k < B_MO && ns < MAX_SHELL) {
            vec3 g = atmoShellOne(k, fromHole(nX), dmin * RS_W, bk.xyz, bk.w)
                   * (2.0 * rho / (2.0 * rho + mL));
            if (dot(g, g) > 1e-12) { shell[ns] = g; shellTau[ns] = tauN; shellId[ns] = k; ns++; }
        }
    }
    float tHit = (hit >= 0) ? length(hitP - ro) : 1e9;

    Layer disk[DISK_ORDERS]; int nd = 0; float tauFront = -1e9;
    if (R.rcase != 1) for (int i = 0; i < DISK_ORDERS; i++) {
        float tc = tcs[i];
        if (tc > 0.0) continue;
        if (hit >= 0 && tc <= tauBody) continue;
        float rc = rcs[i], pc = pcs[i];
        vec3 Xw = fromHole(vec3(rc * cos(pc), rc * sin(pc), 0.0));
#if RING_SRC == 1
        vec4 dk = ringCross(rc, pc, R.lam, Xw);
        disk[nd].tau = tc; disk[nd].e = dk.rgb; disk[nd].a = dk.a; nd++;
#else
        gVolLod = max(0.0, log2(pxA * length(Xw - ro) / RS_W / 0.04));
        vec4 dk = diskEmitKNs(rc, pc, R.lam, diskShellPhase(fph[i]), gFx * DISK_T_RATE, kvCrossSlope(R, rc), 0.5);
        disk[nd].tau = tc; disk[nd].e = dk.rgb * HOLE_DISK_GAIN; disk[nd].a = dk.a; nd++;
#endif
        if (dk.a > 0.02) tauFront = max(tauFront, tc);
    }
    for (int nr = 0; nr < N_RING; nr++)
        if (rings[nr].tau < 0.5 && !(hit >= 0 && rings[nr].tau <= tauBody)) tauFront = max(tauFront, rings[nr].tau);

    vec3 col = vec3(0.0);
    vec3 sbxDir = rdh;
    if (R.escapes) {
        vec3 exitH;
        vec2 tfx = vec2(1.0);
        if (nCoarse > 0 && any) exitH = normalize(wedge ? gPD[BODY_NS_D] : gP[BODY_NS]);
        else if (bImp < SKY_EXACT_B && (tfx = knTauAtR(R, BODY_RMAX)).y < 0.0) {
            float te = tfx.y;
            float ce = clamp(knCosTh(R, te), -1.0, 1.0), se = sqrt(max(1.0 - ce * ce, 0.0));
            float pe = ph + knDPhi(R, te);
            exitH = normalize(vec3(se * cos(pe), se * sin(pe), ce));
        } else {
            float rcO = max(length(relR), 1e-3);
            float cthO = dot(-relR, rdh) / rcO;
            vec3 perp = -relR - rdh * (cthO * rcO); float plO = max(length(perp), 1e-6), bI = max(plO, 1.0);
            float alpha = (1.0 + cthO) * (1.0 / bI + 1.4725 / (bI * bI));
            exitH = normalize(rdh * cos(alpha) + (perp / plO) * sin(alpha));
        }
        if ((nCoarse > 0 && any) || (bImp < SKY_EXACT_B && tfx.y < 0.0)) {
            float rcS = max(length(relR), 1e-3);
            float cthS = dot(-relR, rdh) / rcS;
            vec3 perpS = -relR - rdh * (cthS * rcS); float pl = max(length(perpS), 1e-6), bS = max(pl, 1.0);
            float aS = (1.0 + cthS) * (1.0 / bS + 1.4725 / (bS * bS));
            vec3 trav = normalize(rdh * cos(aS) + (perpS / pl) * sin(aS));
            bS = pl;
            vec3 tang = trav - exitH * dot(trav, exitH);
            float tl = length(tang);
            float dl = asin(clamp(bS / BODY_RMAX, 0.0, 1.0)) * smoothstep(4.0, 10.0, bS);
            if (tl > 1e-4) exitH = normalize(exitH * cos(dl) + (tang / tl) * sin(dl));
        }
#if SKY_BOX == 1
        sbxDir = exitH;
#else
        vec3 rdS = normalize(dirFromHole(exitH));
        vec2 suv = vec2(atan(rdS.z, rdS.x) / TAU + 0.5, 1.0 - acos(clamp(rdS.y, -1.0, 1.0)) / PI);
        float skyLod = log2(max(pxA * 8192.0 / TAU, 1e-3));
        col = textureLod(u_skymap, vec2(wrapU(suv.x, 8192.0), clamp(suv.y, 0.0005, 0.9995)), skyLod).rgb * SKY_GAIN;
#endif
    }
#if SKY_BOX == 1
    {
        float sbxLod, sbxMean;
        vec3 skyC = pow(skyTuned(sbxDir, bImp, rdh, 0.0, -1.0, sbxLod, sbxMean), vec3(2.2)) * SBX_OUT;
        if (R.escapes) col = skyC;
    }
#endif
    float cov = 1.0;
    if (hit >= 0) {
        float wpx = pxA * max(tHit, 1e-4);
        cov = clamp((Bf(hit).w + 0.5 * wpx - hitB) / max(wpx, 1e-7), 0.0, 1.0) * hitCovM;
        vec3 bodyCol = hit < N_STAR ? shadeStar(hit, hitP, hitD, pulse) : shadeBody(hit, hitP + hitShift, hitD);
        col = mix(col, bodyCol, cov);
    }
    vec3 atmoF = vec3(0.0), atmoB = vec3(0.0);
    for (int i = 0; i < MAX_SHELL; i++) {
        if (i >= ns) break;
        if (hit >= 0 && (shellTau[i] < tauBody || shellId[i] == hit)) continue;
        if (shellTau[i] > tauFront) atmoF += shell[i]; else atmoB += shell[i];
    }
    col += atmoB;
    vec3 glareF = vec3(0.0), glareB = vec3(0.0);
    {
        vec2 visAB = st(12, 0).xy;
        for (int sg = 0; sg < N_STAR; sg++) {
            if (hit >= 0 && hit != sg && sysTau[sg] < tauBody) continue;
            float k = ST_R[sg] / max(sysNear[sg] * RS_W, ST_R[sg]);
            float vis = (hit == sg) ? 1.0 : (sg == 0 ? visAB.x : visAB.y);
            vec3 g = (sg == 0 ? starCol(0) : (gSkin > 0.5 ? SKIN_RED : RED_CORE_COL))
                   * (pow(k, 1.8) * (1.2 + 0.9 * pulse) + pow(k, 6.0) * 2.5) * (sg == 0 ? 1.0 : RED_DIM) * vis;
            if (sysTau[sg] > tauFront) glareF += g; else glareB += g;
        }
    }
    col += glareB;

    Layer lay[N_RING + DISK_ORDERS]; int nl = 0;
    for (int nr = 0; nr < N_RING; nr++) {
        if (rings[nr].tau > 0.5) continue;
        if (hit >= 0 && rings[nr].tau <= tauBody) continue;
        vec3 rc; float al; shadeRing(RING_K[nr], rings[nr].e, ringD[nr], rc, al);
        if (al <= 0.0) continue;
        lay[nl].tau = rings[nr].tau; lay[nl].e = rc * al; lay[nl].a = al; nl++;
    }
    for (int i = 0; i < nd; i++) { lay[nl] = disk[i]; nl++; }
    for (int i = 1; i < nl; i++) {
        Layer v = lay[i]; int j = i;
        for (; j > 0 && lay[j - 1].tau < v.tau; j--) lay[j] = lay[j - 1];
        lay[j] = v;
    }
    vec3 acc = vec3(0.0); float Tr = 1.0;
    for (int i = 0; i < nl; i++) {
        vec3 TrC = pow(vec3(Tr), vec3(1.0, 1.0 + 2.0 * KL_REDDEN, 1.0 + 5.0 * KL_REDDEN));
        acc += TrC * lay[i].e;
        Tr *= 1.0 - clamp(lay[i].a, 0.0, 1.0);
    }
    col = acc + Tr * col + atmoF + glareF;
#if SKY_BOX == 1
    bool pureSky = hit < 0 && nl == 0 && dot(atmoF + glareF, vec3(1.0)) < 1e-4 && R.escapes;
    vec4 prevA = texelFetch(iChannel3, ivec2(fragCoord), 0);
    if (pureSky && prevA.a > 0.75 && iFrame > 2) col = mix(prevA.rgb, col, SBX_TAA);
    fragColor = vec4(col, pureSky ? 1.0 : 0.5);
#else
    fragColor = vec4(col, 1.0);
#endif
}
