vec4 prevT(int x, int y) { return texelFetch(iChannel0, ivec2(x, y), 0); }

vec4 clockTexel(bool fresh) {
    if (!fresh) return prevT(2, 0);
    return vec4(0.0, 0.0, 0.0, 0.0);
}

vec3 gravFast(vec3 p, float t, out float dNear, out int hitIdx) {
    vec3 sA = starPos(0, t), sB = starPos(1, t);
    vec3 g = vec3(0.0); dNear = 1e9; hitIdx = -1;
    for (int s = 0; s < N_STAR; s++) {
        vec3 d = (s == 0 ? sA : sB) - p; float r2 = dot(d, d);
        float dd = sqrt(r2) - ST_R[s];
        if (dd < dNear) { dNear = dd; if (dd < 0.0) hitIdx = s; }
        r2 += MET_SOFT * MET_SOFT;
        g += d * (ST_GM[s] / (r2 * sqrt(r2)));
    }
    for (int k = 0; k < N_PL; k++) {
        vec3 d = (PL_HOST[k] == 0 ? sA : sB) + planetRel(k, t, 0.0) - p; float r2 = dot(d, d);
        float dd = sqrt(r2) - PL_R[k];
        if (dd < dNear) { dNear = dd; if (dd < 0.0) hitIdx = B_PL + k; }
        r2 += MET_SOFT * MET_SOFT;
        g += d * (PL_GM[k] / (r2 * sqrt(r2)));
    }
    return g;
}
vec3 starVel(int s, float t) { const float e = 2e-4; return (starPos(s, t + e) - starPos(s, t - e)) / (2.0 * e); }

float fallTime(float GM, float rp, float vinf) {
    float a = GM / (vinf * vinf), e = 1.0 + rp / a;
    float H = acosh(max((MET_R_START / a + 1.0) / e, 1.0));
    return (e * sinh(H) - H) / sqrt(GM / (a * a * a));
}
void hyperStart(float GM, float rp, float vinf, vec3 u, vec3 v, out vec3 pos, out vec3 vel) {
    float a = GM / (vinf * vinf), e = 1.0 + rp / a, n = sqrt(GM / (a * a * a));
    float H = -acosh(max((MET_R_START / a + 1.0) / e, 1.0));
    float q = sqrt(e * e - 1.0), Hd = n / (e * cosh(H) - 1.0);
    pos = a * (e - cosh(H)) * u + a * q * sinh(H) * v;
    vel = (-a * sinh(H) * Hd) * u + (a * q * cosh(H) * Hd) * v;
}

void launchMeteor(int slot, float seq, float tNow, out vec3 pos, out vec3 vel, out int star) {
    vec2 sd = vec2(seq * 0.731 + 3.0, float(slot) * 1.37 + 7.0);
    float r0 = h21(sd), r1 = h21(sd + 1.1), r2 = h21(sd + 2.2), r3 = h21(sd + 3.3);
    star = int(mod(seq, 2.0));
    float GM = ST_GM[star];
    float rp = mix(1.5 * ST_R[star], star == 0 ? 0.11 : 0.20, pow(r0, 1.5));
    float T = MET_FALL_S / TU_S;
    float lo = 0.2, hi = 60.0;
    for (int i = 0; i < 28; i++) { float mid = 0.5 * (lo + hi); if (fallTime(GM, rp, mid) > T) lo = mid; else hi = mid; }
    float vinf = 0.5 * (lo + hi);
    float th = TAU * r1, cz = 2.0 * r2 - 1.0, sz = sqrt(max(1.0 - cz * cz, 0.0));
    vec3 nrm = vec3(sz * cos(th), cz, sz * sin(th));
    vec3 u, v; axisBasis(nrm, u, v);
    float ph = TAU * r3; vec3 uu = cos(ph) * u + sin(ph) * v, vv = -sin(ph) * u + cos(ph) * v;
    vec3 relP, relV; hyperStart(GM, rp, vinf, uu, vv, relP, relV);
    pos = starPos(star, tNow) + relP; vel = starVel(star, tNow) + relV;
}

uniform float u_cockpit;
uniform vec4 u_ckQ;
uniform vec3 u_ckCtr;
uniform float u_ckD;
uniform vec4 u_tmS0, u_tmS1;
#define TM_APP_X 16
#define TM_APP_IT 10
bool tmAim(vec3 d, float r, float th, float ph, vec3 er, vec3 eth, vec3 eph, vec3 Sh, float rS, out vec3 miss) {
    vec3 n = -dirToHole(d);
    KRay R = knSetup(r, th, ph, vec3(dot(n, er), dot(n, eth), dot(n, eph)));
    vec2 tt = knTauAtR(R, rS);
    float best = 1e9;
    miss = vec3(0.0);
    for (int k = 0; k < 2; k++) {
        float tau = k == 0 ? tt.x : tt.y;
        if (tau >= 0.0) continue;
        float c = clamp(knCosTh(R, tau), -1.0, 1.0);
        float phi = ph + knDPhi(R, tau);
        float sn = sqrt(1.0 - c * c);
        vec3 Q = rS * vec3(sn * cos(phi), sn * sin(phi), c);
        float e = length(Q - Sh);
        if (e < best) { best = e; miss = Sh - Q; }
    }
    return best < 1e8;
}
uniform vec4 u_tmB0, u_tmB1;
vec4 tmApparentPt(vec3 P, vec4 pv, bool hold) {
    vec4 qi = qconj(normalize(u_ckQ));
    vec3 ro = u_ckCtr + qrot(qi, vec3(0.0, 0.0, -clamp(u_ckD, 0.01, CAM_D_MAX)));
    { float L = length(ro); if (L < CAM_RMIN * RS_W) ro *= CAM_RMIN * RS_W / max(L, 1e-6); }
    vec3 ds = P - ro;
    float dist = length(ds);
    if (dist < 1e-6) return vec4(0.0);
    vec3 d0 = ds / dist;
    vec3 relR = toHole(ro), Sh = toHole(P);
    float r = length(relR), rS = length(Sh);
    if (rS < knHorizon() * 1.05) return vec4(1.0, 0.0, rS, 0.0);
    float th = kacos(clamp(relR.z / r, -1.0, 1.0)), ph = katan2(relR.y, relR.x);
    vec3 er = relR / r, eph = vec3(-sin(ph), cos(ph), 0.0), eth = vec3(cos(th) * cos(ph), cos(th) * sin(ph), -sin(th));
    vec3 h = normalize(-ro);
    float c0 = clamp(dot(d0, h), -1.0, 1.0);
    vec3 ep = d0 - h * c0;
    float epl = length(ep);
    ep = epl > 1e-5 ? ep / epl : normalize(cross(h, abs(h.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0)));
    float th0 = acos(c0);
    vec3 d = d0, miss = vec3(0.0), mk;
    float err = 1e9;
    if (pv.w > 0.5) {
        vec3 dp = normalize(d0 + pv.xyz);
        if (tmAim(dp, r, th, ph, er, eth, eph, Sh, rS, mk)) { d = dp; miss = mk; err = length(mk); }
    }
    if (err > 0.25 * rS) {
        for (int k = 0; k < 7; k++) {
            float a = min(th0 + float(k * k) * 0.035, 3.0);
            vec3 dk = h * cos(a) + ep * sin(a);
            if (tmAim(dk, r, th, ph, er, eth, eph, Sh, rS, mk)) { float e = length(mk); if (e < err) { err = e; d = dk; miss = mk; } }
        }
    }
    bool held = hold && pv.w > 0.5;
    if (err > 1e8) return held ? vec4(pv.xyz, 0.75) : vec4(2.0, 0.0, rS, 0.0);
    float tol = max(0.02, 0.004 * rS);
    const float DEL = 2e-3;
    for (int it = 0; it < TM_APP_IT; it++) {
        if (err < tol) break;
        vec3 e1 = normalize(cross(d, abs(d.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0))), e2 = cross(d, e1);
        vec3 m1, m2;
        vec3 flat_ = fromHole(miss) / dist;
        vec3 gn = flat_;
        if (tmAim(normalize(d + e1 * DEL), r, th, ph, er, eth, eph, Sh, rS, m1) && tmAim(normalize(d + e2 * DEL), r, th, ph, er, eth, eph, Sh, rS, m2)) {
            vec3 j1 = (m1 - miss) / DEL, j2 = (m2 - miss) / DEL;
            float a11 = dot(j1, j1), a12 = dot(j1, j2), a22 = dot(j2, j2), b1 = -dot(j1, miss), b2 = -dot(j2, miss);
            float det = a11 * a22 - a12 * a12;
            if (det > 1e-6 * a11 * a22 && det > 1e-20) gn = e1 * ((a22 * b1 - a12 * b2) / det) + e2 * ((a11 * b2 - a12 * b1) / det);
        }
        bool acc = false;
        for (int c = 0; c < 2 && !acc; c++) {
            vec3 stp = c == 0 ? gn : flat_;
            float sl = length(stp);
            if (sl > 0.2) stp *= 0.2 / sl;
            float gain = 1.0;
            for (int ls = 0; ls < 4; ls++) {
                vec3 dn = normalize(d + stp * gain);
                if (tmAim(dn, r, th, ph, er, eth, eph, Sh, rS, mk) && length(mk) < err) { d = dn; miss = mk; err = length(mk); acc = true; break; }
                gain *= 0.5;
            }
        }
        if (!acc) break;
    }
    if (err > max(0.12, 0.02 * rS)) return held ? vec4(pv.xyz, 0.75) : vec4(3.0, err, rS, 0.0);
    return vec4(d - d0, 1.0);
}
vec4 tmApparent(int i) {
    if (u_cockpit < 0.5) return vec4(0.0);
    vec4 S = i == 0 ? u_tmS0 : i == 1 ? u_tmS1 : i == 2 ? u_tmB0 : u_tmB1;
    vec4 Sa = (i & 1) == 0 ? u_tmS0 : u_tmS1;
    if (S.w < 0.5 || Sa.w < 0.5) return vec4(0.0);
    return tmApparentPt(S.xyz, prevT(TM_APP_X + i, 0), i < 2);
}

void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    ivec2 ip = ivec2(fragCoord);
    if (ip.y > MB_ROW || ip.x >= max(4 + MET_HIST, N_BODY)) { fragColor = vec4(0.0); return; }
    float dt = clamp(iTimeDelta, 0.0, 0.1);
    bool fresh = iFrame < 2 || dot(prevT(0, 0), prevT(0, 0)) < 0.5;
    vec4 clk = clockTexel(fresh);
    vec4  sp9 = fresh ? vec4(0.5, -1.0, 0.0, 0.0) : prevT(9, 0);
    vec4  wp  = fresh ? vec4(0.0) : prevT(10, 0);
    vec4  wq  = fresh ? vec4(0.0) : prevT(11, 0);
    float su = clamp(sp9.r, 0.0, 1.0);
    bool  speedSwipe = false;
    if (u_bh_auto > 0.5) {
        su = clamp(u_bh_speed, 0.0, 1.0);
    } else {
#ifndef PHONE
    if (u_xb_alive > 0.5) su = clamp(su + (u_xb_trig.y - u_xb_trig.x) * SPEED_TRIG_RATE * dt, 0.0, 1.0);
#else
    {
        vec4 tp0 = prevT(6, 0);
        bool down1 = pointerCount == 1 && !screenLocked;
        speedSwipe = down1 && touchStart.y > TOUCH_RES.y * (1.0 - SPEED_SWIPE_BAND);
        if (speedSwipe && tp0.z > 0.5) su = clamp(su + (touch.x - tp0.x) / TOUCH_RES.x * SPEED_SWIPE_GAIN, 0.0, 1.0);
    }
#endif
    }
    float speed = speedOf(su);
    vec4 wp0 = wp, wq0 = wq;
    {
        float adv = speed * dt * 1e6;
        float whole = floor(adv);
        wq.y += adv - whole;
        float c = floor(wq.y); wq.y -= c; whole += c;
        float us = wq.x + whole;        c = floor(us / 1000.0);  wq.x = us - 1000.0 * c;
        float ms = wp.w + c;            c = floor(ms / 1000.0);  wp.w = ms - 1000.0 * c;
        float s  = wp.z + c;            c = floor(s / 60.0);     wp.z = s - 60.0 * c;
        float m  = wp.y + c;            c = floor(m / 60.0);     wp.y = m - 60.0 * c;
        wp.x += c;
    }
    bool tset = !fresh && u_bh_auto > 0.5 && u_bh_tset2.y > 0.5;
    if (tset) { wp = u_bh_tset; wq = vec4(u_bh_tset2.x, 0.0, wq.z, wq.w); }
    float tNow = orbitTime(clk, wp, wq), dtTu = dt * speed / TU_S, tPrev = tNow - dtTu;
    if (tset) { tPrev = min(orbitTime(clk, wp0, wq0), tNow); dtTu = tNow - tPrev; }
    vec4 sch = fresh ? vec4(MET_FIRST_S, 0.0, 0.0, 0.0) : prevT(4, 0);
#ifdef NO_METEORS
    bool spawnNow = false;
#else
    bool spawnNow = !fresh && sch.r <= 0.0;
#endif
    float seq = sch.g;
    int spawnSlot = int(mod(seq, float(N_MET)));
    if (spawnNow) {
        float gap = MET_EVERY_S * (1.0 + MET_JITTER * (2.0 * h21(vec2(seq * 0.517 + 11.0, 5.0)) - 1.0));
        sch = vec4(gap, seq + 1.0, 0.0, 0.0);
    } else sch.r -= dt * speed;

    if (ip.y == 0) {
        if (ip.x >= TM_APP_X && ip.x < TM_APP_X + 4) { fragColor = tmApparent(ip.x - TM_APP_X); return; }
        if (u_bh_auto > 0.5) {
            if (ip.x == 0) { fragColor = normalize(u_bh_cam_q); return; }
            if (ip.x == 1) { fragColor = vec4(0.0, 0.0, 0.0, log(clamp(u_bh_cam_d, 0.01, CAM_D_MAX))); return; }
            if (ip.x == 7) { fragColor = vec4(clamp(u_bh_lock, 0.0, float(N_TARGET - 1)), -1.0, 0.0, 0.0); return; }
            if (ip.x == 9) { fragColor = vec4(clamp(u_bh_speed, 0.0, 1.0), 0.0, 0.0, 0.0); return; }
            if (ip.x == 14) { fragColor = vec4(u_bh_ctr, 1.0); return; }
        }
        vec4 t13 = fresh ? vec4(0.0) : prevT(13, 0);
#ifndef PHONE
        vec2  stick = (u_xb_alive > 0.5) ? u_xb_ls : vec2(0.0);
        vec2  rs = (u_xb_alive > 0.5) ? u_xb_rs : vec2(0.0);
        rs *= pow(max(length(rs), 1e-4), STICK_CURVE - 1.0);
        float roll = rs.x * XB_ROLL_SIGN * ROLL_RATE;
        if (length(stick) > 1.0) stick = normalize(stick);
        stick *= pow(max(length(stick), 1e-4), STICK_CURVE - 1.0);
        float zoomIn = rs.y;
        bool  home  = fresh || (u_xb_alive > 0.5 && u_xb_tap.w > 0.5);
        int   dTarget = (u_xb_alive > 0.5) ? int(u_xb_tap.y > 0.5) - int(u_xb_tap.x > 0.5) : 0;
        float lockTo = -1.0, padZoom = -1.0;
        vec4  tp = vec4(0.0);
        bool  touched = length(stick) > 0.02 || abs(zoomIn) > 0.02 || abs(roll) > 0.02;
        vec3  dragRot = vec3(0.0);
        vec2  drag = vec2(0.0);
#else
        vec4  tp = prevT(6, 0);
        bool  down = pointerCount > 0 && !screenLocked;
        vec2  drag = vec2(0.0); float pinch = 0.0;
        if (down && pointerCount == 1 && tp.z > 0.5 && !speedSwipe) drag = touch - tp.xy;
        if (down && pointerCount >= 2) {
            float spread = distance(pointers[0].xy, pointers[1].xy);
            if (tp.w > 0.0) pinch = spread - tp.w;
            tp.w = spread;
        } else tp.w = 0.0;
        tp.xy = touch; tp.z = (down && pointerCount == 1) ? 1.0 : 0.0;
        vec2  stick = vec2(0.0);
        float zoomIn = pinch / TOUCH_RES.y * PINCH_GAIN / max(dt, 1e-3) / ZOOM_RATE;
        bool  lifted = !down && t13.b > 0.5;
        bool  home  = fresh || (lifted && t13.b > 2.5 && t13.b < 3.5);
        if (lifted && t13.b > 3.5) t13.r = 1.0 - t13.r;
        t13.b = down ? max(t13.b, float(pointerCount)) : 0.0;
        bool  touched = down;
        int   dTarget = 0;
        float lockTo = -1.0, padZoom = -1.0;
        vec4  t8 = fresh ? vec4(0.0) : prevT(8, 0);
        bool  wasDown = prevT(6, 0).z > 0.5;
        float downFrames = (down && pointerCount == 1) ? t8.r + 1.0 : 0.0;
        bool  tap = !down && wasDown && t8.r > 0.0 && t8.r < TAP_MAX_FRAMES && distance(touch, touchStart) < TAP_MAX_PX;
        if (tap) {
            vec4  q0 = normalize(prevT(0, 0)); float camD0 = exp(prevT(1, 0).w);
            float tgt0 = prevT(7, 0).r;
            vec3  ctr0 = tgt0 > 0.5 ? bodyCalc(int(tgt0) - 1, tNow).xyz : vec3(0.0);
            vec3  ro0 = ctr0 + qrot(qconj(q0), vec3(0.0, 0.0, -camD0));
            float bestD = 1e9;
            for (int i = 0; i < N_BODY; i++) {
                vec4 b = bodyCalc(i, tNow);
                vec3 v = qrot(q0, b.xyz - ro0);
                if (v.z <= 1e-4) continue;
                vec2 sp = v.xy / v.z * FOCAL * TOUCH_RES.y + 0.5 * TOUCH_RES;
                float rpx = b.w / v.z * FOCAL * TOUCH_RES.y;
                float d = distance(sp, touch);
                if (d < max(rpx * 1.3, TAP_TOL_PX) && d - rpx < bestD) { bestD = d - rpx; lockTo = float(i + 1); }
            }
        }
        if (home && !fresh) lockTo = 0.0;
        if (ip.x == 8) { fragColor = vec4(downFrames, 0, 0, 0); return; }
#endif
        vec4  t7 = fresh ? vec4(0.0, -1.0, 0.0, 0.0) : prevT(7, 0);
        float tgt = t7.r;
        bool  retarget = dTarget != 0;
        if (retarget) tgt = mod(tgt + float(dTarget) + float(N_TARGET), float(N_TARGET));
        for (int w = 0; w < N_TARGET; w++) {
            if (tgt < 0.5 || bodyOn(int(tgt) - 1)) break;
            tgt = mod(tgt + float(dTarget == 0 ? 1 : dTarget) + float(N_TARGET), float(N_TARGET));
        }
        if (lockTo >= 0.0 && abs(lockTo - tgt) > 0.5) { tgt = lockTo; retarget = true; }
        float tgtR = tgt > 0.5 ? bodyRadius(int(tgt) - 1) : 0.0;
        float dMin = tgt > 0.5 ? CAM_LOCK_MIN_R * tgtR : CAM_D_MIN;
        bool  sliderMoved = padZoom >= 0.0 && abs(padZoom - t7.g) > 1e-4;
        if (ip.x == 7) { fragColor = vec4(tgt, padZoom >= 0.0 ? padZoom : t7.g, 0, 0); return; }
        if (ip.x == 13) { fragColor = t13; return; }
        if (ip.x == 5) { fragColor = vec4(fract(CLOCK_NOW), 0, 0, 0); return; }
        if (ip.x == 6) { fragColor = tp; return; }
        if (ip.x == 2) { fragColor = clk; return; }
        if (ip.x == 9) { fragColor = vec4(su, 0, 0, 0); return; }
        if (ip.x == 10) { fragColor = wp; return; }
        if (ip.x == 11) { fragColor = wq; return; }
        if (ip.x == 12) {
            vec4  qv = normalize(prevT(0, 0)); float camDv = exp(prevT(1, 0).w);
            float tgv = prevT(7, 0).r;
            vec3  ctrv = tgv > 0.5 ? bodyCalc(int(tgv) - 1, tNow).xyz : vec3(0.0);
            vec4  c14 = prevT(14, 0); if (c14.w > 0.5) ctrv = c14.xyz;
            vec3  rov = ctrv + qrot(qconj(qv), vec3(0.0, 0.0, -camDv));
            fragColor = vec4(starVisibleLensed(0, rov, tNow), starVisibleLensed(1, rov, tNow), 0.0, 0.0);
            return;
        }
        if (ip.x == 3) { fragColor = vec4(touched || home ? 0.0 : min(prevT(3, 0).r + dt, 1e4), 0, 0, 0); return; }
        if (ip.x == 4) { fragColor = sch; return; }

        vec4 om = prevT(1, 0);
        if (home) om = vec4(0.0, 0.0, 0.0, log(tgt > 0.5 ? CAM_LOCK_D_R * tgtR : CAM_D_HOME));
        if (retarget) om.w = log(tgt > 0.5 ? CAM_LOCK_D_R * tgtR : CAM_D_HOME);
        if (sliderMoved) om.w = mix(log(CAM_D_MAX), log(dMin), padZoom);
#ifndef PHONE
        vec3 target = vec3(stick.y * SPIN_RATE, -stick.x * SPIN_RATE, roll);
        if (length(stick) > 0.005 || abs(roll) > 0.005) om.xyz = mix(om.xyz, target, 1.0 - exp(-dt * SPIN_ATTACK));
        else                                             om.xyz *= exp(-dt / SPIN_TAU_DESK);
#else
        vec3 dragRot = vec3(drag.y * TOUCH_Y_SIGN, -drag.x, 0.0) * (TRACK_GAIN / TOUCH_RES.y);
        if (length(drag) > 0.0) {
            om.xyz = mix(om.xyz, dragRot / max(dt, 1.0 / 120.0), 0.3);
            float w = length(om.xyz);
            if (w > FLING_MAX) om.xyz *= FLING_MAX / w;
        } else om.xyz *= exp(-dt / SPIN_TAU);
#endif
        om.w = clamp(om.w - zoomIn * ZOOM_RATE * dt, log(dMin), log(CAM_D_MAX));
        if (ip.x == 1) { fragColor = om; return; }
        if (ip.x == 0) {
            vec4 q = home ? homeQuat() : normalize(prevT(0, 0));
            float w = length(om.xyz);
            float a = length(dragRot);
            if (a > 1e-6)       q = qmul(qaxis(dragRot / a, a), q);
            else if (w > 1e-5)  q = qmul(qaxis(om.xyz / w, w * dt), q);
            fragColor = normalize(q);
            return;
        }
        fragColor = vec4(0.0);
        return;
    }

    if (ip.y == 1 || ip.y == 2) {
        if (ip.x >= N_BODY) { fragColor = vec4(0.0); return; }
        vec4 b = bodyCalc(ip.x, tNow);
        vec3 coarse = floor(b.xyz * 1024.0 + 0.5) / 1024.0;
        fragColor = (ip.y == 1) ? vec4(coarse, b.w) : vec4(b.xyz - coarse, 0.0);
        return;
    }

    if (ip.y == MB_ROW) {
        float gate = MB_SHUTTER * smoothstep(MB_V0, MB_V1, speed);
        if (ip.x < N_STAR || ip.x >= N_BODY || gate <= 0.0 || fresh) { fragColor = vec4(0.0); return; }
        vec4 b1 = bodyCalc(ip.x, tNow), b0 = bodyCalc(ip.x, tPrev);
        vec3 dCam = vec3(0.0);
        if (u_bh_auto > 0.5) {
            vec3 roN = u_bh_ctr + qrot(qconj(normalize(u_bh_cam_q)), vec3(0.0, 0.0, -clamp(u_bh_cam_d, 0.01, CAM_D_MAX)));
            vec4 q0 = prevT(0, 0), c0 = prevT(14, 0);
            vec3 roP = (c0.w > 0.5 ? c0.xyz : vec3(0.0)) + qrot(qconj(normalize(q0)), vec3(0.0, 0.0, -exp(prevT(1, 0).w)));
            dCam = roN - roP;
        }
        vec3 m = gate * ((b1.xyz - b0.xyz) - dCam);
        float L = length(m);
        fragColor = (L > MB_MAXR * b1.w) ? vec4(0.0) : vec4(m, L);
        return;
    }

    int slot = ip.y - MET_ROW0;
    vec4 mP = prevT(0, ip.y), mV = prevT(1, ip.y), mX = prevT(2, ip.y), mF = prevT(3, ip.y);
    bool alive = !fresh && mP.w > 0.5;
    bool spawn = spawnNow && slot == spawnSlot && !alive;

    if (ip.x >= 4) {
        int j = ip.x - 4;
        if (fresh || spawn || !alive) { fragColor = vec4(0.0); return; }
        if ((iFrame % MET_HIST_EVERY) == 0) fragColor = j == 0 ? vec4(mP.xyz, 1.0) : prevT(ip.x - 1, ip.y);
        else fragColor = prevT(ip.x, ip.y);
        return;
    }

    if (spawn) {
        vec3 pos, vel; int star;
        launchMeteor(slot, seq, tNow, pos, vel, star);
        if (ip.x == 0) fragColor = vec4(pos, 1.0);
        else if (ip.x == 1) fragColor = vec4(vel, 0.0);
        else if (ip.x == 2) fragColor = vec4(float(star), 0.0, 1e9, -1.0);
        else fragColor = vec4(0.0);
        return;
    }
    if (!alive) {
        if (ip.x == 2) fragColor = fresh ? vec4(0.0, 0.0, 1e9, -1.0) : vec4(mX.xy, min(mX.z + dt, 1e9), mX.w);
        else if (ip.x == 3) fragColor = mF;
        else fragColor = vec4(0.0);
        return;
    }
    vec3 p = mP.xyz, v = mV.xyz;
    float t0 = tPrev, t1 = tNow;
    int hit = -1; float dNear;
    if (t1 > t0) {
        int SUB = int(6.0 + 2.0 * speed);
        float h = (t1 - t0) / float(SUB), t = t0;
        vec3 g = gravFast(p, t, dNear, hit);
        for (int i = 0; i < 26; i++) {
            if (i >= SUB || hit >= 0) break;
            v += g * (0.5 * h); p += v * h; t += h;
            g = gravFast(p, t, dNear, hit);
            v += g * (0.5 * h);
        }
    }
    bool gone = length(p) > MET_KILL_R && dot(p, v) > 0.0;
    if (hit >= 0) {
        vec4 b = bodyCalc(hit, tNow);
        if (ip.x == 0) fragColor = vec4(p, 0.0);
        else if (ip.x == 1) fragColor = vec4(v, 0.0);
        else if (ip.x == 2) fragColor = vec4(mX.xy, 0.0, float(hit));
        else fragColor = vec4(p - b.xyz, 1.0);
        return;
    }
    if (ip.x == 0) fragColor = vec4(p, gone ? 0.0 : 1.0);
    else if (ip.x == 1) fragColor = vec4(v, 0.0);
    else if (ip.x == 2) fragColor = vec4(mX.xy, min(mX.z + dt, 1e9), mX.w);
    else fragColor = mF;
}
