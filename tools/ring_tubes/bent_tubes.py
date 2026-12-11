#!/usr/bin/env python3
"""bent_tubes.py -- the LENSED line-up tubes of ring_newman (2026-11-25, TODO.md NEXT VERSION item 4).

A tube = the path the light of a line-up travels: from body A, through body B, onward. Whoever sits on that path sees
B in front of A. Near the hole the path is bent, so it is traced with the closed-form Kerr-Newman solver
(tools/kn_analytic/kn_analytic.py, the shader's own maths) instead of drawn as a straight line.

Ship-independent: nothing here knows where the ship is.

How: the solver traces BACKWARD from a camera. A photon flying forward round a hole of spin +a follows the same curve
as a backward one round spin -a, i.e. the mirror image (phi -> -phi). So: mirror the scene, put the "camera" at A
looking at B, trace, mirror back. The aim at A is corrected (shooting) until the path passes through B's centre.

Frames: world -> hole frame (z = spin axis, Rs = 1) as common.glsl toHole; Boyer-Lindquist (r, th, ph) read as plain
spherical coordinates, as the shader does.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path[:0] = [os.path.join(ROOT, "tools", "kn_analytic"), os.path.join(ROOT, "shaders", "ring-newman.mp"), ROOT]
import kn_analytic as KA
import bh_ephemeris as E

A_SPIN, Q_CH = 0.997 * 0.5, 0.07 * 0.5
BEATS_PER_TU = 2880.0 / E.CYCLE_TU
R_KEEP = 20.0
R_CULL = 45.0
R_BETWEEN = 6.0
N_INT = 400
SHOOT = 10

def to_hole(p):
    p = np.asarray(p, float)
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], -1) / E.RS_W

def from_hole(h):
    h = np.asarray(h, float)
    return np.stack([h[..., 0], h[..., 2], -h[..., 1]], -1) * E.RS_W

def bodies(t_tu):
    ids = E.visible_bodies()
    b = np.array([E.bodyCalc(i, t_tu) for i in ids], float)
    return ids, to_hole(b[:, :3]), b[:, 3] / E.RS_W

def _trace(A, v):
    """mirrored-frame paths from points A (n, 3) along unit v (n, 3): xyz (n, T, 3), escapes (n,)."""
    r = np.linalg.norm(A, axis=1)
    th = np.arccos(np.clip(A[:, 2] / r, -1, 1))
    ph = np.arctan2(A[:, 1], A[:, 0])
    er = A / r[:, None]
    eph = np.stack([-np.sin(ph), np.cos(ph), np.zeros_like(ph)], 1)
    eth = np.stack([np.cos(th) * np.cos(ph), np.cos(th) * np.sin(ph), -np.sin(th)], 1)
    n = -v
    lam, eta, nur, nuth = KA.zamo_consts(r, th, (n * er).sum(1), (n * eth).sum(1), (n * eph).sum(1), A_SPIN, Q_CH)
    nur = np.where(nur == 0, 1.0, nur); nuth = np.where(nuth == 0, 1.0, nuth)
    R = KA.Rays(lam, eta, r, th, ph, nur, nuth, A_SPIN, Q_CH)
    with np.errstate(all="ignore"):
        s, rr, c, phi = R.sample(np.arange(len(r)), n_int=N_INT)
    sn = np.sqrt(np.clip(1 - c * c, 0, 1))
    return np.stack([rr * sn * np.cos(phi), rr * sn * np.sin(phi), rr * c], -1), R.escapes

def _closest(xyz, B):
    """per path: closest point to B on the polyline, its segment index, the miss vector B - point."""
    p0, p1 = xyz[:, :-1], xyz[:, 1:]
    d = p1 - p0
    u = np.clip(((B[:, None] - p0) * d).sum(-1) / np.maximum((d * d).sum(-1), 1e-30), 0, 1)
    q = p0 + u[..., None] * d
    dist = np.linalg.norm(B[:, None] - q, axis=-1)
    dist = np.where(np.isfinite(dist), dist, np.inf)
    k = dist.argmin(1)
    i = np.arange(len(k))
    return q[i, k], k, B - q[i, k]

def tubes(t_tu, stats=None):
    """all bent tubes of one moment. Returns a list of dicts: a, b (body ids), path (m, 3) world = the stretch AFTER B
    inside R_KEEP, straight (2, 3) world = the same stretch of the unbent line, miss (Rs), captured."""
    ids, P, Rad = bodies(t_tu)
    M = np.array([1.0, -1.0, 1.0])
    ia, ib = np.meshgrid(np.arange(len(ids)), np.arange(len(ids)), indexing="ij")
    ia, ib = ia.ravel(), ib.ravel()
    keep = ia != ib
    A, B = P[ia], P[ib]
    d = B - A
    L = np.linalg.norm(d, axis=1); L[L == 0] = 1.0
    v0 = d / L[:, None]
    tc = np.maximum(-(B * v0).sum(1), 0.0)
    near = np.linalg.norm(B + v0 * tc[:, None], axis=1)
    keep &= near < R_CULL
    ts = np.clip(-(A * v0).sum(1), 0.0, L)
    between = np.linalg.norm(A + v0 * ts[:, None], axis=1)
    keep &= ~((between < R_BETWEEN) & (ts > 0.0) & (ts < L))
    ia, ib, A, B, v0, L = ia[keep], ib[keep], A[keep], B[keep], v0[keep], L[keep]
    if stats is not None:
        stats["pairs"] = int(len(ids) * (len(ids) - 1)); stats["kept"] = int(len(ia))
    Am, Bm, v = A * M, B * M, v0 * M
    n_rays = 0
    n = len(Am)
    best_v, best_m, best_step = v.copy(), np.full(n, np.inf), np.zeros((n, 3))
    gain = np.ones(n)
    for it in range(SHOOT):
        with np.errstate(all="ignore"):
            xyz, esc = _trace(Am, v)
            q, k, miss = _closest(xyz, Bm)
        n_rays += n
        m = np.linalg.norm(miss, axis=1)
        m = np.where(np.isfinite(m), m, np.inf)
        good = m < best_m
        reach = np.maximum(np.linalg.norm(q - Am, axis=1), 1e-6)
        step = np.where(np.isfinite(miss), miss, 0.0) / reach[:, None]
        best_v[good], best_m[good], best_step[good] = v[good], m[good], step[good]
        gain = np.where(good, 1.0, gain * 0.5)
        v = best_v + best_step * gain[:, None]
        v /= np.linalg.norm(v, axis=1, keepdims=True)
    with np.errstate(all="ignore"):
        xyz, esc = _trace(Am, best_v)
        q, k, miss = _closest(xyz, Bm)
    n_rays += n
    if stats is not None:
        stats["rays"] = n_rays
    out = []
    for j in range(len(ia)):
        p = xyz[j, k[j] + 1:] * M
        ok = np.isfinite(p).all(1)
        p = p[ok]
        rr = np.linalg.norm(p, axis=1)
        ins = rr < R_KEEP
        if not ins.any():
            continue
        s0 = B[j] + v0[j] * 0.0
        tt = np.array([0.0, 2.0 * R_CULL + L[j]])
        st = s0[None] + v0[j][None] * tt[:, None]
        out.append(dict(a=ids[ia[j]], b=ids[ib[j]], path=from_hole(p[ins]), path_h=p[ins], straight_h=st,
                        miss=float(np.linalg.norm(miss[j])), rad_b=float(Rad[ib[j]]), captured=bool(not esc[j]),
                        rmin=float(rr.min())))
    return out

FAN_B = (2.7, 3.0, 3.4, 4.0, 5.0, 6.5, 9.0)
FAN_N = 8

def fans(t_tu, stats=None):
    """BODY BEHIND THE HOLE (single lensing + second images), ship-independent: from every body a fan of light paths
    aimed past the hole. Where a path comes out on the far side, a ship sees that body's bent image (ring / arcs /
    the extra copy at the shadow's edge) arriving from that direction. No aiming needed.
    Returns per body: id, rad (Rs), paths = list of (m, 3) hole-frame stretches inside R_KEEP AFTER the closest pass,
    with turn = how far the path was turned (deg), bmiss = its aim distance, swallowed."""
    ids, P, Rad = bodies(t_tu)
    M = np.array([1.0, -1.0, 1.0])
    A_l, v_l, own, bm = [], [], [], []
    for j in range(len(ids)):
        A = P[j]
        d = np.linalg.norm(A)
        if d < FAN_B[0] + 1.0:
            continue
        u = -A / d
        e1 = np.cross(u, [0.0, 0.0, 1.0]); e1 /= max(np.linalg.norm(e1), 1e-9)
        e2 = np.cross(u, e1)
        for b in FAN_B:
            for k in range(FAN_N):
                ang = 2 * np.pi * (k + 0.5) / FAN_N
                tgt = b * (np.cos(ang) * e1 + np.sin(ang) * e2)
                v = tgt - A
                A_l.append(A); v_l.append(v / np.linalg.norm(v)); own.append(j); bm.append(b)
    A, v, own, bm = np.array(A_l), np.array(v_l), np.array(own), np.array(bm)
    with np.errstate(all="ignore"):
        xyz, esc = _trace(A * M, v * M)
    xyz = xyz * M
    if stats is not None:
        stats["rays"] = len(A)
    out = {j: dict(id=ids[j], rad=float(Rad[j]), pos=P[j], paths=[]) for j in np.unique(own)}
    for i in range(len(A)):
        p = xyz[i]
        p = p[np.isfinite(p).all(1)]
        if len(p) < 4:
            continue
        rr = np.linalg.norm(p, axis=1)
        k0 = int(rr.argmin())
        q = p[k0:]
        q = q[np.linalg.norm(q, axis=1) < R_KEEP]
        if len(q) < 2:
            continue
        dv = q[-1] - q[-2]; dv /= max(np.linalg.norm(dv), 1e-12)
        turn = float(np.degrees(np.arccos(np.clip(dv @ v[i], -1, 1))))
        out[own[i]]["paths"].append(dict(p=q, turn=turn, bmiss=float(bm[i]), swallowed=bool(not esc[i]), rmin=float(rr.min())))
    return list(out.values())

if __name__ == "__main__":
    beat = float(sys.argv[1]) if len(sys.argv) > 1 else 100.0
    st = {}
    t0 = time.perf_counter()
    T = tubes(beat / BEATS_PER_TU, st)
    dt = time.perf_counter() - t0
    miss = np.array([x["miss"] for x in T]); rb = np.array([x["rad_b"] for x in T])
    print(f"beat {beat}: {st['pairs']} ordered pairs, {st['kept']} near the hole, {len(T)} tubes inside {R_KEEP} Rs, "
          f"{sum(x['captured'] for x in T)} end in the hole")
    print(f"  {st['rays']} light paths in {dt:.2f} s = {1e3 * dt / st['rays']:.3f} ms each (one core)")
    print(f"  aim error at B after shooting: median {np.median(miss):.2e} Rs, worst {miss.max():.2e} Rs "
          f"(body radii {rb.min():.3f}..{rb.max():.2f} Rs); misses > 10 % of the radius: {(miss > 0.1 * rb).sum()}")
    st2 = {}
    t0 = time.perf_counter()
    F = fans(beat / BEATS_PER_TU, st2)
    dt = time.perf_counter() - t0
    allp = [q for f in F for q in f["paths"]]
    out_ = [q for q in allp if not q["swallowed"]]
    turn = np.array([q["turn"] for q in out_])
    print(f"  BEHIND THE HOLE: {len(F)} bodies x {len(FAN_B) * FAN_N} paths = {st2['rays']} in {dt:.2f} s; "
          f"{len(allp) - len(out_)} swallowed, {len(out_)} come out; turned by median {np.median(turn):.0f} deg, "
          f"{(turn > 90).sum()} by more than 90 deg (second images), max {turn.max():.0f} deg")
