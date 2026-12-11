#!/usr/bin/env python3
"""hole_table.py -- BODY BEHIND THE HOLE (ring_newman, 2026-11-25): where the ring / arcs of a body are seen.

For a body at distance r_a and polar angle th_a from the hole (its azimuth does not matter: the hole looks the same
turned about its spin axis -- the user's "rotate the baked piece round the hole" idea, which holds exactly here), a
fan of light paths is traced from the body past the hole (bent_tubes._trace, the shader's solver). Behind the hole the
paths of one aim ring come together again: an observer there sees the body as a RING (or arcs). The table stores, for
K distances d behind the hole, the point where the best-converging aim ring meets (the CENTRE LINE of the ring shot),
how tightly it converges (spread) and the aim distance of that ring (-> how big the ring looks from there).

    python3 tools/ring_tubes/hole_table.py OUT.npz         # ~1 min on one core

Read by lookup.HoleEvents. Frame: hole frame (z = spin axis), Rs; the body sits in the x-z plane (azimuth 0).
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bent_tubes as BT

R_A = np.geomspace(4.0, 64.0, 17)
TH_A = np.radians(np.linspace(45.0, 135.0, 11))
AIM_B = np.array([2.7, 2.85, 3.0, 3.2, 3.5, 3.9, 4.4, 5.0, 5.8, 6.8, 8.0, 9.5, 11.5, 14.0])
N_DIR = 12
D_OUT = np.geomspace(2.8, 20.0, 10)

def one(r_a, th_a):
    A = np.array([r_a * np.sin(th_a), 0.0, r_a * np.cos(th_a)])
    u = -A / r_a
    e1 = np.cross(u, [0.0, 1.0, 0.0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    As, vs = [], []
    for b in AIM_B:
        for k in range(N_DIR):
            a = 2 * np.pi * (k + 0.5) / N_DIR
            v = b * (np.cos(a) * e1 + np.sin(a) * e2) - A
            As.append(A); vs.append(v / np.linalg.norm(v))
    M = np.array([1.0, -1.0, 1.0])
    with np.errstate(all="ignore"):
        xyz, esc = BT._trace(np.array(As) * M, np.array(vs) * M)
    xyz = xyz * M
    nb = len(AIM_B)
    P = np.full((nb, N_DIR, len(D_OUT), 3), np.nan)
    for i in range(nb * N_DIR):
        p = xyz[i]
        p = p[np.isfinite(p).all(1)]
        if len(p) < 4:
            continue
        k0 = int(np.linalg.norm(p, axis=1).argmin())
        q = p[k0:]
        s = q @ u
        if len(q) < 2:
            continue
        for j, d in enumerate(D_OUT):
            c = np.where((s[:-1] < d) & (s[1:] >= d))[0]
            if len(c) == 0:
                continue
            c = c[0]
            f = (d - s[c]) / max(s[c + 1] - s[c], 1e-12)
            P[i // N_DIR, i % N_DIR, j] = q[c] + f * (q[c + 1] - q[c])
    ctr = np.full((len(D_OUT), 3), np.nan); spread = np.full(len(D_OUT), np.nan); aim = np.full(len(D_OUT), np.nan)
    for j in range(len(D_OUT)):
        best = None
        for bi in range(nb):
            pts = P[bi, :, j]
            ok = np.isfinite(pts).all(1)
            if ok.sum() < N_DIR - 2:
                continue
            c = pts[ok].mean(0)
            sp = float(np.sqrt(((pts[ok] - c) ** 2).sum(1).mean()))
            if best is None or sp < best[0]:
                best = (sp, c, AIM_B[bi])
        if best is not None:
            spread[j], ctr[j], aim[j] = best[0], best[1], best[2]
    return ctr, spread, aim

def main():
    out = sys.argv[1]
    t0 = time.time()
    C = np.full((len(R_A), len(TH_A), len(D_OUT), 3), np.nan, np.float32)
    S = np.full((len(R_A), len(TH_A), len(D_OUT)), np.nan, np.float32)
    B = np.full((len(R_A), len(TH_A), len(D_OUT)), np.nan, np.float32)
    for i, r in enumerate(R_A):
        for k, th in enumerate(TH_A):
            C[i, k], S[i, k], B[i, k] = one(r, th)
    np.savez_compressed(out, r_a=R_A, th_a=TH_A, d_out=D_OUT, centre=C, spread=S, aim=B)
    ok = np.isfinite(S)
    dev = np.linalg.norm(C[..., :2] - 0, axis=-1)
    off = []
    for i, r in enumerate(R_A):
        for k, th in enumerate(TH_A):
            u = -np.array([np.sin(th), 0.0, np.cos(th)])
            c = C[i, k].astype(float)
            m = np.isfinite(c).all(1)
            off += list(np.linalg.norm(c[m] - (c[m] @ u)[:, None] * u, axis=1))
    off = np.array(off)
    print(f"{ok.sum()} of {ok.size} table points filled in {time.time() - t0:.0f} s -> {out}")
    print(f"  ring shot's centre line vs the straight body-hole line: median {np.median(off):.2f} Rs, 90 % {np.percentile(off, 90):.2f}, max {off.max():.2f}")
    print(f"  how tightly the paths meet (spread): median {np.nanmedian(S):.2f} Rs, 90 % {np.nanpercentile(S, 90):.2f}")
    print(f"  aim ring of the shot: {np.nanmin(B):.2f}..{np.nanmax(B):.2f} Rs (near the hole = small numbers)")

if __name__ == "__main__":
    main()
