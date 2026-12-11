#!/usr/bin/env python3
"""lookup.py -- the pre-baked ORRERY layer read back: line-ups at ONE moment of the loop (2026-11-25, TODO.md item 4).

    L = Loop(bake_dir)
    T = L.at(beat)      # beat = position in the 2,880-beat loop (any float, wraps)

T: dict of arrays, one row per tube, all in the HOLE FRAME (z = spin axis), Rs:
  a, b      body slots (meta["body_names"]): b is the FRONT body, a the one behind it
  pts       (m, K, 3) where the line-up's light runs
  vel       (m, K, 3) how those points move, Rs per BEAT
  x_out     (m, K) distance from the centre line at which the two discs just TOUCH (outer contact)
  x_in      (m, K) ... at which the smaller disc is just fully inside / in front of the bigger one (inner contact)
  size      (m, K) apparent radius (rad) of the bigger disc seen from there
  cap       (m,)  the light ends in the hole (the tube stops there)
Straight-line distances are used for the disc sizes (the light path itself is the bent one).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SIZE_MAX = 0.6

class Loop:
    def __init__(self, d, cache=6):
        self.d = d
        self.meta = json.load(open(os.path.join(d, "meta.json")))
        self.slots = int(self.meta["slots_per_beat"]); self.nbeat = int(self.meta["loop_beats"])
        self.n = self.slots * self.nbeat
        self.cm = int(self.meta["chunk_beats"]) * self.slots
        self.rad = np.array(self.meta["body_rad_rs"])
        self._c, self._order, self._cache = {}, [], cache
        self._eph = None

    def _chunk(self, c):
        if c not in self._c:
            fn = os.path.join(self.d, f"chunk_{c:05d}.npz")
            if not os.path.exists(fn):
                return None
            with np.load(fn) as z:
                cnt = z["count"]
                self._c[c] = dict(off=np.concatenate([[0], np.cumsum(cnt)]), a=z["a"], b=z["b"], pts=z["pts"], cap=z["cap"])
            self._order.append(c)
            if len(self._order) > self._cache:
                self._c.pop(self._order.pop(0), None)
        return self._c[c]

    def moment(self, m):
        m %= self.n
        ch = self._chunk(m // self.cm)
        if ch is None:
            return None
        i = m % self.cm
        s = slice(ch["off"][i], ch["off"][i + 1])
        return ch["a"][s], ch["b"][s], ch["pts"][s], ch["cap"][s]

    def bodies(self, beat):
        """positions (n, 3) of the baked bodies at this beat, hole frame, Rs (the live ephemeris, not baked)."""
        if self._eph is None:
            import bent_tubes as BT
            self._eph = BT
        ids, P, _ = self._eph.bodies((beat % self.nbeat) / self._eph.BEATS_PER_TU)
        return P

    def at(self, beat):
        x = (beat % self.nbeat) * self.slots
        m0 = int(np.floor(x)); f = x - m0
        A, B = self.moment(m0), self.moment(m0 + 1)
        if A is None or B is None:
            return None
        nb = len(self.rad)
        k0 = A[0].astype(int) * nb + A[1]; k1 = B[0].astype(int) * nb + B[1]
        _, i0, i1 = np.intersect1d(k0, k1, return_indices=True)
        p0, p1 = A[2][i0].astype(float), B[2][i1].astype(float)
        pts = p0 + f * (p1 - p0)
        vel = (p1 - p0) * self.slots
        a, b = A[0][i0].astype(int), A[1][i0].astype(int)
        P = self.bodies(beat)
        ra, rb = self.rad[a][:, None], self.rad[b][:, None]
        Lab = np.linalg.norm(P[b] - P[a], axis=1)[:, None]
        D = np.maximum(np.linalg.norm(pts - P[b][:, None], axis=2), 1e-6)
        x_out = (rb * (D + Lab) + ra * D) / Lab
        x_in = np.abs(rb * (D + Lab) - ra * D) / Lab
        size = np.minimum(np.maximum(ra / (D + Lab), rb / D), SIZE_MAX)
        return dict(a=a, b=b, pts=pts, vel=vel, x_out=x_out, x_in=x_in, size=size, cap=A[3][i0] | B[3][i1])

if __name__ == "__main__":
    import time
    L = Loop(sys.argv[1]); beat = float(sys.argv[2])
    t0 = time.perf_counter(); T = L.at(beat); t1 = time.perf_counter(); T = L.at(beat + 0.37); t2 = time.perf_counter()
    if T is None:
        print("not baked yet at this beat"); sys.exit()
    nm = L.meta["body_names"]
    print(f"beat {beat + 0.37:.2f}: {len(T['a'])} tubes; first lookup {1e3 * (t1 - t0):.0f} ms, next {1e3 * (t2 - t1):.1f} ms")
    sp = np.linalg.norm(T["vel"], axis=2)
    print(f"  tube speed (Rs per beat): median {np.median(sp):.2f}, 90 % {np.percentile(sp, 90):.2f}, max {sp.max():.1f}")
    print(f"  outer-contact distance (Rs): median {np.median(T['x_out']):.2f}, 10 % {np.percentile(T['x_out'], 10):.3f}, 90 % {np.percentile(T['x_out'], 90):.2f}")
    print(f"  apparent size of the bigger disc (deg): median {np.degrees(np.median(T['size'])):.2f}, 90 % {np.degrees(np.percentile(T['size'], 90)):.2f}")
    big = np.argsort(-T["size"].max(1))[:6]
    for j in big:
        print(f"   {nm[T['b'][j]]:>14} in front of {nm[T['a'][j]]:<14} size up to {np.degrees(T['size'][j].max()):5.1f} deg, touch at {T['x_out'][j].min():.2f}..{T['x_out'][j].max():.2f} Rs")

class HoleEvents:
    """BODY BEHIND THE HOLE (hole_table.py): for each baked body at a beat, the centre line behind the hole along which
    its ring / arcs are seen. Same row format as Loop.at (a = b = the body's slot), plus w = how much the shot is worth
    by the body's size (a star's ring fills the view, a small moon's is a thin thread)."""
    W_FULL_RAD = 0.5
    W_MIN = 0.15

    def __init__(self, loop, path=None):
        self.L = loop
        with np.load(path or os.path.join(loop.d, "hole_table.npz")) as z:
            self.r_a, self.th_a, self.d_out = z["r_a"].astype(float), z["th_a"].astype(float), z["d_out"].astype(float)
            self.centre, self.spread, self.aim = z["centre"].astype(float), z["spread"].astype(float), z["aim"].astype(float)
        self.lr = np.log(self.r_a)

    def _lines(self, P):
        """centre lines (n, K, 3), spread (n, K), aim (n, K), ok (n,) for body positions P (n, 3), hole frame Rs."""
        r = np.linalg.norm(P, axis=1)
        th = np.arccos(np.clip(P[:, 2] / np.maximum(r, 1e-9), -1, 1))
        ph = np.arctan2(P[:, 1], P[:, 0])
        ok = (r >= self.r_a[0]) & (r <= self.r_a[-1]) & (th >= self.th_a[0]) & (th <= self.th_a[-1])
        fi = np.interp(np.log(np.clip(r, self.r_a[0], self.r_a[-1])), self.lr, np.arange(len(self.lr)))
        fk = np.interp(np.clip(th, self.th_a[0], self.th_a[-1]), self.th_a, np.arange(len(self.th_a)))
        i0 = np.minimum(fi.astype(int), len(self.lr) - 2); k0 = np.minimum(fk.astype(int), len(self.th_a) - 2)
        a, b = (fi - i0), (fk - k0)

        def bil(T):
            w = lambda x: x[(...,) + (None,) * (T.ndim - 2)]
            return (w((1 - a) * (1 - b)) * T[i0, k0] + w(a * (1 - b)) * T[i0 + 1, k0]
                    + w((1 - a) * b) * T[i0, k0 + 1] + w(a * b) * T[i0 + 1, k0 + 1])
        c, s, m = bil(self.centre), bil(self.spread), bil(self.aim)
        cs, sn = np.cos(ph)[:, None], np.sin(ph)[:, None]
        pts = np.stack([c[..., 0] * cs - c[..., 1] * sn, c[..., 0] * sn + c[..., 1] * cs, c[..., 2]], -1)
        return pts, s, m, ok & np.isfinite(pts).all((1, 2))

    def at(self, beat):
        P0, P1 = self.L.bodies(beat), self.L.bodies(beat + 1.0 / self.L.slots)
        p0, s0, m0, ok0 = self._lines(P0)
        p1, _, _, ok1 = self._lines(P1)
        ok = ok0 & ok1
        idx = np.where(ok)[0]
        rad = self.L.rad[idx][:, None]
        r_a = np.linalg.norm(P0[idx], axis=1)[:, None]
        d = self.d_out[None, :]
        x_out = s0[idx] + rad * d / r_a
        size = np.minimum(np.arctan2(m0[idx], d), SIZE_MAX)
        w = np.clip(self.L.rad[idx] / self.W_FULL_RAD, self.W_MIN, 1.0)
        return dict(a=idx, b=idx, pts=p0[idx], vel=(p1[idx] - p0[idx]) * self.L.slots, x_out=x_out, x_in=0.5 * x_out, size=size,
                    cap=np.zeros(len(idx), bool), w=w)
