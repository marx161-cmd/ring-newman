#!/usr/bin/env python3
"""bake.py -- ONE LOOP of ring_newman's lensed line-up tubes (2026-11-25, TODO.md NEXT VERSION item 4).

The pre-baked ORRERY layer: for every moment of the 2,880-beat loop, every pair of bodies whose line-up light passes
through the ship's area: where that light runs (K points, hole frame, Rs). Ship-independent; valid as long as the
orbits in bh_ephemeris.py stay as they are. Read by tools/ring_tubes/lookup.py (appointments for the teacher).

Speed: each moment starts its aiming from the previous moment's aim (warm start) and only re-traces the paths that
still miss, so most moments need 2 traces instead of 11.

    python3 tools/ring_tubes/bake.py OUT_DIR [--jobs 8] [--slots 12] [--from-beat 0 --beats 2880]
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bent_tubes as BT

K = 10
TOL = 0.02
ITER_MAX = 12
CHUNK_BEATS = 16

def moment(t_tu, V, valid):
    """tubes of one moment, warm-started. V (n, n, 3) / valid (n, n): last good aims (hole frame), updated in place.
    Returns a (m,), b (m,) body slots, pts (m, K, 3) float32, cap (m,) bool, n_traces."""
    ids, P, Rad = BT.bodies(t_tu)
    n = len(ids)
    M = np.array([1.0, -1.0, 1.0])
    ia, ib = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    ia, ib = ia.ravel(), ib.ravel()
    A, B = P[ia], P[ib]
    d = B - A
    L = np.linalg.norm(d, axis=1); L[L == 0] = 1.0
    v0 = d / L[:, None]
    tc = np.maximum(-(B * v0).sum(1), 0.0)
    near = np.linalg.norm(B + v0 * tc[:, None], axis=1)
    ts = np.clip(-(A * v0).sum(1), 0.0, L)
    between = np.linalg.norm(A + v0 * ts[:, None], axis=1)
    keep = (ia != ib) & (near < BT.R_CULL) & ~((between < BT.R_BETWEEN) & (ts > 0.0) & (ts < L))
    ia, ib, A, B, v0, L = ia[keep], ib[keep], A[keep], B[keep], v0[keep], L[keep]
    m = len(ia)
    v = np.where(valid[ia, ib][:, None], V[ia, ib], v0)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    Am, Bm = A * M, B * M
    tol = TOL * Rad[ib]
    best_v, best_m = v.copy(), np.full(m, np.inf)
    best_step, gain = np.zeros((m, 3)), np.ones(m)
    best_xyz = np.full((m, BT.N_INT + 1, 3), np.nan)
    best_k = np.zeros(m, int)
    best_esc = np.ones(m, bool)
    act = np.arange(m)
    n_tr = 0
    for it in range(ITER_MAX):
        if len(act) == 0:
            break
        with np.errstate(all="ignore"):
            xyz, esc = BT._trace(Am[act], v[act] * M)
            q, k, miss = BT._closest(xyz, Bm[act])
        n_tr += len(act)
        mm = np.linalg.norm(miss, axis=1)
        mm = np.where(np.isfinite(mm), mm, np.inf)
        good = mm < best_m[act]
        g = act[good]
        reach = np.maximum(np.linalg.norm(q - Am[act], axis=1), 1e-6)
        step = np.where(np.isfinite(miss), miss, 0.0) / reach[:, None] * M
        best_v[g], best_m[g], best_step[g] = v[g], mm[good], step[good]
        best_xyz[g], best_k[g], best_esc[g] = xyz[good] * M, k[good], esc[good]
        gain[act] = np.where(good, 1.0, gain[act] * 0.5)
        act = act[best_m[act] > tol[act]]
        v[act] = best_v[act] + best_step[act] * gain[act][:, None]
        v[act] /= np.linalg.norm(v[act], axis=1, keepdims=True)
    ok = best_m <= tol
    valid[:, :] = False
    V[ia[ok], ib[ok]] = best_v[ok]; valid[ia[ok], ib[ok]] = True
    oa, ob, op, oc = [], [], [], []
    for j in np.where(ok)[0]:
        p = best_xyz[j, best_k[j] + 1:]
        p = p[np.isfinite(p).all(1)]
        if len(p) < 2:
            continue
        ins = np.linalg.norm(p, axis=1) < BT.R_KEEP
        if ins.sum() < 2:
            continue
        i0 = int(np.argmax(ins)); i1 = len(ins) - int(np.argmax(ins[::-1]))
        p = p[max(i0 - 1, 0):min(i1 + 1, len(p))]
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        if s[-1] <= 0:
            continue
        u = np.linspace(0.0, s[-1], K)
        op.append(np.stack([np.interp(u, s, p[:, c]) for c in range(3)], 1))
        oa.append(ia[j]); ob.append(ib[j]); oc.append(not best_esc[j])
    if not op:
        return (np.zeros(0, np.int8),) * 2 + (np.zeros((0, K, 3), np.float32), np.zeros(0, bool), n_tr, int(m - ok.sum()))
    return (np.array(oa, np.int8), np.array(ob, np.int8), np.array(op, np.float32), np.array(oc, bool), n_tr, int(m - ok.sum()))

def chunk(args):
    out_dir, c, m0, m1, slots = args
    fn = os.path.join(out_dir, f"chunk_{c:05d}.npz")
    if os.path.exists(fn):
        return c, 0, 0, 0, 0.0
    n = len(BT.E.visible_bodies())
    V, valid = np.zeros((n, n, 3)), np.zeros((n, n), bool)
    t0 = time.perf_counter()
    A_, B_, P_, C_, cnt = [], [], [], [], []
    tr = bad = 0
    for mi in range(m0, m1):
        a, b, p, cp, ntr, nbad = moment((mi / slots) / BT.BEATS_PER_TU, V, valid)
        A_.append(a); B_.append(b); P_.append(p); C_.append(cp); cnt.append(len(a)); tr += ntr; bad += nbad
    tmp = fn + ".tmp.npz"
    np.savez_compressed(tmp, m0=m0, count=np.array(cnt, np.int32), a=np.concatenate(A_), b=np.concatenate(B_),
                        pts=np.concatenate(P_), cap=np.concatenate(C_))
    os.replace(tmp, fn)
    return c, int(sum(cnt)), tr, bad, time.perf_counter() - t0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--jobs", type=int, default=8); ap.add_argument("--slots", type=int, default=12)
    ap.add_argument("--from-beat", type=int, default=0); ap.add_argument("--beats", type=int, default=2880)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ids = BT.E.visible_bodies()
    meta = dict(slots_per_beat=a.slots, loop_beats=2880, K=K, r_keep=BT.R_KEEP, r_between=BT.R_BETWEEN, tol=TOL,
                chunk_beats=CHUNK_BEATS, body_ids=[int(i) for i in ids], body_names=[BT.E.NAMES[i] for i in ids],
                body_rad_rs=[float(BT.E.bodyRadius(i) / BT.E.RS_W) for i in ids], rs_w=BT.E.RS_W,
                frame="hole frame (z = spin axis), Rs; world = (x, z, -y) * rs_w", made=time.strftime("%Y-%m-%d %H:%M"))
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    jobs = []
    for b0 in range(a.from_beat, a.from_beat + a.beats, CHUNK_BEATS):
        jobs.append((a.out, b0 // CHUNK_BEATS, b0 * a.slots, min(b0 + CHUNK_BEATS, a.from_beat + a.beats) * a.slots, a.slots))
    import multiprocessing as mp
    t0 = time.time(); done = tubes = 0
    with mp.Pool(a.jobs) as pool:
        for c, nt, tr, bad, dt in pool.imap_unordered(chunk, jobs):
            done += 1; tubes += nt
            if dt:
                print(f"chunk {c}: {nt} tubes, {tr} traces, {bad} not aimed, {dt:.0f} s | {done}/{len(jobs)} chunks, "
                      f"{time.time() - t0:.0f} s elapsed", flush=True)
    print(f"DONE {done} chunks, {tubes} tubes, {time.time() - t0:.0f} s", flush=True)

if __name__ == "__main__":
    main()
