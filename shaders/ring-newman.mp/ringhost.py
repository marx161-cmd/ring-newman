"""ring_newman.mp -- the RINGBOX WORLD hosted inside the hole shader (2026-11-23; design + SETTLED list:
docs/2026-11-22-hole-ringbox-merge-design.md, decisions: scope.md here).

The world is today's ringbox, unchanged: the Rust core `ringbox_rs.Core` (ringbox-core, the same module
shaders/ctrl_ringbox.mp runs behind RINGBOX_RUST=1) with ctrl_ringbox.mp's own ring.comp. Gravity-wise the hole IS the
star: nothing in the world knows about the hole. This file only
  - gives the core a stand-in for the renderer's compute api (its kernels compile from ctrl_ringbox.mp; its picture
    uniforms are caught here instead of going to a ringbox image pass that does not exist in this shader),
  - bins the core's grain pool into the ring-plane map (ringmap.comp) the lensed picture reads,
  - hands the picture the moons and THE SIZE KNOB (ring_size.txt: Rs in ringbox units; read every second).
Not run here: the ringbox pad / hand / autopilot input layers (the director owns the inputs of this shader).
KNOWN: the core still flies its ships A and B (unseen here) -- the SETTLED list drops them; removing them is a
ringbox-core change, not done yet."""
import json
import math
import os, re
import sys
import time

import moderngl
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RB_DIR = os.path.normpath(os.path.join(HERE, "..", "ringbox.mp"))
GOAL_FIX = True
TRIM_HI, TRIM_LO = 1.40, 0.90
OLD_BRAIN = False
LIB = os.path.expanduser(os.environ.get("RING_NEWMAN_RS_LIB", "~/.local/lib/ring-newman"))
PLAYER_LASER_REACH = 16.0
PLAYER_AIM_MAX_DEG = 8.0
PLAYER_REBUILD_SU = 1.0
HOLE_WORLD = True
FAR_FLIP = 1
TEAM_PINCER = True
TEAM_CALL_P = True
CALL_TRIM_X, CALL_TRIM_X_OFF, CALL_TRIM_T = 8.0, 3.0, 60.0
CALL_CATCH_MARGIN = -1.0
CALL_PUSH_T = 60.0
CALL_MAX_SU, CALL_COOL_SU, CALL_WAIT_SU = 240.0, 30.0, 45.0
CALL_CAM_DEG = 14.0
LOG_DRAIN_S = 0.0
LIB_FALLBACK = os.path.expanduser(os.environ.get("RINGBOX_RS_LIB", "~/.local/lib/shader-rust/python"))
SHIP_COCKPIT = True
SHIP_VIEW = True
RS_W = 0.019
COCKPIT_D = 0.011
MINIMAP = True
MINIMAP_BOX = 0.42
MINIMAP_PAD = (24.0, 60.0)
MINIMAP_EXTENT = 7.2
MINIMAP_UP = 0.45
MINIMAP_TANH = 0.5
SHIP_PILOT = True
DANCE_MODEL = ""
SHIP_SHOW_R = 0.03
ORRERY_MAX, RING_MAX = 20.0, 5.0
BPM_CLOCK = True
BPM_REF = 120.0
BPM_UNKNOWN = 120.0
WARP_MIN, WARP_MAX = 0.5, 2.0
ORRERY_BAKE = os.path.expanduser(os.environ.get("RING_NEWMAN_BAKE", "~/.local/share/shader-backdrop/ring_tubes/ring_newman_bent_v1"))
APPT_ON = True
APPT_W = 2.0
HOLE_W = 1.0
APPT_HOLE_PER_HIT = 6
APPT_PER_HIT = 10000
APPT_HITS_PER_FRAME = 3
HOLE_SHADOW_R = 1.0
NOGO_R = 1.05
NOGO_W = 3.0
RING_DWELL_W = 0.4
SHADOW_FILL_W = 0.4
FRAME_BIG = (0.25, 0.5)
ORR_LOOK_VAL = 0.4
REST_LOOK = (0.30, 0.20)
EVENT_LOOK = True
BEAT_WEAPONS = True
BEAT_NUKE_WIN_S = 0.06
EVENT_ROUTINE, EVENT_PATH, EVENT_BIG, EVENT_HOT, EVENT_TAU_S = 0.5, 0.8, 1.0, 1.667, 10.0
STAR_PAIRS = False
STAGE_FREE = 3.5
OUTSIDE_FLYBY_W = 1.0
ORR_BIG_BONUS = 1.0
OUTSIDE_EVERY_S, OUTSIDE_SPAN_S, OUTSIDE_DT = 0.5, 9.5, 0.25
OUTSIDE_KEEP_K, OUTSIDE_KEEP_PAD, OUTSIDE_KEEP_W = 3.0, 0.3, 0.5
RING_BLOCKS = True
EVENT_CLOSE_K, EVENT_RING_K = 0.25, 0.375
SWITCH_FULL, SWITCH_FLOOR = 0.25, 0.15
DUAL_X = 3.0
CAM_SHOT_W, CAM_SHOT_FULL_S = 14.0, 3.0
CAM_HOLE_VAL = 0.8
CAM_ORBIT_W, CAM_ORBIT_RMAX, CAM_ORBIT_FULL = 3.0, 2.6, 1.5
CAM_BEHIND_W = 3.0
DIRECTOR = True
DIRECTOR_SHOTS = {
    "WORKERS": dict(shot_w=14.0, hole_val=0.3, orbit_w=0.0, behind_w=1.0, team_x=2.5, dual=5.0, far=False),
    "HOLE":    dict(shot_w=14.0, hole_val=1.2, orbit_w=5.0, behind_w=4.0, team_x=1.0, dual=2.0, far=False),
    "LINEUPS": dict(shot_w=10.0, hole_val=0.5, orbit_w=1.0, behind_w=3.0, team_x=1.0, dual=3.0, far=True),
}
CAM_CUT_W = 2.0
DIRECTOR_BEAT_S, DIRECTOR_BEAT_WAIT_S = 0.05, 1.2
DIRECTOR_HOLE_S, DIRECTOR_LINEUPS_S = (20.0, 35.0), (12.0, 20.0)
DIRECTOR_AFTER_S, DIRECTOR_WORKERS_MIN_S = 4.0, 8.0
DIRECTOR_MOVE_NEED = 0.03

def _director(st, ap):
    """picks the shot; returns nothing. st["action"] = (bool, why) from _moves_log."""
    import random
    now = time.monotonic()
    d = st.setdefault("director", {"shot": None, "t0": 0.0, "until": 0.0, "t_act": -1e9, "why": ""})
    act = st.get("action") or (False, "")
    if act[0]:
        d["t_act"], d["why"] = now, act[1]
    hot = now - d["t_act"] < DIRECTOR_AFTER_S
    want = d["shot"]
    if hot:
        want = "WORKERS"
    elif d["shot"] == "WORKERS":
        if now - d["t0"] >= DIRECTOR_WORKERS_MIN_S:
            want = "HOLE"
    elif d["shot"] is None:
        want = "HOLE"
    elif now >= d["until"]:
        want = "LINEUPS" if d["shot"] == "HOLE" else "HOLE"
    if want == d["shot"]:
        d["wait0"] = None
        return
    if want != "WORKERS" and d["shot"] is not None:
        off = st.get("beat_off_s")
        if off is not None and abs(float(off)) > DIRECTOR_BEAT_S:
            d["wait0"] = d.get("wait0") or now
            if now - d["wait0"] < DIRECTOR_BEAT_WAIT_S:
                return
    d["wait0"] = None
    c = DIRECTOR_SHOTS[want]
    try:
        ap.set_camera(c["shot_w"], CAM_SHOT_FULL_S, c["hole_val"], c["orbit_w"], CAM_ORBIT_RMAX, CAM_ORBIT_FULL, c["behind_w"], c["team_x"], CAM_CUT_W)
    except TypeError:
        return
    if hasattr(ap, "set_dual"):
        ap.set_dual(c["dual"])
    if hasattr(ap, "set_flight_style"):
        ap.set_flight_style(SPIN_W, SPIN_FREE_DPS, RANGE_FAR if c["far"] else 0.0, RANGE_TOL, RANGE_W)
    lo, hi = DIRECTOR_LINEUPS_S if want == "LINEUPS" else DIRECTOR_HOLE_S
    was = d["shot"]
    d.update(shot=want, t0=now, until=now + random.uniform(lo, hi))
    why = f"because {d['why']}" if want == "WORKERS" else (f"for {d['until'] - now:.0f} s" if was != "WORKERS" else f"the action is over; for {d['until'] - now:.0f} s")
    print(f"ringhost: DIRECTOR -> {want} ({why})", file=sys.stderr)
    st.setdefault("moves_lines", []).append(f"DIRECTOR -> {want} ({why})")
EMPTY_LOOK_W, EMPTY_FREE_S = 0.6, 0.75
WALL_R, WALL_SOFT, WALL_W = 6.3, 0.6, 3.0
MOVES_ON, PROSPECT_W = True, 0.15
SEARCH_S, SEARCH_THREADS = 1.0, 4
SHIPP_CLEAR_ON_WRECK = True
SHIPP_ANCHOR_TOL, SHIPP_ANCHOR_MODE = 0.1, "track"
SHIPP_SIM_CLOCK = True
CORE_DT_MAX = 0.05
SHIPP_REFLEX = True
REFLEX_OUT_VR, REFLEX_BACK_VR = 0.02, 0.02
REFLEX_LOW_R, REFLEX_LOW_OK, REFLEX_LOOK_SU = 1.3, 1.45, 1.5
REFLEX_TRUST_GAP, REFLEX_MAX_S = 0.3, 8.0

def pilot_clock(st):
    """SHIPP-FIX 3: ship P's pilot clock = the sim's own clock (the steps the core really took), else time.monotonic()"""
    if not SHIPP_SIM_CLOCK:
        return time.monotonic()
    return st.setdefault("pilot_clock", time.monotonic())
ORR_CANDS_CAP = 0
SPIN_W = 0.3
SPIN_FREE_DPS = 30.0
RANGE_FAR = 3.2
RANGE_TOL = 0.8
RANGE_W = 0.5
RANGE_FAR_S = (10.0, 20.0)
RANGE_NEAR_S = (50.0, 90.0)
THRUSTER_STRENGTH = 1.0 / 3.0
PROBE_FLAG = "/dev/shm/ring_newman_probe"
RECORD_DIR = os.path.expanduser(os.environ.get("RING_NEWMAN_RECORD", ""))
TEAM_BRAIN = True
TEAM_HORIZON_S = 6.0
TEAM_LASER_DEG, TEAM_NUKE_DEG = 10.0, 3.0
SAME_HIT_S = 0.04
SCREEN_RULE = True
LOOP_BEATS, BEATS_PER_S = 2880.0, 2.0
BPM_BAND = (80.0, 160.0)

def fold_bpm(bpm):
    lo, hi = BPM_BAND
    while bpm >= hi:
        bpm *= 0.5
    while bpm < lo:
        bpm *= 2.0
    return bpm
SPEED_MIN_SH, SPEED_MAX_SH = 60.0 / 5.28e6, 20.0

def speed_slider(v):
    """world speed -> the shader's clock slider (inverse of common.glsl speedOf; 0.5 = 1x)."""
    v = min(max(float(v), SPEED_MIN_SH), SPEED_MAX_SH)
    if v >= 1.0:
        return 0.5 + 0.5 * math.log(v) / math.log(SPEED_MAX_SH)
    return 0.5 * (1.0 - math.log(v) / math.log(SPEED_MIN_SH))

def _song_bpm(st, song):
    """the recognised song's tempo from its analysis file, read once per song (path change)."""
    path = song[0] if song else None
    if path is None and st.get("bpm_path", 0) != 0:
        return st.get("bpm_song") or BPM_UNKNOWN
    if path != st.get("bpm_path", 0):
        bpm = 0.0
        if path:
            try:
                import json
                import numpy as np
                with np.load(path) as z:
                    bpm = float(json.loads(bytes(z["meta_json"]).decode()).get("bpm", 0.0) or 0.0)
            except Exception as e:
                print(f"ringhost: BPM CLOCK no tempo in {os.path.basename(str(path))} ({type(e).__name__})", file=sys.stderr)
        raw = bpm if 30.0 <= bpm <= 300.0 else 0.0
        st["bpm_path"], st["bpm_song"] = path, fold_bpm(raw) if raw else 0.0
        b = st["bpm_song"] or BPM_UNKNOWN
        print(f"ringhost: BPM CLOCK {b:.1f} BPM{f' (song {raw:.1f})' if raw and abs(raw - b) > 0.05 else ''} -> world {b / BPM_REF:.3f}x"
              f"{'' if st['bpm_song'] else ' (no song tempo: default)'}", file=sys.stderr)
    return st.get("bpm_song") or BPM_UNKNOWN

def _loop(st):
    """the bake reader (tools/ring_tubes/lookup.py), opened once; None when there is no bake."""
    if "loop" not in st:
        st["loop"] = None
        try:
            tdir = os.path.join(os.path.dirname(os.path.dirname(HERE)), "tools", "ring_tubes")
            if tdir not in sys.path:
                sys.path.insert(0, tdir)
            import importlib
            import lookup
            lookup = importlib.reload(lookup)
            st["loop"] = lookup.Loop(ORRERY_BAKE, cache=8)
            st["loop"].bodies(0.0)
            try:
                st["hole_ev"] = lookup.HoleEvents(st["loop"])
                print("ringhost: ORRERY LAYER + body-behind-the-hole shots (hole_table.npz)", file=sys.stderr)
            except Exception as e:
                st["hole_ev"] = None
                print(f"ringhost: ORRERY LAYER without body-behind-the-hole shots ({type(e).__name__}: {e})", file=sys.stderr)
            print(f"ringhost: ORRERY LAYER on -- bake {ORRERY_BAKE} ({st['loop'].meta.get('made', '?')})", file=sys.stderr)
        except Exception as e:
            print(f"ringhost: ORRERY LAYER off -- no usable bake ({type(e).__name__}: {e})", file=sys.stderr)
    return st["loop"]

def _warm(L, c, pending):
    """load one chunk off the render thread. A load can die on an unrelated exception raised inside this thread (the
    garbage collector dropping an old ringbox_rs object here after a reload): try again, and always clear the mark so
    the main loop can ask again."""
    try:
        for _ in range(3):
            try:
                L._chunk(c)
                break
            except Exception:
                time.sleep(0.05)
    finally:
        pending.discard(c)

def feed_outside(st, ap, now, star, ship=None):
    """the outside orrery's bodies for the next seconds -> the planner (ringbox world: hole frame Rs x size + star)"""
    if not OUTSIDE_FLYBY_W and not ORR_LOOK_VAL or not hasattr(ap, "set_outside"):
        return
    if now - st.get("out_t", -1e9) < OUTSIDE_EVERY_S:
        return
    st["out_t"] = now
    t_w = st.get("orr_t")
    if t_w is None or not st.get("clock_ours"):
        if st.get("out_on"):
            st["out_on"] = False
            ap.set_outside(now, OUTSIDE_DT, [])
        return
    try:
        import bh_ephemeris as E_
    except Exception as e:
        if not st.get("out_err"):
            st["out_err"] = True
            print(f"ringhost: OUTSIDE bodies off (bh_ephemeris: {type(e).__name__}: {e})", file=sys.stderr)
        return
    rate = BEATS_PER_S * float(st.get("cmd_speed", 1.0))
    beat0 = t_w * BEATS_PER_S
    tu_per_beat = E_.CYCLE_TU / LOOP_BEATS
    size = _size(st)
    k = size / E_.RS_W
    sx = [float(c) for c in star[:3]]
    ids = st.get("out_ids")
    if ids is None:
        ids = st["out_ids"] = list(E_.visible_bodies())
    n = int(round(OUTSIDE_SPAN_S / OUTSIDE_DT)) + 1
    out = []
    for i in ids:
        pos, rad = [], 0.0
        for j in range(n):
            b = E_.bodyCalc(i, ((beat0 + j * OUTSIDE_DT * rate) % LOOP_BEATS) * tu_per_beat)
            pos.append([sx[0] + float(b[0]) * k, sx[1] - float(b[2]) * k, sx[2] + float(b[1]) * k])
            rad = float(b[3]) * k
        out.append((rad, pos))
    ap.set_outside(now, OUTSIDE_DT, out)
    if ship is not None:
        try:
            best = min(((math.dist(pos[0], [float(c) for c in ship[:3]]), rad) for rad, pos in out if rad > 0.0),
                       key=lambda q: q[0] / q[1])
            c = st.setdefault("out_clr", {"n": 0, "in": 0, "zone": 0, "min": 1e9})
            c["n"] += 1
            c["min"] = min(c["min"], best[0] / best[1])
            c["in"] += best[0] < best[1]
            c["zone"] += best[0] < OUTSIDE_KEEP_K * best[1] + OUTSIDE_KEEP_PAD
            if now - st.get("out_clr_t", now - 61.0) >= 60.0:
                st["out_clr_t"] = now
                print(f"ringhost: OUTSIDE clearance, last {c['n'] * OUTSIDE_EVERY_S:.0f} s: closest {c['min']:.1f} body radii from a body's centre, "
                      f"inside a body {100.0 * c['in'] / c['n']:.1f} %, inside its keep-out {100.0 * c['zone'] / c['n']:.1f} %", file=sys.stderr)
                st["out_clr"] = {"n": 0, "in": 0, "zone": 0, "min": 1e9}
        except Exception:
            pass
    if not st.get("out_on"):
        st["out_on"] = True
        print(f"ringhost: OUTSIDE bodies ON -- {len(out)} bodies, {n} samples each, every {OUTSIDE_EVERY_S} s", file=sys.stderr)

def feed_appointments(st, ap, now, star, ship):
    """the teacher's drum hits ahead -> appointments from the bake. Hole frame (Rs) = ringbox world / size, same axes
    (ringbox z = the hole's spin axis), so the conversion is one scale + the star's position."""
    L = _loop(st)
    if L is None or not hasattr(ap, "upcoming_hits"):
        return
    speed = float(st.get("cmd_speed", 1.0))
    if abs(speed - st.get("appt_speed", -1.0)) > 1e-6:
        ap.clear_appointments()
        st["appt_speed"], st["appt_done"] = speed, []
    t_w = st.get("orr_t")
    if t_w is None or not st.get("clock_ours"):
        return
    beat_now = (t_w * BEATS_PER_S) % LOOP_BEATS
    rate = BEATS_PER_S * speed
    cm = L.cm / L.slots
    for ahead in (0.0, 7.0 * rate, 14.0 * rate):
        c = int(((beat_now + ahead) % LOOP_BEATS) // cm)
        if c not in L._c and c not in st.setdefault("appt_warm", set()):
            st["appt_warm"].add(c)
            import threading
            threading.Thread(target=_warm, args=(L, c, st["appt_warm"]), daemon=True).start()
    done = st.setdefault("appt_done", {})
    if not isinstance(done, list):
        done = st["appt_done"] = []
    done[:] = [x for x in done if x > now - 1.0]
    size = _size(st)
    sx = np.array(star, float)
    sp = (np.array(ship, float) - sx) / size if ship is not None else None
    n_new = 0
    for (t, w) in ap.upcoming_hits():
        if t <= now + 0.3 or any(abs(t - x) < SAME_HIT_S for x in done):
            continue
        beat = beat_now + (t - now) * rate
        c = int((beat % LOOP_BEATS) // cm)
        if c not in L._c:
            continue
        T = L.at(beat)
        done.append(t)
        st["appt_hits"] = st.get("appt_hits", 0) + 1
        if T is None:
            continue
        wts = np.full(len(T["a"]), APPT_W)
        ids = T["a"].astype(int) * 64 + T["b"].astype(int)
        H = st.get("hole_ev")
        if H is not None and HOLE_W > 0.0:
            try:
                Th = H.at(beat)
                T = {k: np.concatenate([T[k], Th[k]]) for k in ("pts", "vel", "x_out", "x_in", "size")}
                wts = np.concatenate([wts, APPT_W * HOLE_W * Th["w"]])
                ids = np.concatenate([ids, 4096 + Th["a"].astype(int)])
                st["appt_hole"] = st.get("appt_hole", 0) + len(Th["a"])
            except Exception as e:
                if not st.get("hole_err"):
                    st["hole_err"] = True
                    print(f"ringhost: body-behind-the-hole look-up failed ({type(e).__name__}: {e})", file=sys.stderr)
        if len(ids) == 0:
            continue
        if sp is not None:
            dd = np.linalg.norm(T["pts"] - sp[None, None], axis=2)
            kn = dd.argmin(1)
            d = dd[np.arange(len(kn)), kn]
            sc = T["size"][np.arange(len(kn)), kn] * wts / (1.0 + d / 5.0)
        else:
            sc = np.median(T["size"], axis=1) * wts
        hole = ids >= 4096
        o_h = np.where(hole)[0][np.argsort(-sc[hole])][:APPT_HOLE_PER_HIT]
        o_t = np.where(~hole)[0][np.argsort(-sc[~hole])][:APPT_PER_HIT - len(o_h)]
        sel = np.concatenate([o_t, o_h]).astype(int)
        m, K = len(sel), T["pts"].shape[1]
        pts = T["pts"][sel] * size + sx[None, None]
        vel = T["vel"][sel] * (size * rate)
        st["appt_stored"] = ap.add_appointments([float(t)] * m, K, pts.ravel().tolist(), vel.ravel().tolist(),
                            (T["x_out"][sel] * size).ravel().tolist(), (T["x_in"][sel] * size).ravel().tolist(),
                            T["size"][sel].ravel().tolist(), [float(x) for x in wts[sel]], [int(x) for x in ids[sel]])
        st["appt_hole_sel"] = st.get("appt_hole_sel", 0) + int((ids[sel] >= 4096).sum())
        st["appt_n"] = st.get("appt_n", 0) + m
        n_new += 1
        if n_new >= APPT_HITS_PER_FRAME:
            break
    if RECORD_DIR and now - st.get("rec_clock_t", -1e9) >= 1.0:
        st["rec_clock_t"] = now
        try:
            import json as _json
            os.makedirs(RECORD_DIR, exist_ok=True)
            with open(os.path.join(RECORD_DIR, time.strftime("clock_%Y%m%d.jsonl")), "a") as _f:
                _f.write(_json.dumps(dict(t=now, wall=time.time(), beat=beat_now, beats_per_s=rate, speed=speed, rs_su=size,
                                          star=[float(x) for x in sx], far=bool(st.get("range_far")),
                                          bake=ORRERY_BAKE, appt_w=APPT_W, hole_w=HOLE_W)) + "\n")
        except Exception:
            pass
    if now - st.get("appt_log_t", -1e9) > 30.0:
        st["appt_log_t"] = now
        print(f"ringhost: ORRERY LAYER beat {beat_now:.1f} of the loop | {st.get('appt_hits', 0)} drum hits looked up so far, "
              f"{st.get('appt_n', 0)} appointments handed over ({st.get('appt_hole_sel', 0)} of them body-behind-the-hole shots), "
              f"{st.get('appt_stored', 0)} held by the pilot now", file=sys.stderr)

FAILURE_LOG = True
FAIL_STARE_SHARE, FAIL_STARE_S = 0.4, 8.0
FAIL_PARK_V, FAIL_PARK_S = 0.3, 10.0
SCREEN_HALF_RAD = math.radians(26.6)

def _shadow_share(x, fw):
    """share of the screen the hole's shadow covers (ringbox-pilot plan.rs shadow_share); x = ship rel. the star"""
    r = math.sqrt(sum(c * c for c in x))
    fn = math.sqrt(sum(c * c for c in fw))
    if HOLE_SHADOW_R <= 0.0 or r < 1e-9 or fn < 1e-9:
        return 0.0
    a = math.asin(min(1.0, HOLE_SHADOW_R / r))
    s_ = SCREEN_HALF_RAD
    th = math.acos(max(-1.0, min(1.0, -sum(p * q for p, q in zip(x, fw)) / (r * fn))))
    if th >= a + s_:
        return 0.0
    if th <= abs(a - s_):
        return 1.0 if a >= s_ else (a / s_) ** 2
    c1 = math.acos(max(-1.0, min(1.0, (th * th + a * a - s_ * s_) / (2.0 * th * a))))
    c2 = math.acos(max(-1.0, min(1.0, (th * th + s_ * s_ - a * a) / (2.0 * th * s_))))
    k = math.sqrt(max(0.0, (-th + a + s_) * (th + a - s_) * (th - a + s_) * (th + a + s_)))
    return max(0.0, min(1.0, (a * a * c1 + s_ * s_ * c2 - 0.5 * k) / (math.pi * s_ * s_)))

MOVES_LOG = False
MOVES_DIR = os.path.expanduser("~/.local/share/shader-backdrop/ring_newman/moves")
MOVES_EVERY_S, MOVES_DONE, MOVES_HOLD, MOVES_MIN_FREE_GB = 0.5, 0.02, 1.0, 20.0

def _moves_log(st, core):
    if not MOVES_LOG or not hasattr(core, "goal_status"):
        return
    m = st.setdefault("moves", {"t_row": 0.0, "open": {}, "upkeep": None, "t_last": None, "ok": True, "t_df": 0.0})
    now = time.monotonic()
    if now - m["t_row"] < MOVES_EVERY_S:
        return
    m["t_row"] = now
    try:
        if now - m["t_df"] > 60.0:
            m["t_df"] = now
            import shutil
            ok = shutil.disk_usage(os.path.expanduser("~")).free / 1e9 >= MOVES_MIN_FREE_GB
            if ok != m["ok"] or m.get("said") is None:
                print(f"ringhost: MOVES LOG {'writing to ' + MOVES_DIR if ok else 'STOPPED (disk)'}", file=sys.stderr)
            m["ok"], m["said"] = ok, True
        gs = core.goal_status()
        if not isinstance(gs, dict) or not m["ok"]:
            return
        lines = list(st.pop("moves_lines", [])) + list(gs.pop("lines", []) or [])
        t = float(gs["t"])
        out = []
        for ln in lines:
            if "UPKEEP in " in ln:
                m["upkeep"] = ln.split("UPKEEP in ", 1)[1][:60]
            elif "UPKEEP done" in ln or "MODE " in ln:
                m["upkeep"] = None
            out.append({"k": "ev", "t": round(t, 2), "line": ln})
        r3 = lambda x: round(float(x), 4)
        row = {"k": "row", "wall": round(time.time(), 2), "t": round(t, 2), "mode": gs.get("mode"), "upkeep": m["upkeep"],
               "moons": {n: {"now": [r3(x) for x in v["now"]], "goal": [r3(x) for x in v["goal"]] if v.get("goal") else None,
                             "need": r3(v["need"]), "mass_x": r3(v["mass_x"]), "r": r3(v["r"])} for n, v in gs["moons"].items()},
               "ships": {n: {k2: (r3(x) if isinstance(x, float) else x) for k2, x in v.items()} for n, v in gs["ships"].items()},
               "call": gs.get("call"), "dodge": gs.get("dodge")}
        out.append(row)
        why_ = None
        if gs.get("dodge"):
            why_ = f"{gs['dodge'][0]} must get out of {gs['dodge'][1]}'s way"
        elif m["upkeep"]:
            why_ = "a trim: " + str(m["upkeep"])[:40]
        elif gs.get("call"):
            why_ = f"ship P is called to {gs['call'].get('target')}"
        else:
            for sn_, sv_ in gs["ships"].items():
                mn_ = sv_.get("moon")
                if sn_ == "shipP" or not mn_:
                    continue
                if sv_.get("las"):
                    why_ = f"{sn_} is firing at {mn_}"
                    break
                if float(gs["moons"].get(mn_, {}).get("need", 0.0)) > DIRECTOR_MOVE_NEED:
                    why_ = f"{mn_} is being moved"
                    break
        st["action"] = (why_ is not None, why_ or "")
        dt = (t - m["t_last"]) if m["t_last"] is not None else 0.0
        m["t_last"] = t
        if dt < 0.0 or dt > 5.0:
            m["open"], dt = {}, 0.0
        call = gs.get("call") or {}
        for n, v in gs["moons"].items():
            g = tuple(round(float(x), 3) for x in v["goal"]) if v.get("goal") else None
            o = m["open"].get(n)
            if g is None:
                m["open"].pop(n, None)
                continue
            if o is None or o["goal"] != g:
                if o is not None and not o.get("done"):
                    out.append({"k": "move", "t": round(t, 2), "moon": n, "end": "replaced by a new goal", "su": r3(t - o["t0"]),
                                "paused_su": r3(o["paused"]), "p_help_su": r3(o["p_help"]), "beam_su": r3(o["beam"]),
                                "need_left": r3(v["need"]), "from": o["from"], "goal": list(o["goal"])})
                first = o is None
                o = m["open"][n] = {"goal": g, "t0": t, "from": [r3(x) for x in v["now"]], "mass0": float(v["mass_x"]),
                                    "need0": float(v["need"]), "paused": 0.0, "p_help": 0.0, "beam": 0.0, "hold": 0.0,
                                    "done": first and float(v["need"]) < MOVES_DONE}
                continue
            if o.get("done"):
                continue
            if m["upkeep"]:
                o["paused"] += dt
            if call.get("target") == n:
                o["p_help"] += dt
            if any(sv.get("moon") == n and sv.get("las") for sv in gs["ships"].values()):
                o["beam"] += dt
            o["hold"] = o["hold"] + dt if float(v["need"]) < MOVES_DONE else 0.0
            if o["hold"] >= MOVES_HOLD:
                o["done"] = True
                su = t - o["hold"] - o["t0"]
                rec = {"k": "move", "t": round(t, 2), "moon": n, "end": "reached", "su": r3(su), "paused_su": r3(o["paused"]),
                       "p_help_su": r3(o["p_help"]), "beam_su": r3(o["beam"]), "need0": r3(o["need0"]),
                       "mass_x": [r3(o["mass0"]), r3(v["mass_x"])], "from": o["from"], "goal": list(o["goal"])}
                out.append(rec)
                print(f"ringhost: MOVE {n} reached its goal orbit in {su:.1f} su ({su / 0.6:.0f} s at 1x) -- a trim had the team for "
                      f"{o['paused']:.1f} su of it, ship P helped {o['p_help']:.1f} su, a beam was on it {o['beam']:.1f} su, mass "
                      f"{100 * o['mass0']:.0f} -> {100 * float(v['mass_x']):.0f} % | size {o['from'][0]:.2f} -> {g[0]:.2f}, "
                      f"stretch {o['from'][1]:.2f} -> {g[1]:.2f}, tilt {o['from'][2]:.0f} -> {g[2]:.0f} deg", file=sys.stderr)
        os.makedirs(MOVES_DIR, exist_ok=True)
        with open(os.path.join(MOVES_DIR, time.strftime("moves_%Y%m%d.jsonl")), "a") as fh:
            for o_ in out:
                fh.write(json.dumps(o_, separators=(",", ":")) + "\n")
    except Exception as e:
        if not m.get("err"):
            m["err"] = True
            print(f"ringhost: MOVES LOG failed ({type(e).__name__}: {e}) -- further errors not shown", file=sys.stderr)

def failure_watch(st, pr, u, now):
    """pr = core.probe() (log lines since the last one + every body rel. the star); u = this frame's uniforms"""
    if not (FAILURE_LOG and RECORD_DIR) or not isinstance(pr, dict):
        return
    f = st.setdefault("fail", {"moons": None, "nogo": {}, "stare": None, "park": None})
    ev = []
    for ln in pr.get("lines") or ():
        i = ln.find("WRECK ")
        if i >= 0:
            w = ln[i:].split()
            if len(w) >= 4 and w[2] == "hit":
                ev.append({"kind": "wreck", "who": w[1], "what": w[3]})
    bodies = pr.get("bodies")
    if bodies:
        moons = {n for n in bodies if len(n) == 1 and n != "F"}
        if f["moons"] is not None and moons:
            for n in sorted(f["moons"] - moons):
                ev.append({"kind": "moon_lost", "what": n})
        if moons:
            f["moons"] = moons
        for n, b in bodies.items():
            if not n.startswith("ship"):
                continue
            r = math.sqrt(b[0] ** 2 + b[1] ** 2 + b[2] ** 2)
            cur = f["nogo"].get(n)
            if r < NOGO_R:
                if cur is None:
                    f["nogo"][n] = [now, r]
                else:
                    cur[1] = min(cur[1], r)
            elif cur is not None:
                del f["nogo"][n]
                ev.append({"kind": "nogo", "who": n, "t0": round(cur[0], 3), "s": round(now - cur[0], 2), "r_min": round(cur[1], 3)})
        for n in [k for k in f["nogo"] if k not in bodies]:
            cur = f["nogo"].pop(n)
            ev.append({"kind": "nogo", "who": n, "t0": round(cur[0], 3), "s": round(now - cur[0], 2), "r_min": round(cur[1], 3), "gone": True})
        p = bodies.get("shipP")
        fw = u.get("u_shv2") if u is not None else None
        for key, on, lim in (("stare", p is not None and fw is not None and _shadow_share(p[:3], [float(c) for c in fw[:3]]) > FAIL_STARE_SHARE, FAIL_STARE_S),
                             ("park", p is not None and math.sqrt(p[3] ** 2 + p[4] ** 2 + p[5] ** 2)
                              < FAIL_PARK_V * math.sqrt(1.0 / max(math.sqrt(p[0] ** 2 + p[1] ** 2 + p[2] ** 2), 1e-6)), FAIL_PARK_S)):
            if on:
                if f[key] is None:
                    f[key] = now
            elif f[key] is not None:
                if now - f[key] >= lim:
                    ev.append({"kind": "stare" if key == "stare" else "parked", "who": "shipP", "t0": round(f[key], 3), "s": round(now - f[key], 2)})
                f[key] = None
    if not ev:
        return
    try:
        os.makedirs(RECORD_DIR, exist_ok=True)
        with open(os.path.join(RECORD_DIR, time.strftime("failures_%Y%m%d.jsonl")), "a") as fh:
            for e in ev:
                e.update({"v": 1, "t": round(now, 3), "wall": round(time.time(), 2)})
                fh.write(json.dumps(e) + "\n")
                print(f"ringhost: FAILURE LOG {e['kind']} {e.get('who', '')} {e.get('what', '')}"
                      f"{' %.1f s' % e['s'] if 's' in e else ''}", file=sys.stderr)
    except Exception as e_:
        if not st.get("fail_err"):
            st["fail_err"] = True
            print(f"ringhost: FAILURE LOG write failed ({type(e_).__name__}: {e_})", file=sys.stderr)

FRAMES_ON = False
FRAMES_DIR = os.path.expanduser("~/.local/share/shader-backdrop/ring_newman/frames")
FRAMES_FLUSH_S = 1.0
FRAMES_MIN_FREE_GB = 30.0

def _g5(x):
    return float(f"{x:.5g}")

def _pad_rec(xb):
    if not xb:
        return None, []
    ls = list(xb.get("ls") or (0.0, 0.0))[:2]
    rs = list(xb.get("rs") or (0.0, 0.0))[:2]
    p = [_g5(float(v)) for v in (ls[0], ls[1], rs[0], rs[1], xb.get("rt", 0.0) or 0.0, xb.get("lt", 0.0) or 0.0, xb.get("side", 0.0) or 0.0)]
    bt = sorted(k for k, v in (xb.get("btn") or {}).items() if v)
    return p, bt

def frames_record(st, core, px, dt, pr):
    """FRAMES: one line per stepped frame (see the block above); never raises"""
    if not FRAMES_ON or not hasattr(core, "frame_rec"):
        return
    try:
        nowm = time.monotonic()
        if nowm - st.get("fr_disk_t", -1e9) > 60.0:
            st["fr_disk_t"] = nowm
            import shutil
            free = shutil.disk_usage(os.path.expanduser("~")).free / 1e9
            ok = free >= FRAMES_MIN_FREE_GB
            if ok != st.get("fr_disk_ok", True) or "fr_disk_ok" not in st:
                print(f"ringhost: FRAMES {'recording to ' + FRAMES_DIR if ok else 'STOPPED'} ({free:.0f} GB free on /home, floor {FRAMES_MIN_FREE_GB:.0f})", file=sys.stderr)
            st["fr_disk_ok"] = ok
        if not st.get("fr_disk_ok", True):
            return
        fr = core.frame_rec()
        if not fr:
            return
        cock = str(fr.get("cam", "")).upper() == "COCKPIT"
        bodies = fr.get("b") or ()
        rec = {"t": round(pilot_clock(st), 3), "wall": round(time.time(), 3), "dt": _g5(float(dt)), "dtc": _g5(min(max(float(dt), 0.0), CORE_DT_MAX)),
               "spd": _g5(float(st.get("ring_rs", st.get("cmd_speed", 1.0)) or 0.0)), "cam": fr.get("cam"), "mode": fr.get("mode"), "ph": fr.get("phase"),
               "b": [[b[0]] + [_g5(v) for v in b[1:]] for b in bodies]}
        by_ab = st.get("fr_by_ab") or {}
        ships = {}
        for sn, e in (fr.get("s") or {}).items():
            if sn == "shipP":
                xb = px.inputs.get("xb") if cock else px.inputs.get("xb_auto")
                by = ("intent" if st.get("intent_live") else "human") if cock else (st.get("fr_by_p") or "coast")
            else:
                xb = px.inputs.get("xb_" + sn)
                by = by_ab.get(sn, "coast") if xb else "coast"
            if not xb and by != "human":
                by = "coast"
            p, bt = _pad_rec(xb)
            r = {k: [_g5(v) for v in e[k]] for k in ("x", "v", "fw", "up", "om") if e.get(k) is not None}
            r.update(by=by, p=p, bt=bt, las=bool(e.get("las")), bo=bool(e.get("boost")))
            if sn == "shipP" and st.get("intent_live"):
                it_ = st.get("intent_it") or {}
                r["it"] = [it_.get("mv") or "", it_.get("tgt") or "", it_.get("a") if it_.get("a") is not None else 0.0]
                r["k"] = it_.get("k")
            if e.get("job"):
                r["job"] = list(e["job"])
            if e.get("beam") is not None:
                r["beam"] = [_g5(v) for v in e["beam"]]
                r["hit"] = e.get("hit")
            ships[sn] = r
        rec["s"] = ships
        ev = [ln[:200] for ln in ((pr or {}).get("lines") or ()) if any(k in ln for k in ("WRECK", "NUKE", "SHATTER", "COLLISION", "SWALLOWED", "broken up"))]
        masses = {b[0]: b[7] for b in bodies if not str(b[0]).startswith(("ship", "nuke")) and b[0] != "star"}
        prev = st.get("fr_mass") or {}
        dm = {k: _g5(prev[k] - m) for k, m in masses.items() if k in prev and prev[k] - m > 1e-12}
        st["fr_mass"] = masses
        if ev or dm:
            rec["ev"] = ev
            rec["dm"] = dm
        buf = st.setdefault("fr_buf", [])
        buf.append(json.dumps(rec, separators=(",", ":")))
        if nowm - st.get("fr_flush_t", 0.0) >= FRAMES_FLUSH_S:
            st["fr_flush_t"] = nowm
            os.makedirs(FRAMES_DIR, exist_ok=True)
            data = "\n".join(buf) + "\n"
            st["fr_buf"] = []
            with open(os.path.join(FRAMES_DIR, time.strftime("frames_%Y%m%d.jsonl")), "a") as fh:
                fh.write(data)
            st["fr_bytes"] = st.get("fr_bytes", 0) + len(data)
            st["fr_n"] = st.get("fr_n", 0) + data.count("\n")
            if nowm - st.get("fr_log_t", nowm) > 300.0 or "fr_log_t" not in st:
                if "fr_log_t" in st:
                    print(f"ringhost: FRAMES {st['fr_n']} frames, {st['fr_bytes'] / max(st['fr_n'], 1):.0f} bytes / frame", file=sys.stderr)
                st["fr_log_t"] = nowm
    except Exception as e:
        st["fr_buf"] = []
        if not st.get("fr_err"):
            st["fr_err"] = True
            print(f"ringhost: FRAMES recorder failed ({type(e).__name__}: {e}) -- not recording", file=sys.stderr)

def call_mark(st, kind, was, c):
    """CALL-P: ship P taken onto / back from a team job as a FAILURE LOG row (kind "call", ev on | off, "t" = the pilot
    clock): the stretches the team flew ship P are NOT dance flights -- they can be told apart in the teacher's data"""
    try:
        print(f"ringhost: CALL-P ship P {'ON the team job ' + str(kind) + ' (' + str((c or {}).get('why', '')) + ')' if kind else 'back to dancing after ' + str(was)}",
              file=sys.stderr)
    except Exception:
        pass
    if not (FAILURE_LOG and RECORD_DIR):
        return
    try:
        os.makedirs(RECORD_DIR, exist_ok=True)
        row = {"kind": "call", "who": "shipP", "v": 1, "wall": round(time.time(), 2), "t": round(pilot_clock(st), 3),
               "ev": "on" if kind else "off", "job": kind or was}
        if c:
            row.update({k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items() if k in ("target", "why", "role")})
        if not kind and st.get("p_job_t") is not None:
            row["s"] = round(pilot_clock(st) - st["p_job_t"], 3)
        with open(os.path.join(RECORD_DIR, time.strftime("failures_%Y%m%d.jsonl")), "a") as fh:
            fh.write(json.dumps(row) + "\n")
    except Exception as e_:
        if not st.get("call_mark_err"):
            st["call_mark_err"] = True
            print(f"ringhost: CALL-P failure-log row failed ({type(e_).__name__}: {e_})", file=sys.stderr)

def reflex_mark(st, e):
    """SHIPP-FIX 4: the safety reflex's take-over / let-go as FAILURE LOG rows (kind "reflex", "ev" on | off, "t" = the
    pilot clock): the stretches the reflex flew can be told apart in the teacher's recordings"""
    if not (FAILURE_LOG and RECORD_DIR):
        return
    try:
        os.makedirs(RECORD_DIR, exist_ok=True)
        row = {"kind": "reflex", "who": "shipP", "v": 1, "wall": round(time.time(), 2)}
        row.update({("reflex" if k == "kind" else k): (round(v, 3) if isinstance(v, float) else v) for k, v in e.items()})
        with open(os.path.join(RECORD_DIR, time.strftime("failures_%Y%m%d.jsonl")), "a") as fh:
            fh.write(json.dumps(row) + "\n")
    except Exception as e_:
        if not st.get("reflex_err"):
            st["reflex_err"] = True
            print(f"ringhost: REFLEX mark write failed ({type(e_).__name__}: {e_})", file=sys.stderr)

def clock_speed(st, song):
    """the commanded world speed: song tempo / 120 x ship P's warp."""
    warp = min(max(float(st.get("warp", 1.0)), WARP_MIN), WARP_MAX)
    return _song_bpm(st, song) / BPM_REF * warp
STOP_BELOW = 0.02
SIZE_FILE = os.path.join(HERE, "ring_size.txt")

GRAIN_SIDE = 2048
R_IN, R_OUT = 1.0, 2.4
RING_FILL0 = 0.5
RS_SU_DEFAULT = 0.385
MAP_N = 1024
MAP_HALF = 4.0
MAP_ZMAX = 0.5

def grains(n):
    """ctrl_ringbox.mp/sim.py _grains_init + the free-slot scatter of _reset, verbatim (same RNG, same order)."""
    rng = np.random.default_rng(1)
    r = np.sqrt(rng.uniform(R_IN ** 2, R_OUT ** 2, n))
    th = rng.uniform(0.0, 2.0 * math.pi, n)
    z = rng.normal(0.0, 0.004, n)
    v = np.sqrt(1.0 / r) * (1.0 + rng.normal(0.0, 0.001, n))
    P = np.zeros((n, 4), dtype="f4")
    V = np.zeros((n, 4), dtype="f4")
    P[:, 0], P[:, 1], P[:, 2], P[:, 3] = r * np.cos(th), r * np.sin(th), z, 1.0
    V[:, 0], V[:, 1] = -v * np.sin(th), v * np.cos(th)
    V[:, 2] = rng.normal(0.0, 0.002, n)
    P[np.random.default_rng(7).random(P.shape[0], dtype=np.float32) >= RING_FILL0, 3] = 0.0
    return P.tobytes(), V.tobytes()

class _Api:
    """What ringbox-core sees as the renderer's compute api."""

    def __init__(self, api):
        self._api = api
        self.ctx = api.ctx
        self.state = {}
        self.inputs = {"boop": 0, "boop_xy": (0.0, 0.0), "reset": 0}
        try:
            import json as _json
            self.inputs["canvas"] = tuple(float(c) for c in _json.load(open(os.path.join(HERE, "manifest.json")))["canvas"][:2])
        except Exception:
            self.inputs["canvas"] = (1080.0, 2410.0)
        self.uniforms = {}
        self.exposed = {}
        cp = os.path.join(RB_DIR, "compute_common.glsl")
        self._common = open(cp).read() if os.path.isfile(cp) else ""

    def kernel(self, file, variant=None, defines=None):
        a = self._api
        keep = a.dir, a._common
        a.dir, a._common = RB_DIR, self._common
        try:
            return a.kernel(file, variant, defines)
        finally:
            a.dir, a._common = keep

    def texture2d(self, *a, **k):
        return self._api.texture2d(*a, **k)

    def texture3d(self, *a, **k):
        return self._api.texture3d(*a, **k)

    def run(self, *a, **k):
        return self._api.run(*a, **k)

    def set(self, *a, **k):
        return self._api.set(*a, **k)

    def buffer(self, letter):
        return self._api.buffer(letter)

    def expose(self, uniform, tex):
        self.exposed[uniform] = tex

    def render_uniform(self, name, value):
        self.uniforms[name] = value

def _core_module():
    """ringbox_rs from LIB, kept for the life of the process under a private name (an extension module can be
    initialised once; a shader reload must get the same one back). Another ringbox_rs already imported (the live
    ringbox's) stays where it is."""
    key = "ringbox_rs__ring_newman"
    if key in sys.modules:
        return sys.modules[key]
    import importlib.util
    path = os.path.join(LIB, "ringbox_rs.so")
    if not os.path.isfile(path):
        path = os.path.join(LIB_FALLBACK, "ringbox_rs.so")
    keep = sys.modules.pop("ringbox_rs", None)
    try:
        spec = importlib.util.spec_from_file_location("ringbox_rs", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop("ringbox_rs", None)
        if keep is not None:
            sys.modules["ringbox_rs"] = keep
    sys.modules[key] = mod
    return mod

def ring_speed(orrery):
    """the coupling law: orrery speed -> ring speed (see SPEED COUPLING above)."""
    if orrery <= 1.0:
        return max(orrery, 0.0)
    return 1.0 + (min(orrery, ORRERY_MAX) - 1.0) * (RING_MAX - 1.0) / (ORRERY_MAX - 1.0)

def _orrery_speed(api, st, dt):
    """world seconds per wall second, from the orrery's own clock in the state buffer (row 0, texels 2 / 10 / 11 --
    the same texels the pilot and the director read), so it holds in every mode: pilot, director, sticks. The buffer is
    one frame late: its advance since the last read belongs to the LAST step's dt. A clock jump (cycle wrap, a cut)
    gives a wild value for one frame: the last good speed stays."""
    last_dt, st["orr_dt"] = st.get("orr_dt"), dt
    try:
        a = api.read_buffer_rows("B", 1)
        clk, w10, w11 = a[0, 2], a[0, 10], a[0, 11]
        try:
            st["tm_app"] = [tuple(float(x) for x in a[0, 16 + j]) for j in (0, 1)]
            st["tm_app_frames"] = st.get("tm_app_frames", 0) + 1
            st["tm_app_miss"] = st.get("tm_app_miss", 0) + sum(1 for q in st["tm_app"] if q[3] < 0.5)
            st["tm_app_held"] = st.get("tm_app_held", 0) + sum(1 for q in st["tm_app"] if 0.5 < q[3] < 0.9)
            for q in st["tm_app"]:
                if q[3] < 0.5 and q[0] > 0.5:
                    why = st.setdefault("tm_app_why", {})
                    k_ = int(round(q[0]))
                    c_, e_, r_ = why.get(k_, (0, 0.0, 0.0))
                    why[k_] = (c_ + 1, e_ + q[1], r_ + q[2])
        except Exception:
            st["tm_app"] = None
        t = (float(clk[0]) * 60.0 + float(clk[1]) + float(w10[0]) * 3600.0 + float(w10[1]) * 60.0 + float(w10[2])
             + float(w10[3]) * 1e-3 + float(w11[0]) * 1e-6)
    except Exception:
        return st.get("orr_speed", 1.0)
    prev, st["orr_t"] = st.get("orr_t"), t
    if prev is None or not last_dt or last_dt < 1e-4:
        return st.get("orr_speed", 1.0)
    v = (t - prev) / last_dt
    if -0.5 <= v <= ORRERY_MAX * 1.5:
        if abs(v - 1.0) < 0.03:
            v = 1.0
        st["orr_speed"] = max(v, 0.0)
    return st.get("orr_speed", 1.0)

def _size(st):
    now = time.monotonic()
    if now - st.get("size_t", -1e9) > 1.0:
        st["size_t"] = now
        try:
            v = float(open(SIZE_FILE).read().split()[0])
            st["rs_su"] = min(max(v, 0.05), 5.0)
        except Exception:
            st.setdefault("rs_su", RS_SU_DEFAULT)
    return st["rs_su"]

MAP_MENU = True
MENU_GAP = 0.0
MENU_CUE = "/dev/shm/ring_newman_menu"
_MENU_UNIFORMS = (["u_hud", "u_hpad", "u_hring", "u_hrn0", "u_hrn1", "u_hrd0a", "u_hrd0b", "u_hrd1a", "u_hrd1b", "u_hmenu", "u_hchip",
                   "u_hmid", "u_hgp0", "u_hgp1", "u_hgp2", "u_hgq0", "u_hgq1", "u_hgq2",
                   "u_ro", "u_fw", "u_star", "u_m0", "u_m1", "u_m2", "u_m3", "u_sp0", "u_sp1", "u_sp2", "u_shv0", "u_shv1", "u_shv2"] + [f"u_ht{k}" for k in range(27)])

def _beat(st, core, song):
    """per frame: where in the beat we are -> the nuke gate (core.set_beat); the laser pulse is gone (always 1.0)"""
    if not hasattr(core, "set_beat"):
        return
    gate, pulse, ahead = True, 1.0, []
    path, pos = (song[0], float(song[1])) if (BEAT_WEAPONS and song) else (None, 0.0)
    if path:
        if st.get("beat_path") != path:
            st["beat_path"], st["beat_t"] = path, None
            try:
                with np.load(path, allow_pickle=False) as z:
                    b = np.asarray(z["beats"], float) if "beats" in z.files else None
                st["beat_t"] = b if b is not None and len(b) > 4 else None
            except Exception:
                st["beat_t"] = None
            print(f"ringhost: BEAT weapons {'on -- %d beats' % len(st['beat_t']) if st['beat_t'] is not None else 'off (no beat grid for this song)'}",
                  file=sys.stderr)
        b = st.get("beat_t")
        if b is not None and b[0] <= pos < b[-1]:
            i = int(np.searchsorted(b, pos, side="right")) - 1
            L = max(float(b[i + 1] - b[i]), 1e-3)
            ph = (pos - float(b[i])) / L
            gate = min(ph, 1.0 - ph) * L <= BEAT_NUKE_WIN_S
            st["beat_off_s"] = (ph if ph < 0.5 else ph - 1.0) * L
            ahead = [float(x - pos) for x in b[i + 1:i + 9]]
    if not ahead:
        st["beat_off_s"] = None
    if time.monotonic() - st.get("beat_log_t", -1e9) > 20.0:
        st["beat_log_t"] = time.monotonic()
        print(f"ringhost: BEAT state song {os.path.basename(path)[:30] if path else None} pos {pos:.1f} pulse {pulse:.1f} gate {gate} "
              f"beats ahead {len(ahead)} off {st.get('beat_off_s')}", file=sys.stderr)
    try:
        core.set_beat(pulse, gate, ahead, BEAT_NUKE_WIN_S)
    except TypeError:
        core.set_beat(pulse, gate)

def _canvas(st):
    """the picture's real size (manifest.json). The core believes 2410 x 2410 (its default, no "canvas" input here): its
    own HUD layout is therefore off this canvas, and OUR boxes must not be measured with core.state("canvas")."""
    if st.get("canvas_px") is None:
        try:
            import json
            st["canvas_px"] = tuple(float(c) for c in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "manifest.json")))["canvas"][:2])
        except Exception:
            st["canvas_px"] = (1080.0, 2410.0)
    return st["canvas_px"]

def _menu_rect(st, n):
    """THE MENU's list, standing on the minimap box: (x0, top, row height, width) in canvas px, y up. 16 characters of
    6 units + 2 = 98 units across the minimap's width, a row = 9 units."""
    side = MINIMAP_BOX * _canvas(st)[0]
    rh = side * 9.0 / 98.0
    return MINIMAP_PAD[0], MINIMAP_PAD[1] + side + MENU_GAP + n * rh, rh, side

def _menu_xy(st, xy):
    """a tap in OUR layout (_menu_rect) -> the same row as a point inside the core's own list (its layout is another one);
    outside our list = a point outside everything (the core closes the menu); None = the core's rows are not out yet"""
    hm = st.get("menu_core") or (0.0, 0.0, 0.0, 0.0)
    n = int(hm[3])
    if n <= 0 or hm[2] <= 0.0:
        return None
    x0, top, rh, w = _menu_rect(st, n)
    if x0 <= xy[0] <= x0 + w and top - n * rh <= xy[1] <= top:
        i = min(int((top - xy[1]) / rh), n - 1)
        return (hm[0] + hm[2], hm[1] - (i + 0.5) * hm[2])
    return (-1e6, -1e6)

def _pack(txt, floats):
    """text -> floats of 4 characters each (6 bits per character, code - 32; ASCII 32..95 = the 5x7 font)"""
    t = txt.upper()[:4 * floats].ljust(4 * floats)
    out = []
    for f in range(floats):
        v = 0
        for c in range(4):
            o = ord(t[4 * f + c])
            v |= ((o - 32) if 32 <= o <= 95 else 0) << (6 * c)
        out.append(float(v))
    return out

def _readouts(api, st, u, core=None):
    """THE MINIMAP's readouts (image.glsl mmEdgeText; the user's mock-up of 2026-11-25): composed here from the core's three
    HUD lines (u_ht0..14, one character code per float; core _hud_text): top = the moons' sizes; RING %; bottom = the mode /
    formation + its phase + the job (the clock factor "1.08696X" the core appends to the mode is dropped: not a move)."""
    cs = []
    for k in range(15):
        cs += [int(x) for x in (u.get(f"u_ht{k}") or (32.0,) * 4)[:4]]
    L = ["".join(chr(c) if 32 <= c <= 95 else " " for c in cs[20 * i:20 * i + 20]).rstrip() for i in range(3)]
    mode = re.sub(r"\s+[0-9.]+X?$", "", L[0])
    if core is not None and hasattr(core, "hud_mode_text"):
        try:
            mode = core.hud_mode_text() or mode
        except Exception:
            pass
    m = re.match(r"(RING\s+\d+%)\s*(.*)$", L[1])
    ring, job = (m.group(1), m.group(2)) if m else ("", L[1])
    now = time.monotonic()
    if core is not None and hasattr(core, "team_jobs") and now - st.get("ro_job_t", -1e9) > 0.25:
        st["ro_job_t"] = now
        try:
            jobs = core.team_jobs() or {}
            one = lambda j: f"{j.get('kind', '?')} {j.get('target', '')}".strip().upper() if j else "DANCE"
            a_, b_ = one(jobs.get("ship0")), one(jobs.get("ship1"))
            st["ro_job"] = a_ if a_ == b_ else f"A:{a_} B:{b_}"
        except Exception:
            st["ro_job"] = None
    if st.get("ro_job"):
        job = st["ro_job"]
    elif job.startswith("AI RULES"):
        job = ""
    key = (L[2], ring, mode, job)
    if st.get("ro_key") != key:
        st["ro_key"] = key
        top = re.sub(r"\s+", " ", L[2]).strip()
        bot = (mode + ("  " + job if job else "")).strip()[:32]
        a, b, c = _pack(top, 8), _pack(ring, 4), _pack(bot, 8)
        st["ro_u"] = {"u_rnTa0": tuple(a[:4]), "u_rnTa1": tuple(a[4:]), "u_rnTb": tuple(b), "u_rnTc0": tuple(c[:4]),
                      "u_rnTc1": tuple(c[4:]), "u_rnTn": (float(min(len(top), 32)), float(min(len(ring), 16)), float(len(bot)), 0.0)}
    for k, v in st["ro_u"].items():
        api.render_uniform(k, v)

def _menu_uniforms(api, st, u):
    """the core's menu state -> image.glsl rnMenu (rows only; the old TOP / SIDE maps + text strip are FREE's alone now)"""
    chip = u.get("u_hchip") or (0.0, 0.0, 0.0, 0.0)
    hm = tuple(float(x) for x in (u.get("u_hmenu") or (0.0, 0.0, 0.0, 0.0)))
    st["menu_free"] = float(chip[0]) > 0.5
    st["menu_core"] = hm if float(chip[3]) > 0.5 else (0.0, 0.0, 0.0, 0.0)
    n = int(st["menu_core"][3])
    if n > 0 and not st["menu_free"]:
        x0, top, rh, _w = _menu_rect(st, n)
        api.render_uniform("u_rnMenu", (x0, top, rh, float(n)))
    else:
        api.render_uniform("u_rnMenu", (0.0, 0.0, 0.0, 0.0))
    api.render_uniform("u_rnPtr", st.get("menu_ptr") or (0.0, 0.0, 0.0, 0.0))

FREE_GRAB = True

def _free_frame(g):
    """a goal orbit's frame (P to the periapsis, Q, the normal) -- ringbox-core p04_frame"""
    i, O, om = math.radians(float(g[2])), math.radians(float(g[3])), math.radians(float(g[4]))
    n = (math.sin(i) * math.sin(O), -math.sin(i) * math.cos(O), math.cos(i))
    l = (math.cos(O), math.sin(O), 0.0)
    cr = lambda a, b: (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
    nl = cr(n, l)
    P = tuple(l[k] * math.cos(om) + nl[k] * math.sin(om) for k in range(3))
    return P, cr(n, P), n

def _free_grab(api, st, core, cv):
    """-> True while the mouse is FREE GRAB's (a gesture runs, or this press landed on the big map / its chips)"""
    if not FREE_GRAB or not hasattr(core, "free_view"):
        return False
    fg = st.get("freegrab")
    if fg is None:
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("ringnewman_freegrab", os.path.join(RB_DIR, "freegrab.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            class _Sim:
                MODE_FREE, HUD_EXTENT = "free", 3.3
                FREE_CHIPS = ("A", "B", "C", "AB", "ROUND", "RES", "MENU")
                _form_frame = staticmethod(_free_frame)

            class _Grab(mod.FreeGrab):
                cv = None

                def menu_pre(self, *a, **k):
                    return False

                def view(self, api, canvas):
                    return super().view(api, self.cv or canvas)

            st["freegrab_mod"] = mod
            fg = st["freegrab"] = _Grab(_Sim, lambda: st.get("freegrab_core"))
            print("ringhost: FREE GRAB on -- the mouse edits FREE's goal orbits on the big map", file=sys.stderr)
        except Exception as e:
            st["freegrab"] = False
            print(f"ringhost: FREE GRAB off ({type(e).__name__}: {e})", file=sys.stderr)
            return False
    if not fg:
        return False
    st["freegrab_core"] = core
    fg.cv = cv
    inp = getattr(api, "inputs", None)
    try:
        ptr_ = tuple((inp or {}).get("ptr") or ()) + (0.0,) * 6
        btn_ = int(ptr_[2]) if ptr_[5] > 0.5 else 0
        cue_ = None
        if os.path.exists("/dev/shm/ring_newman_grab"):
            cue_ = [float(x) for x in open("/dev/shm/ring_newman_grab").read().split()[:2]]
            os.remove("/dev/shm/ring_newman_grab")
        if (btn_ and not fg.btn_was) or cue_ is not None:
            xy_ = tuple(cue_) if cue_ else (float(ptr_[0]), float(ptr_[1]))
            v_ = fg.view(api, cv) or {}
            r_ = v_.get("rect")
            print(f"ringhost: FREE GRAB press at {xy_} btn {btn_} over_backdrop {ptr_[4]} valid {ptr_[5]} canvas {inp.get('canvas')} | "
                  f"mode {v_.get('mode')} free_map {v_.get('free_map')} sel {v_.get('free_sel')} goals {bool(v_.get('free_goals'))} "
                  f"rect {tuple(round(float(x), 1) for x in r_) if r_ is not None else None} "
                  f"in_block {st['freegrab_mod'].in_block(r_, xy_) if r_ is not None else None} menu_open {core.hud_menu_open()}", file=sys.stderr)
    except Exception as e:
        print(f"ringhost: FREE GRAB debug {type(e).__name__}: {e}", file=sys.stderr)
    n0 = len(fg.log)
    try:
        fg.pre(api)
    except Exception as e:
        fg.g = None
        print(f"ringhost: FREE GRAB {type(e).__name__}: {e}", file=sys.stderr)
        return False
    for ev in fg.log[n0:]:
        if ev[0] in ("chip", "select", "snap"):
            print(f"ringhost: FREE GRAB {ev[0]} {ev[1] if len(ev) > 1 else ''}", file=sys.stderr)
        elif ev[0] in ("tilt", "size"):
            a = st.setdefault("freegrab_sum", {"tilt": [0.0, 0.0], "size": [0.0, 0.0], "t": 0.0})
            a[ev[0]][0] += float(ev[1]); a[ev[0]][1] += float(ev[2])
            if time.monotonic() - a["t"] > 1.0:
                a["t"] = time.monotonic()
                print(f"ringhost: FREE GRAB drag so far -- tilt {a['tilt'][0]:+.1f} deg, node {a['tilt'][1]:+.1f} deg, "
                      f"size {a['size'][0]:+.3f}, stretch {a['size'][1]:+.3f}", file=sys.stderr)
    del fg.log[:-50]
    return fg.g is not None

def _map_menu(api, st, core):
    """before core.step: the pointer -> the core's menu"""
    if not MAP_MENU or not hasattr(core, "hud_menu_open"):
        return
    core.hud_force(True)
    if os.path.exists(MENU_CUE):
        try:
            txt = open(MENU_CUE).read().split()
            os.remove(MENU_CUE)
            if txt and txt[0] == "toggle":
                core.hud_menu_toggle()
            elif len(txt) >= 2 and core.hud_menu_open():
                cvq = tuple(float(c) for c in core.state("canvas"))[:2]
                core.hud_menu_lists([])
                cxy = (float(txt[0]), float(txt[1]))
                if not st.get("menu_free"):
                    cxy = _menu_xy(st, cxy) or (-1e6, -1e6)
                print(f"ringhost: MAP MENU cue tap -> {core.hud_menu_tap(cvq, cxy)}", file=sys.stderr)
            st["menu_cv"] = None
        except Exception as e:
            print(f"ringhost: MAP MENU cue failed ({type(e).__name__}: {e})", file=sys.stderr)
    if st.get("menu_cv") is None:
        try:
            st["menu_cv"] = tuple(float(c) for c in core.state("canvas"))[:2]
            print(f"ringhost: MAP MENU canvas {st['menu_cv']} open {core.hud_menu_open()}", file=sys.stderr)
        except Exception:
            st["menu_cv"] = ()
    inp = getattr(api, "inputs", None) or {}
    ptr = tuple(inp.get("ptr") or ()) + (0.0,) * 6
    st["menu_ptr"] = (float(ptr[0]), float(ptr[1]), 1.0 if (ptr[4] > 0.5 and ptr[5] > 0.5) else 0.0, 0.0)
    btn = int(ptr[2]) if ptr[5] > 0.5 else 0
    press = bool(btn) and not st.get("menu_btn")
    st["menu_btn"] = bool(btn)
    if not core.hud_menu_open():
        try:
            if _free_grab(api, st, core, tuple(float(c) for c in core.state("canvas"))[:2]):
                return
        except Exception as e:
            print(f"ringhost: FREE GRAB failed ({type(e).__name__}: {e})", file=sys.stderr)
    if not press or ptr[4] < 0.5:
        return
    try:
        cv = tuple(float(c) for c in core.state("canvas"))[:2]
    except Exception:
        return
    xy = (float(ptr[0]), float(ptr[1]))
    free = bool(st.get("menu_free"))
    if core.hud_menu_open():
        if not free:
            xy = _menu_xy(st, xy)
            if xy is None:
                return
        core.hud_menu_lists([])
        taken, act = core.hud_menu_tap(cv, xy)
        print(f"ringhost: MAP MENU tap -> {tuple(act) if act else None}", file=sys.stderr)
        return
    side = MINIMAP_BOX * _canvas(st)[0]
    if st.get("mm_on", MINIMAP) and MINIMAP_PAD[0] <= xy[0] <= MINIMAP_PAD[0] + side and MINIMAP_PAD[1] <= xy[1] <= MINIMAP_PAD[1] + side:
        core.hud_menu_toggle()
        print("ringhost: MAP MENU open (click on the minimap)", file=sys.stderr)

def _minimap(api, st, u, star):
    """THE MINIMAP's uniforms (image.glsl miniMap): the core's ringbox-frame values, relative to the hole, turned to the
    orrery's axes (tw, NOT scaled: the model is in ringbox units; u_mmView.w scales orrery points into it)."""
    pp = (getattr(api, "inputs", None) or {}).get("pad_press") or {}
    if pp.get("HUD"):
        st["mm_on"] = not st.get("mm_on", MINIMAP)
        print(f"ringhost: MINIMAP {'on' if st['mm_on'] else 'off'}", file=sys.stderr)
    on = st.get("mm_on", MINIMAP)
    api.render_uniform("u_mmBox", (1.0 if on else 0.0, MINIMAP_BOX, MINIMAP_PAD[0], MINIMAP_PAD[1]))
    tw = lambda v: (float(v[0]), float(v[2]), -float(v[1]))
    rel = lambda p: tw((p[0] - star[0], p[1] - star[1], p[2] - star[2]))
    live = bool(st.get("intent_live"))
    pi_, pf_ = intent_paths(st) if live else (None, None)
    for j_ in range(PATH_N):
        for nm_, pa_ in (("u_itP", pi_), ("u_frP", pf_)):
            xs_ = (pa_ or {}).get("xs") or []
            api.render_uniform(f"{nm_}{j_}", (rel(xs_[j_]) + (1.0,)) if j_ < len(xs_) else (0.0, 0.0, 0.0, 0.0))
    it_ = (st.get("intent_it") or {}) if live else {}
    mv_, tg_ = (it_.get("mv") or "").upper(), (it_.get("tgt") or "").upper()
    txt_ = (f"{mv_} {tg_}".strip() or "MY PATH")[:8]
    for j_, v_ in enumerate(_pack(txt_, 2)):
        api.render_uniform(f"u_itT{j_}", (v_, 0.0, 0.0, 0.0))
    api.render_uniform("u_itN", (float(len(txt_)), float(it_.get("k") or 0.0), float(it_.get("a") or 0.0), 1.0 if live else 0.0))
    if not on:
        return
    unit = lambda v: tuple(c / max(math.sqrt(sum(x * x for x in v)), 1e-12) for c in v)
    api.render_uniform("u_mmView", (MINIMAP_EXTENT, MINIMAP_UP, MINIMAP_TANH, _size(st) / RS_W))
    for j in range(4):
        m = u.get(f"u_m{j}") or (0.0, 0.0, 0.0, 0.0)
        api.render_uniform(f"u_mm{j}", rel(m) + (float(m[3]),) if float(m[3]) > 0.0 else (0.0, 0.0, 0.0, 0.0))
    api.render_uniform("u_mmId", tuple(float(x) for x in (u.get("u_hmid") or (0.0, 1.0, 2.0, 3.0))[:4]))
    for i in range(2):
        sp = u.get(f"u_sp{i}")
        api.render_uniform(f"u_mmS{i}", rel(sp) + (float(sp[3]),) if sp is not None else (0.0, 0.0, 0.0, 0.0))
    cock = bool(st.get("cock"))
    if cock and u.get("u_ro") is not None:
        pos, face, alive = u["u_ro"], u["u_fw"], 1.0
    else:
        sp, hv = u.get("u_sp2"), u.get("u_shv2")
        pos = sp if sp is not None else (0.0, 0.0, 0.0)
        alive = float(sp[3]) if sp is not None else 0.0
        face = hv if hv is not None and sum(float(x) ** 2 for x in hv[:3]) > 1e-12 else (1.0, 0.0, 0.0)
    api.render_uniform("u_mmP", rel(pos) + (alive,))
    api.render_uniform("u_mmPF", unit(tw(face)) + (1.0 if cock else 0.0,))
    hr = u.get("u_hring") or (0.8 * R_IN, 1.35 * R_OUT, 1.0, 3.3)
    api.render_uniform("u_mmRing", tuple(float(x) for x in hr[:4]))
    if u.get("u_hrn0") is None:
        api.render_uniform("u_mmRn0", (0.0, 1.0, 0.0, 1.0))
        api.render_uniform("u_mmRd0a", (1.0, 1.0, 1.0, 1.0))
        api.render_uniform("u_mmRd0b", (1.0, 1.0, 1.0, 1.0))
        api.render_uniform("u_mmRn1", (0.0, 0.0, 0.0, 0.0))
    else:
        for k in range(2):
            n = u.get(f"u_hrn{k}") or (0.0, 0.0, 1.0, 0.0)
            api.render_uniform(f"u_mmRn{k}", tw(n) + (float(n[3]),))
            for h in "ab":
                api.render_uniform(f"u_mmRd{k}{h}", tuple(float(x) for x in (u.get(f"u_hrd{k}{h}") or (0.0,) * 4)[:4]))
    for k in range(3):
        gp, gq = u.get(f"u_hgp{k}"), u.get(f"u_hgq{k}")
        if gp is None or gq is None:
            api.render_uniform(f"u_mmGq{k}", (0.0, 0.0, 0.0, 0.0))
            continue
        api.render_uniform(f"u_mmGp{k}", tw(gp) + (float(gp[3]),))
        api.render_uniform(f"u_mmGq{k}", tw(gq) + (float(gq[3]),))

def setup(api):
    st = api.state.setdefault("ringhost", {})
    for k in ("cnt", "mapf"):
        if st.get(k) is not None:
            st[k].release()
    st.clear()
    st["ok"] = False
    try:
        ringbox_rs = _core_module()
        keep = os.environ.get("RINGBOX_GW")
        os.environ["RINGBOX_GW"] = str(GRAIN_SIDE)
        try:
            core = ringbox_rs.Core()
        finally:
            if keep is None:
                os.environ.pop("RINGBOX_GW", None)
            else:
                os.environ["RINGBOX_GW"] = keep
        if hasattr(core, "set_hole_world"):
            core.set_hole_world(HOLE_WORLD)
            if hasattr(core, "set_player_rebuild"):
                core.set_player_rebuild(PLAYER_REBUILD_SU)
                if hasattr(core, "set_player_laser_reach"):
                    core.set_player_laser_reach(PLAYER_LASER_REACH)
                    print(f"ringhost: ship P's lasers reach {PLAYER_LASER_REACH} units (was 3.0)", file=sys.stderr)
                if hasattr(core, "set_player_aim_max"):
                    core.set_player_aim_max(math.radians(PLAYER_AIM_MAX_DEG))
                    print(f"ringhost: ship P's lasers can be nudged {PLAYER_AIM_MAX_DEG} deg off the nose (pad aim)", file=sys.stderr)
            if hasattr(core, "set_far_flip"):
                core.set_far_flip(FAR_FLIP)
                print(f"ringhost: FAR FLIP {core.far_flip()} (0 off, 1 when the brake-through is blocked / unsafe, 2 always)", file=sys.stderr)
            if hasattr(core, "set_team_pincer"):
                core.set_team_pincer(TEAM_PINCER)
                print(f"ringhost: PAD PINCER {'ON -- a trim pair fires together, steers the moon by the beam share, flies mirrored' if core.team_pincer() else 'off'}", file=sys.stderr)
            if hasattr(core, "set_brain"):
                core.set_brain(OLD_BRAIN)
                hi_, lo_ = core.set_trim(TRIM_HI, TRIM_LO)
                print(f"ringhost: OLD LEARNED BRAIN {'on' if OLD_BRAIN else 'OFF'}; TRIM BAND: a trim starts above {100 * hi_:.0f} % "
                      f"of the design mass, down to {100 * lo_:.0f} %", file=sys.stderr)
            if hasattr(core, "set_goal_fix"):
                core.set_goal_fix(GOAL_FIX)
                print(f"ringhost: MODE REWORK goal step {'ON' if GOAL_FIX else 'off'} (real lasers, velocity to be gained)", file=sys.stderr)
            if hasattr(core, "set_team_call_p"):
                core.set_team_call_p(TEAM_CALL_P, trim_x=CALL_TRIM_X, trim_x_off=CALL_TRIM_X_OFF, trim_t=CALL_TRIM_T,
                                     catch_margin=CALL_CATCH_MARGIN, push_t=CALL_PUSH_T, max_su=CALL_MAX_SU, cool_su=CALL_COOL_SU,
                                     wait_su=CALL_WAIT_SU, cam_deg=CALL_CAM_DEG)
                print(f"ringhost: CALL-P {'ON -- the team calls ship P in: trim above ' + str(CALL_TRIM_X) + ' x, a catch within ' + str(CALL_CATCH_MARGIN) + ' of the floor, a far flip over ' + str(CALL_PUSH_T) + ' su' if core.team_call_p() else 'off'}",
                      file=sys.stderr)
            print(f"ringhost: hole world {'ON (brake, no-go zone)' if core.hole_world() else 'off'}", file=sys.stderr)
        elif HOLE_WORLD:
            print("ringhost: this ringbox_rs has no set_hole_world -- star sling NOT braked, no no-go zone", file=sys.stderr)
        px = _Api(api)
        core.setup(px, grains)
        defs = {"MAP_N": MAP_N}
        st["k_clear"] = api.kernel("ringmap.comp", "MAPCLEAR", defs)
        st["k_bin"] = api.kernel("ringmap.comp", "MAPBIN", defs)
        st["k_resolve"] = api.kernel("ringmap.comp", "MAPRESOLVE", defs)
        cnt = api.ctx.texture((MAP_N, MAP_N), 1, dtype="u4")
        cnt.filter = (moderngl.NEAREST, moderngl.NEAREST)
        mapf = api.ctx.texture((MAP_N, MAP_N), 1, dtype="f2")
        mapf.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        mapf.repeat_x = mapf.repeat_y = False
        st.update(core=core, px=px, cnt=cnt, mapf=mapf, ok=True, coupled=hasattr(core, "set_speed"))
        st["ap"] = None
        if SHIP_PILOT and hasattr(ringbox_rs, "Autopilot"):
            try:
                root = os.path.dirname(os.path.dirname(HERE))
                keep_env = {k: os.environ.get(k) for k in ("RINGBOX_PILOT_DANCE", "RINGBOX_PILOT_DANCE_ONLY")}
                if DANCE_MODEL and os.path.isfile(DANCE_MODEL):
                    os.environ["RINGBOX_PILOT_DANCE"], os.environ["RINGBOX_PILOT_DANCE_ONLY"] = DANCE_MODEL, "1"
                st["ap"] = ringbox_rs.Autopilot(dict(
                    drums_dir=os.path.join(root, "director/scout/data/drums_v1/songs"),
                    derived_dir=os.path.expanduser(os.environ.get("PILOT_DERIVED_DIR", "~/.local/share/shader-backdrop/derived")),
                    labels_dir=(RECORD_DIR or None) if not DANCE_MODEL else None,
                    live_path=os.environ.get("PILOT_LIVE_BANDS", "/dev/shm/shader_bands") or None,
                    config_path=os.environ.get("SHADER_BACKDROP_CONFIG", os.path.join(root, "config.toml")),
                    threaded=True, replan_s=0.5, keep_labels=False, search_s=SEARCH_S, search_threads=SEARCH_THREADS))
                if SCREEN_RULE and hasattr(st["ap"], "set_screen_rule"):
                    st["ap"].set_screen_rule(True)
                if hasattr(st["ap"], "set_hole_view"):
                    st["ap"].set_hole_view(HOLE_SHADOW_R, RING_DWELL_W)
                if hasattr(st["ap"], "set_shadow_fill"):
                    st["ap"].set_shadow_fill(SHADOW_FILL_W)
                if hasattr(st["ap"], "set_frame_big"):
                    st["ap"].set_frame_big(*FRAME_BIG)
                if hasattr(st["ap"], "set_orrery_look"):
                    st["ap"].set_orrery_look(ORR_LOOK_VAL)
                if hasattr(st["ap"], "set_event_look"):
                    st["ap"].set_event_look(EVENT_LOOK, EVENT_ROUTINE, EVENT_PATH, EVENT_BIG, EVENT_HOT, EVENT_TAU_S)
                if hasattr(st["ap"], "set_rest_look"):
                    st["ap"].set_rest_look(*REST_LOOK)
                if hasattr(st["ap"], "set_outside_reward"):
                    st["ap"].set_outside_reward(OUTSIDE_FLYBY_W, ORR_BIG_BONUS)
                    if hasattr(st["ap"], "set_cands_cap"):
                        st["ap"].set_cands_cap(ORR_CANDS_CAP)
                        print(f"ringhost: DEEP SEARCH {SEARCH_S} s x {SEARCH_THREADS} threads per plan; line-up waypoints per hit: "
                              f"{'no cap' if not ORR_CANDS_CAP else ORR_CANDS_CAP}, tubes per hit up to {APPT_PER_HIT}", file=sys.stderr)
                    if hasattr(st["ap"], "set_wall"):
                        st["ap"].set_wall(WALL_R, WALL_SOFT, WALL_W)
                        print(f"ringhost: BOX WALL at {WALL_R} (+{WALL_SOFT}), weight {WALL_W}", file=sys.stderr)
                    if hasattr(st["ap"], "set_moves"):
                        st["ap"].set_moves(MOVES_ON, PROSPECT_W)
                        print(f"ringhost: WATCHING MOVES {'on' if MOVES_ON else 'off'} (vantage, follow, dodge, reposition), prospect weight {PROSPECT_W}", file=sys.stderr)
                    if hasattr(st["ap"], "set_empty_look"):
                        st["ap"].set_empty_look(EMPTY_LOOK_W, EMPTY_FREE_S)
                        print(f"ringhost: EMPTY VIEW cost {EMPTY_LOOK_W} x the share of a plan looking at nothing (first {EMPTY_FREE_S} s of a stretch free)", file=sys.stderr)
                    if hasattr(st["ap"], "set_dual"):
                        st["ap"].set_event_weights(EVENT_CLOSE_K, EVENT_RING_K)
                        st["ap"].set_switch_worth(SWITCH_FULL, SWITCH_FLOOR)
                        st["ap"].set_dual(DUAL_X)
                        print(f"ringhost: RANKING -- close pass x{EVENT_CLOSE_K}, ring x{EVENT_RING_K}; switch cost by the running plan's worth "
                              f"(full at {SWITCH_FULL}, floor {SWITCH_FLOOR}); two kinds at once x{DUAL_X}", file=sys.stderr)
                    if hasattr(st["ap"], "set_outside_keep"):
                        st["ap"].set_outside_keep(OUTSIDE_KEEP_K, OUTSIDE_KEEP_PAD, OUTSIDE_KEEP_W)
                        print(f"ringhost: OUTSIDE keep-out ON -- {OUTSIDE_KEEP_K} x radius + {OUTSIDE_KEEP_PAD}, weight {OUTSIDE_KEEP_W}", file=sys.stderr)
                    st["ap"].set_stage_free(STAGE_FREE)
                if hasattr(st["ap"], "set_ring_blocks"):
                    st["ap"].set_ring_blocks(RING_BLOCKS)
                    st["ap"].set_star_pairs(STAR_PAIRS)
                if hasattr(st["ap"], "set_camera"):
                    try:
                        st["ap"].set_camera(CAM_SHOT_W, CAM_SHOT_FULL_S, CAM_HOLE_VAL, CAM_ORBIT_W, CAM_ORBIT_RMAX, CAM_ORBIT_FULL, CAM_BEHIND_W, 1.0, CAM_CUT_W)
                        print(f"ringhost: CAMERA a cut that is not on a drum hit costs {CAM_CUT_W}; the director {'ON' if DIRECTOR else 'off'}", file=sys.stderr)
                        print(f"ringhost: CAMERA a body behind the hole is an event worth up to {CAM_BEHIND_W}", file=sys.stderr)
                    except TypeError:
                        st["ap"].set_camera(CAM_SHOT_W, CAM_SHOT_FULL_S, CAM_HOLE_VAL, CAM_ORBIT_W, CAM_ORBIT_RMAX, CAM_ORBIT_FULL)
                    print(f"ringhost: CAMERA shots {CAM_SHOT_W} for a subject held {CAM_SHOT_FULL_S} s, the hole worth {CAM_HOLE_VAL}, "
                          f"orbiting it {CAM_ORBIT_W} per {CAM_ORBIT_FULL} rad inside {CAM_ORBIT_RMAX}; a hit with the workers in frame x {DUAL_X}", file=sys.stderr)
                if hasattr(st["ap"], "set_no_go"):
                    st["ap"].set_no_go(NOGO_R, NOGO_W)
                if hasattr(st["ap"], "set_reflex"):
                    st["ap"].set_clear_on_wreck(SHIPP_CLEAR_ON_WRECK)
                    st["ap"].set_anchor(SHIPP_ANCHOR_TOL, SHIPP_ANCHOR_MODE)
                    st["ap"].set_reflex(SHIPP_REFLEX, WALL_R, REFLEX_OUT_VR, WALL_SOFT, REFLEX_BACK_VR, REFLEX_LOW_R, REFLEX_LOW_OK,
                                        REFLEX_LOOK_SU, REFLEX_TRUST_GAP, REFLEX_MAX_S, NOGO_R)
                    print(f"ringhost: SHIPP-FIX clear-on-wreck {SHIPP_CLEAR_ON_WRECK}, real-ship start beyond {SHIPP_ANCHOR_TOL} ({SHIPP_ANCHOR_MODE}), "
                          f"sim clock {SHIPP_SIM_CLOCK}, reflex {SHIPP_REFLEX} (out > {WALL_R}, coast low < {REFLEX_LOW_R})", file=sys.stderr)
                else:
                    print("ringhost: SHIPP-FIX unavailable in this ringbox_rs (no set_reflex) -- the pilot as before", file=sys.stderr)
                st["team"], st["ap_ab"] = None, []
                if TEAM_BRAIN and hasattr(ringbox_rs, "TeamPilot") and hasattr(core, "set_team_pads"):
                    try:
                        st["team"] = ringbox_rs.TeamPilot(dict(horizon_s=TEAM_HORIZON_S,
                                                               labels_dir=(os.path.join(RECORD_DIR, "team") if RECORD_DIR else None)))
                        for _j in (0, 1):
                            st["ap_ab"].append(ringbox_rs.Autopilot(dict(
                                drums_dir=os.path.join(root, "director/scout/data/drums_v1/songs"),
                                derived_dir=os.path.expanduser(os.environ.get("PILOT_DERIVED_DIR", "~/.local/share/shader-backdrop/derived")),
                                labels_dir=(os.path.join(RECORD_DIR, f"idle_ship{_j}") if RECORD_DIR else None),
                                live_path=os.environ.get("PILOT_LIVE_BANDS", "/dev/shm/shader_bands") or None,
                                config_path=os.environ.get("SHADER_BACKDROP_CONFIG", os.path.join(root, "config.toml")),
                                threaded=True, replan_s=0.5, keep_labels=False)))
                        print("ringhost: TEAM BRAIN ready -- one planner for ships A + B, a dance brain each for when they are idle",
                              file=sys.stderr)
                    except Exception as e:
                        st["team"], st["ap_ab"] = None, []
                        print(f"ringhost: TEAM BRAIN unavailable ({type(e).__name__}: {e}) -- the rules fly ships A / B", file=sys.stderr)
                st["env_keep"], st["env_until"] = keep_env, time.monotonic() + 20.0
                print(f"ringhost: SHIP P pilot on, dance model {DANCE_MODEL if os.environ.get('RINGBOX_PILOT_DANCE') else '(none: optimizer)'}",
                      file=sys.stderr)
            except Exception as e:
                print(f"ringhost: ship P pilot unavailable ({type(e).__name__}: {e}) -- ship P coasts", file=sys.stderr)
        if not st["coupled"]:
            print("ringhost: this ringbox_rs has no set_speed -- the ring runs at 1x, NOT coupled to the orrery", file=sys.stderr)
        tex = core.textures()
        gp = tex["gpos"]
        live0 = gp.size[0] * gp.size[1] * RING_FILL0
        st["nref"] = live0 * (2.0 * MAP_HALF / MAP_N) ** 2 / (math.pi * (R_OUT ** 2 - R_IN ** 2))
        print(f"ringhost: RUST ringbox world in the hole shader ({ringbox_rs.__file__}); pool {gp.size[0]}x{gp.size[1]}, "
              f"{live0 / 1e6:.2f}M live grains, {st['nref']:.2f} grains per map texel", file=sys.stderr)
    except Exception as e:
        print(f"ringhost: NO RING -- {type(e).__name__}: {e}", file=sys.stderr)
    api.render_uniform("u_ring", (RS_SU_DEFAULT, MAP_HALF, 1.0, 0.0))

TILT_MODE_FILE = "/dev/shm/ring_tilt_mode"
TILT_PAD_FILE = os.path.join(os.path.dirname(os.path.dirname(HERE)), "pad.json")
TILT_WIDGET = "xb_tilt"
TILT_FRESH_S = 1.5
TILT_UNIT_DEG = 90.0

def tilt_module(st):
    """tilt_control/ring_tilt_ctl.py, re-executed when its own mtime changes (never a stale module after an edit)"""
    import importlib.util
    path = os.path.join(HERE, "tilt_control", "ring_tilt_ctl.py")
    try:
        mt = os.stat(path).st_mtime_ns
    except OSError:
        return None
    if st.get("tilt_mod") is not None and st.get("tilt_mod_mt") == mt:
        return st["tilt_mod"]
    spec = importlib.util.spec_from_file_location("ring_tilt_ctl_ringnewman", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    st["tilt_mod"], st["tilt_mod_mt"] = mod, mt
    return mod

def tilt_input(st):
    """(mode, bank_deg, tip_deg) while the Flight page's tilt is live; None when it is off / gone. Mode file 1/s."""
    now = time.monotonic()
    if now - st.get("tilt_mode_t", -1e9) >= 1.0:
        st["tilt_mode_t"] = now
        try:
            st["tilt_mode"] = "att" if open(TILT_MODE_FILE).read(16).strip().lower() == "att" else "rate"
        except OSError:
            st["tilt_mode"] = None
    if st.get("tilt_mode") is None:
        return None
    try:
        mt = os.stat(TILT_PAD_FILE).st_mtime_ns
        if mt != st.get("tilt_pad_mt"):
            with open(TILT_PAD_FILE) as fh:
                doc = json.load(fh)
            st["tilt_pad"] = (doc.get("widgets") or {}).get(TILT_WIDGET) if isinstance(doc, dict) else None
            st["tilt_pad_mt"] = mt
    except (OSError, ValueError):
        return None
    w = st.get("tilt_pad") or {}
    if time.time() - float(w.get("t", 0.0) or 0.0) > TILT_FRESH_S:
        return None
    return (st["tilt_mode"], float(w.get("x", 0.0) or 0.0) * TILT_UNIT_DEG, float(w.get("y", 0.0) or 0.0) * TILT_UNIT_DEG)

INTENT_OFF_REPLAN = 0.5

def intent_module(st):
    """intent/intent_host.py, re-executed when its own mtime changes (never a stale module after an edit)"""
    import importlib.util
    path = os.path.join(HERE, "intent", "intent_host.py")
    try:
        mt = os.stat(path).st_mtime_ns
    except OSError:
        return None
    if st.get("intent_mod") is not None and st.get("intent_mod_mt") == mt:
        return st["intent_mod"]
    spec = importlib.util.spec_from_file_location("ring_intent_host", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    st["intent_mod"], st["intent_mod_mt"] = mod, mt
    st["intent"] = mod.IntentHost()
    return mod

def intent_host(st):
    mod = intent_module(st)
    if mod is None:
        return None
    if st.get("intent") is None:
        st["intent"] = mod.IntentHost()
    return st["intent"]

def intent_paths(st):
    """(his path, the route being flown) sampled to PATH_N points in the ringbox frame, or (None, None)"""
    ap = st.get("ap")
    if ap is None or not hasattr(ap, "intent_path"):
        return None, None
    try:
        return ap.intent_path(PATH_N), ap.plan_path(PATH_N)
    except Exception:
        return None, None

def intent_off(pi, pf):
    """the honest quality number: mean distance (ringbox units) between the route flown and his painted path"""
    if not pi or not pf:
        return None
    a, b = pi.get("xs") or [], pf.get("xs") or []
    n = min(len(a), len(b))
    if n < 2:
        return None
    return sum(math.dist(a[i], b[i]) for i in range(n)) / n

PATH_N = 8

def step(api, dt):
    st = api.state.get("ringhost")
    if not st or not st.get("ok"):
        return
    core, px = st["core"], st["px"]
    stepped = True
    if hasattr(core, "set_thruster_ship") and st.get("thr_applied") != THRUSTER_STRENGTH:
        st["thr_applied"] = THRUSTER_STRENGTH
        v = core.set_thruster_ship(THRUSTER_STRENGTH)
        print(f"ringhost: THRUSTER SHIP {'ON -- nose + tail thrusters at ' + format(v, '.3f') + ' x the main drive' if v > 0 else 'OFF (plain ship)'}",
              file=sys.stderr)
    want_team = bool(st.get("team") is not None and THRUSTER_STRENGTH > 0 and HOLE_WORLD)
    if hasattr(core, "set_team_pads") and st.get("team_pads") != want_team:
        st["team_pads"] = want_team
        core.set_team_pads(want_team)
        if want_team and hasattr(core, "set_team_windows"):
            core.set_team_windows(TEAM_LASER_DEG, TEAM_NUKE_DEG)
        if not want_team:
            px.inputs.pop("xb_ship0", None); px.inputs.pop("xb_ship1", None)
        print(f"ringhost: TEAM PADS {'ON -- ships A / B have ship P' + chr(39) + 's body and fly on sticks' if want_team else 'OFF -- the rules fly ships A / B'}",
              file=sys.stderr)
    if st.get("coupled"):
        orr = _orrery_speed(api, st, float(dt))
        rs = ring_speed(orr)
        if BPM_CLOCK and st.get("clock_ours"):
            orr = st.get("cmd_speed", 1.0)
            rs = min(max(orr, 0.0), RING_MAX)
        now = time.monotonic()
        if abs(rs - st.get("ring_speed_logged", -1.0)) > 0.05 and now - st.get("speed_log_t", -1e9) > 5.0:
            st["ring_speed_logged"], st["speed_log_t"] = rs, now
            print(f"ringhost: SPEED orrery {orr:.2f}x -> ring {rs:.2f}x", file=sys.stderr)
        if rs < STOP_BELOW:
            stepped = False
        else:
            core.set_speed(rs)
            st["ring_rs"] = rs
    if SHIP_COCKPIT:
        xb = (getattr(api, "inputs", None) or {}).get("xb")
        if not xb and st.get("intent_live") and st.get("intent_hold"):
            xb = dict(st["intent_hold"])
        if xb:
            st["intent_hold"] = dict(xb)
            xb = dict(xb)
            for k in ("ls", "rs"):
                v = list(xb.get(k) or [0.0, 0.0])
                if len(v) >= 2:
                    xb[k] = [-float(v[0]), float(v[1])]
            st["intent_raw"] = xb
            tilt_thumb = -float((xb.get("rs") or (0.0, 0.0))[0])
            try:
                if (os.path.exists("/dev/shm/ring_assist") or os.path.exists("/dev/shm/ring_stab") or os.path.exists("/dev/shm/ring_motion")) and hasattr(core, "frame_rec") and not st.get("assist_dead"):
                    asst = st.get("assist")
                    if asst is None:
                        _root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                        if _root not in sys.path:
                            sys.path.insert(0, _root)
                        from pilot.assist import live as _al
                        asst = st["assist"] = _al.Assist()
                        print(f"ringhost: ASSIST loaded in {asst.load_s:.1f} s (gate {_al.TH}, strength {asst.strength():.2f}; rm /dev/shm/ring_assist = off)", file=sys.stderr)
                    fr_ = core.frame_rec()
                    if fr_ and str(fr_.get("cam", "")).upper() == "COCKPIT":
                        xb, ai_ = asst.step(fr_, xb, float(dt) if dt else 1.0 / 30.0)
                        mv_ = (ai_ or {}).get("move")
                        if mv_ != st.get("assist_mv"):
                            st["assist_mv"] = mv_
                            print(f"ringhost: ASSIST {'-> ' + mv_ + ' at ' + ai_['tgt'] if mv_ else 'lets go'} (shares aim / lock / climb / sling / none-of-them {(ai_ or {}).get('shares')})", file=sys.stderr)
                        st["assist_info"] = ai_
                    else:
                        if asst.hist:
                            asst.reset()
                            st["assist_mv"] = None
                        asst.left_cockpit()
                elif st.get("assist") is not None and st["assist"].hist:
                    st["assist"].reset()
                    st["assist_mv"] = None
            except Exception as e_:
                st["assist_dead"] = True
                print(f"ringhost: ASSIST failed ({type(e_).__name__}: {e_}) -- off until the next restart", file=sys.stderr)
            try:
                ti = None if (st.get("tilt_dead") or st.get("intent_live")) else tilt_input(st)
                if ti:
                    fr_t = core.frame_rec() if hasattr(core, "frame_rec") else None
                    sh_t = ((fr_t or {}).get("s") or {}).get("shipP") or {}
                    if (str((fr_t or {}).get("cam", "")).upper() != "COCKPIT" or not sh_t.get("om")
                            or not sh_t.get("fw") or not sh_t.get("up")):
                        if st.get("tilt_live"):
                            st["tilt_live"] = False
                            print("ringhost: TILT CONTROL sleeps -- not in the cockpit", file=sys.stderr)
                    else:
                        mod_t = tilt_module(st)
                        if mod_t is None:
                            raise RuntimeError("tilt_control/ring_tilt_ctl.py is missing")
                        ctl_t = st.get("tilt_ctl")
                        if ctl_t is None:
                            ctl_t = st["tilt_ctl"] = mod_t.TiltControl()
                        ls_t = list(xb.get("ls") or (0.0, 0.0))[:2]
                        rs_t = list(xb.get("rs") or (0.0, 0.0))[:2]
                        out_t = ctl_t.step(ti[1], ti[2], tilt_thumb, sh_t["om"],
                                           min(max(float(dt) if dt else 1.0 / 30.0, 0.0), CORE_DT_MAX), ti[0],
                                           sh_t.get("fw"), sh_t.get("up"))
                        ls_t[0], ls_t[1], rs_t[0] = out_t["ls_x"], out_t["ls_y"], out_t["rs_x"]
                        xb["ls"], xb["rs"] = ls_t, rs_t
                        if not st.get("tilt_live"):
                            st["tilt_live"] = True
                            print(f"ringhost: TILT CONTROL on -- {ti[0]} mode (tilt = the phone's Flight page; "
                                  f"rm {TILT_MODE_FILE} = off)", file=sys.stderr)
                        elif ti[0] != st.get("tilt_mode_seen"):
                            print(f"ringhost: TILT CONTROL mode -> {ti[0]}", file=sys.stderr)
                        st["tilt_mode_seen"] = ti[0]
                elif st.get("tilt_live"):
                    st["tilt_live"] = False
                    print("ringhost: TILT CONTROL off -- the plain stick", file=sys.stderr)
            except Exception as e_t:
                st["tilt_dead"] = True
                print(f"ringhost: TILT CONTROL failed ({type(e_t).__name__}: {e_t}) -- plain sticks until a restart", file=sys.stderr)
            try:
                hi_ = None if st.get("intent_dead") else intent_host(st)
                k_ = hi_.read() if hi_ is not None else None
                st["intent_live"] = bool(k_ is not None)
                if k_ is not None:
                    xb = hi_.pad_for_core(xb)
                elif hi_ is not None:
                    hi_.left_cockpit()
            except Exception as e_i:
                st["intent_dead"], st["intent_live"] = True, False
                print(f"ringhost: INTENT ROUTE failed ({type(e_i).__name__}: {e_i}) -- the cockpit flies the pad directly", file=sys.stderr)
            px.inputs["xb"] = xb
        else:
            px.inputs.pop("xb", None)
    ap = st.get("ap")
    if ap is not None and stepped:
        try:
            inp = getattr(api, "inputs", None) or {}
            song = inp.get("song")
            song = (str(song[0]), float(song[1])) if song and float(song[1]) >= 0.0 else None
            bpm = float((inp.get("audio") or {}).get("u_beat_bpm", 0.0) or 0.0)
            p_job = None
            st["p_team_pad"] = None
            if st.get("team") is not None and st.get("team_pads") and hasattr(core, "call_p") and hasattr(ap, "set_job"):
                try:
                    c_ = core.call_p()
                    if c_ and (core.team_jobs() or {}).get("shipP"):
                        p_job = str(c_.get("kind"))
                except Exception as e:
                    if not st.get("callp_err"):
                        st["callp_err"] = True
                        print(f"ringhost: CALL-P readout failed ({type(e).__name__}: {e})", file=sys.stderr)
                ap.set_job(p_job)
                if p_job != st.get("p_job"):
                    call_mark(st, p_job, st.get("p_job"), c_ if p_job else None)
                    st["p_job"] = p_job
                    st["p_job_t"] = pilot_clock(st)
                if p_job:
                    st["p_job_fr"] = st.get("p_job_fr", 0) + 1
                st["p_all_fr"] = st.get("p_all_fr", 0) + 1
            try:
                hi_ = st.get("intent")
                if hi_ is not None and not st.get("intent_dead") and st.get("intent_live") and st.get("cock") and not p_job:
                    xb_r = st.get("intent_raw") or {}
                    ti_ = None if st.get("tilt_dead") else tilt_input(st)
                    hi_.gate_step(xb_r, core.frame_rec() if hasattr(core, "frame_rec") else None, float(dt) if dt else 1.0 / 30.0)
                    hi_.request(ap, xb_r, ti_)
                elif hi_ is not None:
                    hi_.off(ap, INTENT_OFF_REPLAN, SEARCH_S, SEARCH_THREADS)
            except Exception as e_i:
                st["intent_dead"] = True
                st["intent_live"] = False
                print(f"ringhost: INTENT ROUTE request failed ({type(e_i).__name__}: {e_i}) -- the planner flies as before", file=sys.stderr)
                try:
                    st["intent"].off(ap, INTENT_OFF_REPLAN, SEARCH_S, SEARCH_THREADS)
                except Exception:
                    pass
            out = ap.tick_core(core, pilot_clock(st), song, bpm)
            if hasattr(ap, "take_reflex_events"):
                for ev_ in ap.take_reflex_events():
                    reflex_mark(st, json.loads(ev_))
            if st.get("team") is not None and st.get("team_pads"):
                try:
                    now_t = pilot_clock(st)
                    tpads = st["team"].tick_core(core, now_t)
                    if p_job and len(tpads) > 2:
                        st["p_team_pad"] = tpads[2]
                    for j_, sn_ in enumerate(("ship0", "ship1")):
                        dz_ = st["ap_ab"][j_]
                        if tpads[j_] is not None:
                            px.inputs["xb_" + sn_] = tpads[j_]
                            st.setdefault("fr_by_ab", {})[sn_] = "team"
                            dz_.tick_core_for(core, now_t, sn_, song, bpm, True)
                            st["team_job_fr"] = st.get("team_job_fr", 0) + 1
                        else:
                            o_ = dz_.tick_core_for(core, now_t, sn_, song, bpm, False)
                            st.setdefault("fr_by_ab", {})[sn_] = "dance"
                            if o_["pad"] is not None:
                                px.inputs["xb_" + sn_] = o_["pad"]
                            else:
                                px.inputs.pop("xb_" + sn_, None)
                            st["team_dance_fr"] = st.get("team_dance_fr", 0) + 1
                    if now_t - st.get("team_log_t2", -1e9) > 30.0:
                        st["team_log_t2"] = now_t
                        jobs = core.team_jobs() if hasattr(core, "team_jobs") else {}
                        txt = ", ".join(f"{'AB'[k_]}: " + (f"{(jobs.get(sn2) or {}).get('kind', '?')} on {(jobs.get(sn2) or {}).get('target', '?')}"
                                                              if jobs.get(sn2) else "dancing")
                                        for k_, sn2 in enumerate(("ship0", "ship1")))
                        tot = max(st.get("team_job_fr", 0) + st.get("team_dance_fr", 0), 1)
                        print(f"ringhost: TEAM BRAIN {txt} | on a job {100.0 * st.get('team_job_fr', 0) / tot:.0f} % of the last 30 s"
                              + (f" | ship P {'CALLED (' + str(st.get('p_job')) + ')' if st.get('p_job') else 'dancing'}, on team jobs "
                                 f"{100.0 * st.get('p_job_fr', 0) / max(st.get('p_all_fr', 0), 1):.1f} % of frames since the start" if TEAM_CALL_P else ""),
                              file=sys.stderr)
                        st["team_job_fr"], st["team_dance_fr"] = 0, 0
                except Exception as e:
                    if not st.get("team_err"):
                        st["team_err"] = True
                        print(f"ringhost: TEAM BRAIN tick failed ({type(e).__name__}: {e})", file=sys.stderr)
            if APPT_ON and not DANCE_MODEL:
                try:
                    pu = px.uniforms
                    star_ = tuple(float(x) for x in (pu.get("u_star") or (0.0, 0.0, 0.0))[:3])
                    sp_ = pu.get("u_sp2")
                    sp_ = tuple(float(x) for x in sp_[:3]) if sp_ is not None and float(sp_[3]) > 0.5 else None
                    feed_appointments(st, ap, pilot_clock(st), star_, sp_)
                    feed_outside(st, ap, pilot_clock(st), star_, sp_)
                except Exception as e:
                    if not st.get("appt_err"):
                        st["appt_err"] = True
                        print(f"ringhost: ORRERY LAYER feed failed ({type(e).__name__}: {e}) -- the teacher flies without it", file=sys.stderr)
            if DIRECTOR and hasattr(ap, "set_camera"):
                _director(st, ap)
            elif hasattr(ap, "set_flight_style"):
                nowm = time.monotonic()
                if nowm >= st.get("range_until", 0.0):
                    import random
                    far = not st.get("range_far", True)
                    lo, hi = RANGE_FAR_S if far else RANGE_NEAR_S
                    st["range_far"], st["range_until"] = far, nowm + random.uniform(lo, hi)
                    ap.set_flight_style(SPIN_W, SPIN_FREE_DPS, RANGE_FAR if far else 0.0, RANGE_TOL, RANGE_W)
                    print(f"ringhost: FLIGHT STYLE {'FAR (overview, ' + str(RANGE_FAR) + ' units out)' if far else 'CLOSE (free)'} "
                          f"for {st['range_until'] - nowm:.0f} s", file=sys.stderr)
            if os.path.exists(PROBE_FLAG):
                try:
                    pu = px.uniforms
                    import json as _json
                    with open(PROBE_FLAG + ".jsonl", "a") as _f:
                        _f.write(_json.dumps(dict(t=pilot_clock(st), wall=time.monotonic(), reflex=out.get("reflex"), dt=float(dt), pad=out.get("pad"),
                                                  p=[float(x) for x in (pu.get("u_sp2") or ())],
                                                  fw=[float(x) for x in (pu.get("u_shv2") or ())],
                                                  up=[float(x) for x in (pu.get("u_shu2") or ())],
                                                  speed=float(st.get("cmd_speed", 1.0)))) + "\n")
                except Exception:
                    pass
            st["ap_summary"] = out.get("summary") or st.get("ap_summary", "")
            if not DANCE_MODEL and time.monotonic() - st.get("plan_log_t", -1e9) > 30.0 and st.get("ap_summary"):
                st["plan_log_t"] = time.monotonic()
                print(f"ringhost: TEACHER plan -- {st['ap_summary']}", file=sys.stderr)
            if out.get("warp") is not None:
                st["warp"] = float(out["warp"])
            if st.get("intent_live") and not p_job and st.get("intent") is not None:
                try:
                    st["intent"].take_pad(out)
                    st["intent_it"] = st["intent"].last
                    st["fr_by_p"] = "intent"
                    off_ = None
                    try:
                        off_ = float(ap.intent_off())
                        hi_.who = str(ap.intent_from() or "")
                        hi_.near_off = float(ap.intent_near())
                    except Exception:
                        off_ = None
                    st["intent"].log_row(st, ap, off_)
                except Exception as e_i:
                    st["intent_dead"], st["intent_live"] = True, False
                    print(f"ringhost: INTENT ROUTE readout failed ({type(e_i).__name__}: {e_i})", file=sys.stderr)
            if out["pad"] is not None:
                px.inputs["xb_auto"] = out["pad"]
                st["fr_by_p"] = "reflex" if out.get("reflex") else "dance"
            elif st.get("p_team_pad") is not None:
                px.inputs["xb_auto"] = st["p_team_pad"]
                st["fr_by_p"] = "team"
            else:
                px.inputs.pop("xb_auto", None)
                st["fr_by_p"] = "coast"
            if out["src"] != st.get("ap_src"):
                st["ap_src"] = out["src"]
                print(f"ringhost: ship P rhythm source: {out['src']}", file=sys.stderr)
        except Exception as e:
            px.inputs.pop("xb_auto", None)
            if not st.get("ap_err"):
                st["ap_err"] = True
                print(f"ringhost: ship P pilot error ({type(e).__name__}: {e})", file=sys.stderr)
        if st.get("env_keep") is not None and time.monotonic() > st["env_until"]:
            for k, v in st.pop("env_keep").items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
    try:
        _beat(st, core, (getattr(api, "inputs", None) or {}).get("song"))
    except Exception as e:
        if not st.get("beat_err"):
            st["beat_err"] = True
            print(f"ringhost: BEAT weapons failed ({type(e).__name__}: {e})", file=sys.stderr)
    try:
        _map_menu(api, st, core)
    except Exception as e:
        if not st.get("menu_err"):
            st["menu_err"] = True
            print(f"ringhost: MAP MENU failed ({type(e).__name__}: {e})", file=sys.stderr)
    if stepped:
        core.step(px, float(dt))
        if SHIPP_SIM_CLOCK:
            st["pilot_clock"] = pilot_clock(st) + min(max(float(dt), 0.0), CORE_DT_MAX)
    elif "u_star" not in px.uniforms:
        core.step(px, 0.0)
    _moves_log(st, core)
    now_d = time.monotonic()
    if hasattr(core, "probe") and now_d - st.get("drain_t", 0.0) >= LOG_DRAIN_S:
        st["drain_t"] = now_d
        pr_ = core.probe()
        if MOVES_LOG and isinstance(pr_, dict):
            st.setdefault("moves_lines", []).extend(pr_.get("lines") or ())
        if st.get("beat_off_s") is not None:
            for ln_ in (pr_.get("lines") or ()) if isinstance(pr_, dict) else ():
                if "NUKE " in ln_ and " hit " in ln_:
                    print(f"ringhost: BEAT blast {st['beat_off_s'] * 1000.0:+.0f} ms from the beat ({ln_.split(':')[0].replace('ringbox', '').strip()[:40]})",
                          file=sys.stderr)
        if stepped:
            frames_record(st, core, px, dt, pr_)
        try:
            failure_watch(st, pr_, px.uniforms, pilot_clock(st))
        except Exception as e:
            if not st.get("fail_err2"):
                st["fail_err2"] = True
                print(f"ringhost: FAILURE LOG failed ({type(e).__name__}: {e})", file=sys.stderr)
    u = px.uniforms
    star = u.get("u_star", (0.0, 0.0, 0.0, 0.0))
    gpos = core.textures()["gpos"]
    g = (MAP_N + 15) // 16
    api.run(st["k_clear"], (g, g, 1), images={1: st["cnt"]})
    api.run(st["k_bin"], ((gpos.size[0] + 15) // 16, (gpos.size[1] + 15) // 16, 1), images={0: gpos, 1: st["cnt"]},
            uniforms={"u_hole": tuple(map(float, star[:3])), "u_mapHalf": float(MAP_HALF), "u_zMax": float(MAP_ZMAX)})
    api.run(st["k_resolve"], (g, g, 1), images={1: st["cnt"], 2: st["mapf"]})
    st["mapf"].build_mipmaps()
    api.expose("u_ringMap", st["mapf"])
    api.render_uniform("u_ring", (float(_size(st)), float(MAP_HALF), float(st["nref"]), 1.0))
    api.render_uniform("u_ringEdge", (float(R_IN), float(R_OUT), 0.0, 0.0))
    cock = False
    if SHIP_COCKPIT and u.get("u_ro") is not None:
        try:
            cock = str(core.state("cam_name")) == "COCKPIT" or float(u.get("u_cockpit", 0.0) or 0.0) > 0.5
        except Exception:
            cock = float(u.get("u_cockpit", 0.0) or 0.0) > 0.5
    if cock != st.get("cock", False):
        st["cock"] = cock
        print(f"ringhost: COCKPIT {'ON -- you fly ship P' if cock else 'OFF -- the model flies ship P'}"
              f"{' (the view stays ship P' + chr(39) + 's eye)' if SHIP_VIEW else ''}", file=sys.stderr)
    api.render_uniform("u_ckYou", 1.0 if cock else 0.0)
    hud = {"u_cockpit": 0.0}
    sp2, sh2, su2 = u.get("u_sp2"), u.get("u_shv2"), u.get("u_shu2")
    ship_eye = (SHIP_VIEW and not cock and sp2 is not None and float(sp2[3]) > 0.5 and sh2 is not None
                and su2 is not None and sum(float(x) ** 2 for x in sh2[:3]) > 1e-12)
    if ship_eye != st.get("ship_eye", None):
        st["ship_eye"] = ship_eye
        if SHIP_VIEW and not cock:
            print(f"ringhost: SHIP VIEW {'ON -- the model flies, the view is ship P' + chr(39) + 's eye' if ship_eye else 'waiting (ship P not alive / no u_shu2 from this ringbox_rs)'}",
                  file=sys.stderr)
    st["clock_ours"] = bool(cock or ship_eye)
    if cock or ship_eye:
        try:
            import director.pose as P
            k = RS_W / _size(st)
            tw = lambda v: (float(v[0]), float(v[2]), -float(v[1]))
            if cock:
                ro, fw, up = u["u_ro"], u["u_fw"], u["u_up"]
            else:
                ro, fw, up = tuple(float(x) for x in sp2[:3]), tuple(float(x) for x in sh2[:3]), tuple(float(x) for x in su2[:3])
            pos = tuple(c * k for c in tw((ro[0] - star[0], ro[1] - star[1], ro[2] - star[2])))
            v = P.unit(tw(fw)); upw = tw(up)
            _, up0 = P.view_basis(v)
            roll = math.atan2(P.dot(upw, P.cross(v, up0)), P.dot(upw, up0))
            q = tuple(float(x) for x in P.look_at_quat(v, roll))
            ctr = tuple(pos[i] + COCKPIT_D * v[i] for i in range(3))
            api.render_uniform("u_bh_auto", 1.0)
            api.render_uniform("u_bh_cam_q", q)
            api.render_uniform("u_bh_cam_d", float(COCKPIT_D))
            api.render_uniform("u_bh_ctr", ctr)
            api.render_uniform("u_bh_lock", 0.0)
            if BPM_CLOCK:
                inp_s = (getattr(api, "inputs", None) or {}).get("song")
                inp_s = (str(inp_s[0]), float(inp_s[1])) if inp_s and float(inp_s[1]) >= 0.0 else None
                st["cmd_speed"] = clock_speed(st, inp_s)
                api.render_uniform("u_bh_speed", speed_slider(st["cmd_speed"]))
            else:
                api.render_uniform("u_bh_speed", 0.5)
            wp = lambda p: tuple(c * k for c in tw((p[0] - star[0], p[1] - star[1], p[2] - star[2])))
            pv = u.get("u_pvel") or (0.0, 0.0, 0.0, 0.0)
            lk = u.get("u_plock") or (0.0, 0.0, 0.0, 0.0)
            pb, wl, wr = u.get("u_pb"), u.get("u_pwL"), u.get("u_pwR")
            fire = pb is not None and float(pb[3]) > 0.5 and wl is not None and wr is not None
            hud.update(u_cockpit=1.0, u_ckQ=q, u_ckCtr=ctr, u_ckD=float(COCKPIT_D),
                       u_ckVel=tw(pv) + (float(pv[3]),),
                       u_ckMode=tuple(float(x) for x in (u.get("u_pmode") or (0.0,) * 4)[:4]),
                       u_ckLock=wp(lk) + (float(lk[3]),) if float(lk[3]) > 0.5 else (0.0, 0.0, 0.0, 0.0),
                       u_ckBeam=wp(pb) + (1.0,) if fire else (0.0, 0.0, 0.0, 0.0),
                       u_ckNear=0.01 * k)
            if fire:
                hud.update(u_ckWL=wp(wl) + (1.0,), u_ckWR=wp(wr) + (1.0,))
            z4 = (0.0, 0.0, 0.0, 0.0)
            tm = {"u_tmK": float(k), "u_tmFs": tuple(float(x) for x in (u.get("u_fxs") or z4)[:4])}
            for j in (0, 1):
                s_, h_, a_, b_ = u.get(f"u_sp{j}"), u.get(f"u_shv{j}"), u.get(f"u_sa{j}"), u.get(f"u_bm{j}")
                alive = s_ is not None and float(s_[3]) > 0.5
                tm[f"u_tmS{j}"] = wp(s_) + (1.0,) if alive else z4
                hd = P.unit(tw(h_)) if (alive and h_ is not None and sum(float(x) ** 2 for x in h_[:3]) > 1e-12) else (0.0, 0.0, 1.0)
                thr = min(math.sqrt(sum(float(x) ** 2 for x in a_[:3])), 1.0) if (alive and a_ is not None) else 0.0
                tm[f"u_tmH{j}"] = tuple(float(x) for x in hd) + (thr,)
                tm[f"u_tmB{j}"] = wp(b_) + (1.0,) if (alive and b_ is not None and float(b_[3]) > 0.5) else z4
            for j in range(4):
                n_, f_ = u.get(f"u_nk{j}"), u.get(f"u_fx{j}")
                tm[f"u_tmN{j}"] = wp(n_) + (1.0,) if (n_ is not None and float(n_[3]) > 0.5) else z4
                tm[f"u_tmF{j}"] = wp(f_) + (float(f_[3]),) if (f_ is not None and float(f_[3]) >= 0.0) else (0.0, 0.0, 0.0, -1.0)
            hud.update(tm)
            st["team_view"] = []
            for j in (0, 1):
                if tm[f"u_tmS{j}"][3] > 0.5:
                    d_ = tuple(tm[f"u_tmS{j}"][i] - (ctr[i] - COCKPIT_D * v[i]) for i in range(3))
                    dn_ = math.sqrt(sum(x * x for x in d_)) or 1e-9
                    ang_ = math.degrees(math.acos(max(-1.0, min(1.0, sum(d_[i] * v[i] for i in range(3)) / dn_))))
                    st["team_view"].append(("AB"[j], ang_, dn_ / k, tm[f"u_tmB{j}"][3] > 0.5))
            st["team_fx"] = (sum(1 for j in range(4) if tm[f"u_tmN{j}"][3] > 0.5), sum(1 for j in range(4) if tm[f"u_tmF{j}"][3] >= 0.0))
            if time.monotonic() - st.get("team_log_t", -1e9) > 15.0 and st["team_view"]:
                st["team_log_t"] = time.monotonic()
                ta = st.get("tm_app") or []
                st["tm_app_n"] = st.get("tm_app_n", 0)
                bent = ", ".join(("AB"[j] + (f" bent {math.degrees(math.sqrt(sum(x * x for x in ta[j][:3]))):.1f} deg" if ta[j][3] > 0.5 else " no light path"))
                                 for j in range(len(ta)))
                print("ringhost: TEAM " + ", ".join(f"ship {n} {a_:.0f} deg off the nose, {d2:.1f} units away{' LASER' if l_ else ''}"
                                                   for n, a_, d2, l_ in st["team_view"])
                      + f" | nukes {st['team_fx'][0]}, blasts {st['team_fx'][1]} | lensing: {bent}"
                      + f" (no light path in {st.get('tm_app_miss', 0)} of {2 * st.get('tm_app_frames', 0)} ship-frames since the last line; held {st.get('tm_app_held', 0)})", file=sys.stderr)
                if st.get("tm_app_why"):
                    nm_ = {1: "ship inside the hole", 2: "no aim reaches its distance", 3: "aiming did not end on the ship"}
                    print("ringhost: TEAM lensing misses: " + "; ".join(f"{nm_.get(k_, k_)} x{c_} (mean miss {e_ / c_:.2f} Rs, ship at {r_ / c_:.1f} Rs)"
                                                                         for k_, (c_, e_, r_) in sorted(st["tm_app_why"].items())), file=sys.stderr)
                st["tm_app_why"] = {}
                st["tm_app_miss"], st["tm_app_frames"], st["tm_app_held"] = 0, 0, 0
            if os.path.exists(PROBE_FLAG + ".team") and any(a_ < 14.0 for _, a_, _, _ in st["team_view"]):
                os.replace(PROBE_FLAG + ".team", PROBE_FLAG + ".team.hit")
            if os.path.exists(PROBE_FLAG + ".laser") and any(l_ and a_ < 24.0 for _, a_, _, l_ in st["team_view"]):
                os.replace(PROBE_FLAG + ".laser", PROBE_FLAG + ".laser.hit")
        except Exception as e:
            hud = {"u_cockpit": 0.0}
            if not st.get("cock_err"):
                st["cock_err"] = True
                print(f"ringhost: cockpit camera error ({type(e).__name__}: {e})", file=sys.stderr)
    for nm, val in st.get("hud_prev", {"u_cockpit": 0.0}).items():
        api.render_uniform(nm, val)
    st["hud_prev"] = hud
    _minimap(api, st, u, star)
    if MAP_MENU:
        _menu_uniforms(api, st, u)
        _readouts(api, st, u, core)
        for k_ in _MENU_UNIFORMS:
            v_ = u.get(k_)
            if v_ is not None:
                api.render_uniform(k_, tuple(float(x) for x in v_))
    ms = [u.get(f"u_m{j}", (0.0, 0.0, 0.0, 0.0)) for j in range(4)]
    sp = u.get("u_sp2")
    if st.get("ap") is not None and sp is not None and float(sp[3]) > 0.5 and float(ms[3][3]) <= 0.0:
        if not st.get("clock_ours"):
            ms[3] = (float(sp[0]), float(sp[1]), float(sp[2]), SHIP_SHOW_R)
        now = time.monotonic()
        if now - st.get("ship_log_t", -1e9) > 10.0:
            st["ship_log_t"] = now
            r = math.sqrt(sum((float(sp[i]) - float(star[i])) ** 2 for i in range(3)))
            print(f"ringhost: ship P at r {r:.2f} ringbox units ({r / _size(st):.1f} Rs)", file=sys.stderr)
    for j, m in enumerate(ms):
        api.render_uniform(f"u_rm{j}", (float(m[0] - star[0]), float(m[1] - star[1]), float(m[2] - star[2]), float(m[3])))
