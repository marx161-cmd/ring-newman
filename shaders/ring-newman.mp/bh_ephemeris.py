"""bh_ephemeris.py -- the binary_hole_music_res.mp body ephemeris (2026-11-14: stars in a 16:1 resonance round the hole), mirrored from common.glsl.

The bodies in this shader are SCRIPTED (closed-form functions of world time), not integrated, so a copy of the same
math here predicts any body's position at any future beat exactly. sim.py plans shots against this; once per start it
also reads buffer B's state texture to resync the world clock and to verify (a mismatch would mean the shader's
constants moved and this file must be updated).

Units: world units and time units (tu). 1 tu = TU_S seconds at 1x. Angles in the GLSL are degrees in the constant
arrays, radians in the helpers -- kept the same way here so the port stays line-for-line.
"""
import math

TAU = 6.283185307179586
DEG = math.pi / 180.0
TU_S = 60.0
RS_W = 0.019
SHADOW_RS = 2.6
CAM_RMIN = 2.6 * RS_W
CAM_D_MIN = 0.08
CAM_D_MAX = 6.0

N_STAR = 2
ST_GM = (1.00, 0.40)
ST_R = (0.011, 0.050)
ST_A = (0.36, 0.91)
ST_E = (0.05, 0.04)
ST_TURNS = (90.0, 45.0)
ST_PERI = (-10.0, 0.0)
ST_INC = (20.0, -20.0)
ST_NODE = (0.0, 0.0)
ST_PH = (0.0, 0.0)
GM_TOT = ST_GM[0] + ST_GM[1]
SYS_I = (20.0, -20.0)
SYS_NODE = (0.0, 0.0)

N_PL = 10
PL_HOST = (0, 0, 0, 0, 0, 0, 1, 1, 1, 1)
PL_A = (0.038, 0.070, 0.106, 0.135, 0.200, 0.282, 0.165, 0.080, 0.112, 0.112)
PL_E = (0.10, 0.04, 0.06, 0.04, 0.02, 0.02, 0.015, 0.02, 0.0, 0.0)
PL_I = (4.0, -3.0, 6.0, 5.0, -5.0, -7.0, 3.0, -4.0, 1.5, 1.5)
PL_O = (30.0, 200.0, 300.0, 40.0, 170.0, 330.0, 250.0, 80.0, 20.0, 20.0)
PL_W = (80.0, 10.0, 250.0, 100.0, 200.0, 330.0, 40.0, 300.0, 0.0, 0.0)
PL_WDOT = (0.0,) * 10
PL_PH = (0.10, 0.60, 0.30, 0.50, 0.85, 0.60, 0.20, 0.45, 0.0, 0.0)
PL_TURNS = (480, 288, 120, 160, 96, 72, 80, 240, 192, 192)
BODY_SCALE = 0.55
BODY_SCALE3 = BODY_SCALE ** 3
PL_R = tuple(r * BODY_SCALE for r in
             (0.0048, 0.0072, 0.0060, 0.0052, 0.0128, 0.0104, 0.0130 * 2.5, 0.0062 * 2.5, 0.0045 * 2.5, 0.0040 * 2.5))
PL_GM = tuple(g * BODY_SCALE3 for g in
              (0.003, 0.006, 0.004, 0.004, 0.014, 0.010, 0.016, 0.005, 0.002, 0.0015))
PL_TILT = (5.0, 23.0, 25.0, 12.0, 27.0, 82.0, 3.0, 40.0, 10.0, 18.0)
PL_RIN = tuple(r * BODY_SCALE for r in (0.0, 0.0, 0.0, 0.0, 0.0165, 0.0170, 0.0, 0.0085, 0.0, 0.0))
PL_ROUT = tuple(r * BODY_SCALE for r in (0.0, 0.0, 0.0, 0.0, 0.0280, 0.0230, 0.0, 0.0150, 0.0, 0.0))
RING_K = (4, 5, 7)
RINGS = {k: (PL_RIN[k], PL_ROUT[k]) for k in RING_K}
SPEED_MAX = 20.0
SUBJECT_MIN_R = 0.0009
PL_AZ = (0.0, 60.0, 200.0, 60.0, 150.0, 240.0, 0.0, 20.0, 90.0, 200.0)
PL_ON = (True, True, False, True, True, True, True, False, True, True)

N_MOON = 8
MO_HOST = (1, 4, 4, 4, 5, 6, 6, 6)
MO_D = tuple(d * BODY_SCALE for d in (0.016, 0.028, 0.035, 0.042, 0.020, 0.029 * 2.5, 0.034 * 2.5, 0.040 * 2.5))
MO_RAD = tuple(r * BODY_SCALE for r in (0.0018, 0.0022, 0.0019, 0.0026, 0.0019, 0.0024 * 2.5, 0.0021 * 2.5, 0.0027 * 2.5))
MO_PH = (0.0, 0.0, 0.33, 0.66, 0.5, 0.0, 0.33, 0.66)
MO_TURNS = (2880, 960, 576, 720, 1440, 720, 480, 960)
MO_ON = (True, True, True, False, True, True, True, False)

N_TRO = 3
TR_HOST = (2, 6, 6)
TR_SIGN = (1.0, 1.0, -1.0)
TR_RAD = tuple(r * BODY_SCALE for r in (0.0030, 0.0036 * 2.5, 0.0032 * 2.5))
TR_ON = (False, True, True)

HS_K1, HS_K2 = 8, 9
HS_A, HS_AMP, HS_P, HS_RND, HS_PH = 0.112, 70.0, 1.0, 0.985, 0.30

B_PL = N_STAR
B_MO = N_STAR + N_PL
B_TR = N_STAR + N_PL + N_MOON
N_BODY = N_STAR + N_PL + N_MOON + N_TRO
N_TARGET = 1 + N_BODY

NAMES = (
    "white_dwarf", "red_dwarf",
    "cinder", "tide", "ochre", "rust", "saturn", "glacier", "jove", "halo", "castor", "pollux",
    "moon_tide_1", "moon_saturn_1", "moon_saturn_2", "moon_saturn_3",
    "moon_glacier_1", "moon_jove_1", "moon_jove_2", "moon_jove_3",
    "trojan_ochre_l4", "trojan_jove_l4", "trojan_jove_l5",
)
assert len(NAMES) == N_BODY

def rotXv(v, a):
    c, s = math.cos(a), math.sin(a)
    return (v[0], c * v[1] - s * v[2], s * v[1] + c * v[2])

def rotYv(v, a):
    c, s = math.cos(a), math.sin(a)
    return (c * v[0] + s * v[2], v[1], -s * v[0] + c * v[2])

def keplerE(M, e):
    E = M
    for _ in range(6):
        E -= (E - e * math.sin(E) - M) / (1.0 - e * math.cos(E))
    return E

def ellipse(a, e, M):
    E = keplerE(M, e)
    return (a * (math.cos(E) - e), 0.0, a * math.sqrt(1.0 - e * e) * math.sin(E))

def frameR(v, node, inc, peri):
    return rotYv(rotXv(rotYv(v, peri), inc), node)

def sysR(s, v):
    return rotYv(rotXv(v, SYS_I[s] * DEG), SYS_NODE[s] * DEG)

CYCLE_TU = 24.0

def cycN(n):
    return TAU * max(math.floor(CYCLE_TU * n / TAU + 0.5), 1.0) / CYCLE_TU

def starPos(s, t):
    n = TAU * ST_TURNS[s] / CYCLE_TU
    return frameR(ellipse(ST_A[s], ST_E[s], n * t + TAU * ST_PH[s]), ST_NODE[s] * DEG, ST_INC[s] * DEG, ST_PERI[s] * DEG)

def horseshoe(k, t):
    n0 = TAU * PL_TURNS[HS_K1] / CYCLE_TU
    psi = TAU * (t / HS_P + HS_PH)
    s, c = math.sin(psi), math.cos(psi)
    amp = HS_AMP * DEG * (2.0 / math.pi)
    phi = amp * math.asin(HS_RND * s)
    dphi = amp * HS_RND * c / math.sqrt(1.0 - HS_RND * HS_RND * s * s) * (TAU / HS_P)
    sgn = 1.0 if k == HS_K1 else -1.0
    r = HS_A - (2.0 / 3.0) * HS_A * sgn * dphi / n0
    lam = n0 * t + sgn * phi + (0.0 if k == HS_K1 else math.pi)
    return r, lam

def planetRel(k, t, lead=0.0):
    a, e = PL_A[k], PL_E[k]
    n = TAU * PL_TURNS[k] / CYCLE_TU
    M = n * t + TAU * PL_PH[k]
    if k in (HS_K1, HS_K2):
        a, M = horseshoe(k, t)
        e = 0.0
    v = ellipse(a, e, M + lead)
    return sysR(PL_HOST[k], frameR(v, PL_O[k] * DEG, PL_I[k] * DEG, (PL_W[k] + PL_WDOT[k] * t) * DEG))

def planetPos(k, t):
    s = starPos(PL_HOST[k], t)
    p = planetRel(k, t, 0.0)
    return (s[0] + p[0], s[1] + p[1], s[2] + p[2])

def spinAxis(k):
    v = rotXv((0.0, 1.0, 0.0), PL_TILT[k] * DEG)
    return sysR(PL_HOST[k], rotYv(v, PL_AZ[k] * DEG))

def axisBasis(ax):
    ref = (1.0, 0.0, 0.0) if abs(ax[0]) < 0.9 else (0.0, 0.0, 1.0)
    u = cross(ax, ref)
    nu = norm(u)
    u = (u[0] / nu, u[1] / nu, u[2] / nu)
    return u, cross(ax, u)

def moonAngle(m, t):
    return TAU * MO_TURNS[m] / CYCLE_TU * t + TAU * MO_PH[m]

def moonPos(m, t):
    h = MO_HOST[m]
    u, v = axisBasis(spinAxis(h))
    th = moonAngle(m, t)
    p = planetPos(h, t)
    c, s = math.cos(th), math.sin(th)
    return (p[0] + MO_D[m] * (c * u[0] + s * v[0]),
            p[1] + MO_D[m] * (c * u[1] + s * v[1]),
            p[2] + MO_D[m] * (c * u[2] + s * v[2]))

def bodyOn(i):
    if i < B_PL:
        return True
    if i < B_MO:
        return PL_ON[i - B_PL]
    if i < B_TR:
        m = i - B_MO
        return MO_ON[m] and PL_ON[MO_HOST[m]]
    tr = i - B_TR
    return TR_ON[tr] and PL_ON[TR_HOST[tr]]

def bodyCalcOn(i, t):
    """(x, y, z, radius) -- shader's bodyCalcOn, on the rail even when the body is off."""
    if i < B_PL:
        return starPos(i, t) + (ST_R[i],)
    if i < B_MO:
        k = i - B_PL
        return planetPos(k, t) + (PL_R[k],)
    if i < B_TR:
        m = i - B_MO
        return moonPos(m, t) + (MO_RAD[m],)
    tr = i - B_TR
    k = TR_HOST[tr]
    s = starPos(PL_HOST[k], t)
    p = planetRel(k, t, TR_SIGN[tr] * TAU / 6.0)
    return (s[0] + p[0], s[1] + p[1], s[2] + p[2], TR_RAD[tr])

def bodyCalc(i, t):
    if i == HOLE:
        return (0.0, 0.0, 0.0, HOLE_R)
    if i > HOLE:
        return seatPos(i - HOLE - 1, t) + (0.0,)
    b = bodyCalcOn(i, t)
    if not bodyOn(i):
        return b[:3] + (0.0,)
    return b

def bodyRadius(i):
    if i == HOLE:
        return HOLE_R
    if i > HOLE:
        return 0.0
    if not bodyOn(i):
        return 0.0
    return bodyCalcOn(i, 0.0)[3]

def visible_bodies():
    return [i for i in range(N_BODY) if bodyOn(i)]

HOLE = N_BODY
HOLE_R = SHADOW_RS * RS_W
HOLE_CAM_MIN = 3.0 * RS_W
TUBE_CELL = 0.02
PILOT_EVENTS = "computed"
CAM_R_MAX = 76.0 * RS_W
CLOSE_BIAS = (10.0 * RS_W, 40.0 * RS_W, 2.0, 0.2)
HOLE_NEVER_TIRES = True
NAMES = NAMES + ("hole",)

SEAT_D = 0.40
SEAT_ELEV_DEG = 1.5
SEATS = (HOLE + 1, HOLE + 2)
NAMES = NAMES + ("cp_white_dwarf", "cp_red_dwarf")

def seatPos(k, t):
    """counterpoint of star k at time t (world)."""
    p = starPos(k, t)
    u = unit(p)
    e = SEAT_ELEV_DEG * DEG
    return (-SEAT_D * u[0] * math.cos(e), SEAT_D * math.sin(e), -SEAT_D * u[2] * math.cos(e))

def host_star(i):
    if i < B_PL:
        return i
    if i < B_MO:
        return PL_HOST[i - B_PL]
    if i < B_TR:
        return PL_HOST[MO_HOST[i - B_MO]]
    return PL_HOST[TR_HOST[i - B_TR]]

def rest_anchor(i, t):
    """what a rest pose keeps in frame beside body i: the hole, REST_HOLE_DEG above / below the centre."""
    return (0.0, 0.0, 0.0)

def home_quat():
    """shader homeQuat(): upright the binary plane, a few degrees above it."""
    from director.pose import qmul, qaxis
    return qmul(qaxis((0.0, 0.0, 1.0), 0.5 * math.pi), qaxis((1.0, 0.0, 0.0), 6.0 * DEG))

_MEET = None

def _star_xyz_np(s, t):
    """starPos for a numpy array of times (same math as starPos, vectorised)."""
    import numpy as np
    n = TAU * ST_TURNS[s] / CYCLE_TU
    e = ST_E[s]
    M = n * t + TAU * ST_PH[s]
    Ecc = M.copy()
    for _ in range(8):
        Ecc -= (Ecc - e * np.sin(Ecc) - M) / (1.0 - e * np.cos(Ecc))
    x = ST_A[s] * (np.cos(Ecc) - e)
    y = np.zeros_like(x)
    z = ST_A[s] * math.sqrt(1.0 - e * e) * np.sin(Ecc)

    def rY(x, y, z, a):
        c, s_ = math.cos(a), math.sin(a)
        return c * x + s_ * z, y, -s_ * x + c * z

    def rX(x, y, z, a):
        c, s_ = math.cos(a), math.sin(a)
        return x, c * y - s_ * z, s_ * y + c * z
    x, y, z = rY(x, y, z, ST_PERI[s] * DEG)
    x, y, z = rX(x, y, z, ST_INC[s] * DEG)
    x, y, z = rY(x, y, z, ST_NODE[s] * DEG)
    return x, y, z

def _build_meetings():
    import numpy as np
    dt = 0.002
    t = np.arange(-1.0, CYCLE_TU + 1.0, dt)
    a = np.stack(_star_xyz_np(0, t), axis=1)
    b = np.stack(_star_xyz_np(1, t), axis=1)
    sep = np.linalg.norm(a - b, axis=1)
    i = np.nonzero((sep[1:-1] < sep[:-2]) & (sep[1:-1] <= sep[2:]))[0] + 1
    y0, y1, y2 = sep[i - 1], sep[i], sep[i + 1]
    den = y0 - 2.0 * y1 + y2
    off = np.where(np.abs(den) > 1e-12, 0.5 * (y0 - y2) / np.where(np.abs(den) > 1e-12, den, 1.0), 0.0)
    tm = t[i] + off * dt
    keep = (tm >= 0.0) & (tm < CYCLE_TU)
    i, off, tm, y0, y1, y2 = i[keep], off[keep], tm[keep], y0[keep], y1[keep], y2[keep]
    xm, _, zm = _star_xyz_np(0, tm)
    lon = np.degrees(np.arctan2(zm, xm)) % 360.0
    sm = y1 - 0.25 * (y0 - y2) * off
    return np.stack([tm, lon, sm], axis=1)

def occasions(t0, t1, kinds=("meet",)):
    """the star-clock events in [t0, t1): dicts kind / t / lon (deg, world atan2(z, x)) / sep / bodies, by time."""
    global _MEET
    if "meet" not in kinds or t1 <= t0:
        return []
    if _MEET is None:
        _MEET = _build_meetings()
    out = []
    k = math.floor(t0 / CYCLE_TU)
    while k * CYCLE_TU < t1:
        for tm, lon, sm in _MEET:
            tt = tm + k * CYCLE_TU
            if t0 <= tt < t1:
                out.append(dict(kind="meet", t=float(tt), lon=float(lon), sep=float(sm), bodies=(0, 1)))
        k += 1
    return out

def host_of(i):
    """the body i orbits: planet -> its star, moon -> its planet, trojan -> its host star; stars / hole / seats -> -1."""
    if i < B_PL or i >= N_BODY:
        return -1
    if i < B_MO:
        return PL_HOST[i - B_PL]
    if i < B_TR:
        return B_PL + MO_HOST[i - B_MO]
    return PL_HOST[TR_HOST[i - B_TR]]

def _turns(i):
    if B_PL <= i < B_MO:
        return float(PL_TURNS[i - B_PL])
    if B_MO <= i < B_TR:
        return float(MO_TURNS[i - B_MO])
    if B_TR <= i < N_BODY:
        return float(PL_TURNS[TR_HOST[i - B_TR]])
    return 0.0

def period(i):
    """tu per revolution of body i round host_of(i); 0.0 for stars, the hole, the seats."""
    n = _turns(i)
    return CYCLE_TU / n if n > 0.0 else 0.0

def satellites(h):
    """visible bodies on a closed rail round h (planets round a star, moons round a planet); no trojans, no horseshoe pair."""
    return [i for i in visible_bodies() if host_of(i) == h and i < B_TR and i - B_PL not in (HS_K1, HS_K2)]

import numpy as _np

def _np_rotX(x, y, z, a):
    c, s = _np.cos(a), _np.sin(a)
    return x, c * y - s * z, s * y + c * z

def _np_rotY(x, y, z, a):
    c, s = _np.cos(a), _np.sin(a)
    return c * x + s * z, y, -s * x + c * z

def _np_ellipse(a, e, M):
    E_ = _np.array(M, dtype=float, copy=True)
    for _ in range(6):
        E_ -= (E_ - e * _np.sin(E_) - M) / (1.0 - e * _np.cos(E_))
    return a * (_np.cos(E_) - e), _np.zeros_like(E_), a * _np.sqrt(1.0 - e * e) * _np.sin(E_)

def _np_frameR(x, y, z, node, inc, peri):
    x, y, z = _np_rotY(x, y, z, peri)
    x, y, z = _np_rotX(x, y, z, inc)
    return _np_rotY(x, y, z, node)

def _np_sysR(s, x, y, z):
    x, y, z = _np_rotX(x, y, z, SYS_I[s] * DEG)
    return _np_rotY(x, y, z, SYS_NODE[s] * DEG)

def _np_horseshoe(k, t):
    n0 = _rate_planet(HS_K1)
    psi = TAU * (t / HS_P + HS_PH)
    s, c = _np.sin(psi), _np.cos(psi)
    amp = HS_AMP * DEG * (2.0 / math.pi)
    phi = amp * _np.arcsin(HS_RND * s)
    dphi = amp * HS_RND * c / _np.sqrt(1.0 - HS_RND * HS_RND * s * s) * (TAU / HS_P)
    sgn = 1.0 if k == HS_K1 else -1.0
    r = HS_A - (2.0 / 3.0) * HS_A * sgn * dphi / n0
    lam = n0 * t + sgn * phi + (0.0 if k == HS_K1 else math.pi)
    return r, lam

def _np_planetRel(k, t, lead=0.0):
    a, e = PL_A[k], PL_E[k]
    M = _rate_planet(k) * t + TAU * PL_PH[k]
    if k in (HS_K1, HS_K2):
        a, M = _np_horseshoe(k, t)
        e = 0.0
    x, y, z = _np_ellipse(a, e, M + lead)
    x, y, z = _np_frameR(x, y, z, PL_O[k] * DEG, PL_I[k] * DEG, (PL_W[k] + PL_WDOT[k] * t) * DEG)
    return _np.stack(_np_sysR(PL_HOST[k], x, y, z), axis=-1)

def _np_planetPos(k, t):
    key = ("p", k, t.tobytes())
    p = _NPC.get(key)
    if p is None:
        if len(_NPC) > 96:
            _NPC.clear()
        p = _NPC[key] = _np_starPos(PL_HOST[k], t) + _np_planetRel(k, t)
    return p

def _np_moonPos(m, t):
    h = MO_HOST[m]
    u, v = axisBasis(spinAxis(h))
    th = _rate_moon(m) * t + TAU * MO_PH[m]
    c, s = _np.cos(th)[:, None], _np.sin(th)[:, None]
    return _np_planetPos(h, t) + MO_D[m] * (c * _np.array(u) + s * _np.array(v))

def bodyCalc_np(i, ts):
    """positions (nt, 3) of body i at the times ts (numpy); the hole / seats / off bodies included (as bodyCalc)."""
    t = _np.asarray(ts, dtype=float).reshape(-1)
    if i >= N_BODY:
        return _np_extra(i, t)
    if i < B_PL:
        return _np_starPos(i, t).copy()
    if i < B_MO:
        return _np_planetPos(i - B_PL, t).copy()
    if i < B_TR:
        return _np_moonPos(i - B_MO, t)
    tr = i - B_TR
    k = TR_HOST[tr]
    return _np_starPos(PL_HOST[k], t) + _np_planetRel(k, t, TR_SIGN[tr] * TAU / 6.0)

def _rate_planet(k):
    return TAU * PL_TURNS[k] / CYCLE_TU

def _rate_moon(m):
    return TAU * MO_TURNS[m] / CYCLE_TU

_NPC = {}

def _np_starPos(s, t):
    key = ("s", s, t.tobytes())
    p = _NPC.get(key)
    if p is None:
        if len(_NPC) > 96:
            _NPC.clear()
        p = _NPC[key] = _np.stack(_star_xyz_np(s, t), axis=-1)
    return p

def _np_extra(i, t):
    if i == HOLE:
        return _np.zeros((len(t), 3))
    k = i - HOLE - 1
    p = _np_starPos(k, t)
    u = p / _np.maximum(_np.linalg.norm(p, axis=1), 1e-12)[:, None]
    e = SEAT_ELEV_DEG * DEG
    out = -SEAT_D * u * math.cos(e)
    out[:, 1] = SEAT_D * math.sin(e)
    return out

def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

def norm(a):
    return math.sqrt(dot(a, a))

def unit(a):
    n = norm(a)
    return (a[0] / n, a[1] / n, a[2] / n) if n > 1e-12 else (0.0, 0.0, 1.0)

def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])

if __name__ == "__main__":
    ev = occasions(0.0, 20.0)
    print(f"meetings in 0..20 tu: {len(ev)}; first {ev[0]}" if ev else "no meetings?!")
    import numpy as _np
    for e in ev[:3]:
        a, b = starPos(0, e["t"]), starPos(1, e["t"])
        print("   check sep %.4f lon %.1f" % (norm(sub(a, b)), math.degrees(math.atan2(a[2], a[0])) % 360.0))
    for t in (0.0, 1.0, 2.0):
        print(f"t={t}")
        print("  stars", [tuple(round(x, 4) for x in starPos(s, t)[:3]) for s in range(N_STAR)])
        for i in visible_bodies():
            p = bodyCalc(i, t)
            print(f"  {i:2d} {NAMES[i]:16s} pos {tuple(round(x, 4) for x in p[:3])} r {p[3]:.4f}")
