#!/usr/bin/env python3
"""
kn_analytic.py -- closed-form Kerr-Newman photon paths (float64 reference).

Formulas: Gralla & Lupsasca 2020, "Null geodesics of the Kerr exterior"
(arXiv 1910.12881), carried over to Kerr-Newman: Delta = r^2 - 2Mr + a^2 + Q^2
only changes the radial quartic's constant term and the horizons; theta motion
is untouched.

Per ray (lambda = L/E, eta = Carter Q/E^2, start r_s, theta_s, phi_s and the
initial FORWARD Mino-time signs nu_r, nu_th of the photon arriving at the camera):
  r(tau)     closed form, radial cases (2) / (3) / (4)   (paper B46 / B75 / B109)
  theta(tau) closed form, ordinary eq. 38 / vortical eq. 64
  phi(tau)   phi_s + integral of the smooth Mino-time rate (Gauss-Legendre);
             closed-form Pi integrals come later, for the shader.
The camera traces BACKWARD: the path is tau = -s, s >= 0.

Units: Rs = 1, M = 0.5 (as kerr_bake.py).
"""
from __future__ import annotations

import numpy as np
from scipy.special import ellipj, ellipkinc

M = 0.5


# ---------------------------------------------------------------- Jacobi, any m <= 1
def jacobi(u, m):
    """sn, cn, dn for real u and parameter m <= 1 (m < 0 via the imaginary-
    modulus transformation, DLMF 22.17: mu = -m/(1-m), u' = u sqrt(1-m))."""
    u = np.asarray(u, float)
    m = np.asarray(m, float) * np.ones_like(u)
    sn = np.empty_like(u); cn = np.empty_like(u); dn = np.empty_like(u)
    pos = m >= 0
    if pos.any():
        s, c, d, _ = ellipj(u[pos], m[pos])
        sn[pos], cn[pos], dn[pos] = s, c, d
    neg = ~pos
    if neg.any():
        mm = m[neg]
        sq = np.sqrt(1.0 - mm)
        mu = -mm / (1.0 - mm)
        s, c, d, _ = ellipj(u[neg] * sq, mu)
        sn[neg] = s / (d * sq)
        cn[neg] = c / d
        dn[neg] = 1.0 / d
    return sn, cn, dn


def F(phi, m):
    return ellipkinc(phi, m)


# ---------------------------------------------------------------- radial roots
def radial_roots(lam, eta, a, Q):
    """Roots r1..r4 of R(r) = (r^2 + a^2 - a lam)^2 - Delta (eta + (lam - a)^2),
    Ferrari form of the paper's eq. 95 (complex128, ordered as in the paper)."""
    zeta = eta + (lam - a) ** 2
    A = a * a - eta - lam * lam
    B = 2.0 * M * zeta
    C = -a * a * eta - Q * Q * zeta
    P = -A * A / 12.0 - C
    Qd = -A ** 3 / 108.0 + A * C / 3.0 - B * B / 8.0
    disc = Qd * Qd / 4.0 + P ** 3 / 27.0
    sq = np.sqrt(disc.astype(complex))
    wp_arg = -Qd / 2.0 + sq
    wm_arg = -Qd / 2.0 - sq
    real = disc >= 0
    wp = np.where(real, np.cbrt(wp_arg.real), wp_arg ** (1.0 / 3.0))
    wm = np.where(real, np.cbrt(wm_arg.real), wm_arg ** (1.0 / 3.0))
    xi0 = (wp + wm - A / 3.0).real
    z = np.sqrt(xi0 / 2.0)
    s1 = np.sqrt((-A / 2.0 - z * z + B / (4.0 * z)).astype(complex))
    s2 = np.sqrt((-A / 2.0 - z * z - B / (4.0 * z)).astype(complex))
    return -z - s1, -z + s1, z - s2, z + s2


def horizon(a, Q):
    return M + np.sqrt(M * M - a * a - Q * Q)


# ---------------------------------------------------------------- one ray family
class Rays:
    """Vectorised closed-form rays. All arrays shape (n,)."""

    def __init__(self, lam, eta, r_s, th_s, ph_s, nu_r, nu_th, a, Q, r_stop_frac=1e-4):
        self.lam, self.eta = lam, eta
        self.r_s, self.th_s, self.ph_s = r_s, th_s, ph_s
        self.nu_r, self.nu_th = nu_r, nu_th
        self.a, self.Q = a, Q
        self.rp = horizon(a, Q)
        self.r_stop = self.rp * (1.0 + r_stop_frac)      # same capture radius as the bake
        self._radial_setup()
        self._polar_setup()

    # ---- radial
    def _radial_setup(self):
        r1, r2, r3, r4 = radial_roots(self.lam, self.eta, self.a, self.Q)
        tol = 1e-9
        r4_real = np.abs(r4.imag) < tol * (1 + np.abs(r4.real))
        r2_real = np.abs(r2.imag) < tol * (1 + np.abs(r2.real))
        case = np.full(self.lam.shape, 4, np.int8)
        case[r2_real & ~r4_real] = 3
        case[r4_real] = 2
        # case (1): camera between r+ and r3 (inside the photon region) -- not handled yet
        c1 = r4_real & (r3.real > self.rp) & (self.r_s < r3.real)
        case[c1] = 1
        self.case = case
        self.roots = (r1, r2, r3, r4)
        n = len(case)
        self.s_end = np.full(n, np.nan)
        self.escapes = np.zeros(n, bool)
        # case 2 ------------------------------------------------------------------
        i = case == 2
        if i.any():
            R1, R2, R3, R4 = (x[i].real for x in self.roots)
            r31, r41, r32, r42 = R3 - R1, R4 - R1, R3 - R2, R4 - R2
            k = r32 * r41 / (r31 * r42)
            c = 0.5 * np.sqrt(r31 * r42)
            x2 = lambda r: np.sqrt(np.clip((r - R4) * r31 / ((r - R3) * r41), 0, None))
            Fs = F(np.arcsin(np.clip(x2(self.r_s[i]), 0, 1)), k)
            X0 = self.nu_r[i] * Fs
            Finf = F(np.arcsin(np.sqrt(r31 / r41)), k)
            inside = R4 < self.r_stop
            Fh = np.where(inside, F(np.arcsin(np.clip(x2(np.maximum(self.r_stop, R4)), 0, 1)), k), 0.0)
            cap = inside & (self.nu_r[i] > 0)
            s_end = np.where(cap, (X0 - Fh) / c, (X0 + Finf) / c)
            self.s_end[i] = s_end
            self.escapes[i] = ~cap
            self._c2 = dict(idx=np.where(i)[0], R3=R3, R4=R4, r31=r31, r41=r41, k=k, c=c, X0=X0)
        # case 3 ------------------------------------------------------------------
        i = case == 3
        if i.any():
            R1, R2 = self.roots[0][i].real, self.roots[1][i].real
            b1, a1 = self.roots[3][i].real, np.abs(self.roots[3][i].imag)
            A_ = np.sqrt(a1 * a1 + (b1 - R2) ** 2)
            B_ = np.sqrt(a1 * a1 + (b1 - R1) ** 2)
            r21 = R2 - R1
            k3 = ((A_ + B_) ** 2 - r21 ** 2) / (4 * A_ * B_)
            sab = np.sqrt(A_ * B_)
            x3 = lambda r: (A_ * (r - R1) - B_ * (r - R2)) / (A_ * (r - R1) + B_ * (r - R2))
            Fs = F(np.arccos(np.clip(x3(self.r_s[i]), -1, 1)), k3)
            Fh = F(np.arccos(np.clip(x3(self.r_stop), -1, 1)), k3)
            Finf = F(np.arccos(np.clip((A_ - B_) / (A_ + B_), -1, 1)), k3)
            nu = self.nu_r[i]
            X0 = nu * Fs
            cap = nu > 0
            self.s_end[i] = np.where(cap, (Fs - Fh) / sab, (Finf - Fs) / sab)
            self.escapes[i] = ~cap
            self._c3 = dict(idx=np.where(i)[0], R1=R1, R2=R2, A=A_, B=B_, k=k3, sab=sab, X0=X0)
        # case 4 ------------------------------------------------------------------
        i = case == 4
        if i.any():
            b1, a1 = self.roots[3][i].real, np.abs(self.roots[3][i].imag)
            b2, a2 = self.roots[1][i].real, np.abs(self.roots[1][i].imag)
            C_ = np.sqrt((a1 - a2) ** 2 + (b1 - b2) ** 2)
            D_ = np.sqrt((a1 + a2) ** 2 + (b1 - b2) ** 2)
            k4 = 4 * C_ * D_ / (C_ + D_) ** 2
            g0 = np.sqrt((4 * a2 * a2 - (C_ - D_) ** 2) / ((C_ + D_) ** 2 - 4 * a2 * a2))
            x4 = lambda r: (r - b2) / a2
            psi = lambda r: np.arctan(x4(r)) + np.arctan(g0)
            Fs = F(psi(self.r_s[i]), k4)
            Fh = F(psi(self.r_stop), k4)
            Finf = F(0.5 * np.pi + np.arctan(g0), k4)
            half = 0.5 * (C_ + D_)
            nu = self.nu_r[i]
            cap = nu > 0
            self.s_end[i] = np.where(cap, (Fs - Fh) / half, (Finf - Fs) / half)
            self.escapes[i] = ~cap
            self._c4 = dict(idx=np.where(i)[0], a2=a2, b1=b1, g0=g0, k=k4, half=half, Fs=Fs)

    def r_at(self, sel, tau):
        """r for rays `sel` (index array) at Mino times tau (shape (len(sel), T))."""
        out = np.full(tau.shape, np.nan)
        for cs, attr in ((2, "_c2"), (3, "_c3"), (4, "_c4")):
            if not hasattr(self, attr):
                continue
            d = getattr(self, attr)
            pos = np.searchsorted(d["idx"], sel)
            pos = np.clip(pos, 0, len(d["idx"]) - 1)
            hit = d["idx"][pos] == sel
            if not hit.any():
                continue
            p = pos[hit][:, None]
            t = tau[hit]
            if cs == 2:
                X = d["X0"][p] + d["c"][p] * t
                sn, _, _ = jacobi(X, np.broadcast_to(d["k"][p], X.shape))
                s2 = sn * sn
                out[hit] = (d["R4"][p] * d["r31"][p] - d["R3"][p] * d["r41"][p] * s2) / (d["r31"][p] - d["r41"][p] * s2)
            elif cs == 3:
                X = d["X0"][p] + d["sab"][p] * t
                _, cn, _ = jacobi(X, np.broadcast_to(d["k"][p], X.shape))
                A_, B_, R1, R2 = d["A"][p], d["B"][p], d["R1"][p], d["R2"][p]
                out[hit] = ((B_ * R2 - A_ * R1) + (B_ * R2 + A_ * R1) * cn) / ((B_ - A_) + (B_ + A_) * cn)
            else:
                nu = self.nu_r[sel[hit]][:, None]
                X = d["Fs"][p] + d["half"][p] * nu * t
                sn, cn, _ = jacobi(X, np.broadcast_to(d["k"][p], X.shape))
                sc = sn / cn
                g0 = d["g0"][p]
                out[hit] = -d["a2"][p] * (g0 - sc) / (1 + g0 * sc) - d["b1"][p]
        return out

    # ---- polar
    def _polar_setup(self):
        a = self.a
        lam, eta = self.lam, self.eta
        dth = 0.5 * (1.0 - (eta + lam * lam) / (a * a))
        root = np.sqrt(dth * dth + eta / (a * a))
        self.up = dth + root
        self.um = dth - root
        cs = np.cos(self.th_s)
        self.vort = eta < 0
        n = len(lam)
        self.th_w = np.zeros(n)        # frequency
        self.th_X0 = np.zeros(n)
        self.th_m = np.zeros(n)
        o = ~self.vort
        if o.any():
            up, um = self.up[o], self.um[o]
            w = np.sqrt(-um * a * a)
            m = up / um
            Gs = -F(np.arcsin(np.clip(cs[o] / np.sqrt(up), -1, 1)), m) / w
            self.th_w[o] = w
            self.th_m[o] = m
            self.th_X0[o] = w * self.nu_th[o] * Gs
        v = self.vort
        if v.any():
            up, um = self.up[v], self.um[v]
            h = np.sign(cs[v])
            w = np.sqrt(um * a * a)
            m = 1.0 - up / um
            ups = np.arcsin(np.sqrt(np.clip((cs[v] ** 2 - um) / (up - um), 0, 1)))
            Gs = -h * F(ups, m) / w
            self.th_w[v] = w
            self.th_m[v] = m
            self.th_X0[v] = w * self.nu_th[v] * Gs
        self.h = np.sign(cs)

    def costh_at(self, sel, tau):
        X = self.th_X0[sel][:, None] + self.th_w[sel][:, None] * tau
        m = np.broadcast_to(self.th_m[sel][:, None], X.shape)
        sn, _, dn = jacobi(X, m)
        vort = self.vort[sel][:, None]
        up = self.up[sel][:, None]; um = self.um[sel][:, None]
        nu = self.nu_th[sel][:, None]; h = self.h[sel][:, None]
        c_ord = -nu * np.sqrt(np.abs(up)) * sn
        c_vor = h * np.sqrt(np.abs(um)) * dn
        return np.where(vort, c_vor, c_ord)

    # ---- phi rate (forward Mino time)
    def phi_rate(self, sel, r, cth):
        a, Q = self.a, self.Q
        lam = self.lam[sel][:, None]
        Del = r * r - 2 * M * r + a * a + Q * Q
        s2 = np.maximum(1.0 - cth * cth, 1e-300)
        return a * (2 * M * r - Q * Q - a * lam) / Del + lam / s2

    # ---- sampled path
    def sample(self, sel, n_int=2000, gl=6):
        """Backward path for rays `sel`: returns s (n, T), r, cos(theta), phi
        at T = n_int + 1 knots (Chebyshev-clustered at both ends), phi by
        composite Gauss-Legendre of order `gl` on each interval."""
        sel = np.asarray(sel)
        se = self.s_end[sel][:, None]
        u = np.linspace(0.0, 1.0, n_int + 1)[None]
        s = se * 0.5 * (1.0 - np.cos(np.pi * u))
        xg, wg = np.polynomial.legendre.leggauss(gl)
        sa, sb = s[:, :-1], s[:, 1:]
        mid, half = 0.5 * (sa + sb), 0.5 * (sb - sa)
        acc = np.zeros(sa.shape)
        for xk, wk in zip(xg, wg):
            sk = mid + half * xk
            rk = self.r_at(sel, -sk)
            ck = self.costh_at(sel, -sk)
            acc += wk * half * self.phi_rate(sel, rk, ck)
        # backward: phi(-s) = phi_s - integral_0^s rate(-s') ds'
        phi = self.ph_s[sel][:, None] - np.concatenate([np.zeros((len(sel), 1)), np.cumsum(acc, 1)], 1)
        r = self.r_at(sel, -s)
        cth = self.costh_at(sel, -s)
        return s, r, cth, phi


# ---------------------------------------------------------------- closed-form phi
from scipy.special import elliprf, elliprj, ellipk  # noqa: E402


def am(u, m):
    """Jacobi amplitude for real u, m <= 1 (unwrapped: am(u + 2K) = am(u) + pi)."""
    u = np.asarray(u, float)
    m = np.broadcast_to(np.asarray(m, float), u.shape)
    K = ellipk(m)
    nper = np.floor((u + K) / (2 * K))
    up = u - 2 * nper * K
    sn, _, _ = jacobi(up, m)
    return np.arcsin(np.clip(sn, -1, 1)) + nper * np.pi


def Pi_inc(n, phi, m):
    """Incomplete Pi(n; phi | m) = int_0^phi dt / ((1 - n sin^2 t) sqrt(1 - m sin^2 t)),
    any real phi (quasi-periodic extension), Cauchy principal value when n sin^2 > 1."""
    phi = np.asarray(phi, float)
    n = np.broadcast_to(np.asarray(n, float), phi.shape)
    m = np.broadcast_to(np.asarray(m, float), phi.shape)
    j = np.round(phi / np.pi)
    p = phi - j * np.pi                      # |p| <= pi/2
    s = np.sin(p); c2 = np.cos(p) ** 2; d2 = 1 - m * s * s
    inc = s * elliprf(c2, d2, 1.0) + n / 3.0 * s ** 3 * elliprj(c2, d2, 1.0, 1 - n * s * s)
    comp = elliprf(0.0, 1 - m, 1.0) + n / 3.0 * elliprj(0.0, 1 - m, 1.0, 1 - n)
    return inc + 2 * j * comp


def _PiMF_n(n, phi, m):
    """(Pi(n; phi|m) - F(phi|m)) / n without dividing by n."""
    phi = np.asarray(phi, float)
    n = np.broadcast_to(np.asarray(n, float), phi.shape); m = np.broadcast_to(np.asarray(m, float), phi.shape)
    j = np.round(phi / np.pi); p = phi - j * np.pi
    s = np.sin(p); c2 = np.cos(p) ** 2; d2 = 1 - m * s * s
    return s ** 3 / 3.0 * elliprj(c2, d2, 1.0, 1 - n * s * s) + 2 * j * elliprj(0.0, 1 - m, 1.0, 1 - n) / 3.0


def _R1(alpha, phi, j):
    """Paper B61/B65 (alpha^2 > 1)."""
    a2 = alpha * alpha
    p1 = np.sqrt((a2 - 1) / (j + (1 - j) * a2))
    s = np.sin(phi); dn = np.sqrt(1 - j * s * s)
    f1 = 0.5 * p1 * np.log(np.abs((p1 * dn + s) / (p1 * dn - s)))
    return (Pi_inc(a2 / (a2 - 1), phi, j) - alpha * f1) / (1 - a2)


def _S1(alpha, phi, j):
    """Paper B91/B92/B95: int_0^phi dt / ((1 + alpha tan t) sqrt(1 - j sin^2 t)).
    f2 checked numerically against the definition (the PDF text is garbled there)."""
    a2 = alpha * alpha
    p2 = np.sqrt((1 + a2) / (1 - j + a2))
    dn = np.sqrt(1 - j * np.sin(phi) ** 2)
    f2 = 0.5 * p2 * np.log(np.abs((1 - p2) / (1 + p2) * (1 + p2 * dn) / (1 - p2 * dn)))
    return (ellipkinc(phi, j) + a2 * Pi_inc(1 + a2, phi, j) - alpha * f2) / (1 + a2)


def _phi_closed(self, sel, tau):
    """phi(tau) - phi_s in closed form for rays `sel` at Mino times tau (any sign).
    Cases 2, 3 (radial) and ordinary/vortical polar. Case 4 -> NaN (not done yet)."""
    a, Q = self.a, self.Q
    rp, rm = self.rp, M - np.sqrt(M * M - a * a - Q * Q)
    lam = self.lam[sel][:, None]
    Ap = a * (2 * M * rp - Q * Q - a * lam) / (rp - rm)
    Am = -a * (2 * M * rm - Q * Q - a * lam) / (rp - rm)
    out = np.full(tau.shape, np.nan)
    # ---- polar G_phi
    X = self.th_X0[sel][:, None] + self.th_w[sel][:, None] * tau
    X0 = np.broadcast_to(self.th_X0[sel][:, None], X.shape)
    mth = np.broadcast_to(self.th_m[sel][:, None], X.shape)
    up = self.up[sel][:, None]; um = self.um[sel][:, None]; w = self.th_w[sel][:, None]
    vort = np.broadcast_to(self.vort[sel][:, None], X.shape)
    n_o = np.broadcast_to(up, X.shape)
    n_v = np.broadcast_to((up - um) / (1 - um), X.shape)
    nn = np.where(vort, n_v, n_o)
    G = (Pi_inc(nn, am(X, mth), mth) - Pi_inc(nn, am(X0, mth), mth)) / w
    G = np.where(vort, G / (1 - um), G)
    # ---- radial I_+-
    for cs, attr in ((2, "_c2"), (3, "_c3"), (4, "_c4")):
        if not hasattr(self, attr):
            continue
        d = getattr(self, attr)
        pos = np.clip(np.searchsorted(d["idx"], sel), 0, len(d["idx"]) - 1)
        hit = d["idx"][pos] == sel
        if not hit.any():
            continue
        p = pos[hit][:, None]
        t = tau[hit]
        Iv = []
        if cs == 2:
            R = self.roots
            gi = d["idx"][pos[hit]]
            R1_, R2_ = R[0][gi].real[:, None], R[1][gi].real[:, None]
            R3, R4 = d["R3"][p], d["R4"][p]
            r31, r41, k, c = d["r31"][p], d["r41"][p], d["k"][p], d["c"][p]
            r42 = R4 - R2_
            r43 = R4 - R3
            Xr = d["X0"][p] + c * t
            kk = np.broadcast_to(k, Xr.shape)
            ph = am(Xr, kk); ph0 = am(np.broadcast_to(d["X0"][p], Xr.shape), kk)
            for rr in (rp, rm):
                # B50 rewritten (see kn_analytic.mp common.glsl): finite when a root sits on the horizon
                r3_, r4_ = rr - R3, rr - R4
                nr = np.broadcast_to(r3_ * r41 / (r4_ * r31), Xr.shape)
                Qd = _PiMF_n(nr, ph, kk) - _PiMF_n(nr, ph0, kk)
                Iv.append(-t / r4_ - 2.0 / np.sqrt(r31 * r42) * r43 * r41 / (r4_ * r4_ * r31) * Qd)
        elif cs == 4:
            a2_, b1_, g0, k, half, Fs = d["a2"][p], d["b1"][p], d["g0"][p], d["k"][p], d["half"][p], d["Fs"][p]
            nu = self.nu_r[sel[hit]][:, None]
            Xr = Fs + half * nu * t
            kk = np.broadcast_to(k, Xr.shape)
            ph = am(Xr, kk); ph0 = am(np.broadcast_to(Fs, Xr.shape), kk)
            for rr in (rp, rm):
                x4 = (rr + b1_) / a2_
                gpm = np.broadcast_to((g0 * x4 - 1) / (g0 + x4), Xr.shape)
                # own derivation (partial fractions in psi = am X): the paper's B114/B116 text is garbled
                dS = _S1(gpm, ph, kk) - _S1(gpm, ph0, kk)
                Iv.append(g0 / (a2_ * (1 - g0 * x4)) * t
                          + nu * (1 + g0 * g0) * dS / (a2_ * (g0 + x4) * (g0 * x4 - 1) * half))
        else:
            A_, B_, R1_, R2_, k, sab = d["A"][p], d["B"][p], d["R1"][p], d["R2"][p], d["k"][p], d["sab"][p]
            Xr = d["X0"][p] + sab * t
            kk = np.broadcast_to(k, Xr.shape)
            ph = am(Xr, kk); ph0 = am(np.broadcast_to(d["X0"][p], Xr.shape), kk)
            r21 = R2_ - R1_
            for rr in (rp, rm):
                ra, rb = rr - R2_, rr - R1_          # r_{+-2}, r_{+-1}
                al = np.broadcast_to((B_ * ra + A_ * rb) / (B_ * ra - A_ * rb), Xr.shape)
                Pt = 2 * r21 * sab / (B_ * ra - A_ * rb) * (_R1(al, ph, kk) - _R1(al, ph0, kk))
                Iv.append(-((B_ + A_) * t + Pt) / (B_ * ra + A_ * rb))
        Ip, Im = Iv
        out[hit] = Ap[hit] * Ip + Am[hit] * Im + lam[hit] * G[hit]
    return out


Rays.phi_closed = _phi_closed


# ---------------------------------------------------------------- camera (ZAMO), any pose
def zamo_consts(r, th, n_r, n_th, n_ph, a, Q):
    """Photon ARRIVING at a ZAMO at (r, th) travelling along the local unit
    direction (n_r, n_th, n_ph) (orthonormal r / theta / phi legs). Returns
    lambda, eta and the forward Mino-time signs nu_r, nu_th. Same maths as
    kerr_bake.kerr_consts, for any camera radius / polar angle."""
    s, c = np.sin(th), np.cos(th)
    Sig = r * r + a * a * c * c
    Del = r * r - 2 * M * r + a * a + Q * Q
    A = (r * r + a * a) ** 2 - a * a * Del * s * s
    alpha = np.sqrt(Sig * Del / A)
    omega = a * (2 * M * r - Q * Q) / A
    varpi = np.sqrt(A / Sig) * s
    pt = 1.0 / alpha
    pp = omega / alpha + n_ph / varpi
    pth = n_th / np.sqrt(Sig)
    g_tt = -(1 - (2 * M * r - Q * Q) / Sig)
    g_tp = -a * (2 * M * r - Q * Q) * s * s / Sig
    g_pp = A * s * s / Sig
    E = -(g_tt * pt + g_tp * pp)
    L = g_tp * pt + g_pp * pp
    p_th = Sig * pth
    Qc = p_th ** 2 + c * c * (L * L / (s * s) - a * a * E * E)
    return L / E, Qc / E ** 2, np.sign(n_r), np.sign(n_th)


# ---------------------------------------------------------------- equatorial crossings (thin disk)
def crossings(self, sel, nmax=4):
    """Backward Mino times of the first `nmax` equatorial crossings of rays `sel`
    (NaN where the ray ends first, or vortical = never crosses). cos(theta) = 0 <=> sn(X) = 0
    <=> X = 2 j K(m) for integer j; walking backward X decreases from X0."""
    sel = np.asarray(sel)
    X0 = self.th_X0[sel]; w = self.th_w[sel]; m = self.th_m[sel]
    K = ellipk(m)
    jfirst = np.floor(X0 / (2 * K))
    jfirst = np.where(jfirst * 2 * K >= X0, jfirst - 1, jfirst)        # strictly below X0
    out = np.full((len(sel), nmax), np.nan)
    for i in range(nmax):
        tau = ((jfirst - i) * 2 * K - X0) / w
        ok = (-tau < self.s_end[sel]) & ~self.vort[sel]
        out[:, i] = np.where(ok, tau, np.nan)
    return out


Rays.crossings = crossings
