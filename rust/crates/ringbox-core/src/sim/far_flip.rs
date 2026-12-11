//! THE FAR FLIP (2026-11-25, branch far-flip; NOT a sim.py port). Operator's idea for the POLAR RING DEADLOCK: in the
//! hole world the star sling is a BRAKE-THROUGH (p05_star.rs: the ships turn C round where it is). A heavy C (it grows by
//! sweeping the ring: 17 x .. 21 x its start mass seen live) turns so slowly that it would sink into the no-go zone during
//! the turn -> the planner refused and waited for ever. "Shove it outwards, and on the way back let it swing around the
//! black hole and catch it on the other side":
//!   1. RAISE  -- push C along its direction of travel until its FAR POINT is out at r_far (cheapest where it is: C is
//!               near-circular, so its low point is where it is now); C then coasts out.
//!   2. FLIP   -- near the far point, where C is slow, reverse its direction of travel: the target is the opposite sense
//!               on the orbit whose LOW point is r_p (C's old radius). The push is big and the window short: NUKES (the
//!               team's beat-timed launches, ships_step) + the lasers.
//!   3. FALL   -- C falls back the other way round, swinging round the hole to r_p (the team only trims the path).
//!   4. CATCH  -- at the low point the existing CATCH phase takes over (brake into the held orbit, then HOLD and the
//!               mode's stages, exactly as after a brake-through).
//! Every stage's target velocity comes from `ff_target` and every hand-over from `ff_next` -- the SAME functions are
//! used by the live phase machine and by the path prediction `ff_simulate` that CHECKS a plan before it is armed (C
//! flown as a point mass under the hole's gravity with HALF the team's laser push, FF_EFF: the lowest point of every
//! leg must stay FF_LOW_MARGIN above NOGO_R, the far point inside FF_WALL, and no other moon within reach).
//! Switch: Rb::FAR_FLIP (0 = off, the default: nothing here runs).
#![allow(non_snake_case, unused_imports, unused_variables)]
use crate::consts::*;
use crate::np;
use crate::dict;
use crate::np::{add3, cross3, div3, dot3, norm3, scale3, sub3};
use crate::rb::Rb;
use crate::value::{V, V3};
use super::hole::{HOLE_BRAKE_GUARD, NOGO_R};
use super::kepler::{kp_elements, kp_propagate};
use std::f64::consts::PI;

/// the far point aimed for first: the box wall (FF_WALL) less a margin
pub const FF_R_MAX: f64 = 6.0;
/// the BOX WALL (ringhost.py WALL_R, ship P's planner; moons leave the system past R_EXIT 7.2): the predicted far point
/// must stay inside it
pub const FF_WALL: f64 = 6.3;
/// nearer far points tried when the far one is not clear (FF_R_STEP apart), never below FF_R_MIN or C's radius + 1
pub const FF_R_MIN: f64 = 3.5;
pub const FF_R_STEP: f64 = 0.25;
/// the predicted lowest point of every leg stays this far outside NOGO_R
pub const FF_LOW_MARGIN: f64 = 0.5;
/// the plan assumes this share of the team's full laser push (2 F_LASER / m x DIVE_EFF): pads, firing windows and the
/// beat pulse never give all of it (the brake-through's plan assumed all and sank C to 1.23 where it planned 2.48)
pub const FF_EFF: f64 = 0.5;
/// the fall's low point r_p = C's radius when the plan is made, clamped to this band (outside the ring, and where the
/// catch may hand over: STAR_FLAT_R 2.3)
pub const FF_RP_MIN: f64 = 2.5;
pub const FF_RP_MAX: f64 = 3.0;
/// within this of the far point aimed for, the raise coasts (the apsis formula is singular at the apsis itself)
pub const FF_APSIS_NEAR: f64 = 0.1;
/// a stage is done when the push still needed is under this (speed units). Tight: out at the far point C moves at
/// ~0.3, so 0.03 there is a tenth of its angular momentum = a low point ~0.5 off
pub const FF_TOL: f64 = 0.008;
/// the fall keeps trimming C onto the orbit with its low point at r_p while it is this far above r_p, then coasts
pub const FF_FALL_TRIM: f64 = 1.0;
/// (FAR_FLIP 1) the far flip is also taken over a CLEAR brake-through whose planned lowest point is within this of the
/// brake guard's floor (NOGO_R + HOLE_BRAKE_GUARD) -- "when it is clearly safer"
pub const FF_PREFER: f64 = 0.3;
/// NUKES in the FLIP only while the lasers alone would still need longer than this (su) for the push left
pub const FF_NUKE_T: f64 = 2.0;
/// a flip nuke's yield cap as a share of the shatter limit (NUKE_SAFE 0.8 elsewhere): measured headless, a 0.8 blast
/// fused a little closer than planned shattered a 1 x C (0.20 per unit mass = the strength)
pub const FF_NUKE_SAFE: f64 = 0.5;
/// the ESCAPE: blocked with no far flip either for this long (su) -> the team TRIMS C (lasers from both sides, the
/// existing trim job) while it waits, until a far flip has a safe plan
pub const FF_TRIM_AFTER: f64 = 10.0;
/// room kept from every other moon along the predicted path (+ both radii)
pub const FF_CLEAR: f64 = 0.08;
/// the prediction gives up after this long (su)
pub const FF_SIM_MAX: f64 = 300.0;
/// the prediction's step (su) = one frame at 1x (lib H)
pub const FF_SIM_DT: f64 = 0.02;

/// one far flip's fixed numbers (chosen when it is armed)
#[derive(Clone, Copy, Debug)]
pub struct FfPar {
    /// the far point aimed for
    pub r_far: f64,
    /// the fall's low point (the catch's radius)
    pub r_p: f64,
    /// C's sense of travel when armed (+1 counter-clockwise seen from +z), and the sense wanted (star["sense"])
    pub s0: f64,
    pub sense: f64,
    /// the CATCH phase's held orbit (p05 _star_target "catch")
    pub a_hold: f64,
    /// the push assumed for timing the flip and for the fall guard (FF_EFF x the full push at arming)
    pub a_trig: f64,
    pub mu: f64,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum FfStage { Raise, Flip, Fall, Catch, Done }

impl FfStage {
    pub fn name(self) -> &'static str {
        match self { FfStage::Raise => "raise", FfStage::Flip => "flip", FfStage::Fall => "fall", FfStage::Catch => "catch", FfStage::Done => "done" }
    }
    pub fn of(s: &str) -> FfStage {
        match s { "raise" => FfStage::Raise, "flip" => FfStage::Flip, "fall" => FfStage::Fall, "catch" => FfStage::Catch, _ => FfStage::Done }
    }
    fn idx(self) -> usize { match self { FfStage::Raise => 0, FfStage::Flip => 1, FfStage::Fall => 2, _ => 3 } }
}

/// in-plane frame at r: (rho, radial unit, prograde tangent unit, radial speed, tangential speed (signed, + = prograde))
#[inline]
fn ff_frame(r: V3, v: V3) -> (f64, V3, V3, f64, f64) {
    let rho = np::pymax(np::hypot2(r[0], r[1]), 1e-9);
    let rh = [r[0] / rho, r[1] / rho, 0.0];
    let th = [-rh[1], rh[0], 0.0];
    (rho, rh, th, dot3(v, rh), dot3(v, th))
}

/// the tangential speed at radius r (radial speed vr) of the orbit with an APSIS at R (far point if R > r, low point if
/// R < r): energy + angular momentum, vt^2 = (2 mu (1/r - 1/R) - vr^2) / (1 - r^2 / R^2). None = no such orbit (the
/// radial speed alone carries C past R).
pub fn vt_for_apsis(r: f64, vr: f64, R: f64, mu: f64) -> Option<f64> {
    let R = if (R - r).abs() < 1e-3 { if R >= r { r + 1e-3 } else { r - 1e-3 } } else { R };
    let x = (2.0 * mu * (1.0 / r - 1.0 / R) - vr * vr) / (1.0 - r * r / (R * R));
    if x.is_finite() && x >= 0.0 { Some(x.sqrt()) } else { None }
}

/// the CATCH phase's target (p05 _star_target "catch" without a plane: tangential, the held orbit's speed, radial 0;
/// vertical left alone inside STAR_FLAT_R) -- for the prediction only
fn ff_catch_target(p: &FfPar, r: V3, v: V3) -> V3 {
    let rn = norm3(r);
    let (rho, _rh, th, _vr, _vt) = ff_frame(r, v);
    let vt = np::pymax(2.0 / rn - 1.0 / p.a_hold, 0.0).sqrt();
    let mut t = scale3(th, p.sense * vt);
    if rho < STAR_FLAT_R { t[2] = v[2]; }
    t
}

/// C's wanted velocity (star frame) in a far-flip stage
pub fn ff_target(p: &FfPar, st: FfStage, r: V3, v: V3) -> V3 {
    let rn = norm3(r);
    let (rho, rh, th, vr, vt) = ff_frame(r, v);
    match st {
        FfStage::Raise => {
            // keep C's radial speed, set its tangential speed (its own sense) for a far point at r_far; within
            // FF_APSIS_NEAR of r_far the formula is singular (C IS at its far point): coast
            if rho > p.r_far - FF_APSIS_NEAR {
                return v;
            }
            let (vr_t, vt_t) = match vt_for_apsis(rho, vr, p.r_far, p.mu) {
                Some(x) => (vr, p.s0 * x),
                None => {
                    let x = 2.0 * p.mu * (1.0 / rho - 1.0 / p.r_far) - vt * vt * (1.0 - rho * rho / (p.r_far * p.r_far));
                    (vr.signum() * np::pymax(x, 0.0).sqrt(), vt)
                }
            };
            add3(scale3(rh, vr_t), scale3(th, vt_t))
        }
        FfStage::Fall if rho < p.r_p + FF_FALL_TRIM => v,   // near the low point: coast (the formula is singular there)
        FfStage::Flip | FfStage::Fall => {
            // the opposite sense, on the orbit whose low point is r_p. FLIP: C is HELD UP while it turns (no inward
            // radial speed: the ships push outward against the hole's pull as much as needed and turn C with the rest)
            // -- a heavy, slow flip stays out at the far point instead of dropping toward the hole; FALL: as it is
            let vr_t = if st == FfStage::Flip { np::pymax(vr, 0.0) } else { vr };
            let vt_t = p.sense * vt_for_apsis(rho, vr_t, p.r_p, p.mu).unwrap_or(0.0);
            add3(scale3(rh, vr_t), scale3(th, vt_t))
        }
        FfStage::Catch | FfStage::Done => ff_catch_target(p, r, v),
    }
}

/// the push the FLIP needs at a far point R for an orbit of angular momentum h: stop (h / R) + the other way round
pub fn ff_flip_dv(p: &FfPar, R: f64, h: f64) -> f64 {
    h / np::pymax(R, 1e-9) + vt_for_apsis(R, 0.0, p.r_p, p.mu).unwrap_or(0.0)
}

/// the stage hand-overs (live and predicted alike). inbound_seen: the fall has been falling (its low point is passed
/// when it climbs again). need_n = |target - v| in the current stage.
pub fn ff_next(p: &FfPar, st: FfStage, inbound_seen: &mut bool, r: V3, v: V3, need_n: f64) -> Option<FfStage> {
    let rn = norm3(r);
    let outbound = dot3(r, v) > 0.0;
    match st {
        FfStage::Raise => {
            if rn >= FF_WALL - 0.15 {
                return Some(FfStage::Flip);
            }
            let (a, e, E, n) = kp_elements(r, v, p.mu)?;          // (unbound cannot happen with r_far inside the wall)
            let apo = a * (1.0 + e);
            if apo < p.r_far - 0.3 {
                return None;                                    // still raising
            }
            if !outbound && rn >= apo - 0.5 {
                return Some(FfStage::Flip);                     // just past the far point
            }
            let M = E - e * E.sin();
            let t_apo = (PI - M).rem_euclid(2.0 * PI) / n;
            let h = norm3(cross3(r, v));
            let tau = ff_flip_dv(p, apo, h) / np::pymax(p.a_trig, 1e-9);
            if t_apo <= 0.5 * tau { Some(FfStage::Flip) } else { None }
        }
        FfStage::Flip => {
            let lz = r[0] * v[1] - r[1] * v[0];
            if lz * p.sense > 0.0 && need_n < FF_TOL { Some(FfStage::Fall) } else { None }
        }
        FfStage::Fall => {
            if !outbound { *inbound_seen = true; }
            if *inbound_seen && outbound { Some(FfStage::Catch) } else { None }
        }
        FfStage::Catch => {
            let lz = r[0] * v[1] - r[1] * v[0];
            if lz * p.sense > 0.0 && need_n < STAR_CATCH_TOL && np::hypot2(r[0], r[1]) >= STAR_FLAT_R { Some(FfStage::Done) } else { None }
        }
        FfStage::Done => None,
    }
}

/// the predicted path of one plan
#[derive(Clone, Debug)]
pub struct FfSim {
    pub ok: bool,
    pub why: String,
    /// lowest r of C per leg: raise (incl. the coast out), flip, fall, catch
    pub low: [f64; 4],
    /// su per leg, push spent per leg (speed units)
    pub t: [f64; 4],
    pub dv: [f64; 4],
    pub far: f64,
    pub total: f64,
}

/// FLY THE PLAN as a point mass (hole gravity mu / r^2, the team's push = a_plan along target - v, at most what the step
/// needs), leg by leg with ff_target / ff_next. others: (name, r, v, radius) of every other moon now (Kepler-propagated
/// along, every 10 steps); rc = C's radius.
pub fn ff_simulate(p: &FfPar, a_plan: f64, r0: V3, v0: V3, others: &[(String, V3, V3, f64)], rc: f64) -> FfSim {
    let mut s = FfSim { ok: false, why: String::new(), low: [f64::INFINITY; 4], t: [0.0; 4], dv: [0.0; 4], far: 0.0, total: 0.0 };
    let (mut x, mut v) = (r0, v0);
    let mut st = FfStage::Raise;
    let mut inb = false;
    let dt = FF_SIM_DT;
    let mut t = 0.0;
    let mut k: usize = 0;
    while t < FF_SIM_MAX {
        let tgt = ff_target(p, st, x, v);
        let err = sub3(tgt, v);
        let en = norm3(err);
        if let Some(ns) = ff_next(p, st, &mut inb, x, v, en) {
            st = ns;
            if st == FfStage::Done { break; }
            continue;
        }
        let a_thr = if en > 1e-12 { scale3(err, np::pymin(a_plan, en / dt) / en) } else { [0.0; 3] };
        let rn = norm3(x);
        let g = scale3(x, -p.mu / (rn * rn * rn));
        v = add3(v, scale3(add3(g, a_thr), dt));
        x = add3(x, scale3(v, dt));
        t += dt;
        k += 1;
        let i = st.idx();
        s.t[i] += dt;
        s.dv[i] += norm3(a_thr) * dt;
        let rn = norm3(x);
        if rn < s.low[i] { s.low[i] = rn; }
        if rn > s.far { s.far = rn; }
        if rn < NOGO_R {
            s.why = format!("C falls into the no-go zone in the {} (r {:.2} at {:.1} su)", st.name(), rn, t);
            s.total = t;
            return s;
        }
        if rn > FF_WALL + 0.2 {
            s.why = format!("C runs out past the wall in the {} (r {:.2})", st.name(), rn);
            s.total = t;
            return s;
        }
        if k % 10 == 0 {
            for (nm, ro, vo, ra) in others.iter() {
                let (xo, _) = kp_propagate(*ro, *vo, t, p.mu);
                let d = norm3(sub3(x, xo));
                if d < rc + ra + FF_CLEAR {
                    s.why = format!("moon {nm} in the way in the {} (closest {:.2} at {:.1} su, r {:.2})", st.name(), d, t, rn);
                    s.total = t;
                    return s;
                }
            }
        }
    }
    s.total = t;
    if st != FfStage::Done {
        s.why = format!("the manoeuvre does not finish in {:.0} su (stuck in the {})", FF_SIM_MAX, st.name());
        return s;
    }
    let floor = NOGO_R + FF_LOW_MARGIN;
    let lows = ["raise", "flip", "fall", "catch"];
    for i in 0..4 {
        if s.low[i].is_finite() && s.low[i] < floor {
            s.why = format!("the {} dips to r {:.2} (floor {:.2})", lows[i], s.low[i], floor);
            return s;
        }
    }
    if s.far > FF_WALL {
        s.why = format!("the far point {:.2} is past the wall {:.1}", s.far, FF_WALL);
        return s;
    }
    s.ok = true;
    s
}

/// the BRAKE-THROUGH flown the same way (p05_hole_brake's target law with HOLE_SINK_Q off: C turned where it is to the
/// catch velocity -- tangential, the held orbit's speed -- radial speed left alone unless its pessimistic sink, timed
/// with the FULL push a_full as the live guard does, would pass NOGO_R + HOLE_BRAKE_GUARD) but pushed with a_plan
/// (FF_EFF of it): -> the lowest r until C climbs back to where it was turned (the hand-over to the catch), or
/// FF_SIM_MAX. Its own plan (_star_path_plan) assumes the full push; this is the "clearly safer" test.
pub fn ff_direct_low(r0: V3, v0: V3, mu: f64, a_full: f64, a_plan: f64, a_hold: f64, sense: f64) -> f64 {
    let (mut x, mut v) = (r0, v0);
    let r_turn = norm3(r0);
    let lz0 = r0[0] * v0[1] - r0[1] * v0[0];
    let dt = FF_SIM_DT;
    let mut t = 0.0;
    let mut low = r_turn;
    let (mut turned, mut dipped) = (false, false);
    let p = FfPar { r_far: 0.0, r_p: 0.0, s0: 0.0, sense, a_hold, a_trig: a_full, mu };
    while t < FF_SIM_MAX {
        let rn = norm3(x);
        let (rho, rh, _th, vr, _vt) = ff_frame(x, v);
        let tgt = ff_catch_target(&p, x, v);
        let tt = sub3(tgt, scale3(rh, dot3(tgt, rh)));
        let vt_now = sub3(v, scale3(rh, vr));
        let tau = norm3(sub3(tt, vt_now)) / np::pymax(a_full, 1e-12);
        let g = mu / (rn * rn);
        let lowf = |vr0: f64| np::pymin(rn, rn + vr0 * tau - 0.5 * g * tau * tau);
        let vr_t = if lowf(vr) < NOGO_R + HOLE_BRAKE_GUARD { np::pymax(vr, 0.0) } else { vr };
        let target = add3(tt, scale3(rh, vr_t));
        let err = sub3(target, v);
        let en = norm3(err);
        let a_thr = if en > 1e-12 { scale3(err, np::pymin(a_plan, en / dt) / en) } else { [0.0; 3] };
        let gv = scale3(x, -mu / (rn * rn * rn));
        v = add3(v, scale3(add3(gv, a_thr), dt));
        x = add3(x, scale3(v, dt));
        t += dt;
        let rn = norm3(x);
        if rn < low { low = rn; }
        if rn < 0.5 { break; }
        let lz = x[0] * v[1] - x[1] * v[0];
        if lz * sense > 0.0 { turned = true; }
        let outbound = dot3(x, v) > 0.0;
        if turned && !outbound { dipped = true; }
        if turned && dipped && outbound && rn >= r_turn - 0.1 { break; }
    }
    low
}

impl Rb {
    /// the far flip's parameters as stored in star["ff"]
    pub(crate) fn ff_par_of(ff: &V) -> FfPar {
        FfPar { r_far: ff.gk("r_far").f(), r_p: ff.gk("r_p").f(), s0: ff.gk("s0").f(), sense: ff.gk("sense").f(),
                a_hold: ff.gk("a_hold").f(), a_trig: ff.gk("a_trig").f(), mu: ff.gk("mu").f() }
    }

    /// PLAN a far flip for C toward `sense` (star["sense"]) with the CATCH's held orbit a_hold: the far points from
    /// FF_R_MAX inward, the first whose predicted path passes -> Ok(star["ff"] dict, armed at stage "raise"), else
    /// Err(the reason of the far point that came closest, with its numbers).
    pub(crate) fn ff_plan(&mut self, w: &V, sense: f64, a_hold: f64) -> Result<V, String> {
        let ids = w.gk("ids").iter_vec();
        let cv = V::s("C");
        if !ids.contains(&cv) {
            return Err("C is gone".into());
        }
        let st = self.part(w, 0).pt();
        let mu = st.m;
        let (xs, vs) = (st.xyz(), st.vxyz());
        let kc = self.id_index(w, &cv);
        let pc = self.part(w, kc).pt();
        let (r, v) = (sub3(pc.xyz(), xs), sub3(pc.vxyz(), vs));
        let m = pc.m;
        let a_team = self.team_k(w) * F_LASER / np::pymax(m, 1e-12) * DIVE_EFF;     // (call-p: 3 with ship P)
        let a_plan = a_team * FF_EFF;
        let rho = np::hypot2(r[0], r[1]);
        let lz = r[0] * v[1] - r[1] * v[0];
        let s0 = if lz != 0.0 { lz.signum() } else { -sense };
        let r_p = np::pymin(np::pymax(rho, FF_RP_MIN), FF_RP_MAX);
        let mut others: Vec<(String, V3, V3, f64)> = Vec::new();
        for (k, nm) in ids.iter().enumerate() {
            let n = nm.pystr();
            if k == 0 || n == "C" || self.kind(nm).as_str() != "moon" { continue; }
            let po = self.part(w, k).pt();
            others.push((n, sub3(po.xyz(), xs), sub3(po.vxyz(), vs), po.r));
        }
        let mut best: Option<(f64, FfSim, f64)> = None;          // (lowest point reached, sim, r_far)
        let r_lo = np::pymax(FF_R_MIN, rho + 1.0);
        let mut r_far = FF_R_MAX;
        while r_far >= r_lo - 1e-9 {
            let par = FfPar { r_far, r_p, s0, sense, a_hold, a_trig: a_plan, mu };
            let sim = ff_simulate(&par, a_plan, r, v, &others, pc.r);
            if sim.ok {
                let ff = dict! {"stage" => "raise", "r_far" => r_far, "r_p" => r_p, "s0" => s0, "sense" => sense,
                    "a_hold" => a_hold, "a_trig" => a_plan, "mu" => mu, "a_team" => a_team,
                    "p_low" => V::list(sim.low.iter().map(|x| V::F(if x.is_finite() { *x } else { -1.0 })).collect()),
                    "p_t" => V::list(sim.t.iter().map(|x| V::F(*x)).collect()),
                    "p_dv" => V::list(sim.dv.iter().map(|x| V::F(*x)).collect()),
                    "p_far" => sim.far, "p_total" => sim.total, "inbound_seen" => false,
                    "low" => V::list(vec![V::F(-1.0); 4]), "far" => 0.0, "dv" => V::list(vec![V::F(0.0); 4])};
                return Ok(ff);
            }
            let lowest = sim.low.iter().cloned().filter(|x| x.is_finite()).fold(f64::INFINITY, f64::min);
            if best.as_ref().map(|b| lowest > b.0).unwrap_or(true) {
                best = Some((lowest, sim, r_far));
            }
            r_far -= FF_R_STEP;
        }
        let g_far = mu / (FF_R_MAX * FF_R_MAX);
        match best {
            Some((_, sim, rf)) => Err(format!("best try far point {:.2}: {} (team push {:.3} planned at {:.0} % = {:.3}, gravity at r {:.1} {:.3})",
                rf, sim.why, a_team, FF_EFF * 100.0, a_plan, FF_R_MAX, g_far)),
            None => Err(format!("no far point to try (C at r {rho:.2})")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn circ(r: f64, mu: f64, s: f64) -> (V3, V3) { ([r, 0.0, 0.0], [0.0, s * (mu / r).sqrt(), 0.0]) }

    #[test]
    fn apsis_formula() {
        // circular r 2.55 -> far point 6.0: the textbook transfer speed
        let mu = 1.0;
        let vt = vt_for_apsis(2.55, 0.0, 6.0, mu).unwrap();
        let a = 0.5 * (2.55 + 6.0);
        assert!((vt - (mu * (2.0 / 2.55 - 1.0 / a)).sqrt()).abs() < 1e-9);
        let vlow = vt_for_apsis(6.0, 0.0, 2.55, mu).unwrap();
        assert!((vlow * 6.0 - vt * 2.55).abs() < 1e-9);
    }

    #[test]
    fn direct_prediction() {
        // the brake-through at half the push: a light C turns quickly (little sink), a heavy one falls far
        let mu = 1.0;
        let (r, v) = circ(2.55, mu, 1.0);
        for mx in [1.0, 2.0, 5.0, 10.0, 17.0] {
            let a = 2.0 * F_LASER / (3e-5 * mx) * DIVE_EFF;
            let low = ff_direct_low(r, v, mu, a, a * FF_EFF, STAR_HOLD_A, -1.0);
            eprintln!("direct {mx} x: lowest r {low:.2}");
            if mx == 1.0 { assert!(low > NOGO_R + HOLE_BRAKE_GUARD + FF_PREFER); }
            if mx == 17.0 { assert!(low < NOGO_R); }
        }
    }

    #[test]
    fn plan_light_and_heavy() {
        let mu = 1.0;
        let (r, v) = circ(2.55, mu, 1.0);
        for mx in [1.0, 5.0, 17.0, 21.0, 40.0, 60.0, 80.0] {
            let m = 3e-5 * mx;
            let a_team = 2.0 * F_LASER / m * DIVE_EFF;
            let par = FfPar { r_far: 6.0, r_p: 2.55, s0: 1.0, sense: -1.0, a_hold: STAR_HOLD_A, a_trig: a_team * FF_EFF, mu };
            let s = ff_simulate(&par, a_team * FF_EFF, r, v, &[], 0.075);
            eprintln!("{mx} x: ok {} why {} low {:?} t {:?} dv {:?} far {:.2} total {:.1}", s.ok, s.why, s.low, s.t, s.dv, s.far, s.total);
            if mx <= 40.0 { assert!(s.ok, "{mx}: {}", s.why); }
            if s.ok { assert!(s.far <= FF_WALL && s.far > 5.5); }
        }
    }
}

#[cfg(test)]
mod trace {
    use super::*;
    /// a step-by-step print of one predicted far flip (FF_MX = C's mass in start masses): cargo test trace_light -- --ignored --nocapture
    #[test]
    #[ignore]
    fn trace_light() {
        let mu = 1.0;
        let (mut x, mut v) = ([2.55, 0.0, 0.0], [0.0, (mu / 2.55f64).sqrt(), 0.0]);
        let mx: f64 = std::env::var("FF_MX").ok().and_then(|x| x.parse().ok()).unwrap_or(1.0); let a_team = 2.0 * F_LASER / (3e-5 * mx) * DIVE_EFF;
        let p = FfPar { r_far: 6.0, r_p: 2.55, s0: 1.0, sense: -1.0, a_hold: STAR_HOLD_A, a_trig: a_team * FF_EFF, mu };
        let mut st = FfStage::Raise; let mut inb = false; let dt = FF_SIM_DT; let mut t = 0.0; let mut k = 0;
        while t < 150.0 {
            let tgt = ff_target(&p, st, x, v); let err = sub3(tgt, v); let en = norm3(err);
            if let Some(ns) = ff_next(&p, st, &mut inb, x, v, en) { eprintln!("t {t:.2} {} -> {} r {:.3} v {:?}", st.name(), ns.name(), norm3(x), v); st = ns; if st == FfStage::Done { break; } continue; }
            let a_thr = if en > 1e-12 { scale3(err, np::pymin(a_team * FF_EFF, en / dt) / en) } else { [0.0; 3] };
            let rn = norm3(x); let g = scale3(x, -mu / (rn * rn * rn));
            v = add3(v, scale3(add3(g, a_thr), dt)); x = add3(x, scale3(v, dt)); t += dt; k += 1;
            if k % 50 == 0 { let (rho, _, _, vr, vt) = ff_frame(x, v); eprintln!("t {t:.2} {} r {rho:.3} vr {vr:.3} vt {vt:.3} need {en:.4} tgt {:?}", st.name(), tgt); }
        }
    }
}
