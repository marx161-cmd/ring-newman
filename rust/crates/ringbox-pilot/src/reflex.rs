//! SHIPP-FIX 4 (2026-11-26): ship P's per-frame SAFETY REFLEX. (Not "the rescuer": the operator's rescuer is a
//! different idea, rescuing moons.) The planner thinks in windows of seconds and only ever plans from a start state;
//! nothing between plans looked at the REAL ship. The reflex does, every frame, and takes the pad over in two cases:
//!   OUT   beyond the box wall (out_r) and moving outward: the nose against the outward drift, full thrust + boost,
//!         until the ship is coming back (radial speed inward); then the pilot replans from the real state.
//!   HOLE  the ship's predicted COAST low point within look_su sim units is under low_r (the no-go radius is 1.05): a
//!         SIDEWAYS burn (prograde, across the radius) that raises the low point -- a straight brake does not work
//!         there (inside r ~0.82 the hole out-pulls the main drive 1.5); it lets go once the coast low point is above
//!         low_ok; then the pilot replans.
//! A running plan the real ship follows (within trust_gap) whose own path stays clear (outside plan_floor = the
//! no-go radius; inside out_r + out_soft) is trusted: the reflex does not
//! fire in normal flying. It overrides the pad only while its condition holds, logs once on take-over and once on
//! let-go, and counts its uses. Off by default (= the pilot as before); the host switches it on (set_reflex).
use crate::model::*;
use crate::plan::Plan;
use crate::snap::Snap;

#[derive(Clone, Copy, Debug)]
pub struct ReflexCfg {
    pub on: bool,
    /// OUT fires beyond this distance from the hole (ringbox units; the host's WALL_R) ...
    pub out_r: f64,
    /// ... when moving outward faster than this (su / su)
    pub out_vr: f64,
    /// a trusted plan may go this far beyond out_r (the wall's full depth, WALL_SOFT)
    pub out_soft: f64,
    /// OUT lets go once the ship comes back at least this fast (su / su, inward)
    pub back_vr: f64,
    /// HOLE fires when the coast low point (within look_su) is under this (ringbox units; no-go 1.05)
    pub low_r: f64,
    /// HOLE lets go once the coast low point is above this
    pub low_ok: f64,
    /// a trusted plan may pass the hole down to this (the planner's own no-go radius, NOGO_R: its plans DO go under
    /// low_r -- measured 1.08 .. 1.22 in clean flying -- and must not trip the reflex)
    pub plan_floor: f64,
    /// how far ahead the coast is looked at (sim units)
    pub look_su: f64,
    /// the running plan is trusted while the real ship is within this of it (ringbox units)
    pub trust_gap: f64,
    /// a reflex that has not reached its goal after this long (real s) lets go anyway (counted as gave_up)
    pub max_s: f64,
}

impl Default for ReflexCfg {
    fn default() -> Self {
        ReflexCfg { on: false, out_r: 6.3, out_vr: 0.02, out_soft: 0.6, back_vr: 0.02, low_r: 1.3, low_ok: 1.45, plan_floor: 1.05, look_su: 1.5,
                    trust_gap: 0.3, max_s: 8.0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind { Out, Hole }

impl Kind {
    pub fn name(self) -> &'static str { match self { Kind::Out => "out", Kind::Hole => "hole" } }
}

/// the reflex's realized record (Stats.reflex)
#[derive(Clone, Debug, Default)]
pub struct ReflexStats {
    pub uses_out: usize,
    pub uses_hole: usize,
    pub s_out: f64,
    pub s_hole: f64,
    pub gave_up: usize,
    /// every use: (start t, kind, s, r at start, speed at start, r at the end, extreme r reached)
    pub log: Vec<(f64, &'static str, f64, f64, f64, f64, f64)>,
}

impl ReflexStats {
    pub fn json(&self) -> serde_json::Value {
        let r = |x: f64| (x * 1e4).round() / 1e4;
        serde_json::json!({"uses_out": self.uses_out, "uses_hole": self.uses_hole, "s_out": r(self.s_out), "s_hole": r(self.s_hole),
            "gave_up": self.gave_up,
            "log": self.log.iter().map(|(t, k, s, r0, v0, r1, rx)| serde_json::json!([r(*t), k, r(*s), r(*r0), r(*v0), r(*r1), r(*rx)])).collect::<Vec<_>>()})
    }
}

/// the reflex flying now
#[derive(Clone, Copy, Debug)]
pub struct Active {
    pub kind: Kind,
    pub t0: f64,
    pub r0: f64,
    pub v0: f64,
    /// the extreme radius reached (OUT: the largest, HOLE: the smallest)
    pub r_ext: f64,
}

/// the ship rel. the hole: (x, v, r, radial speed)
pub fn rel(snap: &Snap, s: &Ship) -> Option<(V3, V3, f64, f64)> {
    let st = snap.bodies.iter().find(|b| b.star)?;
    let x = sub(s.x, st.x);
    let v = sub(s.v, st.v);
    let r = norm(x);
    Some((x, v, r, if r > 1e-9 { dot(x, v) / r } else { 0.0 }))
}

/// the ship's COAST (no thrust) low point from the hole over the next look_su sim units (ringbox units)
pub fn coast_low(snap: &Snap, s: &Ship, look_su: f64) -> f64 {
    let h = snap.su_per_s * DT;
    if !(h > 0.0) { return f64::INFINITY; }
    let n = ((look_su / h).ceil() as usize).clamp(1, 2000);
    let tr = crate::predict::predict(snap, n);
    let (mut x, mut v) = (s.x, s.v);
    let mut low = norm(sub(x, tr.p(0, tr.star)));
    for i in 0..n {
        v = axpy(v, tr.h, tr.grav(i, x));
        x = axpy(x, tr.h, v);
        low = low.min(norm(sub(x, tr.p(i + 1, tr.star))));
    }
    low
}

/// is the running plan trusted: the real ship within trust_gap of it now, and its own path over the look-ahead clear of
/// the condition (HOLE: never under plan_floor; OUT: never beyond out_r + out_soft)
pub fn plan_trusted(cfg: &ReflexCfg, snap: &Snap, s: &Ship, p: &Plan, now: f64, kind: Kind) -> bool {
    let Some((xr, ..)) = crate::autopilot::plan_ref(p, now) else { return false };
    if norm(sub(s.x, xr)) > cfg.trust_gap { return false; }
    let Some(st) = snap.bodies.iter().find(|b| b.star) else { return false };
    let h = snap.su_per_s * DT;
    let n = if h > 0.0 { (cfg.look_su / h).ceil() as usize } else { 0 };
    let i0 = ((now - p.t0) / DT).floor().max(0.0) as usize;
    // the hole barely moves over a second or two: its place now (+ its speed) is enough here
    for j in 0..=n {
        let i = i0 + j;
        if i >= p.xs.len() { break; }
        let c = axpy(st.x, j as f64 * h, st.v);
        let r = norm(sub(p.xs[i], c));
        match kind {
            Kind::Hole => if r < cfg.plan_floor { return false; },
            Kind::Out => if r > cfg.out_r + cfg.out_soft { return false; },
        }
    }
    true
}

fn dbg() -> bool { std::env::var("RINGBOX_REFLEX_DBG").map(|v| v == "1").unwrap_or(false) }

/// which reflex the ship needs now (None = none); plan = the running plan (a trusted one silences the reflex)
pub fn want(cfg: &ReflexCfg, snap: &Snap, s: &Ship, plan: Option<&Plan>, now: f64) -> Option<Kind> {
    let (_, _, r, vr) = rel(snap, s)?;
    if r > cfg.out_r && vr > cfg.out_vr && !plan.map(|p| plan_trusted(cfg, snap, s, p, now, Kind::Out)).unwrap_or(false) {
        return Some(Kind::Out);
    }
    // the coast low point is only worth predicting on the way in, or already low
    if (vr < 0.0 || r < cfg.low_ok) && coast_low(snap, s, cfg.look_su) < cfg.low_r
        && !plan.map(|p| plan_trusted(cfg, snap, s, p, now, Kind::Hole)).unwrap_or(false) {
        if dbg() {
            let gap = plan.and_then(|p| crate::autopilot::plan_ref(p, now)).map(|q| norm(sub(s.x, q.0)));
            let st = snap.bodies.iter().find(|b| b.star).map(|b| b.x).unwrap_or([0.0; 3]);
            let pmin = plan.map(|p| { let i0 = ((now - p.t0) / DT).floor().max(0.0) as usize;
                                      p.xs.iter().skip(i0).take(200).map(|x| norm(sub(*x, st))).fold(f64::INFINITY, f64::min) });
            eprintln!("REFLEXDBG t {now:.2} r {r:.3} vr {vr:.3} coast_low {:.3} plan {} gap {gap:?} plan_min_r {pmin:?}", coast_low(snap, s, cfg.look_su), plan.is_some());
        }
        return Some(Kind::Hole);
    }
    None
}

/// has the active reflex reached its goal
pub fn done(cfg: &ReflexCfg, snap: &Snap, s: &Ship, kind: Kind) -> bool {
    let Some((_, _, r, vr)) = rel(snap, s) else { return true };
    match kind {
        Kind::Out => vr < -cfg.back_vr,
        Kind::Hole => (vr > 0.0 && r > cfg.low_ok) || coast_low(snap, s, cfg.look_su) > cfg.low_ok,
    }
}

/// the thrust direction the reflex wants (world, unit)
pub fn burn_dir(cfg: &ReflexCfg, snap: &Snap, s: &Ship, kind: Kind) -> V3 {
    let Some((x, v, r, vr)) = rel(snap, s) else { return s.fw };
    let rh = sc(x, 1.0 / r.max(1e-9));
    let vt = sub(v, sc(rh, vr));
    match kind {
        Kind::Out => {
            // come back: an inward drift of a few back_vr, the sideways motion kept up to the circular speed there
            let vc = (1.0 / r.max(1e-6)).sqrt();
            let vtn = norm(vt);
            let keep = if vtn > vc { sc(vt, vc / vtn) } else { vt };
            let want = add(sc(rh, -3.0 * cfg.back_vr.max(0.02)), keep);
            let d = unit(sub(want, v));
            if norm(d) > 0.5 { d } else { sc(rh, -1.0) }
        }
        Kind::Hole => {
            // SIDEWAYS: prograde across the radius (more angular momentum = a higher low point); a straight fall has
            // no sideways motion -- then any direction across the radius
            if norm(vt) > 0.05 { unit(vt) } else {
                let mut d = cross(rh, s.up);
                if norm(d) < 1e-3 { d = cross(rh, s.rt); }
                unit(d)
            }
        }
    }
}

/// the reflex's pad: the nose onto the burn direction, full thrust along it (main drive / reverse + the sideways and
/// vertical thrusters while the nose turns), boost once the nose is on it (track_ff's own boost rule)
pub fn pad(s: &Ship, d: V3) -> Pad {
    track_ff(s, s.x, s.v, sc(d, 4.0), Aim::Dir(d), [0.0; 3], [0.0; 3], DT)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snap::Body;

    fn snap_with(x: V3, v: V3) -> (Snap, Ship) {
        let st = Body { name: "star".into(), star: true, x: [0.0; 3], v: [0.0; 3], m: 1.0, r: 0.3 };
        let s = Ship { x, v, fw: [1.0, 0.0, 0.0], rt: [0.0, -1.0, 0.0], up: [0.0, 0.0, 1.0], om: [0.0; 3], boost_t: -1e9, boost_until: -1e9, now: 0.0 };
        (Snap { t: 0.0, su_per_s: 0.6, bodies: vec![st], ship: Some(s.clone()), ..Default::default() }, s)
    }

    #[test]
    fn fires_only_when_needed() {
        let cfg = ReflexCfg { on: true, ..Default::default() };
        // a circular orbit at r 3.5: nothing
        let (sn, s) = snap_with([3.5, 0.0, 0.0], [0.0, (1.0f64 / 3.5).sqrt(), 0.0]);
        assert_eq!(want(&cfg, &sn, &s, None, 0.0), None);
        // outside the wall, moving out: OUT, and its burn points back in
        let (sn, s) = snap_with([7.0, 0.0, 0.0], [0.3, 0.2, 0.0]);
        assert_eq!(want(&cfg, &sn, &s, None, 0.0), Some(Kind::Out));
        assert!(burn_dir(&cfg, &sn, &s, Kind::Out)[0] < -0.5);
        // outside the wall but already coming back: nothing
        let (sn, s) = snap_with([7.0, 0.0, 0.0], [-0.1, 0.2, 0.0]);
        assert_eq!(want(&cfg, &sn, &s, None, 0.0), None);
        // falling at the hole with little sideways speed: HOLE, and its burn is sideways (prograde)
        let (sn, s) = snap_with([2.0, 0.0, 0.0], [-0.9, 0.1, 0.0]);
        assert_eq!(want(&cfg, &sn, &s, None, 0.0), Some(Kind::Hole));
        let d = burn_dir(&cfg, &sn, &s, Kind::Hole);
        assert!(d[1] > 0.99, "{d:?}");
        // a sideways burn raises the coast low point (the brake does not need to win against the hole)
        let low0 = coast_low(&sn, &s, cfg.look_su);
        let (sn2, s2) = snap_with([2.0, 0.0, 0.0], [-0.9, 0.9, 0.0]);
        assert!(coast_low(&sn2, &s2, cfg.look_su) > low0 + 0.3);
    }
}
