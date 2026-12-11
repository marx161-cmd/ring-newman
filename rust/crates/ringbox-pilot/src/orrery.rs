//! 2026-11-25 ring_newman (shader-backdrop shaders/ring_newman.mp/TODO.md, NEXT VERSION item 4): the ORRERY layer.
//! The host hands the pilot APPOINTMENTS: "at this moment a line-up of two orrery bodies is seen from along this
//! curve, looking back along it". Pre-baked and lensed on the host side (tools/ring_tubes: the light of a line-up
//! traced round the hole); the pilot knows nothing about the orrery, pairs or light bending -- it only gets places
//! worth being at on a drum hit, as extra waypoints (plan.rs cands) and extra fly events (here), next to its own.
//!
//! One appointment = one tube at one drum hit: K points along the light's path (ringbox world, su), how they move
//! (su / s), and per point the distance from the centre line at which the two discs TOUCH from outside (x_out) / the
//! smaller one is just fully in front of or inside the bigger one (x_in), and the bigger disc's apparent radius.
//! Events, PILOT's pair moments: outer contact (C1 / C4), inner contact (C2 / C3), the closest pass (MID) -- found on
//! the flight's straight-line motion relative to the tube round the hit (+-WIN s).
use crate::events::{Ev, Kind, CONE};
use crate::model::*;
use crate::predict::Track;

/// how far round its drum hit an appointment is looked at (s): the tube's motion is taken as straight in here
pub const WIN: f64 = 0.2;
/// event weights (events.rs moment_w: C1 / C4 / MID 1.0, C2 / C3 0.6)
pub const W_OUT: f64 = 1.0;
pub const W_IN: f64 = 0.6;
pub const W_MID: f64 = 1.0;
/// apparent radius (rad) at which a line-up counts half (look.rs FRAME_RHO0: "close enough to matter")
pub const RHO0: f64 = 0.035;
/// waypoint candidates per drum hit (the best by size x reach)
pub const CANDS: usize = 6;
/// 2026-11-25 (user: "is there a max targets? we shouldn't cap that"): the host may lift the cap (0 = none)
static CANDS_CAP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(CANDS);
pub fn set_cands_cap(n: usize) { CANDS_CAP.store(n, std::sync::atomic::Ordering::Relaxed); }
pub fn cands_cap() -> usize { CANDS_CAP.load(std::sync::atomic::Ordering::Relaxed) }
/// keep waypoints out of the hole's no-go zone (ringbox-core sim/hole.rs NOGO_R 1.05) with a margin
pub const NOGO: f64 = 1.25;

/// two hit times closer than this are the same drum hit seen at two ticks (s)
pub const SAME_HIT_S: f64 = 0.04;

#[derive(Clone, Debug, Default)]
pub struct Appt {
    /// the drum hit: s from the window start (Req) / absolute pilot time (Autopilot's store)
    pub t: f64,
    pub pts: Vec<V3>,
    pub vel: Vec<V3>,
    pub x_out: Vec<f64>,
    pub x_in: Vec<f64>,
    pub size: Vec<f64>,
    /// the host's weight (1 = plain)
    pub w: f64,
    pub id: u32,
}

/// the stored appointments (absolute time) for a plan window starting at `now`: each one moved ONTO its drum hit
/// (hits = s from now, weight; the nearest within SAME_HIT_S), so its events fall exactly on the hit the planner
/// scores; those without a hit in the window are left out.
pub fn snap_to_hits(appts: &[Appt], now: f64, hits: &[(f64, f64)]) -> Vec<Appt> {
    let mut out = vec![];
    for a in appts {
        let t = a.t - now;
        let Some(h) = hits.iter().map(|h| h.0).min_by(|p, q| (p - t).abs().partial_cmp(&(q - t).abs()).unwrap_or(std::cmp::Ordering::Equal)) else { continue };
        if (h - t).abs() > SAME_HIT_S { continue; }
        let mut b = a.clone();
        b.t = h;
        out.push(b);
    }
    out
}

/// the tube at its nearest point to x
pub struct Near { pub c: V3, pub tan: V3, pub vel: V3, pub x_out: f64, pub x_in: f64, pub size: f64, pub d: f64 }

pub fn near(a: &Appt, x: V3) -> Option<Near> {
    let n = a.pts.len();
    if n < 2 || a.vel.len() != n || a.x_out.len() != n || a.x_in.len() != n || a.size.len() != n { return None; }
    let mut best: Option<(f64, usize, f64)> = None;
    for j in 0..n - 1 {
        let (p0, p1) = (a.pts[j], a.pts[j + 1]);
        let d = sub(p1, p0);
        let l2 = dot(d, d);
        if l2 < 1e-18 { continue; }
        let u = (dot(sub(x, p0), d) / l2).clamp(0.0, 1.0);
        let q = axpy(p0, u, d);
        let dist = norm(sub(x, q));
        if best.map(|b| dist < b.0).unwrap_or(true) { best = Some((dist, j, u)); }
    }
    let (d, j, u) = best?;
    let lerp = |v: &Vec<f64>| v[j] + u * (v[j + 1] - v[j]);
    let lv = |v: &Vec<V3>| axpy(v[j], u, sub(v[j + 1], v[j]));
    Some(Near { c: lv(&a.pts), tan: unit(sub(a.pts[j + 1], a.pts[j])), vel: lv(&a.vel), x_out: lerp(&a.x_out), x_in: lerp(&a.x_in),
                size: lerp(&a.size), d })
}

#[inline] pub fn size_w(rho: f64) -> f64 { rho * rho / (rho * rho + RHO0 * RHO0) }

/// the fly events of the appointments along a flown path (steps 0..=end; fws = the nose per step)
pub fn events(appts: &[Appt], xs: &[V3], fws: &[V3], end: usize) -> Vec<Ev> {
    let mut out = vec![];
    let end = end.min(xs.len().saturating_sub(1)).min(fws.len().saturating_sub(1));
    if end < 2 { return out; }
    for a in appts {
        let fi = a.t / DT;
        if fi < 1.0 || fi > (end - 1) as f64 { continue; }
        let i = fi.floor() as usize;
        let f = fi - i as f64;
        let x = axpy(xs[i], f, sub(xs[i + 1], xs[i]));
        let v = sc(sub(xs[i + 1], xs[i]), 1.0 / DT);
        let Some(nr) = near(a, x) else { continue };
        // seen looking BACK along the light's path; the picture's short half side ~ the pilot's cone
        if angle(fws[i], sc(nr.tan, -1.0)) > CONE + nr.size { continue; }
        if crate::look::ring_blocked_dir(x, sc(nr.tan, -1.0), [0.0; 3]) { continue; }     // seen through the ring: not seen
        // BIG COUNTS MORE (2026-11-25, user: "rewarding size of the outside orrery events is kinda important"): on top of
        // the saturating size_w, up to x (1 + bonus) for a line-up as big as a quarter of the screen; too big loses
        let w0 = a.w * size_w(nr.size) * big_bonus(nr.size) * crate::look::too_big(nr.size.min(1.0).sin());
        if w0 < 1e-3 { continue; }
        // the ship relative to the tube's centre line, across the light's direction, straight round the hit
        let perp = |q: V3| sub(q, sc(nr.tan, dot(q, nr.tan)));
        let (r0, vr) = (perp(sub(x, nr.c)), perp(sub(v, nr.vel)));
        let (aa, bb, cc) = (dot(vr, vr), 2.0 * dot(r0, vr), dot(r0, r0));
        let mut push = |s: f64, w: f64, d: f64| {
            if s.abs() <= WIN { out.push(Ev { t: a.t + s, kind: Kind::Orr, w: w0 * w, a: usize::MAX, b: usize::MAX, d }); }
        };
        if aa < 1e-12 {
            // no relative motion: the picture stands; inside the outer contact it counts as the standing moment
            if cc.sqrt() <= nr.x_out { push(0.0, W_MID, cc.sqrt()); }
            continue;
        }
        let s_min = -bb / (2.0 * aa);
        let d_min = (cc - bb * bb / (4.0 * aa)).max(0.0).sqrt();
        if d_min <= nr.x_out { push(s_min, W_MID, d_min); }
        for (rad, w) in [(nr.x_out, W_OUT), (nr.x_in, W_IN)] {
            let disc = bb * bb - 4.0 * aa * (cc - rad * rad);
            if disc <= 0.0 || rad <= 1e-9 { continue; }
            let sq = disc.sqrt();
            push((-bb - sq) / (2.0 * aa), w, rad);
            push((-bb + sq) / (2.0 * aa), w, rad);
        }
    }
    out
}

/// waypoint candidates for the drum hit at step i: (point, look direction, guess), best first, at most CANDS.
/// xb = the ship's coast position there, reach = how far a waypoint may lie from it, st = the hole (star) position
pub fn cands(appts: &[Appt], i: usize, xb: V3, reach: f64, st: V3) -> Vec<(V3, V3, f64)> {
    let mut out: Vec<(V3, V3, f64)> = vec![];
    for a in appts {
        if ((a.t / DT).round() as i64 - i as i64).abs() > 1 { continue; }
        let Some(nr) = near(a, xb) else { continue };
        let look = sc(nr.tan, -1.0);
        let off = sub(xb, nr.c);
        let side = unit(sub(off, sc(nr.tan, dot(off, nr.tan))));
        // on the centre line (the full overlap) and on the outer contact on the ship's side (the first touch)
        for (p, k) in [(nr.c, W_MID), (axpy(nr.c, nr.x_out, side), W_OUT)] {
            let d = norm(sub(p, xb));
            if d > reach || norm(sub(p, st)) < NOGO { continue; }
            out.push((p, look, a.w * size_w(nr.size) * k / (1.0 + d / reach.max(1e-6))));
        }
    }
    out.sort_by(|p, q| q.2.partial_cmp(&p.2).unwrap_or(std::cmp::Ordering::Equal));
    let cap = cands_cap();
    if cap > 0 { out.truncate(cap); }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tube() -> Appt {
        // a straight tube along +x through the origin, standing still; touch at 0.10, inner contact at 0.04
        let n = 5;
        Appt { t: 1.0, pts: (0..n).map(|k| [k as f64 - 2.0, 0.0, 0.0]).collect(), vel: vec![[0.0; 3]; n], x_out: vec![0.10; n],
               x_in: vec![0.04; n], size: vec![0.2; n], w: 1.0, id: 1 }
    }

    #[test]
    fn crossing_gives_five_moments_on_time() {
        // the ship crosses the tube sideways (+y) at 1 su / s, on the centre line exactly at the hit, nose looking back along -x
        let a = tube();
        let n = 120;
        let xs: Vec<V3> = (0..=n).map(|i| [0.5, (i as f64 * DT - 1.0) * 1.0, 0.0]).collect();
        let fws = vec![[-1.0, 0.0, 0.0]; n + 1];
        let ev = events(&[a], &xs, &fws, n);
        let mut ts: Vec<f64> = ev.iter().map(|e| e.t).collect();
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(ts.len(), 5, "{ts:?}");
        for (got, want) in ts.iter().zip([0.90, 0.96, 1.00, 1.04, 1.10]) { assert!((got - want).abs() < 1e-6, "{got} vs {want}"); }
    }

    #[test]
    fn appointments_snap_onto_their_hit() {
        let mut a = tube(); a.t = 101.013;                       // stored at absolute time; the hit now reads 1.02 s ahead
        let mut far = tube(); far.t = 103.5;                     // no hit near it
        let got = snap_to_hits(&[a, far], 100.0, &[(0.5, 1.0), (1.02, 1.0), (2.0, 1.0)]);
        assert_eq!(got.len(), 1);
        assert!((got[0].t - 1.02).abs() < 1e-12);
    }

    #[test]
    fn spin_and_range_costs() {
        use crate::plan::{range_cost, spin_cost};
        let free = 90f64.to_radians();
        let turn = |dps: f64| -> Vec<V3> { (0..=60).map(|i| { let a = (dps.to_radians()) * i as f64 * DT; [a.cos(), a.sin(), 0.0] }).collect() };
        assert_eq!(spin_cost(&turn(60.0), free), 0.0);                    // a calm pan is free
        assert!((spin_cost(&turn(180.0), free) - 1.0).abs() < 1e-6);      // twice the free rate: 1 per step
        assert!((spin_cost(&turn(720.0), free) - 9.0).abs() < 1e-6);      // a whip: capped
        assert_eq!(range_cost([5.0, 5.9, 4.2].into_iter(), 5.0, 1.0), 0.0);
        use crate::plan::nogo_cost;
        assert_eq!(nogo_cost([1.2, 3.0].into_iter(), 1.05), 0.0);                 // outside: free
        assert!((nogo_cost([0.5, 2.0].into_iter(), 1.05) - 1.5).abs() < 1e-12);   // one of two steps deep inside: 1 (deepest) + 0.5 (mean)
        // one step half-deep in a long window still costs at least its depth (the deepest step is not diluted)
        let mut long = vec![3.0; 1079];
        long.push(1.05 - 0.5 * crate::plan::NOGO_SOFT);
        assert!((nogo_cost(long.into_iter(), 1.05) - (0.5 + 0.5 / 1080.0)).abs() < 1e-12);
        assert!((range_cost([2.0, 2.0].into_iter(), 5.5, 1.0) - 2.5).abs() < 1e-12);
    }

    #[test]
    fn looking_away_sees_nothing() {
        let a = tube();
        let n = 120;
        let xs: Vec<V3> = (0..=n).map(|i| [0.5, i as f64 * DT - 1.0, 0.0]).collect();
        let fws = vec![[1.0, 0.0, 0.0]; n + 1];
        assert!(events(&[a], &xs, &fws, n).is_empty());
    }

    #[test]
    fn candidates_sit_on_the_tube_and_look_back_along_it() {
        let a = tube();
        let c = cands(&[a], 60, [0.5, 0.3, 0.0], 1.0, [0.0, 50.0, 0.0]);
        assert_eq!(c.len(), 2);
        assert!(c.iter().any(|(p, _, _)| norm(sub(*p, [0.5, 0.0, 0.0])) < 1e-9));
        assert!(c.iter().any(|(p, _, _)| norm(sub(*p, [0.5, 0.10, 0.0])) < 1e-9));
        for (_, l, _) in &c { assert!(norm(sub(*l, [-1.0, 0.0, 0.0])) < 1e-9); }
    }
}

// ------------------------------------------------------------------------------------ the OUTSIDE BODIES themselves
// 2026-11-25 (user: "let's reward them right away"): the host hands over where the outside orrery's bodies ARE for the
// next seconds (ringbox world, sampled; they are pictures to the ship: no gravity, no collision). A FLY-BY = the moment
// a body is closest, seen on screen, not behind the hole or the ring: a fly event (kind "orr") worth
// out_w x rho^2 / (rho^2 + OUT_RHO0^2) x too_big -- so the bigger on screen the better, up to about a quarter of it.
// They are also a look target ("out", look.rs). Straight lines of sight (no light bending: near the ship, far from
// the hole, that is close enough; what is behind the hole is simply not counted).
#[derive(Clone, Debug)]
pub struct OutBody { pub r: f64, pub pos: Vec<V3> }
#[derive(Clone, Debug)]
pub struct Outside { pub t0: f64, pub dt: f64, pub bodies: Vec<OutBody> }
impl Outside {
    /// the body's place at absolute pilot time t (None outside the sampled span)
    pub fn at(&self, b: &OutBody, t: f64) -> Option<V3> {
        let u = (t - self.t0) / self.dt.max(1e-9);
        if u < 0.0 || b.pos.len() < 2 || u > (b.pos.len() - 1) as f64 { return None; }
        let j = (u.floor() as usize).min(b.pos.len() - 2);
        Some(axpy(b.pos[j], u - j as f64, sub(b.pos[j + 1], b.pos[j])))
    }
}
static OUT: std::sync::Mutex<Option<std::sync::Arc<Outside>>> = std::sync::Mutex::new(None);
pub fn set_outside(o: Option<Outside>) { if let Ok(mut g) = OUT.lock() { *g = o.map(std::sync::Arc::new); } }
pub fn outside() -> Option<std::sync::Arc<Outside>> { OUT.lock().ok().and_then(|g| g.clone()) }
/// (a fly-by's weight, the line-ups' size bonus); 0 = off
static OUT_W: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BIG_BONUS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub fn set_outside_reward(w: f64, bonus: f64) {
    OUT_W.store(w.max(0.0).to_bits(), std::sync::atomic::Ordering::Relaxed);
    BIG_BONUS.store(bonus.max(0.0).to_bits(), std::sync::atomic::Ordering::Relaxed);
}
pub fn outside_reward() -> [f64; 2] {
    [f64::from_bits(OUT_W.load(std::sync::atomic::Ordering::Relaxed)), f64::from_bits(BIG_BONUS.load(std::sync::atomic::Ordering::Relaxed))]
}
/// apparent radius (rad) at which a fly-by is worth half; smaller than OUT_MIN_RHO = no event
pub const OUT_RHO0: f64 = 0.12;
pub const OUT_MIN_RHO: f64 = 0.03;
#[inline] pub fn big_bonus(rho: f64) -> f64 { 1.0 + outside_reward()[1] * (rho / (0.25 * crate::look::SCREEN_HALF)).clamp(0.0, 1.0) }
#[inline] pub fn out_w(rho: f64) -> f64 { rho * rho / (rho * rho + OUT_RHO0 * OUT_RHO0) * crate::look::too_big(rho.min(1.0).sin()) }

/// 2026-11-25 REPOSITION (the user's point 2, new moves): the best line-ups of the NEXT window (FAR_N of them, absolute
/// pilot time, 6..12 s ahead), set by the executor with every request. A flight earns a small PROSPECT for ending its
/// window on the way to one (plan.rs), and the planner offers a burn toward each (the "reposition" move).
pub const FAR_N: usize = 8;
static FAR: std::sync::Mutex<Option<std::sync::Arc<Vec<Appt>>>> = std::sync::Mutex::new(None);
pub fn set_far(v: Vec<Appt>) { if let Ok(mut g) = FAR.lock() { *g = if v.is_empty() { None } else { Some(std::sync::Arc::new(v)) }; } }
pub fn far() -> Option<std::sync::Arc<Vec<Appt>>> { FAR.lock().ok().and_then(|g| g.clone()) }
/// the FAR_N most promising appointments with t in (t0, t1): by weight x their biggest apparent size
pub fn pick_far(appts: &[Appt], t0: f64, t1: f64) -> Vec<Appt> {
    let mut v: Vec<(f64, &Appt)> = appts.iter().filter(|a| a.t > t0 && a.t < t1)
        .map(|a| (a.w * a.size.iter().cloned().fold(0.0, f64::max), a)).collect();
    v.sort_by(|p, q| q.0.partial_cmp(&p.0).unwrap_or(std::cmp::Ordering::Equal));
    v.into_iter().take(FAR_N).map(|q| q.1.clone()).collect()
}
/// how well a coast from (x, v) -- the window's end, dt_su sim units before the appointment -- arrives on its light:
/// (credit 0..1 x the appointment's weight x size, the tube point aimed at, the miss in su). Straight line, no gravity.
pub fn prospect_of(a: &Appt, x: V3, v: V3, dt_su: f64, a_max: f64) -> Option<(f64, V3, f64)> {
    let nr = near(a, axpy(x, dt_su, v))?;
    let miss = (nr.d - nr.x_out.max(0.0)).max(0.0);
    let reach = 0.3 * a_max * dt_su * dt_su + 0.05;
    Some((a.w * size_w(nr.size) * (1.0 - miss / reach).clamp(0.0, 1.0), nr.c, miss))
}
/// the outside body whose keep-out the path enters deepest: (its place, its velocity in su per step, the step, the zone)
pub fn keep_worst(t_abs: f64, xs: &[V3]) -> Option<(V3, V3, usize, f64)> {
    let [k, pad, w] = outside_keep();
    if w <= 0.0 { return None; }
    let o = outside()?;
    let mut best: Option<(f64, V3, V3, usize, f64)> = None;
    for i in (0..xs.len()).step_by(4) {
        let t = t_abs + i as f64 * DT;
        for b in &o.bodies {
            let (Some(p), Some(p1)) = (o.at(b, t), o.at(b, t + DT)) else { continue };
            let zone = k * b.r + pad;
            let d = norm(sub(p, xs[i]));
            if d >= zone { continue; }
            let depth = (zone - d) / (zone - b.r).max(1e-6);
            if best.map(|q| depth > q.0).unwrap_or(true) { best = Some((depth, p, sub(p1, p), i, zone)); }
        }
    }
    best.map(|q| (q.1, q.2, q.3, q.4))
}

/// THE DODGE (2026-11-25, user: ship P "has no idea it shouldn't park in the way of an approaching star ... make it
/// dodge"): a keep-out round every outside body, moving with it. [k, pad, w]: the zone = k x the body's radius + pad;
/// w = the cost's weight (0 = off).
static KEEP: std::sync::Mutex<[f64; 3]> = std::sync::Mutex::new([0.0; 3]);
pub fn set_outside_keep(k: f64, pad: f64, w: f64) { if let Ok(mut s) = KEEP.lock() { *s = [k.max(1.0), pad.max(0.0), w.max(0.0)]; } }
pub fn outside_keep() -> [f64; 3] { KEEP.lock().map(|s| *s).unwrap_or([0.0; 3]) }
/// the keep-out cost of a flown path (steps from absolute time t_abs): per step how deep the ship sits in the worst
/// body's zone (0 at the zone's edge, 1 at the body's surface and inside), cost = w x (deepest step + mean) -- the same
/// shape as the hole's no-go cost. Steps beyond the sampled span count nothing.
pub fn keep_cost(t_abs: f64, xs: &[V3]) -> f64 {
    let kp = outside_keep();
    if kp[2] <= 0.0 { return 0.0; }
    let Some(o) = outside() else { return 0.0 };
    keep_cost_of(&o, kp, t_abs, xs)
}
pub fn keep_cost_of(o: &Outside, [k, pad, w]: [f64; 3], t_abs: f64, xs: &[V3]) -> f64 {
    if w <= 0.0 { return 0.0; }
    let (mut tot, mut deep, mut n) = (0.0, 0.0f64, 0usize);
    for i in (0..xs.len()).step_by(4) {
        let t = t_abs + i as f64 * DT;
        let mut worst = 0.0f64;
        for b in &o.bodies {
            let Some(p) = o.at(b, t) else { continue };
            let zone = k * b.r + pad;
            let d = norm(sub(p, xs[i]));
            if d < zone { worst = worst.max(((zone - d) / (zone - b.r).max(1e-6)).min(1.0)); }
        }
        tot += worst;
        deep = deep.max(worst);
        n += 1;
    }
    if n == 0 { 0.0 } else { w * (deep + tot / n as f64) }
}

// 2026-12-07 BEHIND THE HOLE (settled list 21c; owner: "can't the ship do the math once per body behind the hole and
// just find out where they'd be?" -- yes: no baked table needed). A body that passes BEHIND the hole as seen from the
// ship has its light wrapped round the shadow into arcs / a ring. The geometry is one angle per body and step: beta =
// the angle between the hole's direction and the body's, with the body farther away than the hole. The moment beta is
// smallest, inside the shadow's own apparent radius rho_h, is an event (kind "orr") worth
//   behind_w x (1 - 0.5 beta / rho_h) x rho_h^2 / (rho_h^2 + OUT_RHO0^2)
// -- dead centre behind the hole pays most, and the bigger the hole stands on screen the better (no too-big loss) --
// if the nose is on the hole (within CONE). For the outside bodies (stars, planets) AND the ring's own moons.
// This REVERSES the 2026-11-25 rule "what is behind the hole is simply not counted".
static BEHIND_W: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub fn set_behind_w(w: f64) { BEHIND_W.store(w.max(0.0).to_bits(), std::sync::atomic::Ordering::Relaxed); }
pub fn behind_w() -> f64 { f64::from_bits(BEHIND_W.load(std::sync::atomic::Ordering::Relaxed)) }
pub fn behind_events(tr: &Track, t_abs: f64, xs: &[V3], fws: &[V3], end: usize) -> Vec<Ev> {
    let mut out = vec![];
    let w = behind_w();
    let rs = crate::look::hole_shadow();
    if w <= 0.0 || rs <= 0.0 { return out; }
    let end = end.min(xs.len().saturating_sub(1)).min(fws.len().saturating_sub(1));
    if end < 8 { return out; }
    const STR: usize = 2;
    let o = if t_abs > 0.0 { outside() } else { None };
    let n_out = o.as_ref().map(|o| o.bodies.len()).unwrap_or(0);
    let moons: Vec<usize> = (0..tr.nb).filter(|k| *k != tr.star).collect();
    for b in 0..(n_out + moons.len()) {
        // beta per sampled step (INFINITY = not behind the hole there)
        let beta: Vec<f64> = (0..=end).step_by(STR).map(|i| {
            let st = tr.p(i, tr.star);
            let p = if b < n_out { let oo = o.as_ref().unwrap(); match oo.at(&oo.bodies[b], t_abs + i as f64 * DT) { Some(p) => p, None => return f64::INFINITY } }
                    else { tr.p(i, moons[b - n_out]) };
            let (h, d) = (sub(st, xs[i]), sub(p, xs[i]));
            let dh = norm(h).max(1e-9);
            if dot(d, h) / dh <= dh { return f64::INFINITY; }          // not farther away than the hole
            angle(h, d)
        }).collect();
        for k in 1..beta.len().saturating_sub(1) {
            if !(beta[k] < beta[k - 1] && beta[k] <= beta[k + 1]) || !beta[k].is_finite() { continue; }
            let i = k * STR;
            let st = tr.p(i, tr.star);
            let dh = norm(sub(st, xs[i])).max(rs);
            let rho_h = (rs / dh).min(1.0).asin();
            if beta[k] > rho_h || angle(fws[i], sub(st, xs[i])) > CONE { continue; }
            let ww = w * (1.0 - 0.5 * beta[k] / rho_h) * rho_h * rho_h / (rho_h * rho_h + OUT_RHO0 * OUT_RHO0);
            if ww < 1e-3 { continue; }
            out.push(Ev { t: i as f64 * DT, kind: Kind::Orr, w: ww, a: usize::MAX, b: usize::MAX, d: beta[k] });
        }
    }
    out
}

/// the fly-by events along a flown path (steps 0..=end, the window starts at absolute time t_abs; st = the hole)
pub fn out_events(t_abs: f64, xs: &[V3], fws: &[V3], end: usize, st: V3) -> Vec<Ev> {
    let mut out = vec![];
    let w = outside_reward()[0];
    let Some(o) = outside().filter(|_| w > 0.0) else { return out };
    let end = end.min(xs.len().saturating_sub(1)).min(fws.len().saturating_sub(1));
    if end < 8 { return out; }
    const STR: usize = 2;
    for b in &o.bodies {
        let d: Vec<f64> = (0..=end).step_by(STR).map(|i| o.at(b, t_abs + i as f64 * DT).map(|p| norm(sub(p, xs[i]))).unwrap_or(f64::INFINITY)).collect();
        for k in 1..d.len().saturating_sub(1) {
            if !(d[k] < d[k - 1] && d[k] <= d[k + 1]) || !d[k].is_finite() { continue; }
            let i = k * STR;
            let rho = (b.r / d[k].max(b.r)).min(1.0).asin();
            if rho < OUT_MIN_RHO { continue; }
            let Some(p) = o.at(b, t_abs + i as f64 * DT) else { continue };
            if angle(fws[i], sub(p, xs[i])) > CONE + rho || crate::look::hidden(xs[i], p, st) { continue; }
            let ww = w * out_w(rho);
            if ww < 1e-3 { continue; }
            out.push(Ev { t: i as f64 * DT, kind: Kind::Orr, w: ww, a: usize::MAX, b: usize::MAX, d: d[k] });
        }
    }
    out
}

#[cfg(test)]
mod out_tests {
    use super::*;
    #[test]
    fn sitting_in_a_stars_way_costs_and_stepping_aside_does_not() {
        // a body of radius 0.5 coming down +y at 1 su / s straight at the origin (there at 3 s)
        let o = Outside { t0: 100.0, dt: 0.5, bodies: vec![OutBody { r: 0.5, pos: (0..14).map(|j| [0.0, 3.0 - j as f64 * 0.5, 0.0]).collect() }] };
        let kp = [3.0, 0.3, 3.0];
        let n = (6.0 / DT) as usize;
        let parked = vec![[0.0; 3]; n + 1];
        let aside: Vec<V3> = (0..=n).map(|i| [(i as f64 * DT).min(3.0) * 1.0, 0.0, 0.0]).collect();   // slides 3 su sideways
        let far = vec![[9.0, 0.0, 0.0]; n + 1];
        let (cp, ca, cf) = (keep_cost_of(&o, kp, 100.0, &parked), keep_cost_of(&o, kp, 100.0, &aside), keep_cost_of(&o, kp, 100.0, &far));
        assert!(cp > 3.0, "parked in the way pays the full depth: {cp}");
        assert!(ca < 0.5 * cp, "stepping aside pays much less: {ca} vs {cp}");
        assert_eq!(cf, 0.0);
        assert_eq!(keep_cost_of(&o, [3.0, 0.3, 0.0], 100.0, &parked), 0.0);
    }
    #[test]
    fn a_fly_by_counts_by_its_size_on_screen() {
        // a body of radius 0.2 rushing along +y at 3 su / s past the ship at the origin; closest (1 su off, on +x) at 1 s
        let body = |off: f64| Outside { t0: 100.0, dt: 0.5, bodies: vec![OutBody { r: 0.2, pos: (0..14).map(|j| [off, 3.0 * (j as f64 * 0.5 - 1.0), 0.0]).collect() }] };
        let n = (4.0 / DT) as usize;
        let (xs, fw) = (vec![[0.0; 3]; n + 1], vec![[1.0, 0.0, 0.0]; n + 1]);
        set_outside_reward(1.0, 0.0);
        set_outside(Some(body(1.0)));
        let e = out_events(100.0, &xs, &fw, n, [50.0, 0.0, 0.0]);
        assert!(e.len() == 1 && (e[0].t - 1.0).abs() < 0.05, "{e:?}");
        let near = e[0].w;
        set_outside(Some(body(3.0)));
        let far = out_events(100.0, &xs, &fw, n, [50.0, 0.0, 0.0]);
        assert!(far.len() == 1 && far[0].w < 0.5 * near, "{far:?} {near}");                // smaller on screen = worth less
        let away = vec![[-1.0, 0.0, 0.0]; n + 1];
        assert!(out_events(100.0, &xs, &away, n, [50.0, 0.0, 0.0]).is_empty());             // nose away: not seen
        set_outside(None);
        set_outside_reward(0.0, 0.0);
    }
}
