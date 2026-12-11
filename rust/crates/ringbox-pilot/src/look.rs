//! 2026-11-21 TWO JOBS (user's design, AUTOPILOT_TODO "NOSE INTEREST RANKING"): shipP has two jobs that work together
//! -- FLY amazing manoeuvres AND LOOK at cool stuff -- combined MULTIPLICATIVELY:
//!   plan score = (fly rewards) x LOOK FACTOR - (fly costs)
//! The look factor is LOOK_LO (0.5, looking at nothing) .. LOOK_HI (2, perfectly framed on top-ranked action), the mean
//! over the planned flight of LO + (HI - LO) x best, best = max over the look TARGETS of value x framing x watch fatigue.
//! Interest ranking (value, highest first):
//!   1. the farming TEAM AT WORK whenever it is not racing (its ships, the laser beams' hit points, nukes in flight, the
//!      moon it works on) -- VAL_TEAM
//!   2. HORSESHOE SWAPS (the pair A / B inside its swap window, PAIR_GATE_DEG, the sim's pass gate) and RESONANCE
//!      ALIGNMENTS (the star + two moons in one row) -- both predicted along the window from the bodies' tracks
//!   3. everything else: each moon, the ring -- VAL_MOON / VAL_RING
//!   4. the SUN: never a look target (sun passes stay fly events: see events.rs star_pass_needs_look). SUN_GLARE
//!      (default 0 = off) would also mark a view with the sun at its centre down; tested 2026-11-22 at 0.7: it killed
//!      the moon-in-front-of-the-sun transits (fly events, star-backed pairs 83 -> 33 landed) -- the nose is on the
//!      moon there, not on the sun
//! FRAMING = near the view centre (Gaussian in the angle off the nose, FRAME_SIG) x close enough to matter (apparent
//! radius rho, rho^2 / (rho^2 + FRAME_RHO0^2)); a two-body target (swap, alignment) = the mean of both members (both in
//! view), the team = its best-framed member. Predicted events count from LOOK_LEAD_S before their start to their end.
//! WATCHING FATIGUE: per target identity W (s) grows while the nose is on it (x its centre term x min(1, 2 x its size
//! term): a distant glance at a tiny target does not tire it), falls at
//! (WATCH_FULL - WATCH_ONSET) / WATCH_RECOVER per s elsewhere; its value sinks from its rank value to NEUTRAL (the value
//! that gives factor 1, never below) between WATCH_ONSET and WATCH_FULL s. The executor keeps W across replans.
use crate::model::*;
use crate::predict::Track;
use crate::snap::Snap;
use ringbox_core::consts as C;

pub const LOOK_LO: f64 = 0.5;
pub const LOOK_HI: f64 = 2.0;
/// the value that gives look factor 1 (a fully watched target sinks to this, never below)
pub const V_NEUTRAL: f64 = (1.0 - LOOK_LO) / (LOOK_HI - LOOK_LO);
pub const VAL_TEAM: f64 = 1.0;
pub const VAL_SWAP: f64 = 0.8;
pub const VAL_ALIGN: f64 = 0.8;
pub const VAL_MOON: f64 = 0.45;
pub const VAL_RING: f64 = 0.35;
/// 2026-11-25 (user: "keep the current points for the moon the two ships work on and reduce it for the ring alone and
/// the moons that currently aren't worked on"): the host may set the value of a moon NOBODY works on and of the ring
/// (Autopilot.set_rest_look); the moon the team works on keeps VAL_MOON (and the team at work its VAL_TEAM). Unset =
/// VAL_MOON / VAL_RING for all, as before.
static REST_MOON: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0x7ff8_0000_0000_0000);
static REST_RING: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0x7ff8_0000_0000_0000);
pub fn set_rest_look(idle_moon: f64, ring: f64) {
    REST_MOON.store(idle_moon.to_bits(), std::sync::atomic::Ordering::Relaxed);
    REST_RING.store(ring.to_bits(), std::sync::atomic::Ordering::Relaxed);
}
/// (a moon nobody works on, the ring)
pub fn rest_look() -> [f64; 2] {
    let g = |a: &std::sync::atomic::AtomicU64, d: f64| { let v = f64::from_bits(a.load(std::sync::atomic::Ordering::Relaxed)); if v.is_finite() && v >= 0.0 { v.min(1.0) } else { d } };
    [g(&REST_MOON, VAL_MOON), g(&REST_RING, VAL_RING)]
}
/// framing: Gaussian width (rad) of the angle off the nose; apparent radius (rad) at which "close enough" is half
pub const FRAME_SIG: f64 = 0.4;
pub const FRAME_RHO0: f64 = 0.035;
/// a predicted event counts from this long before its start
pub const LOOK_LEAD_S: f64 = 1.0;
pub const WATCH_ONSET_S: f64 = 20.0;
pub const WATCH_FULL_S: f64 = 30.0;
pub const WATCH_RECOVER_S: f64 = 15.0;
/// effective radii (su) of the team's small action: a ship (hull + its laser glow / plume), a beam's hit, a nuke
pub const TEAM_SHIP_R: f64 = 0.05;
pub const TEAM_BEAM_R: f64 = 0.04;
pub const TEAM_NUKE_R: f64 = 0.04;
/// a nuke's blast stays a target this long after its predicted detonation
pub const NUKE_FLASH_S: f64 = 1.0;
/// a team ship this close (su) to its moon flies WITH it over the window (station keeping); farther = ballistic
pub const TEAM_HOLD_D: f64 = 1.0;
/// resonance alignment: two moons and the star within this of one line (deg)
pub const ALIGN_DEG: f64 = 6.0;
/// the ring as a target: the nose ray meets the ring plane inside the band, closer than RING_LOOK_MAX; "close" = D0
pub const RING_LOOK_D0: f64 = 0.8;
pub const RING_LOOK_MAX: f64 = 4.0;
/// the sun at the view centre: the view's value x (1 - SUN_GLARE x exp(-angle^2 / SUN_GLARE_SIG^2)); 0 = off
pub const SUN_GLARE: f64 = 0.0;
pub const SUN_GLARE_SIG: f64 = 0.15;
/// the look factor is sampled every STRIDE steps (the nose turns slowly)
pub const STRIDE: usize = 3;
/// ON SCREEN = FULL VALUE (user 2026-11-25, ring_newman: "I don't care much where on screen the action is as long as
/// the action is on screen"): with the screen rule on, a target counts in full anywhere inside the picture instead of
/// by its distance from the view centre. The picture's SHORT half side (ring_newman: FOCAL 1.0 -> atan(0.5) = 26.6 deg;
/// inside it whatever the roll), then a short soft edge so the nose is still pulled towards action just off screen.
/// Off by default (the plain ringbox keeps FRAME_SIG); the host switches it on (ringbox_rs Autopilot.set_screen_rule).
pub const SCREEN_HALF: f64 = 26.6 * std::f64::consts::PI / 180.0;
pub const SCREEN_SOFT: f64 = 8.0 * std::f64::consts::PI / 180.0;
static SCREEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn set_screen_rule(on: bool) { SCREEN.store(on, std::sync::atomic::Ordering::Relaxed); }
pub fn screen_rule() -> bool { SCREEN.load(std::sync::atomic::Ordering::Relaxed) }
/// THE HOLE HIDES WHAT IS BEHIND IT (user 2026-11-25, ring_newman: "tracking motion while looking into deep black"):
/// with a shadow radius set, a look target whose straight line of sight from the ship passes through the shadow
/// (radius round the star = the hole) is not seen: no framing, no watch credit, no nose pull. 0 = off (plain ringbox).
static SHADOW_BITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub fn set_hole_shadow(r: f64) { SHADOW_BITS.store(r.max(0.0).to_bits(), std::sync::atomic::Ordering::Relaxed); }
pub fn hole_shadow() -> f64 { f64::from_bits(SHADOW_BITS.load(std::sync::atomic::Ordering::Relaxed)) }
/// THE RING BLOCKS THE VIEW (2026-11-25, user: "count stuff behind the ring as blocked from view ... when it is close
/// to the ring and looks down and the ring is there, it doesn't actually see stuff. So it automatically avoids that"):
/// switched on by the host (Autopilot.set_ring_blocks), a sight line that passes THROUGH the ring's sheet (the plane
/// of the star, between R_IN and R_OUT) sees nothing: no look credit, no nose pull, no fly event for a line-up seen
/// through it. A target lying IN the plane (the moons, the team at them: closer to it than RING_BLOCK_Z) is not behind
/// the ring. The moons' gaps are not cut out. Off = the plain ringbox.
static RING_BLOCKS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub fn set_ring_blocks(on: bool) { RING_BLOCKS.store(on, std::sync::atomic::Ordering::Relaxed); }
pub fn ring_blocks() -> bool { RING_BLOCKS.load(std::sync::atomic::Ordering::Relaxed) }
pub const RING_BLOCK_Z: f64 = 0.08;
/// does the sight line from x to p pass through the ring's sheet (st = the star)?
#[inline] pub fn ring_blocked(x: V3, p: V3, st: V3) -> bool {
    if !ring_blocks() { return false; }
    let (z0, z1) = (x[2] - st[2], p[2] - st[2]);
    if z0 * z1 >= 0.0 || z1.abs() < RING_BLOCK_Z { return false; }
    let t = z0 / (z0 - z1);
    let q = axpy(x, t, sub(p, x));
    let r = (q[0] - st[0]).hypot(q[1] - st[1]);
    r >= C::R_IN && r <= C::R_OUT
}
/// the same for a far thing seen along the direction d
#[inline] pub fn ring_blocked_dir(x: V3, d: V3, st: V3) -> bool { ring_blocked(x, axpy(x, 1e4, d), st) }
/// is the point p hidden behind the hole (centre st) for an eye at x -- or behind the ring?
#[inline] pub fn hidden(x: V3, p: V3, st: V3) -> bool {
    if ring_blocked(x, p, st) { return true; }
    let r = hole_shadow();
    if r <= 0.0 { return false; }
    let d = sub(p, x);
    let l2 = dot(d, d);
    if l2 < 1e-18 { return false; }
    let t = dot(sub(st, x), d) / l2;
    t > 0.0 && t < 1.0 && norm(sub(axpy(x, t, d), st)) < r
}
/// the screen rule's centre term for an angle off the nose (rad)
#[inline] pub fn on_screen(ang: f64) -> f64 { if ang <= SCREEN_HALF { 1.0 } else { (-((ang - SCREEN_HALF) / SCREEN_SOFT).powi(2)).exp() } }

/// RINGBOX_PILOT_LOOK=0: the look job OFF = the fatigue + nose build f371d65 exactly (score = fly score, the nose pull
/// over every body by apparent size, the sun included, sun passes need the cone); the executor still MEASURES the look
/// (Stats "look") -- the headless before / after readout
/// RINGBOX_PILOT_LOOK_BEAM=0: the beam's guesses without the look estimate (diagnosis)
pub fn look_beam_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("RINGBOX_PILOT_LOOK_BEAM").map(|v| v.trim() != "0").unwrap_or(true))
}

pub fn look_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("RINGBOX_PILOT_LOOK").map(|v| v.trim() != "0").unwrap_or(true))
}

/// the interest rank of a target (1 = top)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rank { Team = 1, Event = 2, Rest = 3 }

#[derive(Clone, Debug)]
pub enum Pos {
    /// a body of the track
    Body(usize),
    /// own positions per step (0..=n)
    Own(Vec<V3>),
}

#[derive(Clone, Debug)]
pub struct Member { pub r: f64, pub pos: Pos }

#[derive(Clone, Debug)]
pub struct Tgt {
    /// the watching-fatigue identity ("team", "swap", "align:A-C", a moon's name, "ring")
    pub id: String,
    pub rank: Rank,
    pub val: f64,
    /// true = every member must be framed (mean), false = the best-framed member
    pub all: bool,
    pub ring: bool,
    /// the ORRERY target: the appointments (t = s from the window start) it is made of; empty = not the orrery
    pub orr: Vec<crate::orrery::Appt>,
    /// true = the members are ONE thing (framed by the radius that holds them all); only the team's main target
    pub group: bool,
    pub mem: Vec<Member>,
    /// active per step (0..=n); empty = always
    pub on: Vec<bool>,
    /// watch time at the window's start (s)
    pub w0: f64,
    /// the value per step (0..=n) when it changes over the window (an EVENT's spike); empty = `val` throughout
    pub vals: Vec<f64>,
}

pub struct Look {
    pub tg: Vec<Tgt>,
    pub n: usize,
}

#[inline] fn smooth(a: f64, b: f64, x: f64) -> f64 { let t = ((x - a) / (b - a)).clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) }
/// the watching fatigue's share of the rank bonus left (1 fresh .. 0 fully watched)
#[inline] pub fn watch_g(w: f64) -> f64 { 1.0 - smooth(WATCH_ONSET_S, WATCH_FULL_S, w) }
/// a target's value after w s of watching: from its rank value down to NEUTRAL (never below; a value under NEUTRAL stays)
#[inline] pub fn watched_val(val: f64, w: f64) -> f64 { let lo = val.min(V_NEUTRAL); lo + (val - lo) * watch_g(w) }
/// one step of the watch memory: c = how centred the target is (0..1), dt s
#[inline] pub fn watch_step(w: f64, c: f64, dt: f64) -> f64 {
    let rec = (WATCH_FULL_S - WATCH_ONSET_S) / WATCH_RECOVER_S;
    (w + dt * (c - (1.0 - c) * rec)).clamp(0.0, WATCH_FULL_S)
}

impl Tgt {
    #[inline] pub fn val_at(&self, i: usize) -> f64 { if self.vals.is_empty() { self.val } else { self.vals[i.min(self.vals.len() - 1)] } }
    #[inline] pub fn on_at(&self, i: usize) -> bool { self.on.is_empty() || self.on[i.min(self.on.len() - 1)] }
    #[inline] fn p(&self, m: &Member, tr: &Track, i: usize) -> V3 {
        match &m.pos { Pos::Body(k) => tr.p(i, *k), Pos::Own(v) => v[i.min(v.len() - 1)] }
    }
}

/// centre term (0..1) of a point p seen from x along the nose fw
#[inline] fn centre(x: V3, fw: V3, p: V3) -> (f64, f64) {
    let d = sub(p, x);
    let dn = norm(d).max(1e-9);
    let c = dot(fw, d) / dn;
    if screen_rule() { return (on_screen(c.clamp(-1.0, 1.0).acos()), dn); }
    ((-2.0 * (1.0 - c) / (FRAME_SIG * FRAME_SIG)).exp(), dn)
}
#[inline] fn size(r: f64, dn: f64) -> f64 { let rho = r / dn.max(r); rho * rho / (rho * rho + FRAME_RHO0 * FRAME_RHO0) * too_big(rho) }

/// TOO BIG LOSES POINTS (2026-11-25, user: ship P "glued in between" the farming ships and their moon; "more points to
/// frame it from a more reasonable perspective"). A target whose apparent radius is up to `full` x the screen's
/// half-angle keeps its value, at `half` x it is worth half, filling the screen (1 x) nothing. (full, half) set by the
/// host (Autopilot.set_frame_big); (0, 0) = off = closer is never worse (the plain ringbox).
static BIG_FULL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static BIG_HALF: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub fn set_frame_big(full: f64, half: f64) {
    BIG_FULL.store(full.max(0.0).to_bits(), std::sync::atomic::Ordering::Relaxed);
    BIG_HALF.store(half.max(0.0).to_bits(), std::sync::atomic::Ordering::Relaxed);
}
pub fn frame_big() -> [f64; 2] {
    [f64::from_bits(BIG_FULL.load(std::sync::atomic::Ordering::Relaxed)), f64::from_bits(BIG_HALF.load(std::sync::atomic::Ordering::Relaxed))]
}
/// rho = sin of the apparent radius
#[inline] pub fn too_big(rho: f64) -> f64 {
    let [full, half] = frame_big();
    if half <= full || half <= 0.0 { return 1.0; }
    let u = rho.clamp(0.0, 1.0).asin() / SCREEN_HALF;
    if u <= full { 1.0 } else if u <= half { 1.0 - 0.5 * (u - full) / (half - full) } else { (0.5 * (1.0 - u) / (1.0 - half).max(1e-6)).max(0.0) }
}
/// EVENTS SPIKE (2026-11-25, user: "a big juicy bonus for watching when they start scooping, breaking or changing
/// orbital paths, catch incoming bodies, explode something"; "spikes high shortly before the event starts, and then
/// gradually gets less interesting over time until it hits baseline"). Before: the team at work was worth VAL_TEAM
/// 1.0 whatever it did -- and it has a job ~95 % of the time (mostly trimming) -- at the look factor's ceiling, so
/// nothing could stand out. With the host's setting (Autopilot.set_event_look; off = as before) the team's value
/// follows WHAT happens: a (baseline, peak) per kind of work, the value = baseline + (peak - baseline) x
/// exp(-age / tau) from the moment that kind of work on that body STARTED (a job change cannot be seen coming, so its
/// spike starts with it); a NUKE's blast IS predicted, so its value climbs over EV_LEAD_S before the blast, peaks at
/// it and falls after. An INCOMING body is a target of its own from the moment it appears. The look factor's ceiling
/// rises to `hot` (x3 = 1.667) for the peaks. A new event is watched FRESH (the watching fatigue restarts).
#[derive(Clone, Copy, Debug)]
pub struct EvCfg { pub on: bool, pub routine: f64, pub path: f64, pub big: f64, pub hot: f64, pub tau: f64 }
static EVCFG: std::sync::Mutex<EvCfg> = std::sync::Mutex::new(EvCfg { on: false, routine: 0.5, path: 0.8, big: 1.0, hot: 1.0, tau: 10.0 });
pub fn set_event_look(c: EvCfg) { if let Ok(mut g) = EVCFG.lock() { *g = c; } }
pub fn event_look() -> EvCfg { EVCFG.lock().map(|g| *g).unwrap_or(EvCfg { on: false, routine: 0.5, path: 0.8, big: 1.0, hot: 1.0, tau: 10.0 }) }
#[inline] pub fn hot_cap() -> f64 { let c = event_look(); if c.on { c.hot.max(1.0) } else { 1.0 } }
pub const EV_LEAD_S: f64 = 1.5;
/// when each event (kind + body) was first seen / last seen, on the pilot clock (the world's, shared by every pilot)
static EV_SEEN: std::sync::Mutex<Vec<(String, f64, f64)>> = std::sync::Mutex::new(Vec::new());
/// the start time of the event `key` (first seen = now); an event not seen for 5 s is forgotten
fn ev_start(key: &str, now: f64) -> f64 {
    let Ok(mut g) = EV_SEEN.lock() else { return now };
    g.retain(|e| now - e.2 < 5.0);
    if let Some(e) = g.iter_mut().find(|e| e.0 == key) { e.2 = e.2.max(now); return e.1.min(now); }
    g.push((key.to_string(), now, now));
    now
}
/// (baseline, peak) of the team's work: mode = w["team"]["mode"], incoming = its target is a body still falling in
pub fn ev_tier(c: &EvCfg, mode: &str, incoming: bool) -> (f64, f64) {
    match mode {
        "trim" | "" => (c.routine, c.routine + 0.1),
        "demolish" | "feed" | "dodge" => (c.big, c.hot),          // (dodge: two moons about to meet, the ships step in)
        "fix" if incoming => (c.big, c.hot),
        "star" => (c.path, c.hot),
        _ => (c.path, 0.5 * (c.path + c.hot)),
    }
}
/// the value per step of an event that started at t0 (pilot clock), window from `now`
fn ev_vals(n: usize, now: f64, t0: f64, base: f64, peak: f64, tau: f64) -> Vec<f64> {
    (0..=n).map(|i| base + (peak - base) * (-((now + i as f64 * DT - t0).max(0.0)) / tau.max(1e-3)).exp()).collect()
}

/// THE OUTSIDE ORRERY AS A LOOK TARGET (2026-11-25, user: "it's still very much preferring the moons over all of the
/// outside orrery ... weigh the outside stuff a tad more, so it gets more incentivized to look around"). FACT before:
/// the look job knew only the team, the moons, their line-ups and the ring -- the nose turned outward was "looking at
/// nothing" (factor 0.5) even while an orrery line-up scored as a fly event. Now the appointments of the window are ONE
/// target "orr" (value set by the host, Autopilot.set_orrery_look; 0 = off = as before): around each drum hit (from
/// LOOK_LEAD_S before to ORR_AFTER_S after) the ship near a tube (full inside its outer contact, fading outside) with
/// the nose back along the light's path frames it; size = the line-up's apparent radius. One watch memory ("orr"), so
/// after 20 - 30 s of it the moons get their turn again.
static ORR_BITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub fn set_orrery_look(v: f64) { ORR_BITS.store(v.clamp(0.0, 1.0).to_bits(), std::sync::atomic::Ordering::Relaxed); }
pub fn orrery_look() -> f64 { f64::from_bits(ORR_BITS.load(std::sync::atomic::Ordering::Relaxed)) }
pub const ORR_AFTER_S: f64 = 0.5;
/// appointments kept per drum hit for the look target (the biggest)
pub const ORR_PER_HIT: usize = 6;
/// outside bodies kept as members of the look target "out" (the biggest on screen from the ship's place)
pub const OUT_LOOK_N: usize = 6;
#[inline] fn orr_on(a: &crate::orrery::Appt, ts: f64) -> bool { ts >= a.t - LOOK_LEAD_S && ts <= a.t + ORR_AFTER_S }
/// the best-seen appointment at step i from x: (how well seen 0..1 without the nose, the direction to look)
fn orr_best(tg: &Tgt, i: usize, x: V3) -> (f64, V3) {
    let ts = i as f64 * DT;
    let (mut zb, mut db) = (0.0f64, [0.0; 3]);
    for a in &tg.orr {
        if !orr_on(a, ts) { continue; }
        let Some(n0) = crate::orrery::near(a, x) else { continue };
        let Some(nr) = crate::orrery::near(a, axpy(x, -(ts - a.t), n0.vel)) else { continue };   // the tube moves: x in its frame at the hit
        let out = nr.x_out.max(1e-3);
        let fall = if nr.d <= out { 1.0 } else { (-((nr.d - out) / out).powi(2)).exp() };
        if ring_blocked_dir(x, sc(nr.tan, -1.0), [0.0; 3]) { continue; }     // seen through the ring (the hole sits at the origin)
        let z = crate::orrery::size_w(nr.size) * too_big(nr.size.min(1.0).sin()) * fall;
        if z > zb { zb = z; db = sc(nr.tan, -1.0); }
    }
    (zb, db)
}

/// the GROUP view of a target (the team at work: its moon + both ships + beams as ONE thing): centroid, the radius that
/// holds every member, how many of them are on screen (mean centre term; hidden behind the hole = 0)
fn group(tg: &Tgt, tr: &Track, i: usize, x: V3, fw: Option<V3>) -> (V3, f64, f64) {
    let k = tg.mem.len().max(1) as f64;
    let mut c = [0.0; 3];
    for m in &tg.mem { c = axpy(c, 1.0 / k, tg.p(m, tr, i)); }
    let st = tr.p(i, tr.star);
    let (mut rg, mut cm) = (0.0f64, 0.0);
    for m in &tg.mem {
        let p = tg.p(m, tr, i);
        rg = rg.max(norm(sub(p, c)) + m.r);
        if hidden(x, p, st) { continue; }
        cm += match fw { Some(f) => centre(x, f, p).0, None => 1.0 };
    }
    (c, rg, cm / k)
}

/// the ring framing: the nose ray meets the ring plane (z of the star) inside the band, near enough -> (q, watch credit)
fn ring_q(x: V3, fw: V3, st: V3) -> (f64, f64) {
    let rz = x[2] - st[2];
    if fw[2].abs() < 1e-6 || fw[2] * rz >= 0.0 { return (0.0, 0.0); }
    let t = -rz / fw[2];
    if t > RING_LOOK_MAX { return (0.0, 0.0); }
    let p = axpy(x, t, fw);
    if hidden(x, p, st) { return (0.0, 0.0); }
    let r = (p[0] - st[0]).hypot(p[1] - st[1]);
    let band = smooth(C::R_IN - 0.05, C::R_IN + 0.05, r) * (1.0 - smooth(C::R_OUT - 0.05, C::R_OUT + 0.05, r));
    let z = 1.0 / (1.0 + t / RING_LOOK_D0);
    (band * z, band * (2.0 * z).min(1.0))
}

/// framing of target tg at step i from x along fw -> (framing q 0..1, watch credit 0..1 = centre x min(1, 2 size))
pub fn frame(tg: &Tgt, tr: &Track, i: usize, x: V3, fw: V3) -> (f64, f64) {
    if tg.ring { return ring_q(x, fw, tr.p(i, tr.star)); }
    if !tg.orr.is_empty() {
        let (z, d) = orr_best(tg, i, x);
        if z <= 0.0 { return (0.0, 0.0); }
        let c = centre(x, fw, add(x, d)).0;
        return (c * z, c * (2.0 * z).min(1.0));
    }
    if tg.group && tg.mem.len() > 1 {
        let (c, rg, cm) = group(tg, tr, i, x, Some(fw));
        let z = size(rg, norm(sub(c, x)).max(1e-9));
        return (cm * z, cm * (2.0 * z).min(1.0));
    }
    let (mut qs, mut cs, mut qb, mut cb) = (0.0, 0.0, 0.0f64, 0.0f64);
    let st = tr.p(i, tr.star);
    for m in &tg.mem {
        if hidden(x, tg.p(m, tr, i), st) { continue; }
        let (c, dn) = centre(x, fw, tg.p(m, tr, i));
        let z = size(m.r, dn);
        let (q, w) = (c * z, c * (2.0 * z).min(1.0));
        qs += q; cs += w;
        if q > qb { qb = q; cb = w; }
    }
    let k = tg.mem.len().max(1) as f64;
    if tg.all { (qs / k, cs / k) } else { (qb, cb) }
}

/// the angle-free "how interesting from here" of a target at step i (value x apparent size; the nose pull) + its
/// direction from x
fn pull_one(tg: &Tgt, tr: &Track, i: usize, x: V3) -> (f64, V3) {
    if !tg.orr.is_empty() {
        let (z, d) = orr_best(tg, i, x);
        return (watched_val(tg.val_at(i), tg.w0) * z, d);
    }
    if tg.group && tg.mem.len() > 1 {
        let (c, rg, cm) = group(tg, tr, i, x, None);
        let to = sub(c, x);
        return (watched_val(tg.val_at(i), tg.w0) * cm * size(rg, norm(to).max(1e-9)), unit(to));
    }
    let mut d = [0.0; 3];
    let mut s = 0.0;
    let st = tr.p(i, tr.star);
    for m in &tg.mem {
        if hidden(x, tg.p(m, tr, i), st) { continue; }
        let to = sub(tg.p(m, tr, i), x);
        let dn = norm(to).max(1e-9);
        let z = size(m.r, dn);
        s += z;
        d = axpy(d, z.max(1e-6), sc(to, 1.0 / dn));
    }
    let k = tg.mem.len().max(1) as f64;
    (watched_val(tg.val_at(i), tg.w0) * if tg.all { s / k } else { s }, unit(d))
}

/// the nose's interest pull at step i from x: the targets' directions weighted (value x size / max)^4 -- the SUN is no
/// target (0 vector when there is nothing)
pub fn pull(lk: &Look, tr: &Track, i: usize, x: V3) -> V3 {
    let mut vs: [(f64, V3); 16] = [(0.0, [0.0; 3]); 16];
    let mut n = 0;
    let mut vmax: f64 = 1e-12;
    for tg in &lk.tg {
        if tg.ring || !tg.on_at(i) || n == vs.len() { continue; }
        let (v, d) = pull_one(tg, tr, i, x);
        vmax = vmax.max(v);
        vs[n] = (v, d);
        n += 1;
    }
    let mut q = [0.0; 3];
    for (v, d) in vs.iter().take(n) { q = axpy(q, (v / vmax).powi(4), *d); }
    unit(q)
}

/// the look along a flight (steps 0..=end): the mean factor + readouts
#[derive(Clone, Debug, Default)]
pub struct LookRes {
    /// the look factor (LOOK_LO .. LOOK_HI)
    pub l: f64,
    /// share of the sampled steps whose best target is rank 1 / rank 2 and framed >= 0.25 (in view, near enough)
    pub r1: f64,
    pub r2: f64,
    /// EMPTY VIEW: the share of the flight spent in stretches with nothing framed, beyond the free length
    pub empty: f64,
    /// SHOTS (camera(), 2026-12-07): the mean over the flight of how "settled" the shot is -- the same subject (the
    /// best-framed target, or the hole) held for s seconds counts min(s / full, 1); a new subject starts at 0
    pub shot: f64,
    /// the share of the flight with the hole in frame
    pub hole: f64,
    /// CUTS: the times (s from the window start) the subject changes to another one (the planner charges a cut that
    /// does not fall on a drum hit, plan.rs camera_w cut_w)
    pub cuts: Vec<f64>,
}

/// 2026-12-07 THE CAMERA REWORK (settled list 21; owner: the dance "picks a spot outside the ring and just spins there",
/// "takes 0 advantage of the lensing"). [shot_full_s, hole_val]:
///   shot_full_s = a subject must be held this long (s) for the shot to count in full (LookRes.shot; the planner pays
///                 shot_w x that, plan.rs set_camera_w) -- SHOTS, NOT HITS: measured before, a subject was held 0.5 s.
///   hole_val    = THE HOLE IS A SUBJECT: its look value (0 = the hole is no target, as before). Framed = on screen,
///                 near enough to read (no "too big" loss: close to the hole is the point).
/// Autopilot.set_camera.
///   team_x      = FOLLOW THE ACTION: the team at work is worth this many times its value (the director's WORKERS
///                 shot; 1 = as before)
static CAM: std::sync::Mutex<[f64; 3]> = std::sync::Mutex::new([0.0, 0.0, 1.0]);
pub fn set_camera(shot_full_s: f64, hole_val: f64, team_x: f64) { if let Ok(mut s) = CAM.lock() { *s = [shot_full_s.max(0.0), hole_val.max(0.0), team_x.max(0.0)]; } }
pub fn camera() -> [f64; 3] { CAM.lock().map(|s| *s).unwrap_or([0.0, 0.0, 1.0]) }
/// THE SUBJECT of a view (2026-12-07, second cut): the ONE THING nearest the view's centre, within SUBJ_DEG of it --
/// the hole, a moon, the team at work (its centre), or -- only if none of those is there -- a framed orrery line-up.
/// The ring is no subject. (First cut: "the best-framed look target"; measured live, it did not lengthen the shots
/// -- the ring and the one shared orrery target stay "framed" while the nose whips from body to body.)
pub const SUBJ_DEG: f64 = 12.0;
const SUBJ_TEAM: usize = 1000;
const SUBJ_ORR: usize = 2000;
fn subject_at(lk: &Look, tr: &Track, i: usize, x: V3, fw: V3) -> Option<usize> {
    let lim = SUBJ_DEG.to_radians();
    let mut best: Option<(f64, usize)> = None;
    let mut take = |a: f64, id: usize| { if a < lim && best.map(|b| a < b.0).unwrap_or(true) { best = Some((a, id)); } };
    for k in 0..tr.nb { take(angle(fw, sub(tr.p(i, k), x)), k); }
    for tg in lk.tg.iter().take(32) {
        if tg.rank == Rank::Team && tg.on_at(i) && !tg.mem.is_empty() { take(angle(fw, sub(group(tg, tr, i, x, None).0, x)), SUBJ_TEAM); }
    }
    if best.is_none() && lk.tg.iter().take(32).any(|tg| !tg.orr.is_empty() && tg.on_at(i) && frame(tg, tr, i, x, fw).0 >= 0.25) {
        return Some(SUBJ_ORR);
    }
    best.map(|b| b.1)
}
/// the subject held RIGHT NOW and for how long (s) -- kept across plans, so a plan that stays on it starts with that
/// credit and one that cuts away starts at 0 (updated whenever a look is built: once per plan request)
static SUBJ_MEM: std::sync::Mutex<(usize, f64, f64)> = std::sync::Mutex::new((usize::MAX, 0.0, -1e9));
fn subject_note(lk: &Look, tr: &Track, s: &Snap) {
    let Some(sh) = s.ship.as_ref() else { return };
    let cur = subject_at(lk, tr, 0, sh.x, sh.fw).unwrap_or(usize::MAX);
    if let Ok(mut m) = SUBJ_MEM.lock() {
        let dt = (s.t - m.2).clamp(0.0, 2.0);
        if cur == m.0 && cur != usize::MAX { m.1 += dt; } else { m.0 = cur; m.1 = 0.0; }
        m.2 = s.t;
    }
}
fn subject_mem() -> (usize, f64) { SUBJ_MEM.lock().map(|m| (m.0, m.1)).unwrap_or((usize::MAX, 0.0)) }

/// how well the hole is framed from x along fw: on screen x its apparent size (the shadow's radius)
#[inline] pub fn hole_q(x: V3, fw: V3, st: V3) -> f64 {
    let r = hole_shadow().max(0.05);
    let (c, dn) = centre(x, fw, st);
    let rho = r / dn.max(r);
    c * rho * rho / (rho * rho + FRAME_RHO0 * FRAME_RHO0)
}

/// 2026-11-25 EMPTY VIEW (user: it "often chains two juicy events together by turning through a bunch of nothing, maybe
/// we can slightly penalise that"): a step is EMPTY when no look target at all is framed at least EMPTY_Q (nothing in
/// view, near enough to read). A stretch of empty steps is free for its first `free_s` seconds (a quick turn); every
/// step beyond counts. LookRes.empty = those steps / all steps; the planner charges w x that (plan.rs). [w, free_s];
/// w 0 = off. Autopilot.set_empty_look.
pub const EMPTY_Q: f64 = 0.15;
static EMPTY: std::sync::Mutex<[f64; 2]> = std::sync::Mutex::new([0.0, 0.75]);
pub fn set_empty_look(w: f64, free_s: f64) { if let Ok(mut s) = EMPTY.lock() { *s = [w.max(0.0), free_s.max(0.0)]; } }
pub fn empty_look() -> [f64; 2] { EMPTY.lock().map(|s| *s).unwrap_or([0.0, 0.75]) }

/// the sun's glare on a view at step i from x along fw: 1 = none, 1 - SUN_GLARE = the sun dead centre
#[inline] pub fn glare(tr: &Track, i: usize, x: V3, fw: V3) -> f64 {
    if SUN_GLARE <= 0.0 { return 1.0; }
    let (c, _) = centre_sig(x, fw, tr.p(i, tr.star), SUN_GLARE_SIG);
    1.0 - SUN_GLARE * c
}

#[inline] fn centre_sig(x: V3, fw: V3, p: V3, sig: f64) -> (f64, f64) {
    let d = sub(p, x);
    let dn = norm(d).max(1e-9);
    ((-2.0 * (1.0 - dot(fw, d) / dn) / (sig * sig)).exp(), dn)
}

/// the look factor one would get at step i from x looking along fw (fresh-start watch values): the beam's estimate for
/// a waypoint
pub fn point_factor(lk: &Look, tr: &Track, i: usize, x: V3, fw: V3) -> f64 {
    let mut best: f64 = 0.0;
    for tg in &lk.tg {
        if !tg.on_at(i) { continue; }
        best = best.max(frame(tg, tr, i, x, fw).0 * watched_val(tg.val_at(i), tg.w0));
    }
    LOOK_LO + (LOOK_HI - LOOK_LO) * (best * glare(tr, i, x, fw)).min(hot_cap())
}

pub fn factor(lk: &Look, tr: &Track, xs: &[V3], fws: &[V3], end: usize) -> LookRes {
    let end = end.min(xs.len() - 1).min(fws.len() - 1).min(lk.n);
    let dt = STRIDE as f64 * DT;
    let mut w: [f64; 32] = [0.0; 32];
    for (k, tg) in lk.tg.iter().enumerate().take(32) { w[k] = tg.w0; }
    let (mut tot, mut n, mut n1, mut n2) = (0.0, 0usize, 0usize, 0usize);
    let free_s = empty_look()[1];
    let (mut run_s, mut n_empty) = (0.0f64, 0usize);
    let cam = camera();
    let mem = subject_mem();
    const HOLE_K: usize = usize::MAX;
    let (mut subj, mut held, mut shot_sum, mut n_hole): (Option<usize>, f64, f64, usize) = (None, 0.0, 0.0, 0);
    let mut last_some: Option<usize> = if mem.0 != usize::MAX { Some(mem.0) } else { None };
    let mut cuts: Vec<f64> = Vec::new();
    let mut i = 0;
    while i <= end {
        let (x, fw) = (xs[i], fws[i]);
        let (mut best, mut br) = (0.0f64, Rank::Rest);
        let mut qmax = 0.0f64;
        let mut bk: Option<usize> = None;
        for (k, tg) in lk.tg.iter().enumerate().take(32) {
            if !tg.on_at(i) { w[k] = watch_step(w[k], 0.0, dt); continue; }
            let (q, c) = frame(tg, tr, i, x, fw);
            qmax = qmax.max(q);
            let v = q * watched_val(tg.val_at(i), w[k]);
            if v > best { best = v; br = if q >= 0.25 { tg.rank } else { Rank::Rest }; bk = if q >= 0.25 { Some(k) } else { None }; }
            w[k] = watch_step(w[k], c, dt);
        }
        // THE HOLE as a subject + THE SHOT: who is the subject at this step, and for how long already
        let qh = hole_q(x, fw, tr.p(i, tr.star));
        if qh >= 0.25 { n_hole += 1; }
        if cam[1] > 0.0 {
            qmax = qmax.max(qh);
            if qh * cam[1] > best { best = qh * cam[1]; br = Rank::Rest; bk = if qh >= 0.25 { Some(HOLE_K) } else { None }; }
        }
        let _ = bk;
        if cam[0] > 0.0 {
            let sj = subject_at(lk, tr, i, x, fw);
            if let Some(k) = sj {                                 // a CUT: another subject than the last one
                if last_some.map(|l| l != k).unwrap_or(false) { cuts.push(i as f64 * DT); }
                last_some = Some(k);
            }
            if sj == subj && i > 0 { held += dt; } else {
                // the window's first step carries how long the SAME subject has been held already (SUBJ_MEM)
                held = match (i, sj) { (0, Some(k)) if k == mem.0 => mem.1.min(cam[0]), _ => 0.0 };
                subj = sj;
            }
            if subj.is_some() { shot_sum += (held / cam[0]).min(1.0); }
        }
        tot += LOOK_LO + (LOOK_HI - LOOK_LO) * (best * glare(tr, i, x, fw)).min(hot_cap());
        if br == Rank::Team { n1 += 1; } else if br == Rank::Event { n2 += 1; }
        if qmax < EMPTY_Q { run_s += dt; if run_s > free_s { n_empty += 1; } } else { run_s = 0.0; }
        n += 1;
        i += STRIDE;
    }
    if n == 0 { return LookRes { l: 1.0, r1: 0.0, r2: 0.0, empty: 0.0, shot: 0.0, hole: 0.0, cuts: vec![] }; }
    LookRes { l: tot / n as f64, r1: n1 as f64 / n as f64, r2: n2 as f64 / n as f64, empty: n_empty as f64 / n as f64,
              shot: shot_sum / n as f64, hole: n_hole as f64 / n as f64, cuts }
}

/// TWO KINDS AT ONCE (events.rs dual): is the TEAM AT WORK on screen at step i from x along fw -- any rank-1 target on,
/// framed at least 0.25 (in view, near enough; the look statistics' own threshold)
pub fn team_in_view(lk: &Look, tr: &Track, i: usize, x: V3, fw: V3) -> bool {
    let i = i.min(lk.n);
    lk.tg.iter().take(32).any(|tg| tg.rank == Rank::Team && tg.on_at(i) && frame(tg, tr, i, x, fw).0 >= 0.25)
}

/// a body of the track by name
fn idx(tr: &Track, nm: &str) -> Option<usize> { tr.names.iter().position(|x| x == nm) }

/// a massless point coasting in the bodies' field from (x, v) over the track (pad_step's integrator)
fn coast(tr: &Track, x0: V3, v0: V3) -> Vec<V3> {
    let (mut x, mut v) = (x0, v0);
    let mut out = Vec::with_capacity(tr.n + 1);
    out.push(x);
    for i in 0..tr.n { v = axpy(v, tr.h, tr.grav(i, x)); x = axpy(x, tr.h, v); out.push(x); }
    out
}

/// a point riding with body k (held offset from it over the window)
fn ride(tr: &Track, k: usize, p0: V3) -> Vec<V3> {
    let off = sub(p0, tr.p(0, k));
    (0..=tr.n).map(|i| add(tr.p(i, k), off)).collect()
}

/// the moon nearest to p (not the star)
fn nearest_moon(tr: &Track, p: V3) -> Option<(usize, f64)> {
    (0..tr.nb).filter(|k| *k != tr.star).map(|k| (k, norm(sub(p, tr.p(0, k))) - tr.r[k]))
        .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
}

/// on-flags with the LOOK_LEAD_S lead: active at i when the event is on at any step in [i, i + lead]
fn lead(on: &[bool]) -> Vec<bool> {
    let l = (LOOK_LEAD_S / DT).round() as usize;
    let n = on.len();
    let mut out = vec![false; n];
    let mut next_on = usize::MAX;
    for i in (0..n).rev() {
        if on[i] { next_on = i; }
        out[i] = next_on != usize::MAX && next_on - i <= l;
    }
    out
}

/// the look targets for a window: the team (when at work), the swap, the alignments, the moons, the ring.
/// watch = the executor's memory (identity, s watched); missing = fresh
pub fn build(s: &Snap, tr: &Track, watch: &[(String, f64)]) -> Look { build_with(s, tr, watch, &[]) }
/// + the orrery appointments of the window (t = s from its start)
pub fn build_with(s: &Snap, tr: &Track, watch: &[(String, f64)], appts: &[crate::orrery::Appt]) -> Look {
    let n = tr.n;
    let w0 = |id: &str| watch.iter().find(|w| w.0 == id).map(|w| w.1).unwrap_or(0.0);
    let mut tg = vec![];
    // 1. the TEAM at work
    let team = &s.team;
    let evc = event_look();
    // an INCOMING body: still well outside its lane and falling in (the feed moon, a new moon)
    let incoming_k = |k: usize| -> bool {
        let (r, v) = (sub(tr.p(0, k), tr.p(0, tr.star)), sub(tr.v(0, k), tr.v(0, tr.star)));
        norm(r) > C::R_OUT + 0.8 && dot(r, v) < 0.0
    };
    let mut team_vals: Vec<f64> = vec![];
    let mut team_w0 = w0("team");
    let team_x = camera()[2];
    if evc.on && team.at_work() {
        let worked_k = team.target.as_deref().and_then(|nm| idx(tr, nm)).filter(|k| *k != tr.star);
        let inc = worked_k.map(|k| incoming_k(k)).unwrap_or(false);
        let (base, peak) = ev_tier(&evc, team.mode.as_str(), inc);
        let key = format!("team:{}:{}:{}", team.mode, team.target.as_deref().unwrap_or(""), inc);
        let t0 = ev_start(&key, s.t);
        team_vals = ev_vals(n, s.t, t0, base, peak, evc.tau).into_iter().map(|v| v * team_x).collect();
        team_w0 = team_w0.min(s.t - t0);                       // a new event is watched fresh
    }
    if team.at_work() {
        let mut mem = vec![];
        let worked = team.target.as_deref().and_then(|nm| idx(tr, nm)).filter(|k| *k != tr.star);
        if let Some(k) = worked { mem.push(Member { r: tr.r[k], pos: Pos::Body(k) }); }
        for sh in &team.ships {
            let anchor = worked.map(|k| (k, norm(sub(sh.x, tr.p(0, k))) - tr.r[k])).or_else(|| nearest_moon(tr, sh.x));
            let pos = match anchor { Some((k, d)) if d < TEAM_HOLD_D => ride(tr, k, sh.x), _ => coast(tr, sh.x, sh.v) };
            mem.push(Member { r: TEAM_SHIP_R, pos: Pos::Own(pos) });
            if let (true, Some(b)) = (sh.laser, sh.beam) {
                let pos = match nearest_moon(tr, b) { Some((k, d)) if d < 0.2 => ride(tr, k, b), _ => vec![b; n + 1] };
                mem.push(Member { r: TEAM_BEAM_R, pos: Pos::Own(pos) });
            }
        }
        for nk in &team.nukes {
            // ballistic to its fuse (FUSE above the target / its closest approach inside FUSE_NEAR / NUKE_LIFE), the
            // blast held NUKE_FLASH_S
            let path = coast(tr, nk.x, nk.v);
            let tk = idx(tr, &nk.target);
            let mut det = n;
            let mut prev = f64::INFINITY;
            for (i, p) in path.iter().enumerate() {
                if nk.age + i as f64 * tr.h > C::NUKE_LIFE { det = i; break; }
                if let Some(k) = tk {
                    let surf = norm(sub(*p, tr.p(i, k))) - tr.r[k];
                    if surf <= C::FUSE || (surf > prev && prev < C::FUSE_NEAR) { det = i; break; }
                    prev = surf;
                }
            }
            let flash = det + (NUKE_FLASH_S / DT).round() as usize;
            let pos: Vec<V3> = (0..=n).map(|i| path[i.min(det)]).collect();
            let mut on = vec![false; n + 1];
            for o in on.iter_mut().take(flash.min(n) + 1) { *o = true; }
            // the blast is predicted: the value climbs over EV_LEAD_S before it, peaks at it, falls after
            let nvals: Vec<f64> = if evc.on {
                (0..=n).map(|i| { let dt = (i as f64 - det as f64) * DT;
                                  if dt < 0.0 { evc.big + (evc.hot - evc.big) * (1.0 + dt / EV_LEAD_S).clamp(0.0, 1.0) }
                                  else { evc.big + (evc.hot - evc.big) * (-dt / (0.5 * NUKE_FLASH_S)).exp() } }).collect()
            } else { vec![] };
            // a nuke member is only "on" while it flies / flashes: a separate target with the team's identity
            tg.push(Tgt { id: "team".into(), rank: Rank::Team, val: VAL_TEAM * team_x, all: false, ring: false, orr: vec![], group: false,
                          mem: vec![Member { r: TEAM_NUKE_R, pos: Pos::Own(pos) }], on, w0: team_w0, vals: nvals });
        }
        if !mem.is_empty() {
            tg.push(Tgt { id: "team".into(), rank: Rank::Team, val: VAL_TEAM * team_x, all: false, ring: false, orr: vec![], group: frame_big()[1] > 0.0, mem, on: vec![], w0: team_w0, vals: team_vals.clone() });
        }
    }
    // 1b. an INCOMING body is worth watching from the moment it appears (before the ships work on it)
    if evc.on {
        for k in 0..tr.nb {
            if k == tr.star || !incoming_k(k) { continue; }
            let key = format!("arr:{}", tr.names[k]);
            let t0 = ev_start(&key, s.t);
            tg.push(Tgt { id: key.clone(), rank: Rank::Event, val: evc.path, all: false, ring: false, orr: vec![], group: false,
                          mem: vec![Member { r: tr.r[k], pos: Pos::Body(k) }], on: vec![], w0: w0(&key).min(s.t - t0),
                          vals: ev_vals(n, s.t, t0, evc.path, evc.hot, evc.tau) });
        }
    }
    // 2a. the HORSESHOE SWAP: the pair inside its swap window (the sim's pass gate), from LOOK_LEAD_S before
    if let (Some(a), Some(b)) = (idx(tr, C::PAIR[0]), idx(tr, C::PAIR[1])) {
        let gate = C::PAIR_GATE_DEG.to_radians();
        let on: Vec<bool> = (0..=n).map(|i| {
            let st = tr.p(i, tr.star);
            angle(sub(tr.p(i, a), st), sub(tr.p(i, b), st)) < gate
        }).collect();
        if on.iter().any(|x| *x) {
            tg.push(Tgt { id: "swap".into(), rank: Rank::Event, val: VAL_SWAP, all: true, ring: false, orr: vec![], group: false,
                          mem: vec![Member { r: tr.r[a], pos: Pos::Body(a) }, Member { r: tr.r[b], pos: Pos::Body(b) }],
                          on: lead(&on), w0: w0("swap"), vals: vec![] });
        }
    }
    // 2b. RESONANCE ALIGNMENTS: two moons and the star in one row (either side of the star)
    let tol = ALIGN_DEG.to_radians();
    let moons: Vec<usize> = (0..tr.nb).filter(|k| *k != tr.star).collect();
    for (ia, &a) in moons.iter().enumerate() {
        for &b in moons.iter().skip(ia + 1) {
            let on: Vec<bool> = (0..=n).map(|i| {
                let st = tr.p(i, tr.star);
                let th = angle(sub(tr.p(i, a), st), sub(tr.p(i, b), st));
                th.min(std::f64::consts::PI - th) < tol
            }).collect();
            if on.iter().any(|x| *x) {
                tg.push(Tgt { id: format!("align:{}-{}", tr.names[a], tr.names[b]), rank: Rank::Event, val: VAL_ALIGN, all: true,
                              ring: false, orr: vec![], group: false, mem: vec![Member { r: tr.r[a], pos: Pos::Body(a) }, Member { r: tr.r[b], pos: Pos::Body(b) }],
                              on: lead(&on), w0: w0(&format!("align:{}-{}", tr.names[a], tr.names[b])), vals: vec![] });
            }
        }
    }
    // 3. the moons and the ring (never the star)
    for &k in &moons {
        let worked_now = team.at_work() && team.target.as_deref() == Some(tr.names[k].as_str());
        tg.push(Tgt { id: tr.names[k].clone(), rank: Rank::Rest, val: if worked_now { VAL_MOON } else { rest_look()[0] }, all: false, ring: false, orr: vec![], group: false,
                      mem: vec![Member { r: tr.r[k], pos: Pos::Body(k) }], on: vec![], w0: w0(&tr.names[k]), vals: vec![] });
    }
    // 4. the outside ORRERY: the window's appointments, the ORR_PER_HIT biggest per drum hit
    let ov = orrery_look();
    if ov > 0.0 && !appts.is_empty() {
        let big = |a: &crate::orrery::Appt| a.w * a.size.iter().cloned().fold(0.0, f64::max);
        let mut v: Vec<&crate::orrery::Appt> = appts.iter().filter(|a| a.pts.len() >= 2).collect();
        v.sort_by(|a, b| a.t.partial_cmp(&b.t).unwrap().then(big(b).partial_cmp(&big(a)).unwrap()));
        let mut keep: Vec<crate::orrery::Appt> = vec![];
        let (mut t_last, mut k) = (f64::NAN, 0usize);
        for a in v {
            if (a.t - t_last).abs() > 1e-6 { t_last = a.t; k = 0; }
            if k < ORR_PER_HIT { keep.push(a.clone()); }
            k += 1;
        }
        let on: Vec<bool> = (0..=n).map(|i| keep.iter().any(|a| orr_on(a, i as f64 * DT))).collect();
        if on.iter().any(|x| *x) {
            tg.push(Tgt { id: "orr".into(), rank: Rank::Rest, val: ov, all: false, ring: false, orr: keep, group: false, mem: vec![], on, w0: w0("orr"), vals: vec![] });
        }
    }
    // 5. the outside orrery's BODIES rushing past (orrery.rs Outside): the OUT_LOOK_N that come closest to the ship's
    //    place now, one target "out" (its best-framed member), the orrery's look value
    if ov > 0.0 {
        if let (Some(o), Some(sh)) = (crate::orrery::outside(), s.ship.as_ref()) {
            let mut near: Vec<(f64, Member)> = vec![];
            for b in &o.bodies {
                let pos: Option<Vec<V3>> = (0..=n).map(|i| o.at(b, s.t + i as f64 * DT)).collect();
                let Some(pos) = pos else { continue };
                let dmin = pos.iter().map(|p| norm(sub(*p, sh.x))).fold(f64::INFINITY, f64::min);
                near.push((dmin / b.r.max(1e-6), Member { r: b.r, pos: Pos::Own(pos) }));
            }
            near.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            let mem: Vec<Member> = near.into_iter().take(OUT_LOOK_N).map(|x| x.1).collect();
            if !mem.is_empty() {
                tg.push(Tgt { id: "out".into(), rank: Rank::Rest, val: ov, all: false, ring: false, orr: vec![], group: false, mem, on: vec![], w0: w0("out"), vals: vec![] });
            }
        }
    }
    tg.push(Tgt { id: "ring".into(), rank: Rank::Rest, val: rest_look()[1], all: false, ring: true, orr: vec![], group: false, mem: vec![], on: vec![], w0: w0("ring"), vals: vec![] });
    let lk = Look { tg, n };
    if camera()[0] > 0.0 { subject_note(&lk, tr, s); }
    lk
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn watch_fatigue_shape() {
        // fresh: full value; 25 s watched: half way to neutral; 30 s: neutral, never below
        assert!((watched_val(1.0, 0.0) - 1.0).abs() < 1e-12);
        assert!((watched_val(1.0, 30.0) - V_NEUTRAL).abs() < 1e-12);
        assert!((watched_val(0.2, 30.0) - 0.2).abs() < 1e-12);
        let mid = watched_val(1.0, 25.0);
        assert!(mid > V_NEUTRAL && mid < 1.0);
        // watching 30 s straight: full; 15 s elsewhere: back at the onset (the bonus is back)
        let mut w = 0.0;
        for _ in 0..300 { w = watch_step(w, 1.0, 0.1); }
        assert!((w - WATCH_FULL_S).abs() < 1e-9);
        for _ in 0..150 { w = watch_step(w, 0.0, 0.1); }
        assert!((w - WATCH_ONSET_S).abs() < 1e-6, "{w}");
        assert!((watch_g(w) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn behind_the_hole_is_hidden() {
        set_hole_shadow(1.0);
        let st = [0.0, 0.0, 0.0];
        assert!(hidden([3.0, 0.0, 0.5], [-2.0, 0.0, 0.0], st));          // straight through the shadow
        assert!(!hidden([3.0, 0.0, 0.5], [2.0, 0.0, 0.0], st));          // on the ship's own side
        assert!(!hidden([3.0, 0.0, 4.0], [-2.0, 0.0, 0.0], st));         // the line passes above the shadow (1.25 from the centre)
        set_hole_shadow(0.0);
        assert!(!hidden([3.0, 0.0, 0.5], [-2.0, 0.0, 0.0], st));         // off = the plain ringbox
    }

    #[test]
    fn lead_window() {
        let mut on = vec![false; 200];
        for o in on.iter_mut().take(150).skip(100) { *o = true; }
        let l = lead(&on);
        assert!(!l[39] && l[40] && l[149] && !l[150]);
    }
}

#[cfg(test)]
mod too_big_tests {
    use super::*;
    #[test]
    fn closer_is_not_always_better() {
        set_frame_big(0.0, 0.0);
        assert!(too_big(0.9) == 1.0);
        set_frame_big(0.25, 0.5);
        let s = SCREEN_HALF;
        assert!(too_big((0.2 * s).sin()) == 1.0);
        assert!((too_big((0.5 * s).sin()) - 0.5).abs() < 1e-9);
        assert!((too_big((0.75 * s).sin()) - 0.25).abs() < 1e-9);
        assert!(too_big((1.2 * s).sin()) == 0.0);
        // a moon of radius 0.15: best somewhere off its surface, worse right on top of it and far away
        let (far, good, glued) = (size(0.15, 20.0), size(0.15, 1.5), size(0.15, 0.3));
        assert!(good > far && good > glued, "{far} {good} {glued}");
        set_frame_big(0.0, 0.0);
    }
}

#[cfg(test)]
mod orr_look_tests {
    use super::*;
    use crate::orrery::Appt;
    #[test]
    fn a_line_up_is_something_to_look_at() {
        // a straight tube along +x through (0, 5, 0), standing still, hit at 1 s, apparent radius 0.1 rad
        let a = Appt { t: 1.0, pts: vec![[-2.0, 5.0, 0.0], [2.0, 5.0, 0.0]], vel: vec![[0.0; 3]; 2], x_out: vec![0.2; 2], x_in: vec![0.1; 2],
                       size: vec![0.1; 2], w: 1.0, id: 1 };
        let tg = Tgt { id: "orr".into(), rank: Rank::Rest, val: 0.4, all: false, ring: false, orr: vec![a], group: false, mem: vec![], on: vec![], w0: 0.0, vals: vec![] };
        let i = (1.0 / DT).round() as usize;
        let (z, d) = orr_best(&tg, i, [0.0, 5.0, 0.0]);
        assert!(z > 0.8 && (d[0] + 1.0).abs() < 1e-9, "{z} {d:?}");                 // on the tube: seen looking back along it
        assert!(orr_best(&tg, i, [0.0, 5.6, 0.0]).0 < 0.1 * z);                      // well outside the tube: (nearly) gone
        assert!(orr_best(&tg, (4.0 / DT) as usize, [0.0, 5.0, 0.0]).0 == 0.0);       // long after the hit: nothing
    }
}

#[cfg(test)]
mod ring_block_tests {
    use super::*;
    #[test]
    fn the_ring_blocks_what_is_behind_it() {
        let st = [0.0; 3];
        set_ring_blocks(true);
        assert!(ring_blocked([1.7, 0.0, 0.3], [1.7, 0.0, -5.0], st));        // just above the sheet, looking down through it
        assert!(!ring_blocked([1.7, 0.0, 0.3], [1.7, 0.0, 5.0], st));        // looking up
        assert!(!ring_blocked([1.7, 0.0, 0.3], [2.0, 0.5, 0.0], st));        // a moon in the plane: not behind it
        assert!(!ring_blocked([4.0, 0.0, 0.3], [4.0, 0.0, -5.0], st));       // outside the ring: clear view down
        assert!(ring_blocked_dir([4.0, 0.0, 1.0], unit([-1.0, 0.0, -0.5]), st));   // from outside, down across the ring
        set_ring_blocks(false);
        assert!(!ring_blocked([1.7, 0.0, 0.3], [1.7, 0.0, -5.0], st));
    }
}

#[cfg(test)]
mod event_tests {
    use super::*;
    #[test]
    fn an_event_spikes_then_settles() {
        let c = EvCfg { on: true, routine: 0.5, path: 0.8, big: 1.0, hot: 1.667, tau: 10.0 };
        assert_eq!(ev_tier(&c, "trim", false), (0.5, 0.6));
        assert_eq!(ev_tier(&c, "demolish", false), (1.0, 1.667));
        assert_eq!(ev_tier(&c, "fix", true), (1.0, 1.667));
        assert!(ev_tier(&c, "fix", false).1 < 1.667);
        let v = ev_vals(360, 100.0, 100.0, 1.0, 1.667, 10.0);          // the event starts now
        assert!((v[0] - 1.667).abs() < 1e-9 && v[360] < v[0] && v[360] > 1.0);
        let late = ev_vals(10, 160.0, 100.0, 1.0, 1.667, 10.0);       // a minute later: the baseline
        assert!((late[0] - 1.0).abs() < 0.01);
        let t0 = ev_start("test:a", 50.0);
        assert_eq!(ev_start("test:a", 52.0), t0);                      // the same event keeps its start
        assert_eq!(ev_start("test:a", 70.0), 70.0);                    // not seen for a while: a new one
    }
}
