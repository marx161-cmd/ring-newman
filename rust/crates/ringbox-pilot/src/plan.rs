//! One planning window (PILOT stage 1 on a ship): candidates per hit -> BEAM over event sequences (reachability mask
//! = the minimum-norm thrust spline through the waypoints stays under the drive) -> EXACT scorer (the ship flown by the
//! tracker on the pad model, events seen from it, the dumb reward + the wreck cost) -> sep-CMA polish -> the plan.
use crate::events::{self, Ev};
use crate::look::{self, Look};
use crate::model::*;
use crate::predict::{ballistic, predict, Basis, Track};
use crate::snap::Snap;
use ringbox_core::consts as C;
use std::time::Instant;

pub const K: usize = 10;
pub const A_MASK: f64 = 1.5;
pub const T_LOOK0: f64 = 1.2;
/// 2026-11-21 COMMITMENT (PILOT's inertia lesson; penalise, don't ban): a plan that departs from the one flying pays
/// SWITCH_W x its deviation over the overlap (nose angle / pi + path distance / SWITCH_D, halved, mean)
pub const SWITCH_W: f64 = 0.4;
pub const SWITCH_D: f64 = 0.3;
/// 2026-11-25 (user: "what if a plan runs low, do we then favour a new plan?" -- it did not: a running plan landing 0 was
/// kept against a better new one, the switch cost being the same whatever the running plan was still worth). Host
/// values [full, floor]: the switch cost x clamp(the running plan's fly rewards still ahead / full, floor, 1).
/// full 0 = off (always the whole cost). Autopilot.set_switch_worth.
static SWITCH_WORTH: std::sync::Mutex<[f64; 2]> = std::sync::Mutex::new([0.0; 2]);
pub fn set_switch_worth(full: f64, floor: f64) { if let Ok(mut s) = SWITCH_WORTH.lock() { *s = [full.max(0.0), floor.clamp(0.0, 1.0)]; } }
pub fn switch_worth() -> [f64; 2] { SWITCH_WORTH.lock().map(|s| *s).unwrap_or([0.0; 2]) }
pub fn switch_scale(kept: &Flight) -> f64 {
    let [full, floor] = switch_worth();
    if full <= 0.0 { 1.0 } else { ((kept.landed + kept.dual + kept.combo.bonus) / full).clamp(floor, 1.0) }
}
/// 2026-11-25 THE BOX WALL (found the same day: ship P "flew out of the system" 3 times in 7 min -- the stage, a moon's
/// distance + STAGE_FREE, had grown to 7.2..10.4 su while the core removes a ship on an open orbit beyond its exit at
/// 7.2; and the deep search's plans earn ~2..3, so the 0.15 / su stage cost and even the wreck's 3.0 no longer held it).
/// The mirror of the hole's no-go cost: beyond `r` from the star a step costs its depth (0 at r, 1 at r + soft and
/// beyond), a flight w x (deepest step + mean). Penalised, not banned. [r, soft, w]; w 0 = off. Autopilot.set_wall.
static WALL: std::sync::Mutex<[f64; 3]> = std::sync::Mutex::new([0.0; 3]);
pub fn set_wall(r: f64, soft: f64, w: f64) { if let Ok(mut s) = WALL.lock() { *s = [r.max(0.0), soft.max(1e-3), w.max(0.0)]; } }
pub fn wall() -> [f64; 3] { WALL.lock().map(|s| *s).unwrap_or([0.0; 3]) }
pub fn wall_cost(rs: impl Iterator<Item = f64>, r0: f64, soft: f64) -> f64 {
    let (mut tot, mut deep, mut n) = (0.0, 0.0f64, 0usize);
    for r in rs { let d = ((r - r0) / soft).clamp(0.0, 1.0); tot += d; deep = deep.max(d); n += 1; }
    if n == 0 { 0.0 } else { deep + tot / n as f64 }
}

/// 2026-11-25 THE WATCHING MOVES (the user's point 2: "what are those standard moves exactly and could we change or
/// improve those or add to them?" -- every standard move was a rescue: settle, home, climb, leave). Four more, offered
/// as finalists beside the beam's (the exact score decides; coast stays, the free baseline):
///   VANTAGE     be above / below the ring plane over the moon the team works on, moving with it, nose on it
///   FOLLOW      keep station close to that moon (two points riding with it)
///   DODGE       the coast enters an outside body's keep-out: a push sideways off its path
///   REPOSITION  a burn that brings the coast onto one of the next window's best line-ups (orrery.rs far)
/// + PROSPECT: a flight whose window ENDS on the way to one of those line-ups earns w x its credit (0..1 x weight x
/// size; the best one only) -- without it nothing would pay for a move toward something beyond the 6 s.
/// [moves on (> 0.5), prospect weight]. Autopilot.set_moves.
static MOVES: std::sync::Mutex<[f64; 2]> = std::sync::Mutex::new([0.0; 2]);
pub fn set_moves(on: bool, prospect_w: f64) { if let Ok(mut s) = MOVES.lock() { *s = [if on { 1.0 } else { 0.0 }, prospect_w.max(0.0)]; } }
pub fn moves() -> [f64; 2] { MOVES.lock().map(|s| *s).unwrap_or([0.0; 2]) }
const VANTAGE_H: [f64; 2] = [0.8, 1.6];
const FOLLOW_D: [f64; 2] = [0.4, 0.8];

/// TWO KINDS AT ONCE (events.rs dual): a landed hit with a second, different kind on screen counts x this. 1 = off.
static DUAL_BITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0x3ff0_0000_0000_0000);
pub fn set_dual(x: f64) { DUAL_BITS.store(x.max(1.0).to_bits(), std::sync::atomic::Ordering::Relaxed); }
pub fn dual_x() -> f64 { f64::from_bits(DUAL_BITS.load(std::sync::atomic::Ordering::Relaxed)) }
fn commit_tail() -> bool { std::env::var("RINGBOX_PILOT_COMMIT_TAIL").map(|v| v.trim() != "0").unwrap_or(true) }
/// the nose's pull toward the most interesting body nearby (apparent size^4 weighted) vs 1 at a planned look
pub const INTEREST_W: f64 = 0.35;
pub const LOOK_AFTER: f64 = 0.25;
/// 2026-11-21 NOSE POLICY (user: "it's space, he doesn't need to look where he flies. He should look to where stuff is
/// interesting, and only start facing where he needs to fly if (a) there's something interesting there or (b) he needs
/// the big thrusters to make his move"): the nose = the interest look (planned looks + the size-weighted pull) EXCEPT
/// while a BIG burn is planned: the drive the plan asks for (its thrust spline, the max over the next BURN_LEAD_S --
/// the calm nose needs ~1.5 s to swing) blends the nose onto +/- the burn axis (the side nearer the interest look:
/// RT or LT, never more than 90 deg away) from BURN_LO to BURN_HI su/su^2. Below BURN_LO the tracker flies the
/// correction with the nose where it is: RT/LT for the part along the nose, the rest across it -- the PLAIN ship: the
/// vertical thrusters (0.9) + a roll; the THRUSTER SHIP (model.rs thruster_ship s > 0, ring_newman s = 1/3): its
/// sideways and up/down thruster pairs, each up to 2 s x A = 1.0 at s = 1/3, no roll (2026-11-26 SHIPP-FIX: this said
/// "shipP has no sideways thrusters", stale since the thruster ship). BURN_HI = the plain ship's vertical thrusters'
/// limit (0.9; the thruster ship's cross thrust per axis is 1.0, so the blend tops out a little early there -- kept,
/// see the shipp-fix report): above it only the main drive (1.5, along the nose) can deliver. (a) needs no rule of
/// its own: a flight direction with something interesting in it IS the interest look.
pub const BURN_LO: f64 = 0.6;
pub const BURN_HI: f64 = 0.9;
pub const BURN_LEAD_S: f64 = 1.5;
fn dbg() -> bool { std::env::var("RINGBOX_PILOT_DEBUG").map(|v| v == "1").unwrap_or(false) }
/// 2026-11-21 THE STAGE (fix for the parked dancer; penalise, don't ban): the action = the star, the moons' orbits and
/// the ring. STAGE radius round the star = max(R_OUT, every moon's distance + its CLOSE range) + STAGE_FREE. Outside it
/// every step costs STAGE_W x the excess (su), mean over the window, and the window's END costs HOME_W x the mean
/// excess of the COAST from there over EXT_S more real s (the window is only 6 s: a fast pass looks fine inside it and
/// still leaves; a ship falling back already pays less, one parked far out keeps paying). Inside the stage on a coast
/// that stays inside, both are exactly 0: the dancer's own scoring is untouched. A cost only, never a limit.
pub const STAGE_FREE: f64 = 1.5;
/// 2026-11-25 (user: let ship P out toward the closer star's path): the host may widen the free margin
/// (Autopilot.set_stage_free); unset / negative = STAGE_FREE
static STAGE_FREE_BITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0x7ff8_0000_0000_0000);
pub fn set_stage_free(v: f64) { STAGE_FREE_BITS.store(v.to_bits(), std::sync::atomic::Ordering::Relaxed); }
pub fn stage_free() -> f64 { let v = f64::from_bits(STAGE_FREE_BITS.load(std::sync::atomic::Ordering::Relaxed)); if v.is_finite() && v >= 0.0 { v } else { STAGE_FREE } }
pub const STAGE_W: f64 = 0.15;
pub const HOME_W: f64 = 0.15;
pub const EXT_S: f64 = 12.0;
const EXT_N: usize = 48;
/// HOME candidates: end the window falling toward the star at these radial speeds (su / su), tangential motion kept
const HOME_VR: [f64; 4] = [0.0, 0.3, 0.6, 1.0];

#[derive(Clone, Copy, Debug)]
pub struct Budget {
    pub beam: usize,
    pub top_exact: usize,
    pub cma_gens: usize,
    pub cma_lam: usize,
    /// DEEP SEARCH (2026-11-25, user: "make the search really work for it ... 4 cores ... let them search for a second
    /// or two"): > 0 = a TIME budget -- the polish runs on the best DEEP_POLISH finalists until this many s after the
    /// request (cma_gens is ignored), and the executor plans from where the ship WILL be then (autopilot.rs advance).
    pub time_s: f64,
    /// worker threads for the beam, the exact flights and the polish (1 = all inline, as before)
    pub threads: usize,
}
impl Budget {
    pub const DESKTOP: Budget = Budget { beam: 12, top_exact: 8, cma_gens: 10, cma_lam: 12, time_s: 0.0, threads: 1 };
    pub const PHONE: Budget = Budget { beam: 8, top_exact: 5, cma_gens: 6, cma_lam: 8, time_s: 0.0, threads: 1 };
    /// the teacher's deep search: a wide beam, many exact flights, the polish until the time is up
    pub fn deep(time_s: f64, threads: usize) -> Budget {
        let th = threads.max(1);
        Budget { beam: 48, top_exact: 32, cma_gens: 10, cma_lam: 4 * th.max(3), time_s: time_s.max(0.05), threads: th }
    }

    /// INTENT ROUTE (2026-11-28, the owner: "the search budget about 0.1 s"): the phone's measured sweet spot -- a route
    /// makes the candidates good, so the beam can stay small and 0.1 s of polish on one thread is where more stops paying.
    pub fn intent(time_s: f64, threads: usize) -> Budget {
        let th = threads.max(1);
        Budget { beam: 12, top_exact: 8, cma_gens: 6, cma_lam: 4 * th.max(3), time_s: time_s.max(0.05), threads: th }
    }
}
/// finalists polished in a deep search (the time left is shared between them)
pub const DEEP_POLISH: usize = 3;

fn low_priority() {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    unsafe {
        extern "C" { fn setpriority(which: i32, who: u32, prio: i32) -> i32; fn gettid() -> i32; }
        setpriority(0, gettid() as u32, 10);                       // this thread only: the music and the renderer go first
    }
}
/// THE SEARCH'S STANDING POOL (2026-11-25, user: "if that's gonna help we should do it"): the first version started
/// its threads anew for every beam step and every polish generation (~1,400 thread starts a second). One pool of
/// low-priority threads, kept for the life of the process (rebuilt only when another thread count is asked for).
static POOL: std::sync::Mutex<Option<(usize, std::sync::Arc<rayon::ThreadPool>)>> = std::sync::Mutex::new(None);
fn pool(threads: usize) -> Option<std::sync::Arc<rayon::ThreadPool>> {
    let mut g = POOL.lock().ok()?;
    if let Some((n, p)) = g.as_ref() { if *n == threads { return Some(p.clone()); } }
    let p = rayon::ThreadPoolBuilder::new().num_threads(threads).thread_name(|i| format!("ringbox-search-{i}"))
        .start_handler(|_| low_priority()).build().ok()?;
    let p = std::sync::Arc::new(p);
    *g = Some((threads, p.clone()));
    Some(p)
}
/// f over the items on the standing pool's `threads` threads (low priority), results in the items' order; 1 = inline
pub fn par_map<T: Send, R: Send>(threads: usize, items: Vec<T>, f: impl Fn(T) -> R + Sync + Send) -> Vec<R> {
    use rayon::prelude::*;
    if threads <= 1 || items.len() <= 1 { return items.into_iter().map(f).collect(); }
    if std::env::var("RINGBOX_SEARCH_POOL").map(|v| v == "0").unwrap_or(false) { return par_map_scoped(threads, items, f); }
    match pool(threads) {
        Some(p) => p.install(|| items.into_par_iter().map(f).collect()),
        None => items.into_iter().map(f).collect(),
    }
}

/// the first version (threads started per call), kept for comparison: RINGBOX_SEARCH_POOL=0
fn par_map_scoped<T: Send, R: Send>(threads: usize, items: Vec<T>, f: impl Fn(T) -> R + Sync) -> Vec<R> {
    let n = items.len();
    let q = std::sync::Mutex::new(items.into_iter().enumerate());
    let out = std::sync::Mutex::new((0..n).map(|_| None).collect::<Vec<Option<R>>>());
    std::thread::scope(|sc| {
        for _ in 0..threads.min(n) {
            sc.spawn(|| {
                low_priority();
                loop {
                    let it = q.lock().unwrap().next();
                    let Some((i, x)) = it else { break };
                    let r = f(x);
                    out.lock().unwrap()[i] = Some(r);
                }
            });
        }
    });
    out.into_inner().unwrap().into_iter().map(|x| x.unwrap()).collect()
}

/// a waypoint: be at p at step i (the intended event: kind, body), looking at `look`
#[derive(Clone, Debug)]
pub struct Wp {
    pub i: usize,
    pub p: V3,
    pub look: Option<usize>,
    pub guess: f64,
    pub kind: &'static str,
    pub body: usize,
    pub body2: usize,
    /// look along this DIRECTION at the waypoint (orrery appointments: the line-up is not a body of the track)
    pub look_dir: Option<V3>,
}

/// a waypoint carried to the next window (absolute time, body NAMES: the next snapshot may order them differently)
#[derive(Clone, Debug)]
pub struct Seed {
    pub t_abs: f64,
    pub p: V3,
    pub look: Option<String>,
    pub guess: f64,
    pub kind: &'static str,
    pub body: String,
    pub body2: String,
}

pub struct Req {
    pub id: u64,
    pub snap: Snap,
    /// hits (s from snap.t, weight), inside (0, H)
    pub hits: Vec<(f64, f64)>,
    pub src: &'static str,
    pub seeds: Vec<Seed>,
    pub budget: Budget,
    /// the plan the executor is flying now (a candidate: a new plan must beat it)
    pub keep: Option<Plan>,
    /// COMBO memory: a star pass already flown whose combo is still open (abs time, its closeness weight, on a hit,
    /// the thrust delta-v spent since it) -- a moon swing in this window still completes it
    pub combo: Option<ComboMem>,
    /// FATIGUE memory: the passes already flown (abs time, body name, close_w), FATIGUE_KEEP_S back
    pub passes: Vec<(f64, String, f64)>,
    /// TWO JOBS watching-fatigue memory: (look target identity, s watched) -- look.rs
    pub watch: Vec<(String, f64)>,
    /// ORRERY appointments inside the window (t = s from snap.t): orrery.rs
    pub appts: Vec<crate::orrery::Appt>,
    /// SHIPP-FIX (2026-11-26): the executor's notes on this request (where its start came from, the reflex), copied
    /// into the label as "exec"; Null = none
    pub exec: serde_json::Value,
    /// INTENT ROUTE (2026-11-28): the human's likely path + the recognised move's station; None = today's planner
    pub route: Option<Route>,
}

#[derive(Clone, Copy, Debug)]
pub struct ComboMem { pub t_abs: f64, pub w: f64, pub beat: bool, pub dv: f64 }

/// 2026-11-28 INTENT ROUTE (the human steers the PLAN, not the ship): the pilot's pad rolled forward over the horizon
/// -- the LIKELY PATH -- as a "plan as data" reference in the camera planner's `Path` shape (knots of position + nose +
/// timing), plus the station the recognised move asks for. The planner treats it two ways:
///   - a SCORE TERM: every candidate pays w_path x its mean distance from the path (so "near the intent, flyable");
///   - a CANDIDATE FAMILY: the path itself fitted to the thrust spline, and a leg to the station.
/// Safety terms (wreck / no-go / wall / escape / keep-out) are never scaled by any of it. The camera pilot's warm start
/// (`Req.warm`) is the precedent; this is the same idea for a ship. Empty = no intent (today's planner, bit for bit).
#[derive(Clone, Debug, Default)]
pub struct Route {
    /// absolute pilot time of xs[0]
    pub t0: f64,
    /// s between samples (the rollout's DT unless the host says otherwise)
    pub dt: f64,
    pub xs: Vec<V3>,
    /// the nose per sample (unit); may be empty
    pub look: Vec<V3>,
    /// the rollout's APPLIED thrust per sample (su/su^2): what his pad really asks the drive for -- the near window's
    /// "act at once, in proportion" is measured against this
    pub as_: Vec<V3>,
    /// the recognised move's station at the window's end (world point) and the velocity to arrive with
    pub station: Option<V3>,
    pub station_v: Option<V3>,
    /// what the recogniser said (for the label / the HUD): move ("aim" | "lock" | "climb" | "sling"), its body
    pub mv: &'static str,
    pub target: String,
    /// cost per su of mean distance from the path (0 = the path is only a candidate, never a penalty)
    pub w_path: f64,
    /// reward 0..w_tgt for ending the window at the station (0 by TGT_SCALE su away)
    pub w_tgt: f64,
    /// how much of the path's ATTITUDE the flight's nose takes (0 = the plan's own look, 1 = his nose)
    pub att: f64,
    /// the dance / teacher rewards are scaled by this while an intent flies (1 = as today, 0 = off)
    pub reward_scale: f64,
    /// 1 = the NEAR-TERM RULE is armed (the first NEAR_S of the window must be his path and his nose, hard-capped);
    /// 0 = the old 6 s-mean-only cost
    pub near: f64,
    /// multiplier on the switch cost against the running plan (hysteresis: an unchanged input keeps the same route)
    pub sw: f64,
    /// multiplier on the tracker's calm-nose limits for this plan (the rollout's nose turns at the pad's own rate;
    /// 1 = the calm nose of a dance, 2 = his hands)
    pub nose: f64,
    /// multiplier on the BOX WALL cost (the intent's own path may not trade the box for his gas: measured, ship P left
    /// the system 4 times in a 21 min cockpit session with the wall at its dance weight)
    pub wall_k: f64,
}

/// INTENT: the near window (s) -- the part of the route he judges next; the cost there is NEAR_K x heavier and the
/// deviation has a CAP (su), the nose must be his (att 1) and the drive must deliver his gas, all soft-but-steep and
/// together at most NEAR_MAX_PEN so a wreck / escape / no-go always outbids them (safety is never traded for intent).
pub const NEAR_S: f64 = 1.5;
pub const NEAR_K: f64 = 3.0;
pub const NEAR_CAP: f64 = 0.12;
pub const NEAR_W: f64 = 8.0;
pub const NEAR_ANG: f64 = 8f64.to_radians();
pub const NEAR_AW: f64 = 4.0;
pub const NEAR_TW: f64 = 6.0;
pub const NEAR_MAX_PEN: f64 = 2.5;
/// how far the roll-out's attitude blend is his out to (s) before it eases to Route.att
pub const NEAR_ATT_S: f64 = 1.5;
impl Route {
    /// the path at absolute time t (clamped at both ends): (position, nose-if-any)
    pub fn at(&self, t: f64) -> Option<(V3, Option<V3>)> {
        let n = self.xs.len();
        if n == 0 || self.dt <= 0.0 { return None; }
        let f = ((t - self.t0) / self.dt).clamp(0.0, (n - 1) as f64);
        let i = f.floor() as usize;
        let j = (i + 1).min(n - 1);
        let u = f - i as f64;
        let lerp = |a: V3, b: V3| add(sc(a, 1.0 - u), sc(b, u));
        let look = if self.look.len() == n { Some(unit(lerp(self.look[i], self.look[j]))) } else { None };
        Some((lerp(self.xs[i], self.xs[j]), look))
    }
    /// mean distance of a flown path from the route (the honest "how literally did it follow me" number)
    pub fn mean_off(&self, t0: f64, xs: &[V3]) -> f64 {
        let mut a = 0.0;
        let mut c = 0usize;
        for (i, x) in xs.iter().enumerate() {
            if let Some((xr, _)) = self.at(t0 + i as f64 * DT) { a += norm(sub(*x, xr)); c += 1; }
        }
        if c == 0 { 0.0 } else { a / c as f64 }
    }
}

/// INTENT: the target term's distance scale (su): a window ending within this of the station earns the rest of w_tgt
pub const TGT_SCALE: f64 = 3.0;
/// INTENT: the rollout's input fade -- the held pad is assumed to continue, fading to zero between FADE_AT and the end
/// of the horizon, so a path SETTLES instead of accelerating / spinning for ever (the owner's rule)
pub const INTENT_FADE_AT: f64 = 1.2;

/// THE INTENT PATH (2026-11-28): the ship rolled forward over the planning horizon under the pad held, the same pad law
/// and the same predicted gravity the candidates are flown with (measured stick -> spin / thrust gains included), with
/// the input fading out after INTENT_FADE_AT so the path settles. -> the reference Path + nothing else.
pub fn rollout_route(s: &Snap, pad: Pad, fade_at: f64) -> Route {
    let tr = predict(s, N);
    let h = tr.h;
    let mut route = Route { t0: s.t, dt: DT, w_path: 1.0, reward_scale: 1.0, ..Default::default() };
    let Some(ship) = s.ship.clone() else { return route; };
    let mut sh = ship;
    route.xs.push(sh.x);
    route.look.push(sh.fw);
    let end = N as f64 * DT;
    for i in 0..N {
        let t = i as f64 * DT;
        let f = if fade_at <= 0.0 || t <= fade_at { 1.0 } else { (1.0 - (t - fade_at) / (end - fade_at).max(1e-6)).clamp(0.0, 1.0) };
        // the pad held, faded: stick deflections and the drive alike (a held gas settles at a higher speed, a held stick
        // stops turning -- "keep the motion we have, changed like that")
        let p = Pad { ls: [pad.ls[0] * f, pad.ls[1] * f], rs: [pad.rs[0] * f, pad.rs[1] * f], rt: pad.rt * f, lt: pad.lt * f,
                      lb: pad.lb && f >= 0.999, rb: false, side: pad.side * f };
        let g = tr.grav(i, sh.x);
        let a = pad_step(&mut sh, &p, DT, h, g);
        route.xs.push(sh.x);
        route.look.push(sh.fw);
        route.as_.push(a);
    }
    route
}

/// THE RECOGNISED MOVE -> a station in the predicted window (the team pilot's `Job` shape, one leg): aim / lock ride with
/// the moon named (the station keeps the ship's own offset, clamped to a workable range); climb = a point out of the hole
/// at r 3 ahead on the ship's own orbit; sling = the mirror point through the hole at r 3.5. None = no move.
pub fn move_station(s: &Snap, mv: &str, target: &str) -> Option<(V3, V3, &'static str, String)> {
    let tr = predict(s, N);
    let ship = s.ship.as_ref()?;
    let st = tr.p(N, tr.star);
    match mv {
        "aim" | "lock" => {
            let k = tr.names.iter().position(|x| x == target).filter(|k| *k != tr.star)?;
            let rel = sub(ship.x, tr.p(0, k));
            let d = norm(rel).clamp(if mv == "aim" { 1.2 } else { 0.9 }, 2.8);
            let rel = if norm(rel) > 1e-6 { sc(unit(rel), d) } else { [1.0, 0.0, 0.0] };
            Some((add(tr.p(N, k), rel), tr.v(N, k), if mv == "aim" { "aim" } else { "lock" }, tr.names[k].clone()))
        }
        "climb" => {
            let q = sub(ship.x, tr.p(0, tr.star));
            let out = unit([q[0], q[1], 0.0]);
            let out = if norm(out) < 0.5 { [1.0, 0.0, 0.0] } else { out };
            let ax = unit(cross(out, unit(sub(ship.v, tr.v(0, tr.star)))));       // the orbit's normal
            let ax = if norm(ax) < 0.5 { [0.0, 0.0, 1.0] } else { ax };
            let ahead = rot(out, ax, 90f64.to_radians());
            let r = norm(q).max(2.0) + 0.8;
            Some((add(st, sc(unit(ahead), r.clamp(2.4, 3.6))), tr.v(N, tr.star), "climb", String::new()))
        }
        "sling" => {
            let out = unit(sub(ship.x, tr.p(0, tr.star)));
            let out = if norm(out) < 0.5 { [1.0, 0.0, 0.0] } else { out };
            Some((add(st, sc(out, -3.5)), tr.v(N, tr.star), "sling", String::new()))
        }
        _ => None,
    }
}

/// the intent path as a thrust spline: the K knots whose displacement best fits the path's own, by least squares on the
/// basis (the ballistic path is the reference the knots correct). None = degenerate.
fn route_knots(cx: &Ctx, rt: &Route) -> Option<Vec<V3>> {
    let (k, n) = (cx.bs.k, cx.bs.n);
    let mut g = vec![0.0; k * k];
    let mut d = vec![[0.0; 3]; k];
    let mut rows = 0usize;
    for i in 0..=n {
        let Some((xr, _)) = rt.at(cx.t_abs + i as f64 * DT) else { continue };
        let y = sub(xr, cx.xb[i]);
        let row = &cx.bs.gx[i * k..(i + 1) * k];
        for a in 0..k {
            for b in 0..k { g[a * k + b] += row[a] * row[b]; }
            d[a] = axpy(d[a], row[a], y);
        }
        rows += 1;
    }
    if rows < k { return None; }
    let mut rhs = d;
    if !gauss(&mut g, &mut rhs, k) { return None; }
    // a spline that asks the drive beyond its limit is pulled back to it (the score, not a refusal: this is the
    // human's path, and the exact flight says what it costs)
    let peak = (0..=n).map(|i| norm(cx.bs.eval(&cx.bs.b, i, &rhs))).fold(0.0, f64::max);
    if peak > 2.0 * A_MASK { let s = 2.0 * A_MASK / peak; for c in rhs.iter_mut() { *c = sc(*c, s); } }
    Some(rhs)
}

/// the intent path's point at planning step i (None = the route does not cover it)
fn route_at(cx: &Ctx, rt: &Route, i: usize) -> Option<V3> { rt.at(cx.t_abs + i as f64 * DT).map(|q| q.0) }

/// a combo in the adopted plan (abs times): the star pass, the moon pass, the link's delta-v, q, the bonus
#[derive(Clone, Copy, Debug)]
pub struct PlannedCombo { pub t_star: f64, pub t_moon: f64, pub dv: f64, pub q: f64, pub beats: u32, pub bonus: f64, pub from_mem: bool }

/// the flown plan the executor tracks
#[derive(Clone, Debug)]
pub struct Plan {
    pub t0: f64,
    pub xs: Vec<V3>,
    pub vs: Vec<V3>,
    pub af: Vec<V3>,
    /// the nose direction per step (the blended look schedule)
    pub aim: Vec<V3>,
    pub score: f64,
    /// steps of this plan that were PLANNED (a kept plan's coasting tail is not a commitment)
    pub n_commit: usize,
    /// the tracker's calm-nose scale this plan was flown with (1 = a dance's calm nose; keep it for the executor)
    pub nose: f64,
}

pub struct Rep {
    pub id: u64,
    pub plan: Option<Plan>,
    pub seeds: Vec<Seed>,
    pub label: serde_json::Value,
    pub summary: String,
    /// the combos the adopted plan (new or KEEP) flies into
    pub combos: Vec<PlannedCombo>,
}

pub struct Flight {
    pub xs: Vec<V3>,
    pub vs: Vec<V3>,
    pub fws: Vec<V3>,
    pub af: Vec<V3>,
    pub aim: Vec<V3>,
    pub wreck: Option<usize>,
    pub evs: Vec<Ev>,
    pub landed: f64,
    /// TWO KINDS AT ONCE: the bonus on top of `landed`, and how many landed hits held two kinds
    pub dual: f64,
    pub dual_n: usize,
    pub pairs: Vec<(usize, usize)>,
    pub score: f64,
    pub min_d: f64,
    /// the ship ends the window UNBOUND (it is leaving the system = lost, booked like a wreck)
    pub escape: bool,
    /// search guide only (CMA): sum of hit w x event w x exp(-(dt / SOFT_S)^2) -- never part of the decision
    pub soft: f64,
    /// the STAGE cost booked in score (mean excess + the end's projected excess, weighted)
    pub stage: f64,
    /// distance from the star at the window's end (su)
    pub r_end: f64,
    /// the COMBO bonus (booked in score) and its links
    pub combo: events::Combo,
    /// FATIGUE: the cost booked in score, the highest body fatigue met, this flight's passes
    pub fatigue: f64,
    pub fat_max: f64,
    pub passes: Vec<events::Pass>,
    /// share of steps whose nose was pulled onto a big burn (the nose policy's readout)
    pub burn_share: f64,
    /// TWO JOBS: the look along this flight (factor, rank-1 / rank-2 framed shares)
    pub look: look::LookRes,
    /// INTENT: the near-window's mean distance from his path (su) and its penalty (booked in score)
    pub near: f64,
}

/// RING DWELL (user 2026-11-25, ring_newman: "less likely to chill directly inside the ring plane ... the ring grains are
/// entirely super huge directly in front of our camera"): a cost for the share of the window spent INSIDE the ring's
/// sheet (over the band, closer to the plane than RING_DWELL_Z1, full inside RING_DWELL_Z0). Crossing it stays cheap
/// (a crossing is a few steps); sitting in it costs up to the weight. 0 = off (plain ringbox); the host sets it.
pub const RING_DWELL_Z0: f64 = 0.06;
pub const RING_DWELL_Z1: f64 = 0.20;
static DWELL_BITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub fn set_ring_dwell(w: f64) { DWELL_BITS.store(w.max(0.0).to_bits(), std::sync::atomic::Ordering::Relaxed); }
pub fn ring_dwell_w() -> f64 { f64::from_bits(DWELL_BITS.load(std::sync::atomic::Ordering::Relaxed)) }
/// SHADOW FILL (2026-11-25, user: the ship sits at the ring's edge staring into the hole; "a slight penalty for the
/// more only hole shadow is on screen"): each step costs the share of the screen (a disc of look::SCREEN_HALF round
/// the nose) that the hole's shadow (look::hole_shadow() round the star, seen from the ship) covers, past
/// SHADOW_FILL_FREE; mean over the window x the weight. Penalised, not banned. 0 = off.
static SHFILL_BITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub fn set_shadow_fill(w: f64) { SHFILL_BITS.store(w.max(0.0).to_bits(), std::sync::atomic::Ordering::Relaxed); }
pub fn shadow_fill_w() -> f64 { f64::from_bits(SHFILL_BITS.load(std::sync::atomic::Ordering::Relaxed)) }
pub const SHADOW_FILL_FREE: f64 = 0.10;
/// 0..1: the share of the screen the shadow covers; x = ship, fw = nose, st = the hole
pub fn shadow_share(x: V3, fw: V3, st: V3) -> f64 {
    let rs = look::hole_shadow();
    let d = sub(st, x);
    let r = norm(d);
    if rs <= 0.0 || r < 1e-9 { return 0.0; }
    let a = (rs / r).min(1.0).asin();                    // the shadow's half-angle
    let s = look::SCREEN_HALF;
    let th = crate::model::angle(fw, d);                 // its centre off the nose
    if th >= a + s { return 0.0; }
    if th <= (a - s).abs() { return if a >= s { 1.0 } else { (a / s) * (a / s) }; }
    // two discs (flat): the lens area
    let c1 = ((th * th + a * a - s * s) / (2.0 * th * a)).clamp(-1.0, 1.0).acos();
    let c2 = ((th * th + s * s - a * a) / (2.0 * th * s)).clamp(-1.0, 1.0).acos();
    let k = ((-th + a + s) * (th + a - s) * (th - a + s) * (th + a + s)).max(0.0).sqrt();
    ((a * a * c1 + s * s * c2 - 0.5 * k) / (std::f64::consts::PI * s * s)).clamp(0.0, 1.0)
}
pub fn shadow_fill_cost(share: f64) -> f64 { ((share - SHADOW_FILL_FREE) / (1.0 - SHADOW_FILL_FREE)).max(0.0) }

/// 0..1: how much inside the ring's sheet the point q (relative to the star) is
pub fn ring_dwell_at(q: V3) -> f64 {
    let r = q[0].hypot(q[1]);
    if r < C::R_IN - 0.1 || r > C::R_OUT + 0.1 { return 0.0; }
    let z = q[2].abs();
    if z >= RING_DWELL_Z1 { 0.0 } else if z <= RING_DWELL_Z0 { 1.0 } else { let t = (RING_DWELL_Z1 - z) / (RING_DWELL_Z1 - RING_DWELL_Z0); t * t * (3.0 - 2.0 * t) }
}

/// FLIGHT STYLE (user 2026-11-25, ring_newman, after the first minutes of the teacher flying; both 0 = off):
/// SPIN: "less tumble happy ... a super fast whip around in place" -- the nose is free to turn while the ship coasts,
///   so every change of look target was flown as fast as the ship can turn. A cost on the nose's turning rate above
///   spin_free (rad / s): spin_w x mean over the window of min(((rate - free) / free)^2, SPIN_CAP). Calm pans are
///   free, a whip costs; penalised, not banned.
/// RANGE: "fly further out more often ... an overview ... a healthy mix": while the host asks for a distance
///   (range_r > 0), every step farther than range_tol from it (distance from the star) costs range_w x the excess
///   (capped at RANGE_CAP su), and the stage is widened so the stage / home costs do not pull against it. The host
///   switches it on for a stretch (far) and off again (close, as before).
/// NO-GO ZONE (ring_newman 2026-11-25; design SETTLED 19: "ONE no-go radius (the shadow edge) that every planner
/// respects" -- the teacher did not know it and was logged at r 0.94): a cost for the share of the window spent inside
/// nogo_r of the star, deeper = more (full NOGO_SOFT inside the edge), x nogo_w. Penalised, not banned. 0 = off.
/// 2026-11-25 (ab-team, operator): + the DEEPEST step's depth, so a single step inside already costs up to the full
/// weight whatever the window's length (the mean alone was diluted by longer windows; both brains cut through).
pub const NOGO_SOFT: f64 = 0.25;
static NOGO: std::sync::Mutex<[f64; 2]> = std::sync::Mutex::new([0.0; 2]);
pub fn set_no_go(r: f64, w: f64) { if let Ok(mut s) = NOGO.lock() { *s = [r.max(0.0), w.max(0.0)]; } }
pub fn no_go() -> [f64; 2] { NOGO.lock().map(|s| *s).unwrap_or([0.0; 2]) }
/// the no-go cost of a path (distances from the star per step), before its weight: the deepest step's depth (0..1)
/// + the mean depth over the path
pub fn nogo_cost(rs: impl Iterator<Item = f64>, r0: f64) -> f64 {
    let (mut tot, mut n, mut deep) = (0.0, 0usize, 0.0f64);
    for r in rs { let d = ((r0 - r) / NOGO_SOFT).clamp(0.0, 1.0); tot += d; deep = deep.max(d); n += 1; }
    if n == 0 { 0.0 } else { deep + tot / n as f64 }
}
pub const SPIN_CAP: f64 = 9.0;
pub const RANGE_CAP: f64 = 3.0;
static STYLE: std::sync::Mutex<[f64; 5]> = std::sync::Mutex::new([0.0; 5]);
/// spin_w, spin_free (rad / s), range_r (su; 0 = no wish), range_tol (su), range_w
pub fn set_flight_style(v: [f64; 5]) { if let Ok(mut s) = STYLE.lock() { *s = v; } }
/// 2026-12-07 THE CAMERA REWORK (settled list 21), the planner's side. [shot_w, orbit_w, orbit_rmax, orbit_full]:
///   shot_w     = the reward for a settled shot (look.rs LookRes.shot, 0..1) -- next to ~1 per landed hit
///   orbit_w    = the reward for ORBITING THE HOLE: the angle swept round it while closer than orbit_rmax (and outside
///                the no-go zone), orbit_full rad per window = 1 (owner: "if the ship flies orbits around the hole
///                while close stuff looks insane, we should push that")
/// 0 = off = as before. Autopilot.set_camera.
///   cut_w      = CUTS ON THE BEAT: a change of subject costs this much unless it falls on a drum hit (within CUT_SIG;
///                a weak hit excuses less; with no hit in the window half of it)
static CAMW: std::sync::Mutex<[f64; 5]> = std::sync::Mutex::new([0.0; 5]);
pub fn set_camera_w(v: [f64; 5]) { if let Ok(mut s) = CAMW.lock() { *s = v; } }
pub fn camera_w() -> [f64; 5] { CAMW.lock().map(|s| *s).unwrap_or([0.0; 5]) }
pub const CUT_SIG: f64 = 0.08;
/// the cost of a flight's cuts against the window's drum hits (t s, weight), before its weight
pub fn cut_cost(cuts: &[f64], hits: &[(f64, f64)]) -> f64 {
    if hits.is_empty() { return 0.5 * cuts.len() as f64; }
    cuts.iter().map(|tc| 1.0 - hits.iter().map(|(t, w)| w.clamp(0.0, 1.0) * (-((tc - t) / CUT_SIG).powi(2)).exp()).fold(0.0, f64::max)).sum()
}
/// the angle swept round the star while inside [lo, hi] of it, as a share of `full` rad (capped at 1)
pub fn orbit_sweep(rel: impl Iterator<Item = V3>, lo: f64, hi: f64, full: f64) -> f64 {
    let (mut tot, mut prev): (f64, Option<V3>) = (0.0, None);
    for r in rel {
        let d = norm(r);
        let inside = d > lo && d < hi;
        if let (Some(p), true) = (prev, inside) { tot += angle(p, r); }
        prev = if inside { Some(r) } else { None };
    }
    if full > 0.0 { (tot / full).min(1.0) } else { 0.0 }
}
pub fn flight_style() -> [f64; 5] { STYLE.lock().map(|s| *s).unwrap_or([0.0; 5]) }
/// the spin cost of a nose schedule (unit vectors per step), before its weight
pub fn spin_cost(fws: &[V3], free: f64) -> f64 {
    if fws.len() < 2 || free <= 0.0 { return 0.0; }
    let mut tot = 0.0;
    for i in 0..fws.len() - 1 {
        let rate = angle(fws[i], fws[i + 1]) / DT;
        if rate > free { tot += (((rate - free) / free).powi(2)).min(SPIN_CAP); }
    }
    tot / (fws.len() - 1) as f64
}
/// the range cost of a path (distances from the star per step), before its weight
pub fn range_cost(rs: impl Iterator<Item = f64>, goal: f64, tol: f64) -> f64 {
    let (mut tot, mut n) = (0.0, 0usize);
    for r in rs { tot += ((r - goal).abs() - tol).max(0.0).min(RANGE_CAP); n += 1; }
    if n == 0 { 0.0 } else { tot / n as f64 }
}

pub const SOFT_S: f64 = 0.08;
pub const SOFT_K: f64 = 0.3;

pub struct Ctx<'a> {
    /// the window's start on the pilot clock (the outside bodies' time base); 0 = unknown (no outside events)
    pub t_abs: f64,
    pub tr: &'a Track,
    pub bs: &'a Basis,
    pub xb: Vec<V3>,
    pub vb: Vec<V3>,
    pub ship0: Ship,
    pub hits: Vec<(f64, f64)>,
    /// the stage radius round the star for this window (see STAGE_FREE)
    pub stage_r: f64,
    /// the COMBO carried in from before the window (t < 0, dv_at = -(delta-v spent since the star pass))
    pub combo: Option<events::Open>,
    /// the FATIGUE memory (passes before the window, t < 0)
    pub fat_mem: Vec<events::Pass>,
    /// TWO JOBS: the look targets of this window (team, swap, alignments, moons, ring)
    pub lk: &'a Look,
    /// ORRERY appointments of this window (orrery.rs)
    pub appts: &'a [crate::orrery::Appt],
    /// INTENT ROUTE (2026-11-28): the human's likely path + the recognised move's station; None = no intent
    pub route: Option<&'a Route>,
    /// the tracker's calm-nose scale for this window (1 = a dance's calm nose, 2 = his hands; see model::track_ff_n)
    pub nose: f64,
}

/// the stage radius from the predicted window: the ring's outer edge or the farthest moon's reach, + STAGE_FREE
pub fn stage_radius(tr: &Track) -> f64 {
    let mut r = C::R_OUT;
    for i in [0, tr.n] {
        let st = tr.p(i, tr.star);
        for k in 0..tr.nb {
            if k != tr.star { r = r.max(norm(sub(tr.p(i, k), st)) + events::close_range(tr.r[k])); }
        }
    }
    r + stage_free()
}

/// the mean stage excess of the COAST from (x, v) at step i over EXT_S real s (star + moons' mass as one body at the
/// star, leapfrog in the star's frame, EXT_N steps): where the ship is headed after the window
pub fn coast_excess(cx: &Ctx, i: usize, x: V3, v: V3) -> f64 {
    let tr = cx.tr;
    let mu: f64 = tr.m.iter().sum();
    let mut r = sub(x, tr.p(i, tr.star));
    let mut u = sub(v, tr.v(i, tr.star));
    let h = EXT_S * tr.h / DT / EXT_N as f64;
    let acc = |r: V3| { let d = norm(r).max(tr.r[tr.star]); sc(r, -mu / (d * d * d)) };
    let mut a = acc(r);
    let mut tot = 0.0;
    for _ in 0..EXT_N {
        u = axpy(u, 0.5 * h, a);
        r = axpy(r, h, u);
        a = acc(r);
        u = axpy(u, 0.5 * h, a);
        tot += (norm(r) - cx.stage_r).max(0.0);
    }
    tot / EXT_N as f64
}

/// how far x is outside the stage at step i (0 inside)
#[inline] pub fn stage_excess(cx: &Ctx, i: usize, x: V3) -> f64 {
    (norm(sub(x, cx.tr.p(i, cx.tr.star))) - cx.stage_r).max(0.0)
}

// ---------------------------------------------------------------------------------------------- reachability
fn gauss(g: &mut [f64], rhs: &mut [V3], m: usize) -> bool {
    for c in 0..m {
        let mut p = c;
        for r in c + 1..m { if g[r * m + c].abs() > g[p * m + c].abs() { p = r; } }
        if g[p * m + c].abs() < 1e-18 { return false; }
        if p != c {
            for j in 0..m { g.swap(c * m + j, p * m + j); }
            rhs.swap(c, p);
        }
        for r in 0..m {
            if r == c { continue; }
            let f = g[r * m + c] / g[c * m + c];
            if f == 0.0 { continue; }
            for j in c..m { g[r * m + j] -= f * g[c * m + j]; }
            rhs[r] = sub(rhs[r], sc(rhs[c], f));
        }
    }
    for c in 0..m { rhs[c] = sc(rhs[c], 1.0 / g[c * m + c]); }
    true
}

/// minimum-norm control points through the waypoints (displacement from the ballistic path) AND a net-zero velocity
/// change at the window's end (the ship stays as bound as its ballistic path: a feasibility condition of the search,
/// not a reward term), None when the spline needs more than A_MASK anywhere (the reachability mask)
pub fn solve(cx: &Ctx, wps: &[Wp]) -> Option<Vec<V3>> {
    if wps.is_empty() { return Some(vec![[0.0; 3]; cx.bs.k]); }
    solve_end(cx, wps, [0.0; 3], false)
}

/// solve with a chosen velocity change at the window's end; fit = scale an over-limit spline down to the limit
/// instead of refusing it (the SETTLE candidate: a partial correction still beats none)
pub fn solve_end(cx: &Ctx, wps: &[Wp], dv_end: V3, fit: bool) -> Option<Vec<V3>> {
    solve_dv(cx, wps, None, dv_end, fit)
}

/// solve_end + (i_dv) the same velocity change already reached at step i_dv (a burn up front, then coasting)
pub fn solve_dv(cx: &Ctx, wps: &[Wp], i_dv: Option<usize>, dv_end: V3, fit: bool) -> Option<Vec<V3>> {
    let (k, n) = (cx.bs.k, cx.bs.n);
    let mut rows: Vec<&[f64]> = wps.iter().map(|w| &cx.bs.gx[w.i * k..(w.i + 1) * k]).collect();
    let mut y: Vec<V3> = wps.iter().map(|w| sub(w.p, cx.xb[w.i])).collect();
    if let Some(i) = i_dv.filter(|i| *i < n) {
        rows.push(&cx.bs.gv[i * k..(i + 1) * k]);
        y.push(dv_end);
    }
    rows.push(&cx.bs.gv[n * k..(n + 1) * k]);
    y.push(dv_end);
    let m = rows.len();
    let mut g = vec![0.0; m * m];
    let mut tr = 0.0;
    for a in 0..m {
        for b in 0..m { g[a * m + b] = (0..k).map(|j| rows[a][j] * rows[b][j]).sum(); }
        tr += g[a * m + a];
    }
    for a in 0..m { g[a * m + a] += 1e-9 * tr / m as f64 + 1e-15; }
    if !gauss(&mut g, &mut y, m) { return None; }
    let mut c = vec![[0.0; 3]; k];
    for (a, r) in rows.iter().enumerate() {
        for j in 0..k { c[j] = axpy(c[j], r[j], y[a]); }
    }
    let mut i = 0;
    let mut peak: f64 = 0.0;
    while i <= n {
        peak = peak.max(norm(cx.bs.eval(&cx.bs.b, i, &c)));
        if peak > A_MASK && !fit { return None; }
        i += 3;
    }
    if peak > A_MASK { for x in c.iter_mut() { *x = sc(*x, A_MASK / peak); } }
    Some(c)
}

/// SETTLE (no events): end the window on the prograde circular orbit through the ballistic end point (around the star)
fn settle(cx: &Ctx, share: f64) -> Option<Vec<V3>> {
    let tr = cx.tr;
    let n = tr.n;
    let st = tr.p(n, tr.star);
    let r = sub(cx.xb[n], st);
    let rxy = r[0].hypot(r[1]).max(1e-6);
    let tang = [-r[1] / rxy, r[0] / rxy, 0.0];
    let vc = add(tr.v(n, tr.star), sc(tang, (tr.m[tr.star] / norm(r).max(1e-6)).sqrt()));
    solve_end(cx, &[], sc(sub(vc, cx.vb[n]), share), true)
}

/// HOME (the ship is off the stage, or its coast leaves it): falling toward the star at radial speed vr, the
/// tangential motion kept but capped at the circular speed there (prograde round z when there is none: a BOUND way
/// back that misses the star). The burn is a CONSTANT thrust along the change from t = 0 (equal knots up to the step
/// i_dv the change is due, None = the window's end), at most A_MASK: a min-norm spline starts weak (the first knot
/// lies mostly before t = 0) and the replan every 0.5 s only ever flies that weak start -- the ship never turned.
/// -> (knots, the burn: its direction and last step -- the nose points along it while it lasts)
fn home(cx: &Ctx, vr: f64, i_dv: Option<usize>) -> Option<(Vec<V3>, Burn)> {
    let tr = cx.tr;
    let n = cx.bs.n;
    let i = i_dv.unwrap_or(n).min(n);
    let rel = sub(cx.xb[i], tr.p(i, tr.star));
    let rh = unit(rel);
    let v = sub(cx.vb[i], tr.v(i, tr.star));
    let vt = sub(v, sc(rh, dot(v, rh)));
    let vc = (tr.m[tr.star] / norm(rel).max(1e-6)).sqrt();
    let t_dir = if norm(vt) > 1e-3 { unit(vt) } else { unit(cross([0.0, 0.0, 1.0], rh)) };
    let vt_new = sc(t_dir, norm(vt).min(vc));
    let dv = sub(add(sc(rh, -vr), vt_new), v);
    const_burn(cx, dv, i)
}

/// LEAVE (FATIGUE's way out of a lap): change the velocity relative to the star by `mag` along +/- its own direction
/// (prograde raises the far side of the orbit out of the lap, retrograde drops it), due by step i, constant burn from 0
fn leave(cx: &Ctx, mag: f64, i: usize) -> Option<(Vec<V3>, Burn)> {
    let tr = cx.tr;
    let i = i.min(cx.bs.n);
    let v = sub(cx.vb[i], tr.v(i, tr.star));
    if norm(v) < 1e-6 { return None; }
    const_burn(cx, sc(unit(v), mag), i)
}

/// CLIMB OUT (2026-11-25, user: "boost out of falling into the hole"): the ship's coast dips toward the no-go zone and
/// no other candidate climbs. A constant push from t = 0 that changes the velocity by `mag`, due by step i, along
/// `mix` between straight OUT (0) and PROGRADE (1). Unlike every other burn it may ask for up to the BOOST's thrust:
/// the pad tracker presses LB once the nose is on the burn, the exact flight flies the real boost (1.2 s, then its
/// cool-down at normal thrust). The nose rides the burn (never the reverse trigger: the boost only works forward).
/// (first try: boost thrust for 5 s -- flung the ship out of the system every time, never chosen.)
/// (measured: a change of 2 or 4 -- the only ones strong enough to call the boost -- threw the ship out of the system
/// in every case; 1.0 already ends at r ~4. So the offered pushes are gentle and the boost is allowed, not needed.)
const CLIMB_MAG: [f64; 3] = [0.4, 0.8, 1.6];
/// the move is offered while the coast comes within this x the no-go radius inside the window
pub const CLIMB_MARGIN: f64 = 1.4;
fn climb(cx: &Ctx, mix: f64, mag: f64, i: usize) -> Option<(Vec<V3>, Burn)> {
    let tr = cx.tr;
    let rel = sub(cx.xb[0], tr.p(0, tr.star));
    if norm(rel) < 1e-6 { return None; }
    let rh = unit(rel);
    let v = sub(cx.vb[0], tr.v(0, tr.star));
    let vt = sub(v, sc(rh, dot(v, rh)));
    let t_dir = if norm(vt) > 1e-3 { unit(vt) } else { unit(cross([0.0, 0.0, 1.0], rh)) };
    let u = unit(add(sc(rh, 1.0 - mix), sc(t_dir, mix)));
    const_burn_cap(cx, sc(u, mag), i.min(cx.bs.n), crate::model::BOOST_X * crate::model::A, false)
}

/// a CONSTANT thrust from t = 0 delivering the velocity change dv by step i (at most A_MASK); the nose rides the burn
fn const_burn(cx: &Ctx, dv: V3, i: usize) -> Option<(Vec<V3>, Burn)> { const_burn_cap(cx, dv, i, A_MASK, true) }
/// cap = the most thrust it may ask for; flip = the nose may take the reverse side (LT) when that is nearer
fn const_burn_cap(cx: &Ctx, dv: V3, i: usize, cap: f64, flip: bool) -> Option<(Vec<V3>, Burn)> {
    let (k, n) = (cx.bs.k, cx.bs.n);
    let span = n as f64 / (k as f64 - 3.0);
    let jmax = ((i as f64 / span).floor() as usize + 1).min(k - 1);
    let g: f64 = (0..=jmax).map(|j| cx.bs.gv[i * k + j]).sum();
    if g <= 1e-9 || norm(dv) < 1e-6 { return None; }
    let a = (norm(dv) / g).min(cap);
    let u = unit(dv);
    let i_end = (((jmax as f64) * span).round() as usize).min(n);
    let u = if !flip || dot(u, cx.ship0.fw) >= 0.0 { u } else { sc(u, -1.0) };     // RT or LT: the side nearer the nose
    Some(((0..k).map(|j| if j <= jmax { sc(unit(dv), a) } else { [0.0; 3] }).collect(), Burn { dir: u, i_end }))
}

/// a HOME burn's nose: along the burn while it lasts, then the usual interest look
#[derive(Clone, Copy, Debug)]
pub struct Burn { pub dir: V3, pub i_end: usize }

// ---------------------------------------------------------------------------------------------- candidates
fn cands(cx: &Ctx, i: usize) -> Vec<Vec<Wp>> {
    let tr = cx.tr;
    let mut out = vec![];
    let xb = cx.xb[i];
    let t_su = i as f64 * tr.h;
    let reach = 0.6 * A_MASK * t_su * t_su + 0.02;       // a single waypoint's bound (min-norm spline < the full burn)
    let z = [0.0, 0.0, 1.0];
    let st = tr.p(i, tr.star);
    // CLOSE flybys
    for k in 0..tr.nb {
        let (c, r) = (tr.p(i, k), tr.r[k]);
        if norm(sub(c, xb)) - r - close_range_max(r) > reach { continue; }
        let mut u = unit(sub(cx.vb[i], tr.v(i, k)));
        if norm(u) < 0.5 { u = z; }
        let mut e1 = unit(cross(u, z));
        if norm(e1) < 0.5 { e1 = [1.0, 0.0, 0.0]; }
        let e2 = cross(u, e1);
        let side = unit(sub(sub(xb, c), sc(u, dot(sub(xb, c), u))));
        let mut dirs = vec![e1, sc(e1, -1.0), e2, sc(e2, -1.0)];
        if norm(side) > 0.5 { dirs.push(side); }
        for ds in [0.5 * r + 0.02, 1.5 * r + 0.05] {
            for d in &dirs {
                let p = add(c, sc(*d, r + ds));
                if norm(sub(p, xb)) > reach { continue; }
                let m = events::fatigue_mult(events::fatigue_at(i as f64 * DT, k, &cx.fat_mem, &[])).max(0.0);
                let lk = if k == tr.star && look::look_on() { None } else { Some(k) };     // the sun is never a look target
                out.push(vec![Wp { i, p, look: lk, guess: events::close_w(ds, r) * m * if k == tr.star { 1.0 } else { events::event_weights()[0] }, kind: "close", body: k, body2: usize::MAX, look_dir: None }]);
            }
        }
    }
    // ALIGN seats (front k, back l: on the l -> k line, beyond k)
    for k in 0..tr.nb {
        // TWO JOBS: a seat with the STAR in front needs the nose on the sun -- never a look target
        if k == tr.star && look::look_on() { continue; }
        for l in 0..tr.nb {
            if k == l { continue; }
            let (ck, cl) = (tr.p(i, k), tr.p(i, l));
            let u = unit(sub(ck, cl));
            for s in [(8.0 * tr.r[k]).max(0.2), (20.0 * tr.r[k]).max(0.5)] {
                let p = add(ck, sc(u, s + tr.r[k]));
                if norm(sub(p, xb)) > reach { continue; }
                let g = if l == tr.star { 1.2 } else { 1.0 };
                out.push(vec![Wp { i, p, look: Some(k), guess: g, kind: "mid", body: k, body2: l, look_dir: None }]);
            }
        }
    }
    // RING plane points (+ gap radii)
    let q = sub(xb, st);
    let rxy = q[0].hypot(q[1]).max(1e-6);
    let dir = [q[0] / rxy, q[1] / rxy, 0.0];
    let mut radii = vec![(rxy.clamp(C::R_IN + 0.05, C::R_OUT - 0.05), 0.8, "ring", usize::MAX)];
    for k in 0..tr.nb {
        if k == tr.star { continue; }
        let qk = sub(tr.p(i, k), st);
        let rk = qk[0].hypot(qk[1]);
        if (C::R_IN..=C::R_OUT).contains(&rk) { radii.push((rk, 1.2, "gap", k)); }
    }
    for (r, g, kind, body) in radii {
        let p = add(st, sc(dir, r));
        if norm(sub(p, xb)) > reach { continue; }
        if body != usize::MAX && norm(sub(p, tr.p(i, body))) < 0.15 { continue; }
        // a crossing, not a touch: a lead-in point RING_LEAD s earlier, RING_DZ off the plane on the ship's side
        let side = if xb[2] - st[2] >= 0.0 { 1.0 } else { -1.0 };
        let il = i.saturating_sub((RING_LEAD / DT).round() as usize).max(1);
        let pl = add(sub(p, sc(sub(cx.xb[i], cx.xb[il]), 1.0)), [0.0, 0.0, side * RING_DZ]);
        out.push(vec![Wp { i: il, p: pl, look: None, guess: 0.0, kind: "lead", body: usize::MAX, body2: usize::MAX, look_dir: None },
                      Wp { i, p, look: None, guess: g * events::event_weights()[1], kind, body, body2: usize::MAX, look_dir: None }]);
    }
    // ORRERY appointments on this hit (orrery.rs): be on the line-up's light, looking back along it
    for (p, ld, g) in crate::orrery::cands(cx.appts, i, xb, reach, st) {
        out.push(vec![Wp { i, p, look: None, guess: g, kind: "orr", body: usize::MAX, body2: usize::MAX, look_dir: Some(ld) }]);
    }
    // TWO JOBS: every candidate's guess x the look factor it would have at its waypoint (looking at its body, else along
    // the interest pull): the beam prefers the moves that frame the action (the exact score decides)
    if look::look_on() && look::look_beam_on() {
        for cd in out.iter_mut() {
            for w in cd.iter_mut() {
                if w.guess <= 0.0 { continue; }
                let fw = match (w.look_dir, w.look) { (Some(d), _) => d, (None, Some(k)) => unit(sub(tr.p(w.i, k), w.p)), (None, None) => look::pull(cx.lk, tr, w.i, w.p) };
                if norm(fw) > 0.5 { w.guess *= look::point_factor(cx.lk, tr, w.i, w.p, fw); } else { w.guess *= look::LOOK_LO; }
            }
        }
    }
    out
}

fn close_range_max(r: f64) -> f64 { 1.5 * r + 0.05 }

/// a waypoint that completes a combo (events::combo_target's rule on the planned waypoint)
fn combo_wp(w: &Wp, star: usize) -> bool {
    if events::COMBO_MOONS_ONLY { w.kind == "close" && w.body != star } else { w.kind != "lead" && !(w.kind == "close" && w.body == star) }
}

/// the thrust delta-v the min-norm spline asks for between steps i0 and i1 (the beam's link estimate)
fn spline_dv(cx: &Ctx, c: &[V3], i0: usize, i1: usize) -> f64 {
    let mut t = 0.0;
    let mut i = i0;
    while i < i1.min(cx.bs.n) { t += norm(cx.bs.eval(&cx.bs.b, i, c)) * 3.0 * cx.tr.h; i += 3; }
    t
}
const RING_LEAD: f64 = 0.25;
const RING_DZ: f64 = 0.04;

// ---------------------------------------------------------------------------------------------- exact flight
/// the nose schedule at step i from the reference point x: every planned look (Gaussian in time, width t_look) plus a
/// soft pull toward the most interesting body nearby -- a smooth direction, never a snap between targets
fn nose_dir(cx: &Ctx, i: usize, x: V3, wps: &[Wp], sig: f64) -> V3 { nose_look(cx, i, x, wps, sig, false).0 }

/// a candidate's NOSE variant: bn = the big-burn nose; near = the NEAR look schedule (TWO JOBS): the pull goes to the
/// nearest big body by apparent size (the pre-TWO-JOBS pull, the sun left out) instead of the ranked look targets --
/// a flyby keeps its moon in view; the exact score (fly x look) chooses between them
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nv { pub bn: bool, pub near: bool }

/// nose_dir + how strongly a PLANNED look holds the nose at step i (0..1: the looks' Gaussian weights summed)
fn nose_look(cx: &Ctx, i: usize, x: V3, wps: &[Wp], sig: f64, near: bool) -> (V3, f64) {
    let tr = cx.tr;
    let mut d = [0.0; 3];
    let mut gs = 0.0;
    for w in wps {
        let g = (-((i as f64 - w.i as f64) / sig).powi(2)).exp();
        if g <= 1e-4 { continue; }
        if let Some(ld) = w.look_dir { d = axpy(d, g, ld); gs += g; continue; }
        let Some(k) = w.look else { continue };
        d = axpy(d, g, unit(sub(tr.p(i, k), x))); gs += g;
    }
    let lo = look::look_on();
    if lo && !near {
        // TWO JOBS: the pull goes to the ranked look targets (team > swap / alignment > moons), never the sun
        return (unit(axpy(d, INTEREST_W, look::pull(cx.lk, tr, i, x))), gs.min(1.0));
    }
    // the size pull (TWO JOBS' NEAR variant: without the sun)
    let skip = |b: usize| lo && b == tr.star;
    let mut rmax: f64 = 1e-9;
    let rho: Vec<f64> = (0..tr.nb).map(|b| { let r = if skip(b) { 0.0 } else { tr.r[b] / norm(sub(tr.p(i, b), x)).max(tr.r[b]) }; rmax = rmax.max(r); r }).collect();
    let mut q = [0.0; 3];
    for b in 0..tr.nb { if !skip(b) { q = axpy(q, (rho[b] / rmax).powi(4), unit(sub(tr.p(i, b), x))); } }
    (unit(axpy(d, INTEREST_W, unit(q))), gs.min(1.0))
}

/// A/B switches (diagnosis; default on): RINGBOX_PILOT_NOSE_FF=0 = the tracker without the aim feed-forward (v6),
/// RINGBOX_PILOT_BURN_NOSE=0 = no big-burn nose rule
pub fn nose_ff_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("RINGBOX_PILOT_NOSE_FF").map(|v| v.trim() != "0").unwrap_or(true))
}
fn burn_nose_on() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("RINGBOX_PILOT_BURN_NOSE").map(|v| v.trim() != "0").unwrap_or(true))
}

pub fn fly(cx: &Ctx, c: &[V3], wps: &[Wp], t_look: f64) -> Flight { fly_b(cx, c, wps, t_look, None, Nv::default()) }

/// the largest planned thrust of knots c over the window (su/su^2)
fn peak_thrust(cx: &Ctx, c: &[V3]) -> f64 { (0..=cx.bs.n).step_by(3).map(|i| norm(cx.bs.eval(&cx.bs.b, i, c))).fold(0.0, f64::max) }

/// bn = the BIG-BURN nose (the nose swings onto the burn axis for a big burn); false = the nose stays on the interest
/// look and the tracker flies what it can. Both are candidates: the exact score (switch cost included) chooses.
pub fn fly_b(cx: &Ctx, c: &[V3], wps: &[Wp], t_look: f64, burn: Option<Burn>, nv: Nv) -> Flight {
    let bn = nv.bn;
    // INTENT ROUTE: the human's pad also painted the ATTITUDE along the path; the nose follows it by `att` (a tip / turn
    // he asked for), the rest stays the plan's own look (and the burn axis, which always wins for a big burn)
    let att = cx.route.map(|r| r.att.clamp(0.0, 1.0)).unwrap_or(0.0);
    let sig = (t_look / DT).max(1.0);
    let n = cx.tr.n;
    let ar: Vec<V3> = (0..=n).map(|i| cx.bs.eval(&cx.bs.b, i, c)).collect();
    let big = burn_blend(&ar);
    let mut f = fly_ref(cx, &|i| {
        let xr = add(cx.xb[i], cx.bs.eval(&cx.bs.gx, i, c));
        let vr = add(cx.vb[i], cx.bs.eval(&cx.bs.gv, i, c));
        let nd = match burn {
            Some(b) if i <= b.i_end => b.dir,
            _ => {
                // a PLANNED look (the event this plan is built for) outranks the burn axis: the burn blend fades
                // with the look's strength at this step
                let (look, held) = nose_look(cx, i, xr, wps, sig, nv.near);
                // in the NEAR window the nose IS his (att 1.0), easing to the plan's own look after NEAR_ATT_S
                let t_i = i as f64 * DT;
                let a_i = if cx.route.map(|r| r.near > 0.5).unwrap_or(false) {
                    1.0 - (1.0 - att) * ((t_i - NEAR_ATT_S) / NEAR_ATT_S).clamp(0.0, 1.0)
                } else { att };
                let look = match cx.route.map(|r| r.at(cx.t_abs + t_i)).flatten() {
                    Some((_, Some(rl))) if a_i > 0.0 && norm(rl) > 0.5 => unit(add(sc(look, 1.0 - a_i), sc(rl, a_i))),
                    _ => look,
                };
                let (k, u) = big[i.min(n)];
                let k = if bn { k * (1.0 - held) } else { 0.0 };
                if k > 0.0 && norm(u) > 0.5 {
                    let u = if dot(u, look) >= 0.0 { u } else { sc(u, -1.0) };
                    unit(add(sc(look, 1.0 - k), sc(u, k)))
                } else { look }
            }
        };
        (xr, vr, ar[i.min(n)], nd)
    });
    f.burn_share = if bn { big.iter().take(n).filter(|b| b.0 > 0.5).count() as f64 / n.max(1) as f64 } else { 0.0 };
    f
}

/// per step: (the big-burn blend 0..1, the burn axis: the planned thrust over the next BURN_LEAD_S weighted by how far
/// each step exceeds BURN_LO -- a smooth axis, not the single strongest step, which jumps)
fn burn_blend(ar: &[V3]) -> Vec<(f64, V3)> {
    let lead = (BURN_LEAD_S / DT).round() as usize;
    let mag: Vec<f64> = ar.iter().map(|a| norm(*a)).collect();
    (0..ar.len()).map(|i| {
        let (mut mx, mut ax) = (0.0f64, [0.0; 3]);
        for q in i..(i + lead + 1).min(ar.len()) {
            mx = mx.max(mag[q]);
            let e = mag[q] - BURN_LO;
            if e > 0.0 {
                let u = sc(ar[q], e / mag[q]);
                ax = if dot(u, ax) >= 0.0 { add(ax, u) } else { sub(ax, u) };     // +/- : RT and LT are one axis
            }
        }
        let k = ((mx - BURN_LO) / (BURN_HI - BURN_LO)).clamp(0.0, 1.0);
        (k * k * (3.0 - 2.0 * k), unit(ax))
    }).collect()
}

/// the running plan kept: its reference + nose from `off` steps in, then coasting on (nose: the interest pull)
fn fly_keep(cx: &Ctx, k: &Plan, off: f64) -> Flight {
    let m = k.af.len();
    let tail = (k.xs[m.min(k.xs.len() - 1)], k.vs[m.min(k.vs.len() - 1)]);
    let mut post: Option<(Vec<V3>, Vec<V3>, usize)> = None;
    let i_end = (m as f64 - off).floor().max(0.0) as usize;
    if i_end < cx.tr.n {
        let (mut x, mut v) = tail;
        let (mut xs, mut vs) = (vec![x], vec![v]);
        for i in i_end..cx.tr.n { v = axpy(v, cx.tr.h, cx.tr.grav(i, x)); x = axpy(x, cx.tr.h, v); xs.push(x); vs.push(v); }
        post = Some((xs, vs, i_end));
    }
    fly_ref(cx, &|i| {
        let f = i as f64 + off;
        let j = f.floor() as usize;
        if j + 1 < m {
            let u = f - j as f64;
            let l = |a: V3, b: V3| add(sc(a, 1.0 - u), sc(b, u));
            (l(k.xs[j], k.xs[j + 1]), l(k.vs[j], k.vs[j + 1]), k.af[j], k.aim[j])
        } else {
            let (xs, vs, i0) = post.as_ref().unwrap();
            let q = (i - i0).min(xs.len() - 1);
            (xs[q], vs[q], [0.0; 3], nose_dir(cx, i, xs[q], &[], 1.0))
        }
    })
}

/// how far flight f departs from the kept flight kf: mean over the window of (nose angle / pi + path distance /
/// SWITCH_D capped at 1) / 2 -- 0 = the same flight, 1 = everything different
/// counted over the kept plan's still-COMMITTED steps only (n_commit), normalised by the whole window
pub fn deviation(f: &Flight, kf: &Flight, n_commit: usize) -> f64 {
    let n = f.fws.len().min(kf.fws.len()).min(f.xs.len()).min(kf.xs.len());
    if n == 0 { return 1.0; }
    let mut t = 0.0;
    for i in 0..n.min(n_commit) {
        t += angle(f.fws[i], kf.fws[i]) / std::f64::consts::PI + (norm(sub(f.xs[i], kf.xs[i])) / SWITCH_D).min(1.0);
    }
    0.5 * t / n as f64
}

fn fly_ref(cx: &Ctx, rf: &dyn Fn(usize) -> (V3, V3, V3, V3)) -> Flight {
    let tr = cx.tr;
    let n = tr.n;
    let mut s = cx.ship0.clone();
    let (mut xs, mut vs, mut fws, mut af, mut aimv) =
        (vec![s.x], vec![s.v], vec![s.fw], Vec::with_capacity(n), Vec::with_capacity(n));
    let mut wreck = None;
    let mut thrust = 0.0;
    // the reference + nose schedule up front: the tracker follows the schedule's own turn (feed-forward)
    let refs: Vec<(V3, V3, V3, V3)> = (0..=n).map(|i| rf(i)).collect();
    let aims: Vec<V3> = refs.iter().map(|r| r.3).collect();
    for i in 0..n {
        let (xr, vr, ar, nd) = refs[i];
        let (wf, alf) = if nose_ff_on() { aim_rates(&aims, i) } else { ([0.0; 3], [0.0; 3]) };
        let pad = track_ff_n(&s, xr, vr, ar, Aim::Dir(nd), wf, alf, DT, cx.nose);
        let g = tr.grav(i, s.x);
        let a = pad_step(&mut s, &pad, DT, tr.h, g);
        thrust += norm(a);
        af.push(a);
        aimv.push(nd);
        xs.push(s.x);
        vs.push(s.v);
        fws.push(s.fw);
        if wreck.is_none() {
            for k in 0..tr.nb {
                if norm(sub(s.x, tr.p(i + 1, k))) < tr.r[k] + SHIP_R + events::WRECK_MARGIN { wreck = Some(i + 1); break; }
            }
            if wreck.is_some() { break; }
        }
    }
    // >>> INTENT: THE NEAR-TERM RULE (2026-11-28, the owner: "the first 1.5 s must follow the intent path tightly ...
    // hard cap on the commanded thrust direction and attitude from his in that window unless safety demands it").
    // His path, his nose and his gas in the first NEAR_S, capped in total at NEAR_MAX_PEN (2.5) so a wreck / escape /
    // no-go / wall (3.0 each) always outbids it: safety is never traded for intent.
    let (mut near_off, mut near_pen) = (0.0, 0.0);
    if let Some(rt) = cx.route.filter(|r| r.near > 0.5 && r.w_path > 0.0) {
        let i0 = (0.15 / DT).round() as usize;
        let i1 = ((NEAR_S / DT).round() as usize).min(af.len()).min(xs.len() - 1);
        if i1 > i0 + 2 {
            let (mut dsum, mut asum, mut short, mut n2) = (0.0, 0.0, 0.0, 0usize);
            for i in i0..i1 {
                let t = cx.t_abs + i as f64 * DT;
                if let Some((xr, look)) = rt.at(t) {
                    dsum += norm(sub(xs[i], xr));
                    if let Some(rl) = look { asum += angle(fws[i], rl); }
                    let his = rt.as_.get(i).copied().unwrap_or([0.0; 3]);
                    short += (norm(his) - norm(af[i.min(af.len() - 1)])).max(0.0);
                    n2 += 1;
                }
            }
            if n2 > 0 {
                near_off = dsum / n2 as f64;
                let a_mean = asum / n2 as f64;
                let s_mean = short / n2 as f64;
                let pos = NEAR_W * (near_off - NEAR_CAP).max(0.0);
                let att_p = NEAR_AW * (a_mean - NEAR_ANG).max(0.0);
                let thr_p = NEAR_TW * (s_mean - 0.10).max(0.0);
                near_pen = (pos + att_p + thr_p).min(NEAR_MAX_PEN);
            }
        }
    }
    // <<< INTENT
    let end = wreck.unwrap_or(xs.len() - 1);
    let mut evs = events::events(tr, &xs, &fws, end);
    evs.extend(crate::orrery::events(cx.appts, &xs, &fws, end));
    if cx.t_abs > 0.0 { evs.extend(crate::orrery::out_events(cx.t_abs, &xs, &fws, end, tr.p(0, tr.star))); }
    evs.extend(crate::orrery::behind_events(tr, cx.t_abs, &xs, &fws, end));       // BEHIND THE HOLE: the ring moment
    // FATIGUE: this flight's passes against the memory; a tired body's events are worth less, its passes cost
    let passes = events::passes(tr, &xs, end);
    events::fatigue_events(&mut evs, &passes, &cx.fat_mem);
    let (fatigue, fat_max) = events::fatigue_cost(&passes, &cx.fat_mem);
    let hits: Vec<(f64, f64)> = cx.hits.iter().copied().filter(|h| wreck.map(|w| h.0 <= w as f64 * DT).unwrap_or(true)).collect();
    let (landed, pairs) = events::landed(&evs, &hits);
    let mut min_d = f64::INFINITY;
    for (i, x) in xs.iter().enumerate() {
        for k in 0..tr.nb { min_d = min_d.min(norm(sub(*x, tr.p(i, k))) - tr.r[k]); }
    }
    // leaving the system: unbound against the star + moons at the window's end (the core removes a ship past 2 R_EXIT)
    let escape = wreck.is_none() && {
        let (x, v) = (*xs.last().unwrap(), *vs.last().unwrap());
        let i = xs.len() - 1;
        let vrel = sub(v, tr.v(i, tr.star));
        let mut e = 0.5 * dot(vrel, vrel);
        for k in 0..tr.nb { e -= tr.m[k] / norm(sub(x, tr.p(i, k))).max(1e-6); }
        e > 0.0
    };

    // THE STAGE: mean excess over the window (a wreck holds its last point) + the end's excess projected along the
    // coast on from there (one that stays inside the stage = 0: nothing pulls toward the star there)
    let mut ex = 0.0;
    for (i, x) in xs.iter().enumerate() { ex += stage_excess(cx, i, *x); }
    let i_last = xs.len() - 1;
    let (x_last, v_last) = (xs[i_last], vs[i_last]);
    let e_last = stage_excess(cx, i_last, x_last);
    ex += (n + 1 - xs.len()) as f64 * e_last;
    let r_end = norm(sub(x_last, tr.p(i_last, tr.star)));
    let ahead = coast_excess(cx, i_last, x_last, v_last);
    let stage = STAGE_W * ex / (n + 1) as f64 + HOME_W * ahead;
    // TWO JOBS: the LOOK along this flight with the nose it flies (the factor multiplies the rewards only)
    let lr = look::factor(cx.lk, tr, &xs, &fws, end);
    let lf = if look::look_on() { lr.l } else { 1.0 };
    let mut soft = 0.0;
    for (t, w) in &hits {
        let mut b: f64 = 0.0;
        for e in &evs { b = b.max(e.w * (-((e.t - t) / SOFT_S).powi(2)).exp()); }
        soft += w * b;
    }
    // THE COMBO: cumulative thrust delta-v per step (the tracker's real thrust, the pad model's), then the rule
    let mut cdv = Vec::with_capacity(af.len() + 1);
    cdv.push(0.0);
    for a in &af { let l = *cdv.last().unwrap(); cdv.push(l + norm(*a) * tr.h); }
    let combo = events::combo(tr, &xs, &cdv, &evs, &hits, &pairs, end, cx.combo);
    let lost = wreck.is_some() || escape;
    // TWO JOBS, multiplicative: the fly REWARDS (hits landed + the combo; both >= 0) x the look factor, then every COST
    // in full (wreck / escape, fuel tie, stage, fatigue): a multiplier never shrinks a cost, and a flight with nothing
    // to multiply (parking with a good view) earns 0
    let (dual, dual_n) = events::dual(&evs, &hits, &pairs, dual_x(), &|t: f64| {
        let i = ((t / DT).round() as usize).min(xs.len() - 1);
        look::team_in_view(cx.lk, tr, i, xs[i], fws[i])
    });
    let reward = landed + combo.bonus + dual;
    let dwell_w = ring_dwell_w();
    let dwell = if dwell_w > 0.0 { dwell_w * xs.iter().enumerate().map(|(i, x)| ring_dwell_at(sub(*x, tr.p(i, tr.star)))).sum::<f64>() / xs.len().max(1) as f64 } else { 0.0 };
    let sty = flight_style();
    let spin = if sty[0] > 0.0 { sty[0] * spin_cost(&fws, sty[1]) } else { 0.0 };
    let range = if sty[2] > 0.0 && sty[4] > 0.0 { sty[4] * range_cost(xs.iter().enumerate().map(|(i, x)| norm(sub(*x, tr.p(i, tr.star)))), sty[2], sty[3]) } else { 0.0 };
    let shw = shadow_fill_w();
    let shfill = if shw > 0.0 { shw * xs.iter().zip(fws.iter()).enumerate().map(|(i, (x, f))| shadow_fill_cost(shadow_share(*x, *f, tr.p(i, tr.star)))).sum::<f64>() / xs.len().max(1) as f64 } else { 0.0 };
    let ng = no_go();
    let nogo = if ng[0] > 0.0 && ng[1] > 0.0 { ng[1] * nogo_cost(xs.iter().enumerate().map(|(i, x)| norm(sub(*x, tr.p(i, tr.star)))), ng[0]) } else { 0.0 };
    let prospect = {
        let pw = moves()[1];
        match crate::orrery::far().filter(|_| pw > 0.0 && wreck.is_none() && cx.t_abs > 0.0) {
            Some(far) => {
                let t_end = cx.t_abs + i_last as f64 * DT;
                pw * far.iter().filter(|a| a.t > t_end + 0.5)
                    .filter_map(|a| crate::orrery::prospect_of(a, x_last, v_last, (a.t - t_end) / DT * tr.h, A_MASK).map(|q| q.0)).fold(0.0, f64::max)
            }
            None => 0.0,
        }
    };
    let wl = wall();
    let wk = cx.route.map(|r| r.wall_k.clamp(1.0, 8.0)).unwrap_or(1.0);
    let wallc = if wl[2] > 0.0 { wl[2] * wk * wall_cost(xs.iter().enumerate().map(|(i, x)| norm(sub(*x, tr.p(i, tr.star)))), wl[0], wl[1]) } else { 0.0 };
    let empty = look::empty_look()[0] * lr.empty;                  // EMPTY VIEW: long stretches with nothing framed
    let keep = if cx.t_abs > 0.0 { crate::orrery::keep_cost(cx.t_abs, &xs) } else { 0.0 };   // THE DODGE: outside bodies' keep-out
    // INTENT ROUTE (2026-11-28): stay near the human's path, reach the station of the move the gate recognised, and
    // let the dance / teacher rewards stand back (the MOVE satisfies his intent; the events must not steer the ship).
    // SAFETY IS UNTOUCHED: wreck / escape, no-go, wall, keep-out, stage and fuel are booked in full whatever the route.
    let (rs, ioff, tgt) = match cx.route {
        Some(rt) => {
            let off = if rt.w_path > 0.0 { rt.mean_off(cx.t_abs, &xs) } else { 0.0 };
            let tg = match (&rt.station, rt.w_tgt > 0.0) {
                (Some(s), true) => {
                    // PROGRESS to the station (one 6 s window can only close part of a long leg): the share of the gap
                    // this window closes -- or the share of the arrival once inside TGT_SCALE su
                    let s0 = match rt.station_v { Some(v) => sub(*s, sc(v, n as f64 * DT * cx.tr.h)), None => *s };
                    let d0 = norm(sub(cx.ship0.x, s0)).max(0.5);
                    let d_end = norm(sub(x_last, *s));
                    let open = (1.0 - d_end / d0).clamp(0.0, 1.0);
                    let close = (1.0 - d_end / TGT_SCALE).clamp(0.0, 1.0);
                    rt.w_tgt * open.max(close)
                }
                _ => 0.0,
            };
            (rt.reward_scale.clamp(0.0, 1.0), off, tg)
        }
        None => (1.0, 0.0, 0.0),
    };
    let intent = match cx.route { Some(rt) => rt.w_path * ioff, None => 0.0 };
    // THE CAMERA REWORK: a settled shot + orbiting the hole (both rewards; scaled away with the others while a route flies)
    let cw = camera_w();
    let shot = if cw[0] > 0.0 { cw[0] * lr.shot } else { 0.0 };
    let orbit = if cw[1] > 0.0 && wreck.is_none() {
        cw[1] * orbit_sweep(xs.iter().enumerate().map(|(i, x)| sub(*x, tr.p(i, tr.star))), no_go()[0].max(0.5) * 1.05, cw[2], cw[3])
    } else { 0.0 };
    let cutc = if cw[4] > 0.0 && !lr.cuts.is_empty() { cw[4] * cut_cost(&lr.cuts, &hits) } else { 0.0 };
    let score = rs * (prospect + reward * lf + shot + orbit) + tgt - intent - near_pen - cutc
        - if lost { events::WRECK_COST } else { 0.0 } - events::FUEL_TIE * thrust / n as f64 - stage - fatigue - dwell - spin - range - nogo - shfill - keep - empty - wallc;
    let soft = soft * lf;
    Flight { xs, vs, fws, af, aim: aimv, wreck, evs, landed, dual, dual_n, pairs, score, min_d, escape, soft, stage, r_end, combo, fatigue, fat_max, passes,
             burn_share: 0.0, look: lr, near: near_off }
}

// ---------------------------------------------------------------------------------------------- sep-CMA
struct Rng(u64);
impl Rng {
    fn u(&mut self) -> f64 {
        self.0 ^= self.0 >> 12; self.0 ^= self.0 << 25; self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn n(&mut self) -> f64 { (-2.0 * self.u().ln()).sqrt() * (2.0 * std::f64::consts::PI * self.u()).cos() }
}

fn unpack(x: &[f64], k: usize) -> (Vec<V3>, f64) {
    ((0..k).map(|j| [x[3 * j], x[3 * j + 1], x[3 * j + 2]]).collect(), x[3 * k].exp().clamp(0.2, 2.0))
}

/// sep-CMA-ES (diagonal covariance) on the knot values + ln t_look, maximising the exact score; returns the best seen
fn cma(cx: &Ctx, c0: &[V3], wps: &[Wp], tl0: f64, gens: usize, lam: usize, seed: u64, best0: f64, keep: Option<(&Flight, usize)>, bn: Nv,
       deadline: Option<Instant>, th: usize) -> (Vec<V3>, f64, f64, usize) {
    let k = c0.len();
    let d = 3 * k + 1;
    let mut m: Vec<f64> = c0.iter().flat_map(|c| c.iter().copied()).collect();
    m.push(tl0.ln());
    let mut sigma = 0.25;
    let mut diag: Vec<f64> = vec![1.0; d];
    let mu = lam / 2;
    let mut w: Vec<f64> = (0..mu).map(|i| ((mu as f64 + 0.5).ln() - ((i + 1) as f64).ln())).collect();
    let sw: f64 = w.iter().sum();
    for x in w.iter_mut() { *x /= sw; }
    let mueff = 1.0 / w.iter().map(|x| x * x).sum::<f64>();
    let df = d as f64;
    let cs = (mueff + 2.0) / (df + mueff + 5.0);
    let ds = 1.0 + 2.0 * (((mueff - 1.0) / (df + 1.0)).sqrt() - 1.0).max(0.0) + cs;
    let cc = (4.0 + mueff / df) / (df + 4.0 + 2.0 * mueff / df);
    let c1 = (2.0 / ((df + 1.3).powi(2) + mueff)) * (df + 2.0) / 3.0;
    let cmu = ((2.0 * (mueff - 2.0 + 1.0 / mueff) / ((df + 2.0).powi(2) + mueff)) * (df + 2.0) / 3.0).min(1.0 - c1);
    let chi = df.sqrt() * (1.0 - 1.0 / (4.0 * df) + 1.0 / (21.0 * df * df));
    let (mut ps, mut pc) = (vec![0.0; d], vec![0.0; d]);
    let mut rng = Rng(seed | 1);
    let (mut best, mut best_f) = (m.clone(), best0);
    let mut evals = 0;
    let gens = if deadline.is_some() { usize::MAX } else { gens };
    for _ in 0..gens {
        if let Some(dl) = deadline { if Instant::now() >= dl || sigma < 1e-5 { break; } }
        // the generation's samples first (one random stream, whatever the thread count), then flown side by side
        let xy: Vec<(Vec<f64>, Vec<f64>)> = (0..lam).map(|_| {
            let y: Vec<f64> = (0..d).map(|j| diag[j].sqrt() * rng.n()).collect();
            let x: Vec<f64> = (0..d).map(|j| m[j] + sigma * y[j]).collect();
            (x, y)
        }).collect();
        let res: Vec<(f64, f64)> = par_map(th, xy.iter().collect(), |(x, _)| {
            let (c, tl) = unpack(x, k);
            let fl = fly_b(cx, &c, wps, tl, None, bn);
            (fl.score - keep.map(|(k, nc)| SWITCH_W * switch_scale(k) * deviation(&fl, k, nc)).unwrap_or(0.0), fl.soft)
        });
        let mut pop: Vec<(f64, Vec<f64>, Vec<f64>)> = Vec::with_capacity(lam);
        for ((x, y), (sc_, soft)) in xy.into_iter().zip(res) {
            evals += 1;
            if sc_ > best_f { best_f = sc_; best = x.clone(); }
            pop.push((sc_ + SOFT_K * soft, x, y));
        }
        pop.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let mut yw = vec![0.0; d];
        for (i, wi) in w.iter().enumerate() { for j in 0..d { yw[j] += wi * pop[i].2[j]; } }
        for j in 0..d { m[j] += sigma * yw[j]; }
        let a = (cs * (2.0 - cs) * mueff).sqrt();
        for j in 0..d { ps[j] = (1.0 - cs) * ps[j] + a * yw[j] / diag[j].sqrt(); }
        let psn = ps.iter().map(|x| x * x).sum::<f64>().sqrt();
        sigma *= ((cs / ds) * (psn / chi - 1.0)).exp();
        let hs = if psn / (1.0 - (1.0 - cs).powi(2)).sqrt() < (1.4 + 2.0 / (df + 1.0)) * chi { 1.0 } else { 0.0 };
        let b = hs * (cc * (2.0 - cc) * mueff).sqrt();
        for j in 0..d {
            pc[j] = (1.0 - cc) * pc[j] + b * yw[j];
            let rank: f64 = w.iter().enumerate().map(|(i, wi)| wi * pop[i].2[j] * pop[i].2[j]).sum();
            diag[j] = ((1.0 - c1 - cmu) * diag[j] + c1 * pc[j] * pc[j] + cmu * rank).max(1e-12);
        }
    }
    let (c, tl) = unpack(&best, k);
    (c, tl, best_f, evals)
}

// ---------------------------------------------------------------------------------------------- the window
fn planned_combos(c: &events::Combo, t0: f64) -> Vec<PlannedCombo> {
    c.links.iter().map(|l| PlannedCombo { t_star: t0 + l.t_star, t_moon: t0 + l.t_moon, dv: l.dv, q: l.q, beats: l.beats, bonus: l.bonus, from_mem: l.t_star < 0.0 }).collect()
}

fn combo_j(c: &events::Combo) -> serde_json::Value {
    // links: [t star, t moon, sun close_w, moon close_w, link dv, q, halves on a hit, bonus]; open: [t, sun close_w, on a hit]
    serde_json::json!({"bonus": r5(c.bonus), "links": c.links.iter().map(|l| serde_json::json!([r5(l.t_star), r5(l.t_moon), r5(l.w_sun), r5(l.w_moon), r5(l.dv), r5(l.q), l.beats, r5(l.bonus)])).collect::<Vec<_>>(),
                       "open": c.open.map(|o| serde_json::json!([r5(o.t), r5(o.w), o.beat]))})
}

fn r5(x: f64) -> f64 { (x * 1e5).round() / 1e5 }
/// the team's job state in a label (the snapshot's rank-1 look input; examples/combo_labels reads it back)
fn team_j(t: &crate::snap::Team) -> serde_json::Value {
    serde_json::json!({"racing": t.racing, "target": t.target, "mode": t.mode, "feed": t.feed, "farm": t.farm, "herd": t.herd,
        "ships": t.ships.iter().map(|s| serde_json::json!([s.name, jv(s.x), jv(s.v), s.laser, s.beam.map(jv)])).collect::<Vec<_>>(),
        "nukes": t.nukes.iter().map(|n| serde_json::json!([jv(n.x), jv(n.v), n.target, r5(n.age)])).collect::<Vec<_>>()})
}
/// the look readout of a flight: [factor, rank-1 framed share, rank-2 framed share]
fn look_j(l: &look::LookRes) -> serde_json::Value { serde_json::json!([r5(l.l), r5(l.r1), r5(l.r2), r5(l.empty)]) }
/// ring_newman label extras (2026-11-25, recording the teacher for the model): the appointments of the window as
/// [t, id, weight] (their geometry is recomputed from the bake by id + the host's clock log), and the scoring style in
/// force (thruster ship, flight style, no-go, ring dwell, hole shadow, screen rule). Null when nothing of it is on.
fn extras_j(req: &Req) -> serde_json::Value {
    let (sty, ng) = (flight_style(), no_go());
    let thr = crate::model::thruster_ship();
    if req.appts.is_empty() && thr <= 0.0 && sty.iter().all(|x| *x == 0.0) && ng[1] <= 0.0 { return serde_json::Value::Null; }
    let ev_j = { let e = look::event_look(); serde_json::json!([e.on, e.routine, e.path, e.big, e.hot, e.tau]) };
    serde_json::json!({
        "appts": req.appts.iter().map(|a| serde_json::json!([r5(a.t), a.id, r5(a.w)])).collect::<Vec<_>>(),
        "style": {"thruster": r5(thr), "spin_w": r5(sty[0]), "spin_free": r5(sty[1]), "range_r": r5(sty[2]), "range_tol": r5(sty[3]),
                  "range_w": r5(sty[4]), "nogo_r": r5(ng[0]), "nogo_w": r5(ng[1]), "ring_dwell_w": r5(ring_dwell_w()), "shadow_fill_w": r5(shadow_fill_w()), "frame_big": look::frame_big(), "orr_look": r5(look::orrery_look()), "rest_look": look::rest_look(), "event_look": ev_j, "stage_free": r5(stage_free()), "outside": crate::orrery::outside_reward(), "ring_blocks": look::ring_blocks(), "star_pairs": events::star_pairs(),
                  "hole_shadow": r5(look::hole_shadow()), "screen_rule": look::screen_rule()}})
}
fn jv(v: V3) -> serde_json::Value { serde_json::json!([r5(v[0]), r5(v[1]), r5(v[2])]) }

pub fn plan(req: &Req) -> Rep {
    let t_start = Instant::now();
    let s = &req.snap;
    let Some(ship) = s.ship.clone() else {
        return Rep { id: req.id, plan: None, seeds: vec![], label: serde_json::Value::Null, summary: "no ship".into(), combos: vec![] };
    };
    let tr = predict(s, N);
    let bs = Basis::new(K, N, tr.h);
    let (xb, vb) = ballistic(&tr, ship.x, ship.v);
    let stage_r = { let sty = flight_style(); let r = stage_radius(&tr); if sty[2] > 0.0 && sty[4] > 0.0 { r.max(sty[2] + sty[3] + 0.5) } else { r } };
    let mem = req.combo.filter(|m| s.t - m.t_abs <= events::COMBO_CAP_S)
        .map(|m| events::Open { t: m.t_abs - s.t, w: m.w, beat: m.beat, dv_at: -m.dv });
    let fat_mem: Vec<events::Pass> = req.passes.iter()
        .filter_map(|(t, nm, w)| tr.names.iter().position(|x| x == nm).map(|b| events::Pass { t: t - s.t, body: b, w: *w }))
        .filter(|p| p.t <= 0.0 && p.t > -events::FATIGUE_KEEP_S).collect();
    let lk = look::build_with(s, &tr, &req.watch, &req.appts);
    let cx = Ctx { t_abs: s.t, tr: &tr, bs: &bs, xb, vb, ship0: ship.clone(), hits: req.hits.clone(), stage_r, combo: mem, fat_mem, lk: &lk, appts: &req.appts,
                   route: req.route.as_ref(), nose: req.route.as_ref().map(|r| r.nose.clamp(1.0, 3.0)).unwrap_or(1.0) };
    // FATIGUE on the ballistic path: does coasting on run into a tired body?
    let bal_fat = events::fatigue_cost(&events::passes(&tr, &cx.xb, N), &cx.fat_mem).0;
    let t_pred = t_start.elapsed().as_secs_f64();
    // BEAM over the hits in time order: skip, or one candidate waypoint (mask = solve)
    // COMBO in the beam (a guide, like the guesses): open = (star pass step, its guessed close_w, delta-v before it, on
    // a hit -- beam waypoints sit on hits, so a planned star / moon flyby counts as a half on a hit)
    struct Node { wps: Vec<Wp>, gain: f64, cost: f64, c: Vec<V3>, open: Option<(usize, f64, f64, bool)> }
    let mut nodes = vec![Node { wps: vec![], gain: 0.0, cost: 0.0, c: vec![[0.0; 3]; K], open: mem.map(|m| (0, m.w, -m.dv_at, m.beat)) }];
    let mut n_cand = 0usize;
    let mut n_solve = 0usize;
    // COMBO reachability evidence: star-pass nodes, moon extensions tried after one, those that passed the mask
    let (mut n_star_nodes, mut n_combo_try, mut n_combo_ok) = (0usize, 0usize, 0usize);
    // DANCE MODEL (dance.rs): RINGBOX_PILOT_DANCE_ONLY=1 + a model = no beam, no CMA, no free flybys
    let dmodel = crate::dance::model();
    let dance_only = dmodel.is_some() && crate::dance::only();
    for (t, w) in req.hits.iter().filter(|_| !dance_only && req.route.is_none()) {
        let i = (t / DT).round() as usize;
        if i < 3 || i > N { continue; }
        let cs = cands(&cx, i);
        n_cand += cs.len();
        let mut next: Vec<Node> = Vec::with_capacity(nodes.len() * (cs.len() + 1));
        let th = req.budget.threads;
        let parts: Vec<(Vec<Node>, [usize; 4])> = par_map(th, nodes.iter().collect(), |nd: &Node| {
            let mut kids = vec![];
            let mut cn = [0usize; 4];                              // solves, combo tries, combo ok, star nodes
            for cd in &cs {
                if nd.wps.last().map(|l| cd[0].i <= l.i + 3).unwrap_or(false) { continue; }
                let mut wps = nd.wps.clone();
                wps.extend(cd.iter().cloned());
                let g = cd.iter().map(|x| x.guess).sum::<f64>();
                cn[0] += 1;
                let tries = nd.open.is_some() && combo_wp(cd.last().unwrap(), tr.star);
                if tries { cn[1] += 1; }
                if let Some(c) = solve(&cx, &wps) {
                    let cost = c.iter().map(|x| dot(*x, *x)).sum();
                    let last = cd.last().unwrap();
                    let (mut gain, mut open) = (nd.gain + w * g, nd.open);
                    if tries { cn[2] += 1; }
                    if last.kind == "close" && last.body == tr.star {
                        cn[3] += 1;
                        open = Some((last.i, last.guess, 0.0, true));
                    } else if let Some((i0, w0, dv0, b0)) = open.filter(|_| combo_wp(last, tr.star)) {
                        gain += events::combo_value(w0, last.guess, dv0 + spline_dv(&cx, &c, i0, last.i), b0 as u32 + 1);
                        open = None;
                    }
                    kids.push(Node { wps, gain, cost, c, open });
                }
            }
            (kids, cn)
        });
        for (kids, cn) in parts {
            next.extend(kids);
            n_solve += cn[0]; n_combo_try += cn[1]; n_combo_ok += cn[2]; n_star_nodes += cn[3];
        }
        next.extend(nodes.drain(..));
        next.sort_by(|a, b| b.gain.partial_cmp(&a.gain).unwrap().then(a.cost.partial_cmp(&b.cost).unwrap()));
        next.truncate(req.budget.beam);
        nodes = next;
    }
    let t_beam = t_start.elapsed().as_secs_f64();
    // seeds = the running plan's remaining waypoints, re-solved in this window
    let idx = |nm: &str| tr.names.iter().position(|x| x == nm);
    let mut seed_wps = vec![];
    for sd in &req.seeds {
        let t = sd.t_abs - s.t;
        let i = (t / DT).round() as i64;
        if i < 3 || i > N as i64 { continue; }
        let body = idx(&sd.body).unwrap_or(usize::MAX);
        let look = sd.look.as_deref().and_then(idx);
        if sd.look.is_some() && look.is_none() { continue; }
        seed_wps.push(Wp { i: i as usize, p: sd.p, look, guess: sd.guess, kind: sd.kind, body, body2: idx(&sd.body2).unwrap_or(usize::MAX), look_dir: None });
    }
    let mut finals: Vec<(Vec<Wp>, Vec<V3>, &'static str, Option<Burn>)> =
        nodes.iter().take(req.budget.top_exact).map(|n| (n.wps.clone(), n.c.clone(), "beam", None)).collect();
    if !seed_wps.is_empty() {
        if let Some(c) = solve(&cx, &seed_wps) { finals.push((seed_wps.clone(), c, "seed", None)); }
    }
    // DANCE MODEL proposals: M plans (knots + look waypoints) -> the same exact scorer as every candidate
    let mut t_model = 0.0;
    if let Some(mm) = dmodel {
        let t0 = Instant::now();
        let obs = crate::dance::encode(req, &tr, &cx.xb, &lk);
        let out = mm.forward(&obs);
        for p in crate::dance::decode(req, &tr, &out) {
            let wps: Vec<Wp> = p.looks.iter().map(|(i, k)| Wp { i: *i, p: cx.xb[*i], look: Some(*k), guess: 0.0, kind: "look", body: usize::MAX, body2: usize::MAX, look_dir: None }).collect();
            finals.push((wps, p.c, "model", None));
        }
        t_model = t0.elapsed().as_secs_f64();
    }
    finals.push((vec![], vec![[0.0; 3]; K], "coast", None));
    for share in [1.0, 0.5] {
        if let Some(c) = settle(&cx, share) { finals.push((vec![], c, "settle", None)); }
    }
    // HOME (only when the ballistic path leaves the stage, or its coast would): the way back when no event is reachable
    if (0..=N).step_by(30).any(|i| stage_excess(&cx, i, cx.xb[i]) > 0.0) || coast_excess(&cx, N, cx.xb[N], cx.vb[N]) > 0.0 {
        for vr in HOME_VR {
            for i_dv in [Some(N / 3), None] {
                if let Some((c, b)) = home(&cx, vr, i_dv) { finals.push((vec![], c, "home", Some(b))); }
            }
        }
    }
    // CLIMB OUT (only while the coast comes near the no-go zone): a boosted push outward / prograde / between
    {
        let ng = no_go();
        if ng[0] > 0.0 && ng[1] > 0.0 && (0..=N).step_by(6).any(|i| norm(sub(cx.xb[i], tr.p(i, tr.star))) < CLIMB_MARGIN * ng[0]) {
            for mix in [0.0, 0.5, 1.0] {
                for mag in CLIMB_MAG {
                    if let Some((c, b)) = climb(&cx, mix, mag, N / 4) { finals.push((vec![], c, "climb", Some(b))); }
                }
            }
        }
    }
    // FATIGUE's ways out (only while it bites on the ballistic path, or a star pass left a combo open): moon flybys at
    // free times -- not tied to a hit: the combo pays them -- and constant burns along / against the orbit
    let fat_on = (bal_fat > 0.0 || mem.is_some()) && cx.route.is_none();
    let mut n_free = 0usize;
    if fat_on {
        let mut free: Vec<(f64, Vec<Wp>, Vec<V3>)> = vec![];
        for q in [N / 4, N / 2, 3 * N / 4, N] {
            for cd in cands(&cx, q).into_iter().filter(|_| !dance_only) {
                if cd.len() != 1 || cd[0].kind != "close" || cd[0].body == tr.star || cd[0].guess <= 0.0 { continue; }
                n_solve += 1;
                if let Some(c) = solve(&cx, &cd) {
                    let cost: f64 = c.iter().map(|x| dot(*x, *x)).sum();
                    free.push((cd[0].guess - 1e-3 * cost, cd, c));
                }
            }
        }
        free.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        for (_, w, c) in free.into_iter().take((req.budget.top_exact / 2).max(1)) { finals.push((w, c, "free", None)); n_free += 1; }
        for (mag, i_dv) in [(0.3, N / 3), (0.6, N / 3), (-0.3, N / 3)] {
            if let Some((c, b)) = leave(&cx, mag, i_dv) { finals.push((vec![], c, "leave", Some(b))); n_free += 1; }
        }
    }
    // THE WATCHING MOVES (see MOVES): vantage, follow, dodge, reposition
    let mut n_moves = [0usize; 4];
    // (the teacher only: ships A / B's idle dance brains share these process-wide switches and must keep dancing)
    if moves()[0] > 0.5 && req.budget.time_s > 0.0 && !dance_only && req.route.is_none() {
        let z = [0.0, 0.0, 1.0];
        let ok_place = |i: usize, q: V3| { let r = norm(sub(q, tr.p(i, tr.star))); r > crate::orrery::NOGO && r < stage_r };
        // where the team works: the moon it works on, else the moon its ships are at
        let focus: Option<usize> = s.team.target.as_deref().and_then(|nm| tr.names.iter().position(|x| x == nm)).filter(|k| *k != tr.star)
            .or_else(|| {
                if s.team.ships.is_empty() { return None; }
                let c = sc(s.team.ships.iter().fold([0.0; 3], |a, sh| add(a, sh.x)), 1.0 / s.team.ships.len() as f64);
                (0..tr.nb).filter(|k| *k != tr.star).map(|k| (norm(sub(tr.p(0, k), c)), k))
                    .min_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)).filter(|q| q.0 < 1.5).map(|q| q.1)
            });
        if let Some(k) = focus {
            let dv_end = sub(tr.v(N, k), cx.vb[N]);                // end the window moving with the moon
            let mk = |i: usize, q: V3, kind: &'static str| Wp { i, p: q, look: Some(k), guess: 0.0, kind, body: k, body2: usize::MAX, look_dir: None };
            let out_n = { let q = sub(tr.p(N, k), tr.p(N, tr.star)); unit([q[0], q[1], 0.0]) };
            for h in VANTAGE_H {
                for sg in [1.0, -1.0] {
                    let q = add(tr.p(N, k), add(sc(z, sg * h), sc(out_n, 0.3 * h)));
                    if !ok_place(N, q) { continue; }
                    n_solve += 1;
                    if let Some(c) = solve_end(&cx, &[mk(N, q, "vantage")], dv_end, true) { finals.push((vec![mk(N, q, "vantage")], c, "vantage", None)); n_moves[0] += 1; }
                }
            }
            for d in FOLLOW_D {
                for dir in [out_n, z, sc(z, -1.0)] {
                    let off = sc(dir, d + tr.r[k]);
                    let (q1, q2) = (add(tr.p(N / 2, k), off), add(tr.p(N, k), off));
                    if !ok_place(N / 2, q1) || !ok_place(N, q2) { continue; }
                    let w2 = vec![mk(N / 2, q1, "follow"), mk(N, q2, "follow")];
                    n_solve += 1;
                    if let Some(c) = solve_end(&cx, &w2, dv_end, true) { finals.push((w2, c, "follow", None)); n_moves[1] += 1; }
                }
            }
        }
        if cx.t_abs > 0.0 {
            // DODGE: off the path of the outside body whose keep-out the coast enters deepest
            if let Some((pb, vb_step, i, zone)) = crate::orrery::keep_worst(cx.t_abs, &cx.xb) {
                let i = i.max(12);
                let t_su = i as f64 * tr.h;
                let rel = sub(sc(vb_step, 1.0 / tr.h.max(1e-9)), cx.vb[i.min(N)]);      // the body's motion as the ship sees it (su / su)
                let u = if norm(rel) > 1e-6 { unit(rel) } else { z };
                let mut e1 = cross(u, z);
                if norm(e1) < 0.3 { e1 = cross(u, [1.0, 0.0, 0.0]); }
                let e1 = unit(e1);
                let e2 = cross(u, e1);
                let side = { let q = sub(cx.xb[i.min(N)], pb); sub(q, sc(u, dot(q, u))) };
                let mut dirs = vec![e1, sc(e1, -1.0), e2, sc(e2, -1.0)];
                if norm(side) > 1e-6 { dirs.insert(0, unit(side)); }
                for dir in dirs {
                    for m in [1.0, 2.0] {
                        let dv = sc(dir, m * zone / t_su.max(0.2));
                        if let Some((c, b)) = const_burn(&cx, dv, (i / 2).max(12).min(N / 3)) {
                            finals.push((vec![], c.clone(), "dodge", Some(b)));
                            finals.push((vec![], c, "dodge", None));               // the same push, the nose left on the action
                            n_moves[2] += 2;
                        }
                    }
                }
            }
            // REPOSITION: a burn in the window's first third that puts the coast onto a line-up of the next window
            if let Some(far) = crate::orrery::far() {
                let t_end = cx.t_abs + N as f64 * DT;
                let mut best: Vec<(f64, V3)> = vec![];
                for a in far.iter().filter(|a| a.t > t_end + 0.5) {
                    let dt_su = (a.t - t_end) / DT * tr.h;
                    let Some((_, c, miss)) = crate::orrery::prospect_of(a, cx.xb[N], cx.vb[N], dt_su, A_MASK) else { continue };
                    if miss < 0.05 { continue; }                                   // the coast gets there already
                    let aim = axpy(cx.xb[N], dt_su, cx.vb[N]);
                    let t_coast = dt_su + N as f64 * tr.h * (1.0 - 1.0 / 6.0);     // from the middle of the burn to the line-up
                    best.push((a.w, sc(sub(c, aim), 1.0 / t_coast.max(0.2))));
                }
                best.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                for (_, dv) in best.into_iter().take(3) {
                    if let Some((c, _)) = const_burn(&cx, dv, N / 3) { finals.push((vec![], c, "reposition", None)); n_moves[3] += 1; }
                }
            }
        }
    }
    let _ = n_moves;
    // >>> INTENT ROUTE (2026-11-28): three candidates from the human's plan-as-data, all scored by the same exact
    // scorer (which now also pays for leaving the path). "route" = his path itself, fitted to the thrust spline;
    // "tgt" = the station of the recognised move, arrived at and ridden along with; "route_tgt" = his path for the
    // first half of the window, then on to that station.
    let mut n_route = 0usize;
    if let Some(rt) = req.route.as_ref().filter(|r| r.xs.len() > 4) {
        if let Some(c) = route_knots(&cx, rt) {
            finals.push((vec![], c.clone(), "route", None)); n_route += 1;
            // SOFT ROUTE: the same line with less drive -- his direction kept, just under the drive that would throw the
            // ship out of the box / dip it into the no-go (the smallest refusal of his input, so the ship stays on HIS
            // line instead of being handed a dance candidate; the exact scorer picks how much is enough)
            for f in [0.75, 0.5, 0.35, 0.25, 0.15, 0.05] {
                let c2: Vec<V3> = c.iter().map(|q| sc(*q, f)).collect();
                finals.push((vec![], c2, "route", None)); n_route += 1;
            }
            // BENT ROUTE: how low does his path dip? (evaluate the spline's own path) -- if it breaks the no-go, bend the
            // MIDDLE of it outward, both sides, smallest first; the exact scorer keeps the cheapest that is safe
            let ng_r = no_go()[0];
            if ng_r > 0.0 {
                let (mut minr, mut i_min) = (f64::INFINITY, 0usize);
                for i in 0..=cx.bs.n {
                    let x = add(cx.xb[i], cx.bs.eval(&cx.bs.gx, i, &c));
                    let rr = norm(sub(x, cx.tr.p(i, cx.tr.star)));
                    if rr < minr { minr = rr; i_min = i; }
                }
                if minr < 1.30 * ng_r {
                    let need = 1.40 * ng_r - minr;
                    let q = sub(add(cx.xb[i_min], cx.bs.eval(&cx.bs.gx, i_min, &c)), cx.tr.p(i_min, cx.tr.star));
                    let out = unit([q[0], q[1], q[2]]);
                    let ax = [0.0, 0.0, 1.0];
                    let side = unit(cross(ax, out));
                    for dir in [out, side, sc(side, -1.0)] {
                        for f in [1.0, 1.8] {
                            let mut c2 = c.clone();
                            for j in 2..cx.bs.k.min(8) {
                                let wj = 1.0 - ((j as f64 - 4.5) / 3.5).abs();
                                if wj > 0.0 { c2[j] = axpy(c2[j], need * f * wj * 6.0, dir); }
                            }
                            finals.push((vec![], c2, "bend", None)); n_route += 1;
                        }
                    }
                }
            }
        }
        if let (Some(st), Some(sv)) = (rt.station, rt.station_v) {
            let dv_end = sub(sv, cx.vb[N]);
            let step_su = DT * tr.h;                                     // sim units per planning step
            let at = |i: usize| add(st, sc(sv, (i as f64 - N as f64) * step_su));
            let wp = |i: usize, p: V3, kind: &'static str| Wp { i, p, look: None, guess: 0.0, kind, body: usize::MAX, body2: usize::MAX, look_dir: None };
            n_solve += 1;
            if let Some(c) = solve_end(&cx, &[wp(N / 2, at(N / 2), "tgt"), wp(N, at(N), "tgt")], dv_end, true) {
                finals.push((vec![], c, "tgt", None)); n_route += 1;
            }
            if let Some(p_mid) = route_at(&cx, rt, N / 2) {
                let w2 = vec![wp(N / 2, p_mid, "route_tgt"), wp(N, at(N), "route_tgt")];
                n_solve += 1;
                if let Some(c) = solve_end(&cx, &w2, dv_end, true) { finals.push((w2, c, "route_tgt", None)); n_route += 1; }
            }
        }
    }
    let _ = n_route;
    // <<< INTENT ROUTE
    // the plan flying now, flown on from here: every new candidate pays the switch cost against it
    let mut exact = 0;
    let mut n_commit = 0usize;
    let kept: Option<Flight> = req.keep.as_ref().and_then(|k| {
        let off = (s.t - k.t0) / DT;
        if off >= 0.0 && off < (k.af.len() - 1) as f64 {
            // RINGBOX_PILOT_COMMIT_TAIL=1 (default): a kept plan stays committed over its whole window (the calmest);
            // 0 = only its originally PLANNED steps commit (re-plans more freely)
            n_commit = if commit_tail() { usize::MAX } else { (k.n_commit as f64 - off).max(0.0) as usize };
            Some(fly_keep(&cx, k, off))
        } else { None }
    });
    if kept.is_some() { exact += 1; }
    let sw_h = cx.route.map(|r| r.sw.clamp(0.0, 5.0)).unwrap_or(1.0);
    let sw = |f: &Flight| kept.as_ref().map(|k| SWITCH_W * sw_h * switch_scale(k) * deviation(f, k, n_commit)).unwrap_or(0.0);
    let mut best: Option<(Flight, Vec<Wp>, Vec<V3>, f64, &'static str, f64, Nv)> = None;
    let (mut n_exact_star, mut n_exact_combo) = (0usize, 0usize);
    // NOSE POLICY: a candidate that plans a BIG burn (no HOME / LEAVE: those ride their burn anyway) is flown twice --
    // nose on the interest look, and nose onto the burn axis for the burn
    // TWO JOBS: + the NEAR look schedule (Nv.near) for every candidate without a HOME / LEAVE burn
    let mut runs: Vec<(Vec<Wp>, Vec<V3>, &'static str, Option<Burn>, Nv)> = vec![];
    for (wps, c, from, burn) in finals {
        let two = burn_nose_on() && burn.is_none() && peak_thrust(&cx, &c) > BURN_LO;
        if two { runs.push((wps.clone(), c.clone(), from, None, Nv { bn: true, near: false })); }
        if look::look_on() && burn.is_none() { runs.push((wps.clone(), c.clone(), from, None, Nv { bn: false, near: true })); }
        runs.push((wps, c, from, burn, Nv::default()));
    }
    let (mut n_bn, mut n_near) = (0usize, 0usize);
    let flights: Vec<Flight> = par_map(req.budget.threads, runs.iter().collect(), |r| fly_b(&cx, &r.1, &r.0, T_LOOK0, r.3, r.4));
    let mut pol: Vec<(f64, Vec<Wp>, Vec<V3>, Nv, &'static str)> = vec![];   // deep search: the finalists worth polishing
    for ((wps, c, from, burn, bn), f) in runs.into_iter().zip(flights) {
        if bn.bn { n_bn += 1; }
        if bn.near { n_near += 1; }
        exact += 1;
        if !f.combo.opened.is_empty() { n_exact_star += 1; }
        if !f.combo.links.is_empty() { n_exact_combo += 1; }
        let adj = f.score - sw(&f);
        if dbg() {
            if let Some(b) = burn {
                let want = c[0];
                let del: V3 = f.af.iter().take(b.i_end).fold([0.0; 3], |acc, x| axpy(acc, tr.h, *x));
                let ang: Vec<String> = (0..=b.i_end.min(f.fws.len() - 1)).step_by(30).map(|i| format!("{:.0}", angle(f.fws[i], b.dir).to_degrees())).collect();
                eprintln!("    burn |a| {:.2} steps {} want dv {:.2} delivered {:.2} along {:.2} | nose-burn deg {}", norm(want), b.i_end,
                          norm(want) * b.i_end as f64 * tr.h, norm(del), dot(del, unit(want)), ang.join(" "));
            }
            eprintln!("  final {from:7} score {:.4} landed {:.3} stage {:.4} r_end {:.2} wreck {:?} escape {} sw {:.4}", f.score, f.landed, f.stage,
                      f.r_end, f.wreck, f.escape, sw(&f));
        }
        if req.budget.time_s > 0.0 && !wps.is_empty() { pol.push((adj, wps.clone(), c.clone(), bn, from)); }
        if best.as_ref().map(|b| adj > b.5).unwrap_or(true) { best = Some((f, wps, c, T_LOOK0, from, adj, bn)); }
    }
    let (bf, mut bw, bc, _, mut from, badj, mut bnose) = best.unwrap();
    let beam_score = bf.score;
    let t_exact = t_start.elapsed().as_secs_f64();
    // CMA polish of the winner (only when it has something to polish), on score - switch cost
    let (mut fl, mut c, mut tl, mut evals, mut adj) = (bf, bc.clone(), T_LOOK0, 0, badj);
    if req.budget.time_s > 0.0 && !dance_only {
        // DEEP SEARCH: the best DEEP_POLISH distinct finalists (by their waypoints) share the time that is left
        let deadline = t_start + std::time::Duration::from_secs_f64(req.budget.time_s);
        pol.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        let sig = |w: &[Wp]| -> Vec<(usize, [i64; 3])> { w.iter().map(|x| (x.i, [(x.p[0] * 1e4) as i64, (x.p[1] * 1e4) as i64, (x.p[2] * 1e4) as i64])).collect() };
        let mut seen: Vec<Vec<(usize, [i64; 3])>> = vec![];
        pol.retain(|q| { let s_ = sig(&q.1); if seen.contains(&s_) || seen.len() >= DEEP_POLISH { false } else { seen.push(s_); true } });
        let m = pol.len();
        for (j, (a0, wps, c0, nv, frm)) in pol.into_iter().enumerate() {
            let t_now = Instant::now();
            if t_now >= deadline { break; }
            let dl = t_now + (deadline - t_now) / (m - j) as u32;
            let (c2, tl2, f2, ev) = cma(&cx, &c0, &wps, T_LOOK0, 0, req.budget.cma_lam, req.id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (0xA5 + j as u64),
                                        a0, kept.as_ref().map(|k| (k, n_commit)), nv, Some(dl), req.budget.threads);
            evals += ev;
            if f2 > adj {
                fl = fly_b(&cx, &c2, &wps, tl2, None, nv);
                c = c2; tl = tl2; adj = f2; bw = wps; from = frm; bnose = nv;
            }
        }
    } else if !bw.is_empty() && req.budget.cma_gens > 0 && !dance_only {
        let (c2, tl2, f2, ev) = cma(&cx, &bc, &bw, T_LOOK0, req.budget.cma_gens, req.budget.cma_lam,
                                    req.id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5, badj, kept.as_ref().map(|k| (k, n_commit)), bnose, None, 1);
        evals = ev;
        if f2 > badj {
            fl = fly_b(&cx, &c2, &bw, tl2, None, bnose);
            c = c2;
            tl = tl2;
            adj = f2;
        }
    }
    let switch_cost = sw(&fl);
    if kept.as_ref().map(|kf| kf.score >= adj).unwrap_or(false) {
        {
            let kf = kept.as_ref().unwrap();
            // KEEP wins: the running plan goes on unchanged
            let t_all = t_start.elapsed().as_secs_f64();
            let summary = format!("{} hits, KEEP the running plan: landed {:.3} two-kinds {:.3} fatigue {:.3} stage {:.3} r_end {:.2} (best new {:.3} - switch {:.3}), {:.1} ms",
                                  req.hits.len(), kf.landed, kf.dual + kf.combo.bonus, kf.fatigue, kf.stage, kf.r_end, fl.score, switch_cost, t_all * 1e3);
            let label = serde_json::json!({"v": 1, "id": req.id, "t": s.t, "keep": true,
                "score": {"total": r5(kf.score), "landed": r5(kf.landed), "stage": r5(kf.stage), "r_end": r5(kf.r_end), "stage_r": r5(stage_r),
                          "best_new": r5(fl.score), "switch_cost": r5(switch_cost), "combo": combo_j(&kf.combo), "dual": r5(kf.dual), "dual_n": kf.dual_n,
                          "fatigue": r5(kf.fatigue), "fat_max": r5(kf.fat_max), "passes": kf.passes.len(), "burn_share": r5(kf.burn_share),
                          "look": look_j(&kf.look), "best_new_look": look_j(&fl.look)},
                "work": {"cand": n_cand, "solve": n_solve, "exact": exact, "cma_evals": evals, "combo": [n_star_nodes, n_combo_try, n_combo_ok, n_exact_star, n_exact_combo],
                         "fatigue": [r5(bal_fat), cx.fat_mem.len(), n_free], "ms": [r5(t_pred * 1e3), r5((t_beam - t_pred) * 1e3), r5((t_exact - t_beam) * 1e3), r5((t_all - t_exact) * 1e3)]}});
            // the same flight, re-anchored at now: its horizon refreshes (the kept reference + its coasting tail)
            let kf = kept.unwrap();
            let combos = planned_combos(&kf.combo, s.t);
            let intent_lbl = req.route.as_ref().map(|rt| intent_j(rt, rt.mean_off(s.t, &kf.xs), kf.near));
            let plan = Plan { t0: s.t, xs: kf.xs, vs: kf.vs, af: kf.af, aim: kf.aim, score: kf.score, n_commit, nose: cx.nose };
            let mut label = label;
            label["orr"] = extras_j(req);
            if !req.exec.is_null() { label["exec"] = req.exec.clone(); }
            if let Some(v) = intent_lbl { label["intent"] = v; }
            return Rep { id: req.id, plan: Some(plan), seeds: req.seeds.clone(), label, summary, combos };
        }
    }
    let t_all = t_start.elapsed().as_secs_f64();
    // label (stage-2 training row) + the plan
    let evs_j: Vec<serde_json::Value> = fl.evs.iter().map(|e| serde_json::json!([r5(e.t), e.kind.name(), r5(e.w),
        if e.a == usize::MAX { "".into() } else { tr.names[e.a].clone() }, if e.b == usize::MAX { "".into() } else { tr.names[e.b].clone() }, r5(e.d)])).collect();
    let landed_j: Vec<serde_json::Value> = fl.pairs.iter().map(|(h, e)| serde_json::json!([*h, *e])).collect();
    let nm = |k: usize| if k == usize::MAX { String::new() } else { tr.names[k].clone() };
    let label = serde_json::json!({
        "v": 1, "id": req.id, "t": s.t, "su_per_s": s.su_per_s, "star_mode": s.star_mode, "src": req.src,
        "bodies": s.bodies.iter().map(|b| serde_json::json!([b.name, jv(b.x), jv(b.v), b.m, b.r])).collect::<Vec<_>>(),
        "team": team_j(&s.team),
        "ship": {"x": jv(ship.x), "v": jv(ship.v), "fw": jv(ship.fw), "rt": jv(ship.rt), "up": jv(ship.up), "om": jv(ship.om),
                 "boost_left": r5((ship.boost_until - ship.now).max(0.0)), "boost_cool": r5((ship.boost_t + BOOST_COOL - ship.now).max(0.0))},
        "hits": req.hits.iter().map(|(t, w)| serde_json::json!([r5(*t), r5(*w)])).collect::<Vec<_>>(),
        "winner": {"from": from, "wps": bw.iter().map(|w| serde_json::json!([r5(w.i as f64 * DT), w.kind, nm(w.body), nm(w.body2), jv(w.p), w.look.map(nm)])).collect::<Vec<_>>(),
                   "c": c.iter().map(|x| jv(*x)).collect::<Vec<_>>(), "t_look": r5(tl), "k": K, "h_s": H_S, "burn_nose": bnose.bn, "near_nose": bnose.near},
        "score": {"total": r5(fl.score), "landed": r5(fl.landed), "beam": r5(beam_score), "switch_cost": r5(switch_cost), "kept_total": kept.as_ref().map(|k| r5(k.score)), "wreck": fl.wreck.map(|w| r5(w as f64 * DT)), "escape": fl.escape, "soft": r5(fl.soft),
                  "stage": r5(fl.stage), "r_end": r5(fl.r_end), "stage_r": r5(stage_r), "combo": combo_j(&fl.combo), "dual": r5(fl.dual), "dual_n": fl.dual_n,
                  "combo_mem": mem.map(|m| serde_json::json!([r5(m.t), r5(m.w), m.beat, r5(-m.dv_at)])),
                  "min_d": r5(fl.min_d), "events": evs_j, "landed_pairs": landed_j,
                  "fatigue": r5(fl.fatigue), "fat_max": r5(fl.fat_max), "burn_share": r5(fl.burn_share), "look": look_j(&fl.look),
                  "targets": lk.tg.iter().map(|t| serde_json::json!([t.id, t.rank as u8, r5(t.w0), t.on.iter().filter(|x| **x).count()])).collect::<Vec<_>>(),
                  "passes": fl.passes.iter().map(|p| serde_json::json!([r5(p.t), nm(p.body), r5(p.w)])).collect::<Vec<_>>(),
                  "fat_mem": cx.fat_mem.iter().map(|p| serde_json::json!([r5(p.t), nm(p.body), r5(p.w)])).collect::<Vec<_>>()},
        "work": {"cand": n_cand, "solve": n_solve, "exact": exact, "cma_evals": evals, "combo": [n_star_nodes, n_combo_try, n_combo_ok, n_exact_star, n_exact_combo],
                 "fatigue": [r5(bal_fat), cx.fat_mem.len(), n_free], "burn_nose_runs": n_bn, "near_nose_runs": n_near, "model_ms": r5(t_model * 1e3), "dance_only": dance_only,
                 "ms": [r5(t_pred * 1e3), r5((t_beam - t_pred) * 1e3), r5((t_exact - t_beam) * 1e3), r5((t_all - t_exact) * 1e3)]},
    });
    let summary = format!("{} hits, plan from {from}{}: {} wps, landed {:.3} two-kinds {:.3} x look {:.2} fatigue {:.3} (beam {:.3}), stage {:.3} r_end {:.2}/{:.2}, wreck {} escape {}, min surface d {:.3}, {:.1} ms",
                          req.hits.len(), if bnose.bn { " (burn nose)" } else if bnose.near { " (near look)" } else { "" }, bw.len(), fl.landed, fl.dual + fl.combo.bonus, fl.look.l, fl.fatigue, beam_score, fl.stage, fl.r_end, stage_r, fl.wreck.is_some(), fl.escape, fl.min_d, t_all * 1e3);
    // ORRERY layer readout: appointments in the window, "orr" waypoints of the winner, orrery events landed on a hit
    let summary = if req.appts.is_empty() { summary } else {
        let n_wp = bw.iter().filter(|w| w.kind == "orr").count();
        let n_land = fl.pairs.iter().filter(|(_, e)| fl.evs.get(*e).map(|x| x.kind == events::Kind::Orr).unwrap_or(false)).count();
        format!("{summary} | orrery: {} appointments, {} waypoints, {} of {} landed hits", req.appts.len(), n_wp, n_land, fl.pairs.len())
    };
    let summary = match req.route.as_ref() {
        Some(rt) => format!("{summary} | INTENT {} {}{}: off {:.2} su from his path (w {:.1} path / {:.1} goal)",
                            if rt.mv.is_empty() { "path" } else { rt.mv }, rt.target,
                            if rt.target.is_empty() { "" } else { " " }, rt.mean_off(s.t, &fl.xs), rt.w_path, rt.w_tgt),
        None => summary,
    };
    let seeds = bw.iter().filter(|w| w.kind != "look" && w.kind != "orr").map(|w| Seed {
        t_abs: s.t + w.i as f64 * DT, p: w.p, look: w.look.map(nm), guess: w.guess, kind: w.kind, body: nm(w.body), body2: nm(w.body2),
    }).collect();
    let n_full = fl.af.len();
    let combos = planned_combos(&fl.combo, s.t);
    let intent_lbl = req.route.as_ref().map(|rt| intent_j(rt, rt.mean_off(s.t, &fl.xs), fl.near));
    let plan = Plan { t0: s.t, xs: fl.xs, vs: fl.vs, af: fl.af, aim: fl.aim, score: fl.score, n_commit: n_full, nose: cx.nose };
    let mut label = label;
    label["orr"] = extras_j(req);
    if !req.exec.is_null() { label["exec"] = req.exec.clone(); }
    // the winner's orrery waypoints with the direction they look along (the winner's "wps" rows carry no direction)
    label["orr_wps"] = serde_json::json!(bw.iter().filter(|w| w.kind == "orr").map(|w| serde_json::json!([r5(w.i as f64 * DT), jv(w.p), w.look_dir.map(jv)])).collect::<Vec<_>>());
    if let Some(v) = intent_lbl { label["intent"] = v; }
    Rep { id: req.id, plan: Some(plan), seeds, label, summary, combos }
}

/// INTENT ROUTE: the label row (and the log's readout): the dial weights, the recognised move, and how far the adopted
/// flight really stays from the human's path ("off", su, mean over the window) -- the honest quality number
fn intent_j(rt: &Route, off: f64, near: f64) -> serde_json::Value {
    serde_json::json!({"mv": rt.mv, "target": rt.target, "w_path": r5(rt.w_path), "w_tgt": r5(rt.w_tgt),
                       "reward": r5(rt.reward_scale), "station": rt.station.map(jv), "off": r5(off), "near_off": r5(near),
                       "near": r5(rt.near), "sw": r5(rt.sw), "nose": r5(rt.nose)})
}

#[cfg(test)]
mod shadow_fill_tests {
    use super::*;
    #[test]
    fn share_of_the_screen() {
        look::set_hole_shadow(1.0);
        let st = [0.0, 0.0, 0.0];
        assert!(shadow_share([3.2, 0.0, 0.0], [1.0, 0.0, 0.0], st) == 0.0);                 // nose away from the hole
        let c = shadow_share([3.2, 0.0, 0.0], [-1.0, 0.0, 0.0], st);                        // nose on it from the ring's edge
        assert!((c - 0.468).abs() < 0.02, "{c}");
        assert!(shadow_share([1.5, 0.0, 0.0], [-1.0, 0.0, 0.0], st) == 1.0);                // close: all black
        let half = shadow_share([3.2, 0.0, 0.0], unit([-1.0, 0.33, 0.0]), st);              // the hole at the screen's edge
        assert!(half > 0.05 && half < c, "{half}");
        assert!(shadow_fill_cost(0.05) == 0.0 && shadow_fill_cost(1.0) == 1.0);
        look::set_hole_shadow(0.0);
        assert!(shadow_share([3.2, 0.0, 0.0], [-1.0, 0.0, 0.0], st) == 0.0);
    }
}
