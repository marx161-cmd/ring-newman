//! The executor: snapshot + song -> (worker thread) plans -> the virtual pad every frame. Always on; off only in the
//! MANUAL cockpit (snap.manual), back on (replan at once) when the user leaves it. preempt() = RESCUE's hook (step 2):
//! the plan is dropped in the same call, no finishing moves.
use crate::lights::{LightOut, Lights};
use crate::model::*;
use crate::music::Music;
use crate::plan::{self, Budget, ComboMem, Plan, Rep, Req, Seed};
use crate::events::{self as ev_mod, Open};
use crate::snap::Snap;
use pilot_core::live::LiveAccents;
use pilot_core::rhythm::RhythmCfg;
use pilot_core::Log;
use std::io::Write;
use std::sync::mpsc;

fn nose_dbg() -> bool { std::env::var("RINGBOX_PILOT_NOSEDBG").map(|v| v == "1").unwrap_or(false) }

pub struct Cfg {
    pub rhythm: RhythmCfg,
    /// winners log dir (stage-2 labels), None = off
    pub labels_dir: Option<String>,
    pub log: Log,
    /// false = plan inside tick (tests: deterministic)
    pub threaded: bool,
    pub replan_s: f64,
    pub budget: Budget,
    /// silent REPLAY packs (features_v2) when no music is heard; None = off
    pub replay_dir: Option<String>,
}

/// INTENT ROUTE (2026-11-28, the owner's design: "the pad no longer flies the ship; it paints a LIKELY PATH, and the
/// ship's planner flies that path cleanly"). The host hands in the pad AS INTERPRETED (the core's own convention -- the
/// one player_step reads), the gate's recognised move + body, and the dial's weights. At every replan the pilot rolls the
/// pad forward into a `plan::Route` (the human's reference path) and the planner flies near it.
#[derive(Clone, Debug)]
pub struct IntentReq {
    pub pad: Pad,
    /// the gate's move: "" (his path alone) | "aim" | "lock" | "climb" | "sling"
    pub mv: &'static str,
    pub target: String,
    /// cost per su of mean distance from the path
    pub w_path: f64,
    /// reward 0..w_tgt for ending the window at the move's station
    pub w_tgt: f64,
    /// the dance / teacher rewards' scale while an intent flies (1 = as today, 0.15 = strongly down-weighted)
    pub reward_scale: f64,
    /// the held input starts fading this many s into the horizon (plan.rs INTENT_FADE_AT)
    pub fade_at: f64,
    /// how much of the painted ATTITUDE the flown nose takes AFTER the near window (0 = the plan's own look, 1 = his)
    pub att: f64,
    /// 1 = the NEAR-TERM RULE is armed (first 1.5 s: his path, his nose, his gas, hard-capped; plan.rs NEAR_*)
    pub near: f64,
    /// multiplier on the switch cost against the running plan (an unchanged input keeps the same route)
    pub sw: f64,
    /// multiplier on the tracker's calm-nose limits (2 = his hands, 1 = a dance's calm nose)
    pub nose: f64,
    /// the recognised move only bends the FAR part of the route when his painted path already heads at the station
    /// within this angle (rad); beyond it the move is dropped -- the gate misfires on ordinary input
    pub cone: f64,
    /// multiplier on the BOX WALL cost while an intent flies (his gas may not trade the box)
    pub wall_k: f64,
}

/// DEEP SEARCH: the plan starts this long after its search's time budget ends (hand-over, a frame or two of slack)
pub const LEAD_MARGIN_S: f64 = 0.1;

/// the world `lead` s after `snap` (taken at `now`): the bodies by the pilot's own prediction, the ship where the plan
/// it is flying takes it (planned place, speed and nose; no plan = its coast), the team's ships with the moon they
/// hold station at (else straight on), nukes straight on. What the request for a plan that starts then is built from.
pub fn advance(snap: &Snap, plan: Option<&Plan>, now: f64, lead: f64) -> Snap { advance_from(snap, plan, None, now, lead, None).0 }

/// SHIPP-FIX 2 (2026-11-26): how a new plan's start is found when the REAL ship is not on the running plan
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Anchor {
    /// the real ship now, coasted (no thrust) to the plan's start
    Coast,
    /// the running plan's state at the start, shifted by the real-minus-plan offset (place and speed) of now
    Shift,
    /// the real ship now, flown to the plan's start by the tracker on the running plan (what the executor will do
    /// until the new plan takes over)
    Track,
}

/// the plan's reference at absolute time t: (place, speed, feed-forward thrust, nose, nose turn rate, nose turn
/// acceleration); None = t outside the plan
pub fn plan_ref(p: &Plan, t: f64) -> Option<(V3, V3, V3, V3, V3, V3)> {
    let f = (t - p.t0) / DT;
    if f < 0.0 || f >= (p.af.len() - 1) as f64 { return None; }
    let i = f.floor() as usize;
    let u = f - i as f64;
    let lerp = |a: V3, b: V3| add(sc(a, 1.0 - u), sc(b, u));
    let aim = unit(lerp(p.aim[i], p.aim[(i + 1).min(p.aim.len() - 1)]));
    let (wf, alf) = if plan::nose_ff_on() { aim_rates(&p.aim, i) } else { ([0.0; 3], [0.0; 3]) };
    Some((lerp(p.xs[i], p.xs[i + 1]), lerp(p.vs[i], p.vs[i + 1]), p.af[i], aim, wf, alf))
}

/// advance() with SHIPP-FIX 2: cur = the plan the executor flies NOW, nxt = the plan waiting for its start (flown from
/// its t0 on). anchor = Some((tol, mode)) -> the plans' own state is used only while the real ship is within tol of cur
/// now (place gap + speed gap x the lead in sim units); otherwise (or with no plan flying now) the start comes from the
/// REAL ship by `mode`. None = as before (the plans' state whenever one covers the start). -> (the world then, the gap
/// measured (-1 = no plan flying now), true = started from the real ship)
pub fn advance_from(snap: &Snap, cur: Option<&Plan>, nxt: Option<&Plan>, now: f64, lead: f64, anchor: Option<(f64, Anchor)>) -> (Snap, f64, bool) {
    let plan = nxt.or(cur);
    let l = ((lead / DT).round() as usize).max(1);
    let tr = crate::predict::predict(snap, l);
    let mut s2 = snap.clone();
    s2.t = now + l as f64 * DT;
    for (k, b) in s2.bodies.iter_mut().enumerate() { b.x = tr.p(l, k); b.v = tr.v(l, k); }
    let (mut gap, mut real) = (-1.0, false);
    if let Some(sh) = s2.ship.as_mut() {
        let on_plan = plan.and_then(|p| {
            let f = (s2.t - p.t0) / DT;
            if f >= 0.0 && f < (p.xs.len().min(p.vs.len()) - 1) as f64 { Some((p, f.round() as usize)) } else { None }
        });
        // SHIPP-FIX 2: is the real ship on the plan it flies now? (no plan flying now while one waits = it coasts: off)
        let off = match anchor {
            Some((tol, mode)) if plan.is_some() => match cur.and_then(|c| plan_ref(c, now)) {
                Some((xr, vr, ..)) => {
                    gap = norm(sub(sh.x, xr)) + norm(sub(sh.v, vr)) * tr.h * l as f64;
                    if gap > tol { Some((mode, Some((sub(sh.x, xr), sub(sh.v, vr))))) } else { None }
                }
                None => Some((mode, None)),
            },
            _ => None,
        };
        let on_plan = if off.is_some() { None } else { on_plan };
        if let Some((mode, d)) = off {
            real = true;
            match (mode, plan.and_then(|p| on_plan_at(p, s2.t).map(|i| (p, i))), d) {
                (Anchor::Shift, Some((p, i)), Some((dx, dv))) => { sh.x = add(p.xs[i], dx); sh.v = add(p.vs[i], dv); }
                (Anchor::Track, _, _) => {
                    // the executor until the new plan takes over: cur, then nxt from its t0 (none = coast)
                    let mut s = sh.clone();
                    for i in 0..l {
                        let t = now + i as f64 * DT;
                        let p = match nxt { Some(n) if t >= n.t0 => Some(n), _ => cur };
                        let pad = match p.and_then(|p| plan_ref(p, t)) {
                            Some((xr, vr, af, aim, wf, alf)) => track_ff(&s, xr, vr, af, Aim::Dir(aim), wf, alf, DT),
                            None => Pad::default(),
                        };
                        let g = tr.grav(i, s.x);
                        pad_step(&mut s, &pad, DT, tr.h, g);
                    }
                    s.now = sh.now;      // (the common tail below advances the clock)
                    *sh = s;
                }
                _ => { for i in 0..l { sh.v = axpy(sh.v, tr.h, tr.grav(i, sh.x)); sh.x = axpy(sh.x, tr.h, sh.v); } }
            }
        }
        match on_plan {
            Some((p, i)) => {
                sh.x = p.xs[i];
                sh.v = p.vs[i];
                if !p.aim.is_empty() {
                    let fw = p.aim[i.min(p.aim.len() - 1)];
                    if norm(fw) > 0.5 {
                        let fw = unit(fw);
                        let mut rt = cross(fw, sh.up);
                        if norm(rt) < 1e-6 { rt = cross(fw, sh.rt); }
                        if norm(rt) > 1e-6 { sh.fw = fw; sh.rt = unit(rt); sh.up = cross(sh.rt, sh.fw); }
                    }
                }
            }
            None if real => {}
            None => {
                for i in 0..l { sh.v = axpy(sh.v, tr.h, tr.grav(i, sh.x)); sh.x = axpy(sh.x, tr.h, sh.v); }
            }
        }
        if !real || off_track(anchor) { sh.om = [0.0; 3]; }
        sh.now += l as f64 * DT;
    }
    let span = tr.h * l as f64;
    let with_moon = |x: V3| -> Option<V3> {
        let mut best: Option<(f64, usize)> = None;
        for k in 0..tr.nb {
            if k == tr.star { continue; }
            let d = norm(sub(x, tr.p(0, k)));
            if d < crate::look::TEAM_HOLD_D && best.map(|b| d < b.0).unwrap_or(true) { best = Some((d, k)); }
        }
        best.map(|(_, k)| sub(tr.p(l, k), tr.p(0, k)))
    };
    for ts in s2.team.ships.iter_mut() {
        match with_moon(ts.x) {
            Some(d) => { ts.x = add(ts.x, d); if let Some(b) = ts.beam.as_mut() { *b = add(*b, d); } }
            None => { ts.x = axpy(ts.x, span, ts.v); }
        }
    }
    for nk in s2.team.nukes.iter_mut() { nk.x = axpy(nk.x, span, nk.v); nk.age += span; }
    (s2, gap, real)
}

fn on_plan_at(p: &Plan, t: f64) -> Option<usize> {
    let f = (t - p.t0) / DT;
    if f >= 0.0 && f < (p.xs.len().min(p.vs.len()) - 1) as f64 { Some(f.round() as usize) } else { None }
}

/// Track mode keeps the tracker's own turn rate (the ship really turns then); the others start with none, as before
fn off_track(anchor: Option<(f64, Anchor)>) -> bool { !matches!(anchor, Some((_, Anchor::Track))) }

pub struct Out {
    /// None = the pilot does not fly (manual cockpit / preempted): the host sends no xb_auto
    pub pad: Option<Pad>,
    pub lights: LightOut,
    pub plan_age: f64,
}

struct Worker {
    tx: mpsc::Sender<Req>,
    rx: mpsc::Receiver<Rep>,
}

pub struct Autopilot {
    cfg: Cfg,
    music: Music,
    lights: Lights,
    plan: Option<Plan>,
    /// DEEP SEARCH: a plan that starts in the future (it was planned from where the ship will be); flown from its t0
    next_plan: Option<Plan>,
    seeds: Vec<Seed>,
    worker: Option<Worker>,
    pending: Option<u64>,
    next_id: u64,
    last_req: f64,
    was_manual: bool,
    preempted: bool,
    pub last_summary: String,
    pub plans: u64,
    /// every reply's label (tests read them; the log file gets them too)
    pub keep_labels: bool,
    /// 2026-11-25 (phone-flight, HEADLESS TESTS ONLY): an inline (threaded = false) plan is handed over this many s of
    /// the snapshot clock after its request, as a worker thread's reply would be -- a time-budget plan starts that far
    /// ahead and must not be replaced before it starts. 0 (default) = at once, as before.
    pub inline_latency_s: f64,
    held: Option<(f64, Rep)>,
    pub labels: Vec<serde_json::Value>,
    rec: Vec<Frame>,
    fired: Vec<(f64, f64)>,
    last_eval: f64,
    had_ship: bool,
    last_t: f64,
    pub stats: Stats,
    /// COMBO: cumulative thrust delta-v the pilot has given the ship (the pad's thrust x sim time), the last pad's thrust
    dv_cum: f64,
    last_thrust: f64,
    /// the realized CLOSE detector (last 3 frames: t, ship x, nose, bodies) + events waiting for their +-20 ms hits
    near: Vec<(f64, V3, V3, Vec<(V3, f64, bool)>)>,
    pend: Vec<(f64, usize, f64, bool)>,
    recent_hits: Vec<(f64, f64)>,
    /// ORRERY layer (orrery.rs): the host's appointments (absolute pilot time) + the upcoming hits it asks them for
    appts: Vec<crate::orrery::Appt>,
    up_last: Vec<(f64, f64)>,
    /// the combo memory handed to the planner (a star pass flown, its combo still open)
    mem: Option<(ComboMem, f64)>,
    /// star pass times already counted as a PLANNED combo
    counted: Vec<f64>,
    /// FATIGUE memory (realized, frame by frame): one pass detector per body, the passes flown (abs t, body, close_w)
    pass_det: std::collections::HashMap<String, ev_mod::PassDet>,
    passes: Vec<(f64, String, f64)>,
    /// TWO JOBS watching-fatigue memory (look target identity -> s watched), realized frame by frame
    watch: std::collections::BTreeMap<String, f64>,
    last_dt: f64,
    /// SHIPP-FIX 1 (2026-11-26, switch; false = as before): a wreck / rebuild drops every stale plan (plan, next_plan,
    /// seeds, the request in flight) so the rebuilt ship never flies the dead ship's plan. Host: set_shipp_fix.
    pub clear_on_wreck: bool,
    /// SHIPP-FIX 2 (2026-11-26, switch; None = as before): a new plan starts from the running plan's state only while
    /// the real ship is within this of the plan (place gap + speed gap x the lead, sim units), else from the REAL ship
    /// by the Anchor mode. Host: set_anchor.
    pub anchor: Option<(f64, Anchor)>,
    /// SHIPP-FIX 2 readout: plans started from the real ship / from the plan, the last gap measured
    pub anchor_real: u64,
    pub anchor_plan: u64,
    pub anchor_gap: f64,
    /// SHIPP-FIX 4 (2026-11-26): the per-frame SAFETY REFLEX (reflex.rs; cfg.on false = as before). Host: set_reflex.
    pub reflex: crate::reflex::ReflexCfg,
    reflex_on: Option<crate::reflex::Active>,
    /// the last use that ended: (end t, kind, s) -- the next plans' labels carry it ("exec" "reflex")
    reflex_last: Option<(f64, &'static str, f64)>,
    /// take-over / let-go events since the host last drained them (reflex_events)
    pub reflex_events: Vec<serde_json::Value>,
    /// 2026-11-26 CALL-P: Some(kind) while the TEAM flies this pilot's ship (trim | catch | push; the host sets it each
    /// frame via set_job). The pilot stands aside as for the cockpit, its plans dropped (SHIPP-FIX drop_plans) at the
    /// first frame; the safety reflex stays armed on a TRIM job only (a catch / push works near the hole or the wall by
    /// design, where the reflex would fight it). None = as before.
    pub on_job: Option<String>,
    /// (kind, start t) of the job under way
    job_open: Option<(String, f64)>,
    /// the last job that ended: (end t, kind, s) -- the next plans' labels carry it ("exec" "job")
    job_last: Option<(f64, String, f64)>,
    /// jobs taken, s on jobs, ship P lost while on a job
    pub job_n: u64,
    pub job_s: f64,
    pub job_lost: u64,
    /// INTENT ROUTE (2026-11-28): how far the last adopted plan really flew from the human's path (su, mean over the
    /// window; from the label's "intent" row). NAN = no plan with a route yet -- the honest quality number for the log.
    pub last_intent_off: f64,
    /// INTENT: the adopted plan's near-window mean distance from his path (su) -- the number that says "does the ship do
    /// what the sticks say NOW" (the whole-window mean is last_intent_off)
    pub last_intent_near: f64,
    /// INTENT: who won the last plan -- "keep" (the running plan went on) or the candidate family ("route", "tgt",
    /// "route_tgt", "beam", "coast", "settle", "home", "vantage", "follow", "climb", ...)
    pub last_from: String,
    /// INTENT ROUTE (2026-11-28): the host's request (pad + recognised move + dial weights); None = today's pilot
    pub intent: Option<IntentReq>,
    /// INTENT: the route last handed to a plan request (the HUD / log read it)
    pub intent_route: Option<plan::Route>,
    /// INTENT: plan and fly although the host's camera is the manual cockpit -- there the host sends the pilot's pad to
    /// the core instead of the human's, while the camera, the HUD, the crosshair and every button stay the human's
    pub force_fly: bool,
}

/// INTENT: n points evenly off a per-step lane (positions or nose directions)
fn sample(v: &[V3], n: usize) -> Vec<V3> {
    let m = v.len();
    if m == 0 || n == 0 { return vec![]; }
    (0..n).map(|j| v[((j as f64 / (n.max(2) - 1) as f64) * (m - 1) as f64).round() as usize]).collect()
}

/// body `name`'s fatigue at abs time t from the realized pass memory
fn mem_fatigue(passes: &[(f64, String, f64)], name: &str, t: f64) -> f64 {
    passes.iter().filter(|p| p.1 == name && p.0 < t - 0.05).map(|p| p.2.min(1.0) * (-(t - p.0) / ev_mod::FATIGUE_COOL_S).exp()).sum()
}

/// one recorded frame of the REAL flight (what the world did, not what the plan said); dv = cumulative thrust delta-v
struct Frame { t: f64, x: V3, fw: V3, dv: f64, bodies: Vec<(String, V3, f64, f64, bool)> }

/// the realized show, scored with the same events + reward as the planner (headless evidence, stage-2 outcome)
#[derive(Default, Debug, Clone)]
pub struct Stats {
    pub flown_s: f64,
    pub manual_s: f64,
    pub hits: usize,
    pub hits_landed: usize,
    pub landed: f64,
    pub wrecks: usize,
    pub kinds: std::collections::BTreeMap<String, usize>,
    /// (hit time, event kind, body, other body, event weight, distance / angle) of every landed hit
    pub log: Vec<(f64, String, String, String, f64, f64)>,
    /// closest surface distance per evaluated span
    pub near: Vec<f64>,
    /// the ship's mean distance from the star per evaluated span (the STAGE fix's evidence)
    pub r_star: Vec<f64>,
    /// every realized event (abs time, kind, weight, body, cumulative thrust delta-v there): a control song's hits can
    /// be scored against the same flight; the combo reachability is read from it
    pub events: Vec<(f64, &'static str, f64, String, f64)>,
    /// COMBO (realized): star CLOSE passes, those on a hit, combos the adopted plans flew into (distinct star passes;
    /// their halves on a hit), combos FLOWN (star time, gap s, link delta-v, q, bonus, halves on a hit), the open one
    pub sun_passes: usize,
    pub sun_landed: usize,
    pub combos_planned: usize,
    pub combos_planned_q: Vec<f64>,
    pub combos_planned_beats: Vec<u32>,
    pub combos: Vec<(f64, f64, f64, f64, f64, u32)>,
    pub combo_bonus: f64,
    real_open: Option<Open>,
    /// FATIGUE (realized): passes per body, the cost those passes booked, the highest fatigue met,
    /// log (t, body, close_w, F before it, worth m)
    pub fat_passes: std::collections::BTreeMap<String, usize>,
    pub fat_cost: f64,
    pub fat_max: f64,
    pub fat_log: Vec<(f64, String, f64, f64, f64)>,
    /// TWO JOBS (realized, s of flight): look time measured, the look factor's integral; rank 1 (team at work) / rank 2
    /// (swap window, alignment) available, in the cockpit cone (team: any member; two-body targets: both), framed
    /// (q >= 0.25); the nose on the sun (the sun in the cockpit cone), all and outside big burns (thrust >= 0.75 su/su^2
    /// or boost)
    pub look: LookStats,
    /// SHIPP-FIX 4: the safety reflex's uses
    pub reflex: crate::reflex::ReflexStats,
}

#[derive(Default, Debug, Clone)]
pub struct LookStats {
    pub s: f64,
    pub l_sum: f64,
    pub r1_s: f64,
    pub r1_cone_s: f64,
    pub r1_frame_s: f64,
    pub r2_s: f64,
    pub r2_cone_s: f64,
    pub r2_frame_s: f64,
    pub sun_cone_s: f64,
    /// the nose AIMED at the sun (within 10 deg + its radius), all / outside big burns
    pub sun_aim_s: f64,
    pub sun_aim_noburn_s: f64,
    /// the SUN is what the nose looks at: the body nearest the view centre, within 10 deg + its radius (a moon in front
    /// of the sun = the moon), all / outside big burns
    pub sun_front_s: f64,
    pub sun_front_noburn_s: f64,
    pub noburn_s: f64,
    pub sun_cone_noburn_s: f64,
    /// s with the best-framed target of each identity (what the nose spent its time on)
    pub best: std::collections::BTreeMap<String, f64>,
    pub watch_max: f64,
    /// the ship's speed relative to the star per flying frame (su / su: the parking check)
    pub speed: Vec<f64>,
}

impl LookStats {
    pub fn json(&self) -> serde_json::Value {
        let r = |x: f64| (x * 1e4).round() / 1e4;
        let sh = |x: f64, of: f64| if of > 0.0 { r(x / of) } else { f64::NAN };
        serde_json::json!({"s": r(self.s), "factor_mean": sh(self.l_sum, self.s),
            "r1_avail": sh(self.r1_s, self.s), "r1_cone": sh(self.r1_cone_s, self.s), "r1_frame": sh(self.r1_frame_s, self.s),
            "r1_cone_when_avail": sh(self.r1_cone_s, self.r1_s),
            "r2_avail": sh(self.r2_s, self.s), "r2_cone": sh(self.r2_cone_s, self.s), "r2_frame": sh(self.r2_frame_s, self.s),
            "r2_cone_when_avail": sh(self.r2_cone_s, self.r2_s),
            "sun_cone": sh(self.sun_cone_s, self.s), "sun_cone_noburn": sh(self.sun_cone_noburn_s, self.noburn_s),
            "sun_aim": sh(self.sun_aim_s, self.s), "sun_aim_noburn": sh(self.sun_aim_noburn_s, self.noburn_s),
            "sun_front": sh(self.sun_front_s, self.s), "sun_front_noburn": sh(self.sun_front_noburn_s, self.noburn_s),
            "noburn_share": sh(self.noburn_s, self.s), "watch_max": r(self.watch_max),
            "speed_median": r({ let mut v = self.speed.clone(); v.sort_by(|a, b| a.partial_cmp(b).unwrap()); if v.is_empty() { f64::NAN } else { v[v.len() / 2] } }),
            "best": self.best.iter().map(|(k, v)| (k.clone(), serde_json::json!(sh(*v, self.s)))).collect::<serde_json::Map<_, _>>()})
    }
}

/// is a target in the cockpit cone from x along fw (team: any member, two-body: every member; ring: the ray in band)
fn in_cone(tg: &crate::look::Tgt, tr: &crate::predict::Track, x: V3, fw: V3) -> bool {
    if tg.ring { return crate::look::frame(tg, tr, 0, x, fw).1 > 0.5; }
    let one = |m: &crate::look::Member| {
        let p = match &m.pos { crate::look::Pos::Body(k) => tr.p(0, *k), crate::look::Pos::Own(v) => v[0] };
        let to = sub(p, x);
        let rho = (m.r / norm(to).max(m.r)).min(1.0).asin();
        angle(fw, to) <= ev_mod::CONE + rho
    };
    if tg.all { tg.mem.iter().all(one) } else { tg.mem.iter().any(one) }
}

impl Stats {
    pub fn json(&self) -> serde_json::Value {
        let r = |x: f64| (x * 1e4).round() / 1e4;
        let near_min = self.near.iter().cloned().fold(f64::INFINITY, f64::min);
        let mut v = self.near.clone();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let near_med = if v.is_empty() { f64::NAN } else { v[v.len() / 2] };
        let mut rs = self.r_star.clone();
        rs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let r_med = if rs.is_empty() { f64::NAN } else { rs[rs.len() / 2] };
        let r_max = rs.last().copied().unwrap_or(f64::NAN);
        let r_last = self.r_star.last().copied().unwrap_or(f64::NAN);
        serde_json::json!({"flown_s": r(self.flown_s), "manual_s": r(self.manual_s), "hits": self.hits, "hits_landed": self.hits_landed,
            "landed": r(self.landed), "lost": self.wrecks, "kinds": self.kinds,
            "near_min": r(near_min), "near_median": r(near_med),
            "r_median": r(r_med), "r_max": r(r_max), "r_last": r(r_last),
            "events": self.events.iter().map(|(t, k, w, b, dv)| serde_json::json!([r(*t), k, r(*w), b, r(*dv)])).collect::<Vec<_>>(),
            "combo": {"sun_passes": self.sun_passes, "sun_landed": self.sun_landed, "planned": self.combos_planned,
                      "planned_q_mean": r(mean(&self.combos_planned_q)),
                      "planned_on_beat": self.combos_planned_beats.iter().filter(|b| **b > 0).count(),
                      "flown": self.combos.len(), "bonus": r(self.combo_bonus),
                      "flown_on_beat": self.combos.iter().filter(|c| c.5 > 0).count(),
                      "beat_bonus_share": r(if self.combo_bonus > 0.0 { self.combos.iter().map(|c| c.4 * (1.0 - ev_mod::COMBO_BEAT_BONUS.powi(-(c.5 as i32)))).sum::<f64>() / self.combo_bonus } else { 0.0 }),
                      "gap_mean": r(mean(&self.combos.iter().map(|c| c.1).collect::<Vec<_>>())),
                      "link_dv": self.combos.iter().map(|c| r(c.2)).collect::<Vec<_>>(),
                      "flown_log": self.combos.iter().map(|c| serde_json::json!([r(c.0), r(c.1), r(c.2), r(c.3), r(c.4), c.5])).collect::<Vec<_>>()},
            "look": self.look.json(),
            "reflex": self.reflex.json(),
            "fatigue": {"passes": self.fat_passes, "cost": r(self.fat_cost), "f_max": r(self.fat_max),
                        "log": self.fat_log.iter().map(|(t, b, w, f, m)| serde_json::json!([r(*t), b, r(*w), r(*f), r(*m)])).collect::<Vec<_>>()},
            "landed_log": self.log.iter().map(|(t, k, a, b, w, d)| serde_json::json!([r(*t), k, a, b, r(*w), r(*d)])).collect::<Vec<_>>()})
    }
}

fn mean(v: &[f64]) -> f64 { if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 } }

fn civil(days: i64) -> (i64, i64, i64) {
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (yoe + era * 400 + if m <= 2 { 1 } else { 0 }, m, d)
}

fn write_label(dir: &str, v: &serde_json::Value) { write_label_named(dir, "", v) }

/// write_label with a file-name prefix (the team pilot: "team_YYYYMMDD.jsonl")
pub fn write_label_named(dir: &str, prefix: &str, v: &serde_json::Value) {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    let (y, m, d) = civil(secs.div_euclid(86400));
    let _ = std::fs::create_dir_all(dir);
    let p = format!("{dir}/{prefix}{y:04}{m:02}{d:02}.jsonl");
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(p) {
        let mut v = v.clone();
        v["wall"] = serde_json::json!(secs);
        let _ = writeln!(f, "{}", v);
    }
}

impl Autopilot {
    pub fn new(cfg: Cfg, live: Option<LiveAccents>) -> Autopilot {
        let music = Music::new(cfg.rhythm.clone(), live, cfg.log.clone(), !cfg.threaded, cfg.replay_dir.clone());
        let worker = if cfg.threaded {
            let (tx, rx_req) = mpsc::channel::<Req>();
            let (tx_rep, rx) = mpsc::channel::<Rep>();
            let dir = cfg.labels_dir.clone();
            std::thread::Builder::new().name("ringbox-pilot".into()).spawn(move || {
                while let Ok(mut req) = rx_req.recv() {
                    while let Ok(newer) = rx_req.try_recv() { req = newer; }   // only the newest snapshot matters
                    let rep = plan::plan(&req);
                    if let Some(d) = &dir { if !rep.label.is_null() { write_label(d, &rep.label); } }
                    if tx_rep.send(rep).is_err() { break; }
                }
            }).ok();
            Some(Worker { tx, rx })
        } else { None };
        Autopilot {
            cfg, music, lights: Lights::default(), plan: None, next_plan: None, seeds: vec![], worker, pending: None, next_id: 1,
            last_req: f64::NEG_INFINITY, was_manual: false, preempted: false, last_summary: String::new(), plans: 0,
            keep_labels: false, inline_latency_s: 0.0, held: None, labels: vec![], rec: vec![], fired: vec![], last_eval: f64::NAN, had_ship: false, last_t: f64::NAN,
            stats: Stats::default(), dv_cum: 0.0, last_thrust: 0.0, near: vec![], pend: vec![], recent_hits: vec![], appts: vec![], up_last: vec![], mem: None,
            counted: vec![], pass_det: Default::default(), passes: vec![], watch: Default::default(), last_dt: 0.0,
            clear_on_wreck: false, anchor: None, anchor_real: 0, anchor_plan: 0, anchor_gap: -1.0,
            reflex: Default::default(), reflex_on: None, reflex_last: None, reflex_events: vec![],
            on_job: None, job_open: None, job_last: None, job_n: 0, job_s: 0.0, job_lost: 0,
            intent: None, intent_route: None, force_fly: false, last_intent_off: f64::NAN, last_intent_near: f64::NAN, last_from: String::new(),
        }
    }

    /// RESCUE (step 2) takes the ship: the plan is gone NOW
    /// ORRERY layer: the drum hits ahead (absolute pilot time, weight) -- the host looks its bake up for these
    pub fn upcoming_hits(&self) -> Vec<(f64, f64)> { self.up_last.clone() }
    /// ORRERY layer: the host's appointments for hits ahead (t = absolute pilot time). Replaces those at the same hits.
    pub fn add_appts(&mut self, v: Vec<crate::orrery::Appt>) {
        // a hit's absolute time wanders by some ms from tick to tick (it comes from the player's song position): a
        // new batch REPLACES whatever was stored for the same hit (within SAME_HIT_S)
        for a in &v { self.appts.retain(|o| (o.t - a.t).abs() > crate::orrery::SAME_HIT_S); }
        self.appts.extend(v);
    }
    pub fn clear_appts(&mut self) { self.appts.clear(); }
    pub fn n_appts(&self) -> usize { self.appts.len() }
    /// SHIPP-FIX 4: the reflex flying now ("out" | "hole"), None = none
    pub fn reflex_now(&self) -> Option<&'static str> { self.reflex_on.map(|a| a.kind.name()) }

    /// SHIPP-FIX 4: one frame of the safety reflex -> Some(pad) while it flies. Take-over drops every plan (and the
    /// request in flight); let-go asks for a new plan from the real ship at once.
    fn reflex_tick(&mut self, snap: &Snap, ship: &Ship, now: f64) -> Option<Pad> {
        use crate::reflex as rf;
        let cfg = self.reflex;
        let (_, v, r, _) = rf::rel(snap, ship)?;
        let sp = norm(v);
        if let Some(mut a) = self.reflex_on {
            a.r_ext = match a.kind { rf::Kind::Out => a.r_ext.max(r), rf::Kind::Hole => a.r_ext.min(r) };
            let s_on = now - a.t0;
            let gave_up = s_on > cfg.max_s;
            if gave_up || rf::done(&cfg, snap, ship, a.kind) {
                self.reflex_on = None;
                let st = &mut self.stats.reflex;
                match a.kind { rf::Kind::Out => st.s_out += s_on, rf::Kind::Hole => st.s_hole += s_on }
                if gave_up { st.gave_up += 1; }
                st.log.push((a.t0, a.kind.name(), s_on, a.r0, a.v0, r, a.r_ext));
                self.reflex_last = Some((now, a.kind.name(), s_on));
                self.last_req = f64::NEG_INFINITY;
                let msg = format!("autopilot: REFLEX {} lets go{} after {:.2} s -- r {:.2} speed {:.2} (extreme r {:.2}); replanning from the real ship",
                                  a.kind.name(), if gave_up { " (gave up)" } else { "" }, s_on, r, sp, a.r_ext);
                (self.cfg.log)(&msg);
                self.reflex_events.push(serde_json::json!({"ev": "off", "kind": a.kind.name(), "t": now, "s": s_on, "r": r, "speed": sp,
                                                           "r_ext": a.r_ext, "gave_up": gave_up}));
                return None;
            }
            self.reflex_on = Some(a);
            return Some(rf::pad(ship, rf::burn_dir(&cfg, snap, ship, a.kind)));
        }
        let k = rf::want(&cfg, snap, ship, self.plan.as_ref(), now)?;
        self.drop_plans();
        self.reflex_on = Some(rf::Active { kind: k, t0: now, r0: r, v0: sp, r_ext: r });
        match k { rf::Kind::Out => self.stats.reflex.uses_out += 1, rf::Kind::Hole => self.stats.reflex.uses_hole += 1 }
        let msg = format!("autopilot: REFLEX {} takes over -- r {:.2} speed {:.2}{}", k.name(), r, sp,
                          if k == rf::Kind::Hole { format!(" coast low point {:.2}", rf::coast_low(snap, ship, cfg.look_su)) } else { String::new() });
        (self.cfg.log)(&msg);
        self.reflex_events.push(serde_json::json!({"ev": "on", "kind": k.name(), "t": now, "r": r, "speed": sp}));
        Some(rf::pad(ship, rf::burn_dir(&cfg, snap, ship, k)))
    }

    /// the plan the executor flies now (readout: tests compare the real ship with it)
    pub fn flying_plan(&self) -> Option<&Plan> { self.plan.as_ref() }
    /// INTENT (2026-11-28): the human's reference path, sampled to n points -> (t0, dt, xs, look) for the HUD / the log
    pub fn intent_samples(&self, n: usize) -> Option<(f64, f64, Vec<V3>, Vec<V3>)> {
        let r = self.intent_route.as_ref()?;
        Some((r.t0, r.dt, sample(&r.xs, n), sample(&r.look, n)))
    }
    /// the route actually being flown (the running plan, else the one waiting for its start), sampled to n points
    pub fn plan_samples(&self, n: usize) -> Option<(f64, f64, Vec<V3>, Vec<V3>)> {
        let p = self.plan.as_ref().or(self.next_plan.as_ref())?;
        Some((p.t0, DT, sample(&p.xs, n), sample(&p.aim, n)))
    }
    pub fn preempt(&mut self) {
        self.preempted = true;
        self.plan = None;
        self.seeds.clear();
    }

    /// SHIPP-FIX 1: forget every plan (the running one, the one waiting for its start, the seeds) and the request in
    /// flight (its reply is then dropped by take()'s id check); the next frame with a ship requests a plan from it
    fn drop_plans(&mut self) -> bool {
        let any = self.plan.is_some() || self.next_plan.is_some() || self.pending.is_some() || self.held.is_some() || !self.seeds.is_empty();
        self.plan = None;
        self.next_plan = None;
        self.seeds.clear();
        self.pending = None;
        self.held = None;
        self.last_req = f64::NEG_INFINITY;
        any
    }

    /// a hot reload's old pilot: stop its live-accents reader (the worker thread ends when this is dropped)
    pub fn close(&self) { self.music.close(); }

    /// INTENT (2026-11-28): the replan period (s); the executor plans again this often (0.1 s while an intent flies)
    pub fn replan(&mut self, s: f64) { self.cfg.replan_s = s.max(0.02); }
    /// INTENT: the search's time budget (0 = the fixed budget) and its threads
    pub fn search(&mut self, time_s: f64, threads: usize) {
        self.cfg.budget = if time_s > 0.0 { Budget::intent(time_s, threads.max(1)) } else { Budget::DESKTOP };
    }

    pub fn resume(&mut self) {
        self.preempted = false;
        self.last_req = f64::NEG_INFINITY;
    }

    pub fn src(&self) -> &'static str { self.music.src }

    /// the host's music gate (desktop: false while the synthetic clock runs = speech / silence), None = unknown
    pub fn set_music_hint(&mut self, h: Option<bool>) { self.music.hint = h; }

    fn take(&mut self, rep: Rep) {
        if Some(rep.id) != self.pending { return; }
        self.pending = None;
        self.plans += 1;
        self.last_summary = rep.summary.clone();
        if self.keep_labels { self.labels.push(rep.label.clone()); }
        if let Some(v) = rep.label.get("intent").and_then(|q| q.get("off")).and_then(|q| q.as_f64()) { self.last_intent_off = v; }
        if let Some(v) = rep.label.get("intent").and_then(|q| q.get("near_off")).and_then(|q| q.as_f64()) { self.last_intent_near = v; }
        self.last_from = rep.label.get("winner").and_then(|w| w.get("from")).and_then(|v| v.as_str()).unwrap_or("keep").to_string();
        if !self.preempted && !self.was_manual {
            if let Some(p) = rep.plan {           // None = KEEP: the running plan goes on
                if p.t0 > self.last_t + 1e-3 { self.next_plan = Some(p); } else { self.next_plan = None; self.plan = Some(p); }
                self.seeds = rep.seeds;
                let now = self.last_t;
                self.counted.retain(|t| now - t < 30.0);
                for c in &rep.combos {
                    if !self.counted.iter().any(|t| (t - c.t_star).abs() < 0.25) {
                        self.counted.push(c.t_star);
                        self.stats.combos_planned += 1;
                        self.stats.combos_planned_q.push(c.q);
                        self.stats.combos_planned_beats.push(c.beats);
                    }
                }
            }
        }
    }

    /// score the recorded real flight over [last_eval, now - 0.2] (frames resampled to the planning grid)
    fn evaluate(&mut self, now: f64) {
        let t0 = self.last_eval;
        let t1 = now - 0.2;
        if !(t1 - t0 >= 1.0) || self.rec.len() < 4 { return; }
        let fr: Vec<&Frame> = self.rec.iter().filter(|f| f.t >= t0 - 0.05 && f.t <= t1 + 0.05).collect();
        self.last_eval = t1;
        if fr.len() < 4 { return; }
        let names: Vec<String> = fr[0].bodies.iter().map(|b| b.0.clone()).collect();
        if fr.iter().any(|f| f.bodies.len() != names.len() || f.bodies.iter().zip(names.iter()).any(|(b, n)| &b.0 != n)) { return; }
        let n = ((fr[fr.len() - 1].t - fr[0].t) / DT).floor() as usize;
        if n < 3 { return; }
        let ta = fr[0].t;
        let nb = names.len();
        let (mut pos, mut xs, mut fws, mut cdv) = (Vec::with_capacity((n + 1) * nb), vec![], vec![], vec![]);
        let mut j = 0;
        for i in 0..=n {
            let t = ta + i as f64 * DT;
            while j + 2 < fr.len() && fr[j + 1].t < t { j += 1; }
            let (a, b) = (fr[j], fr[(j + 1).min(fr.len() - 1)]);
            let u = if b.t > a.t { ((t - a.t) / (b.t - a.t)).clamp(0.0, 1.0) } else { 0.0 };
            let l = |p: V3, q: V3| add(sc(p, 1.0 - u), sc(q, u));
            for k in 0..nb { pos.push(l(a.bodies[k].1, b.bodies[k].1)); }
            xs.push(l(a.x, b.x));
            fws.push(unit(l(a.fw, b.fw)));
            cdv.push(a.dv * (1.0 - u) + b.dv * u);
        }
        let b0 = &fr[0].bodies;
        let tr = crate::predict::Track {
            n, nb, h: 0.0, vel: vec![[0.0; 3]; pos.len()], pos, r: b0.iter().map(|b| b.2).collect(), m: b0.iter().map(|b| b.3).collect(),
            star: b0.iter().position(|b| b.4).unwrap_or(0), names: names.clone(),
        };
        let evs = crate::events::events(&tr, &xs, &fws, n);
        let hits: Vec<(f64, f64)> = self.fired.iter().filter(|h| h.0 >= ta && h.0 < ta + n as f64 * DT).map(|h| (h.0 - ta, h.1)).collect();
        let (landed, pairs) = crate::events::landed(&evs, &hits);
        let mut near = f64::INFINITY;
        for (i, x) in xs.iter().enumerate() { for k in 0..nb { near = near.min(norm(sub(*x, tr.p(i, k))) - tr.r[k]); } }
        let st = &mut self.stats;
        st.near.push(near);
        st.r_star.push(xs.iter().enumerate().map(|(i, x)| norm(sub(*x, tr.p(i, tr.star)))).sum::<f64>() / xs.len() as f64);
        let nm0 = |k: usize| if k == usize::MAX { String::new() } else { names[k].clone() };
        for e in &evs {
            let i = ((e.t / DT).floor() as usize).min(n);
            st.events.push((ta + e.t, e.kind.name(), e.w, nm0(e.a), cdv[i]));
            if e.kind == ev_mod::Kind::Close && e.a == tr.star { st.sun_passes += 1; }
        }
        // the realized COMBO (the open one carried across spans: its time re-based on this span's start)
        let open = st.real_open.take().map(|o| Open { t: o.t - ta, ..o });
        let cb = ev_mod::combo(&tr, &xs, &cdv, &evs, &hits, &pairs, n, open);
        st.sun_landed += pairs.iter().filter(|(_, e)| evs[*e].kind == ev_mod::Kind::Close && evs[*e].a == tr.star).count();
        st.combo_bonus += cb.bonus;
        for l in &cb.links { st.combos.push((ta + l.t_star, l.t_moon - l.t_star, l.dv, l.q, l.bonus, l.beats)); }
        st.real_open = cb.open.map(|o| Open { t: o.t + ta, ..o });
        st.hits += hits.len();
        st.hits_landed += pairs.len();
        st.landed += landed;
        let nm = |k: usize| if k == usize::MAX { String::new() } else { names[k].clone() };
        for (hi, ei) in pairs {
            let e = &evs[ei];
            *st.kinds.entry(e.kind.name().to_string()).or_insert(0) += 1;
            st.log.push((ta + hits[hi].0, e.kind.name().to_string(), nm(e.a), nm(e.b), e.w, e.d));
        }
        self.fired.retain(|h| h.0 >= ta + n as f64 * DT - 1.0);
        self.rec.retain(|f| f.t >= t1 - 0.5);
    }

    pub fn tick(&mut self, snap: &Snap, song: &Option<(String, f64)>, bpm: f64) -> Out {
        // INTENT ROUTE: in the cockpit the camera and the HUD stay the human's, but this pilot flies -- snap.manual is
        // what switches the pilot off, so it is the one thing the mode overrides (see force_fly)
        let forced;
        let snap = if self.force_fly && snap.manual {
            forced = Snap { manual: false, ..snap.clone() };
            &forced
        } else {
            snap
        };
        let o = self.tick_inner(snap, song, bpm);
        self.look_memory(snap, &o);
        // the thrust this pad gives the ship until the next frame (the COMBO's delta-v account)
        self.last_thrust = match (&o.pad, &snap.ship) { (Some(p), Some(s)) => norm(pad_thrust(s, p)), _ => 0.0 };
        o
    }

    /// COMBO memory (realized, frame by frame): a CLOSE pass on the star (local minimum of the surface distance inside
    /// its CLOSE range, seen in the cockpit cone) opens it with its closeness weight (+ whether a hit fell in its
    /// +-20 ms: the beat bonus half); the next moon pass, any other star pass, leaving the moons' region or the sanity
    /// cap close it. The planner gets it with the thrust delta-v spent since, so a replan after the sun pass still
    /// scores the moon swing as the combo's second half.
    fn combo_memory(&mut self, snap: &Snap, fired: &[(f64, f64)], flying: bool) {
        let now = snap.t;
        let Some(s) = snap.ship.as_ref().filter(|_| flying) else {
            self.near.clear(); self.pend.clear(); self.mem = None;
            return;
        };
        self.recent_hits.extend(fired.iter().copied());
        self.recent_hits.retain(|h| now - h.0 < 1.0);
        let si = snap.bodies.iter().position(|b| b.star);
        let bodies: Vec<(V3, f64, bool)> = snap.bodies.iter().map(|b| (b.x, b.r, b.star)).collect();
        if self.near.last().map(|f| f.3.len() != bodies.len()).unwrap_or(false) { self.near.clear(); }
        self.near.push((now, s.x, s.fw, bodies));
        if self.near.len() > 3 { self.near.remove(0); }
        if self.near.len() == 3 {
            let (f0, f1, f2) = (&self.near[0], &self.near[1], &self.near[2]);
            for k in 0..f1.3.len() {
                let d = |f: &(f64, V3, V3, Vec<(V3, f64, bool)>)| norm(sub(f.1, f.3[k].0)) - f.3[k].1;
                let (d0, d1, d2) = (d(f0), d(f1), d(f2));
                let r = f1.3[k].1;
                if !(d1 <= d0 && d1 < d2 && d1 < ev_mod::close_range(r)) { continue; }
                let to = sub(f1.3[k].0, f1.1);
                let rho = (r / norm(to).max(r)).min(1.0).asin();
                // TWO JOBS: a star pass counts seen or not (events.rs star_pass_needs_look), a moon pass in the cone
                if (!f1.3[k].2 || ev_mod::star_pass_needs_look()) && angle(f1.2, to) > ev_mod::CONE + rho { continue; }
                let den = d0 - 2.0 * d1 + d2;
                let fr = if den.abs() < 1e-15 { 0.0 } else { (0.5 * (d0 - d2) / den).clamp(-0.5, 0.5) };
                let t = f1.0 + fr * if fr >= 0.0 { f2.0 - f1.0 } else { f1.0 - f0.0 };
                self.pend.push((t, k, ev_mod::close_w(d1, r), f1.3[k].2));
            }
        }
        let mut ready: Vec<(f64, usize, f64, bool)> = self.pend.iter().copied().filter(|p| now >= p.0 + ev_mod::HIT_WIN).collect();
        self.pend.retain(|p| now < p.0 + ev_mod::HIT_WIN);
        ready.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        for (t, _k, w, star) in ready {
            let pts: f64 = self.recent_hits.iter().filter(|h| (h.0 - t).abs() <= ev_mod::HIT_WIN).map(|h| h.1 * w).sum();
            if star {
                // any star pass opens a combo (trajectory first); on a hit = the beat bonus half; a tired star's pass
                // opens a lesser one (FATIGUE: its worth x max(0, m))
                let f = snap.bodies.get(_k).map(|b| mem_fatigue(&self.passes, &b.name, t)).unwrap_or(0.0);
                let w = w * ev_mod::fatigue_mult(f).max(0.0);
                self.mem = Some((ComboMem { t_abs: t, w, beat: pts > 0.0, dv: 0.0 }, self.dv_cum));
            } else if ev_mod::COMBO_MOONS_ONLY {
                self.mem = None;                         // the moon swing completed it: done (no chains)
            }
        }
        if let (Some((m, _)), Some(si)) = (self.mem, si) {
            let st = snap.bodies[si].x;
            let region = snap.bodies.iter().filter(|b| !b.star).map(|b| norm(sub(b.x, st)) + ev_mod::close_range(b.r)).fold(0.0, f64::max);
            if norm(sub(s.x, st)) > region || now - m.t_abs > ev_mod::COMBO_CAP_S { self.mem = None; }
        }
        if let Some((m, dv0)) = &mut self.mem { m.dv = (self.dv_cum - *dv0).max(0.0); }
    }

    /// FATIGUE memory (realized, frame by frame): every body's pass detector on the real flight (seen or not); a pass
    /// joins the memory every replan gets (Req.passes), FATIGUE_KEEP_S long; the stats book what it cost
    fn fatigue_memory(&mut self, snap: &Snap, flying: bool) {
        let now = snap.t;
        self.passes.retain(|p| now - p.0 < ev_mod::FATIGUE_KEEP_S);
        let Some(s) = snap.ship.as_ref().filter(|_| flying) else { self.pass_det.clear(); return; };
        for b in &snap.bodies {
            let det = self.pass_det.entry(b.name.clone()).or_default();
            if let Some((t, w)) = det.step(now, sub(s.x, b.x), b.r) {
                let f = mem_fatigue(&self.passes, &b.name, t);
                let m = ev_mod::fatigue_mult(f);
                let st = &mut self.stats;
                *st.fat_passes.entry(b.name.clone()).or_insert(0) += 1;
                st.fat_cost += ev_mod::FATIGUE_W * w.min(1.0) * (-m).max(0.0);
                st.fat_max = st.fat_max.max(f);
                st.fat_log.push((t, b.name.clone(), w, f, m));
                self.passes.push((t, b.name.clone(), w));
            }
        }
    }

    /// TWO JOBS (realized, frame by frame while the pilot flies): every look target's framing with the REAL nose ->
    /// the watching-fatigue memory (Req.watch, kept across replans) + the look stats; the nose on the sun
    fn look_memory(&mut self, snap: &Snap, o: &Out) {
        let dt = self.last_dt;
        let flying = !snap.manual && self.on_job.is_none() && !self.preempted && snap.ship.is_some();
        let Some(s) = snap.ship.as_ref().filter(|_| flying) else { return };
        if dt <= 0.0 { return; }
        let tr = crate::predict::predict(snap, 0);
        let wv: Vec<(String, f64)> = self.watch.iter().map(|(k, v)| (k.clone(), *v)).collect();
        // the orrery appointments round now (t = s from now; the plan windows snap them onto hits, here the stored times)
        let ap_now: Vec<crate::orrery::Appt> = if crate::look::orrery_look() > 0.0 {
            self.appts.iter().filter(|a| (a.t - snap.t).abs() < 2.0).map(|a| { let mut b = a.clone(); b.t -= snap.t; b }).collect()
        } else { vec![] };
        let lk = crate::look::build_with(snap, &tr, &wv, &ap_now);
        let (x, fw) = (s.x, s.fw);
        let st = &mut self.stats.look;
        st.s += dt;
        let (mut best, mut bid) = (0.0f64, String::new());
        let (mut r1, mut r1c, mut r1f, mut r2, mut r2c, mut r2f) = (false, false, false, false, false, false);
        let mut seen: std::collections::BTreeMap<String, f64> = Default::default();
        for tg in &lk.tg {
            if !tg.on_at(0) { continue; }
            let (q, c) = crate::look::frame(tg, &tr, 0, x, fw);
            let v = q * crate::look::watched_val(tg.val, tg.w0);
            if v > best { best = v; bid = tg.id.clone(); }
            let e = seen.entry(tg.id.clone()).or_insert(0.0);
            *e = e.max(c);
            let cone = in_cone(tg, &tr, x, fw);
            match tg.rank {
                crate::look::Rank::Team => { r1 = true; r1c |= cone; r1f |= q >= 0.25; }
                crate::look::Rank::Event => { r2 = true; r2c |= cone; r2f |= q >= 0.25; }
                _ => {}
            }
        }
        st.l_sum += dt * (crate::look::LOOK_LO + (crate::look::LOOK_HI - crate::look::LOOK_LO) * (best * crate::look::glare(&tr, 0, x, fw)).min(1.0));
        if r1 { st.r1_s += dt; } if r1c { st.r1_cone_s += dt; } if r1f { st.r1_frame_s += dt; }
        if r2 { st.r2_s += dt; } if r2c { st.r2_cone_s += dt; } if r2f { st.r2_frame_s += dt; }
        if !bid.is_empty() { *st.best.entry(bid).or_insert(0.0) += dt; }
        // the watch memory: every identity seen now steps with its centre term, the others recover
        let ids: Vec<String> = self.watch.keys().cloned().chain(seen.keys().cloned()).collect();
        for id in ids {
            let c = seen.get(&id).copied().unwrap_or(0.0);
            let w = crate::look::watch_step(self.watch.get(&id).copied().unwrap_or(0.0), c, dt);
            st.watch_max = st.watch_max.max(w);
            if w <= 0.0 && c <= 0.0 { self.watch.remove(&id); } else { self.watch.insert(id, w); }
        }
        // the nose on the sun (the sun in the cockpit cone), and outside big burns
        if let Some(sun) = snap.bodies.iter().find(|b| b.star) {
            st.speed.push(norm(sub(s.v, sun.v)));
            let to = sub(sun.x, x);
            let rho = (sun.r / norm(to).max(sun.r)).min(1.0).asin();
            let on_sun = angle(fw, to) <= ev_mod::CONE + rho;
            let aim_sun = angle(fw, to) <= 10f64.to_radians() + rho;
            // the body nearest the view centre (angle minus its angular radius) is the sun
            let off = |b: &crate::snap::Body| { let t = sub(b.x, x); angle(fw, t) - (b.r / norm(t).max(b.r)).min(1.0).asin() };
            let front = aim_sun && snap.bodies.iter().filter(|b| !b.star).all(|b| off(b) > off(sun));
            let big = o.pad.map(|p| norm(pad_thrust(s, &p)) >= 0.75 || s.now < s.boost_until || (p.lb && s.now - s.boost_t > BOOST_COOL)).unwrap_or(false);
            if on_sun { st.sun_cone_s += dt; }
            if aim_sun { st.sun_aim_s += dt; }
            if front { st.sun_front_s += dt; }
            if !big { st.noburn_s += dt; if on_sun { st.sun_cone_noburn_s += dt; } if aim_sun { st.sun_aim_noburn_s += dt; } if front { st.sun_front_noburn_s += dt; } }
        }
    }

    fn tick_inner(&mut self, snap: &Snap, song: &Option<(String, f64)>, bpm: f64) -> Out {
        let now = snap.t;
        let (up, fired) = self.music.tick(song, bpm, now, H_S);
        self.up_last = up.clone();
        self.appts.retain(|a| a.t > now - 0.5);
        // the realized show (only while the pilot flies: the manual cockpit and wrecks cut the record)
        let flying = !snap.manual && self.on_job.is_none() && !self.preempted && snap.ship.is_some();
        self.last_dt = if self.last_t.is_nan() { 0.0 } else { (now - self.last_t).clamp(0.0, 0.25) };
        if !self.last_t.is_nan() {
            let dt = (now - self.last_t).clamp(0.0, 0.25);
            if flying { self.dv_cum += self.last_thrust * dt * snap.su_per_s; }
            if flying { self.stats.flown_s += dt; } else if snap.manual { self.stats.manual_s += dt; } else if self.on_job.is_some() { self.job_s += dt; }
        }
        self.last_t = now;
        if self.had_ship && snap.ship.is_none() && !snap.manual {
            if self.on_job.is_some() { self.job_lost += 1; } else { self.stats.wrecks += 1; }
        }
        let had_ship = self.had_ship;
        self.had_ship = snap.ship.is_some();
        if flying {
            let s = snap.ship.as_ref().unwrap();
            if self.last_eval.is_nan() { self.last_eval = now; }
            self.fired.extend(fired.iter().copied());
            self.rec.push(Frame { t: now, x: s.x, fw: s.fw, dv: self.dv_cum, bodies: snap.bodies.iter().map(|b| (b.name.clone(), b.x, b.r, b.m, b.star)).collect() });
            if now - self.last_eval >= 3.0 { self.evaluate(now); }
        } else if !self.rec.is_empty() {
            self.evaluate(now + 0.2);
            self.rec.clear();
            self.last_eval = f64::NAN;
            self.stats.real_open = None;
        }
        self.fatigue_memory(snap, flying);
        self.combo_memory(snap, &fired, flying);
        let lights = self.lights.update(now, &fired, snap.ship.as_ref().map(|s| s.x), snap.star_mode);
        if let Some(wk) = &self.worker {
            let mut got = vec![];
            while let Ok(r) = wk.rx.try_recv() { got.push(r); }
            for r in got { self.take(r); }
        }
        if self.held.as_ref().map(|h| now >= h.0).unwrap_or(false) {      // (headless tests: inline_latency_s)
            let (_, r) = self.held.take().unwrap();
            self.take(r);
        }
        // SHIPP-FIX 1: the ship is gone (wrecked, waiting for its rebuild) or has just reappeared -> nothing planned for
        // the old ship survives (before: the rebuilt ship flew the dead ship's plan, 3-7 units off for 8-12 s)
        if snap.ship.is_none() || snap.manual {
            if let Some(a) = self.reflex_on.take() {      // the ship is gone / the user flies: the reflex's use ends here
                let s_on = now - a.t0;
                match a.kind { crate::reflex::Kind::Out => self.stats.reflex.s_out += s_on, crate::reflex::Kind::Hole => self.stats.reflex.s_hole += s_on }
                self.stats.reflex.log.push((a.t0, a.kind.name(), s_on, a.r0, a.v0, f64::NAN, a.r_ext));
                (self.cfg.log)(&format!("autopilot: REFLEX {} ends after {:.2} s -- {}", a.kind.name(), s_on, if snap.manual { "manual cockpit" } else { "the ship is gone" }));
                self.reflex_events.push(serde_json::json!({"ev": "off", "kind": a.kind.name(), "t": now, "s": s_on, "lost": snap.ship.is_none()}));
            }
        }
        if self.clear_on_wreck && !snap.manual && (snap.ship.is_none() || !had_ship) && self.drop_plans() {
            (self.cfg.log)(if snap.ship.is_none() { "autopilot: ship gone -- its plans dropped" } else { "autopilot: ship back -- stale plans dropped, replanning from it" });
        }
        // CALL-P: the team flies the ship (a job); the dance pilot stands aside, its plans dropped at the first frame
        match (&self.on_job, &self.job_open) {
            (Some(k), None) => {
                let k = k.clone();
                self.drop_plans();
                self.job_open = Some((k.clone(), now));
                self.job_n += 1;
                (self.cfg.log)(&format!("autopilot: ship P CALLED by the team ({k}) -- the dance pilot stands aside, its plans dropped"));
            }
            (None, Some((k, t0))) => {
                let (k, s_on) = (k.clone(), now - t0);
                (self.cfg.log)(&format!("autopilot: ship P back from the team's {k} after {s_on:.1} s -- replanning from the real ship"));
                self.job_last = Some((now, k, s_on));
                self.job_open = None;
                self.drop_plans();
            }
            _ => {}
        }
        if let Some(k) = self.on_job.clone() {
            if k != "trim" {
                if let Some(a) = self.reflex_on.take() {    // (a catch / push job: the reflex stands down)
                    (self.cfg.log)(&format!("autopilot: REFLEX {} ends -- ship P is on the team's {k}", a.kind.name()));
                    self.reflex_events.push(serde_json::json!({"ev": "off", "kind": a.kind.name(), "t": now, "s": now - a.t0, "job": k}));
                }
            }
            if !snap.manual {
                if k == "trim" && self.reflex.on {
                    if let Some(ship) = &snap.ship {
                        if let Some(pad) = self.reflex_tick(snap, ship, now) { return Out { pad: Some(pad), lights, plan_age: -1.0 }; }
                    }
                }
                return Out { pad: None, lights, plan_age: -1.0 };
            }
        }
        if snap.manual {
            if !self.was_manual { (self.cfg.log)("autopilot: manual cockpit -- the pilot is off"); }
            self.was_manual = true;
            self.plan = None;
            self.next_plan = None;
            self.seeds.clear();
            return Out { pad: None, lights, plan_age: -1.0 };
        }
        if self.preempted {
            return Out { pad: None, lights, plan_age: -1.0 };
        }
        let back = self.was_manual;
        if back {
            (self.cfg.log)("autopilot: back from the cockpit -- replanning from here");
            self.was_manual = false;
            self.last_req = f64::NEG_INFINITY;
        }
        let Some(ship) = &snap.ship else {
            self.plan = None;
            return Out { pad: Some(Pad::default()), lights, plan_age: -1.0 };   // zero pad: player_step rebuilds the ship
        };
        // SHIPP-FIX 4: the safety reflex looks at the REAL ship every frame and flies it while its condition holds
        if self.reflex.on {
            if let Some(pad) = self.reflex_tick(snap, ship, now) { return Out { pad: Some(pad), lights, plan_age: -1.0 }; }
        }
        // INTENT ROUTE: with a 0.1 s search a reply can land while the previous plan is still waiting for its start --
        // asking again then would replace it and the ship would never take off. While an intent flies, ask only when
        // NOTHING is waiting either (the cadence is the replan_s below); with no intent this is exactly the old test.
        let idle = if self.intent.is_some() { self.plan.is_none() && self.next_plan.is_none() } else { self.plan.is_none() };
        if self.pending.is_none() && (idle || now - self.last_req >= self.cfg.replan_s) {
            // DEEP SEARCH: the plan will arrive budget.time_s from now -- it is planned from where the world and the ship
            // will be then (+ LEAD_MARGIN_S), the plan flying meanwhile carries the ship there
            let lead = if self.cfg.budget.time_s > 0.0 { self.cfg.budget.time_s + LEAD_MARGIN_S } else { 0.0 };
            let flying = self.next_plan.as_ref().or(self.plan.as_ref());
            let (rsnap, gap, real) = if lead > 0.0 { advance_from(snap, self.plan.as_ref(), self.next_plan.as_ref(), now, lead, self.anchor) } else { (snap.clone(), -1.0, false) };
            let mut exec = serde_json::Value::Null;
            if self.anchor.is_some() && (gap >= 0.0 || real) {
                if real { self.anchor_real += 1; } else { self.anchor_plan += 1; }
                self.anchor_gap = gap;
                exec = serde_json::json!({"anchor": if real { "real" } else { "plan" }, "gap": (gap * 1e4).round() / 1e4});
            }
            // SHIPP-FIX 4: a plan made soon after the reflex flew says so (the teacher's rows can be told apart)
            if let Some((t_end, kind, s_on)) = self.reflex_last {
                if now - t_end < 10.0 {
                    if exec.is_null() { exec = serde_json::json!({}); }
                    exec["reflex"] = serde_json::json!({"kind": kind, "ago_s": ((now - t_end) * 1e3).round() / 1e3, "s": (s_on * 1e3).round() / 1e3});
                }
            }
            // CALL-P: a plan made soon after a team job says so (the ship was flown by the team, not danced)
            if let Some((t_end, kind, s_on)) = &self.job_last {
                if now - t_end < 10.0 {
                    if exec.is_null() { exec = serde_json::json!({}); }
                    exec["job"] = serde_json::json!({"kind": kind, "ago_s": ((now - t_end) * 1e3).round() / 1e3, "s": (s_on * 1e3).round() / 1e3});
                }
            }
            let t_req = if lead > 0.0 { rsnap.t } else { now };
            // REPOSITION / PROSPECT (only the pilot that is handed appointments sets them: the store is process-wide)
            if !self.appts.is_empty() { crate::orrery::set_far(crate::orrery::pick_far(&self.appts, t_req + H_S, t_req + 2.0 * H_S)); }
            let hits: Vec<(f64, f64)> = up.iter().map(|(t, w)| (t - t_req, *w)).filter(|(t, _)| *t > 0.0 && *t < H_S).collect();
            let hits_w = hits.clone();
            // INTENT ROUTE: roll the pad forward from where the plan starts -> the human's likely path (+ the station of
            // the move the gate recognised). Off = None, and then nothing below changes (today's planner, bit for bit).
            let route = self.intent.as_ref().map(|q| {
                let mut r = plan::rollout_route(&rsnap, q.pad, q.fade_at);
                r.w_path = q.w_path;
                r.w_tgt = q.w_tgt;
                r.reward_scale = q.reward_scale;
                r.att = q.att;
                r.near = q.near;
                r.sw = q.sw;
                r.nose = q.nose;
                r.wall_k = q.wall_k;
                r.mv = q.mv;
                r.target = q.target.clone();
                if !q.mv.is_empty() {
                    if let Some((st, sv, mv, nm)) = plan::move_station(&rsnap, q.mv, &q.target) {
                        // 2026-11-28 THE CONE: a recognised move only attaches when HIS painted path already heads at
                        // that station -- the gate misfires (measured: "sling at star" in 63 % of a cockpit session and
                        // pulling him round the hole); his own path is the second, independent witness
                        let head = r.xs.last().map(|e| sub(*e, r.xs[0])).unwrap_or([0.0; 3]);
                        let to = rsnap.ship.as_ref().map(|sh| sub(st, sh.x)).unwrap_or(head);
                        if norm(head) > 1e-6 && norm(to) > 1e-6 && crate::model::angle(unit(head), unit(to)) <= q.cone {
                            r.station = Some(st);
                            r.station_v = Some(sv);
                            r.mv = mv;
                            r.target = nm;
                        } else {
                            r.station = None;                             // the move did not match where he is going
                            r.mv = "";
                            r.target = String::new();
                        }
                    } else {
                        r.station = None;                                     // e.g. no such moon: his path alone
                    }
                }
                r
            });
            self.intent_route = route.clone();
            let req = Req { id: self.next_id, snap: rsnap, hits, src: self.music.src, seeds: self.seeds.clone(), budget: self.cfg.budget,
                            keep: flying.cloned(), combo: self.mem.map(|m| m.0), passes: self.passes.clone(),
                            appts: crate::orrery::snap_to_hits(&self.appts, t_req, &hits_w),
                            watch: self.watch.iter().map(|(k, v)| (k.clone(), *v)).collect(), exec, route };
            self.pending = Some(self.next_id);
            self.next_id += 1;
            self.last_req = now;
            match &self.worker {
                Some(wk) => { let _ = wk.tx.send(req); }
                None => {
                    let rep = plan::plan(&req);
                    if let Some(d) = &self.cfg.labels_dir { if !rep.label.is_null() { write_label(d, &rep.label); } }
                    if self.inline_latency_s > 0.0 { self.held = Some((now + self.inline_latency_s, rep)); } else { self.take(rep); }
                }
            }
        }
        if self.next_plan.as_ref().map(|p| now >= p.t0).unwrap_or(false) { self.plan = self.next_plan.take(); }
        let Some(p) = &self.plan else { return Out { pad: Some(Pad::default()), lights, plan_age: -1.0 } };
        let f = (now - p.t0) / DT;
        if f < 0.0 || f >= (p.af.len() - 1) as f64 {
            self.plan = None;
            return Out { pad: Some(Pad::default()), lights, plan_age: -1.0 };
        }
        let i = f.floor() as usize;
        let u = f - i as f64;
        let lerp = |a: V3, b: V3| add(sc(a, 1.0 - u), sc(b, u));
        let xr = lerp(p.xs[i], p.xs[i + 1]);
        let vr = lerp(p.vs[i], p.vs[i + 1]);
        let af = p.af[i];
        let aim = Aim::Dir(unit(lerp(p.aim[i], p.aim[(i + 1).min(p.aim.len() - 1)])));
        let (wf, alf) = if plan::nose_ff_on() { aim_rates(&p.aim, i) } else { ([0.0; 3], [0.0; 3]) };
        let pad = track_ff_n(ship, xr, vr, af, aim, wf, alf, DT, p.nose.clamp(1.0, 3.0));
        if nose_dbg() {
            if let Some(st) = snap.bodies.iter().find(|b| b.star) {
                let to = sub(st.x, ship.x);
                let a = unit(lerp(p.aim[i], p.aim[(i + 1).min(p.aim.len() - 1)]));
                eprintln!("NOSEDBG t {:.3} d {:.3} aim-sun {:.1} fw-sun {:.1} fw-aim {:.1} |om| {:.2} rt {:.2} lt {:.2}", now, norm(to) - st.r,
                          angle(a, to).to_degrees(), angle(ship.fw, to).to_degrees(), angle(ship.fw, a).to_degrees(), norm(ship.om), pad.rt, pad.lt);
            }
        }
        Out { pad: Some(pad), lights, plan_age: now - p.t0 }
    }
}
