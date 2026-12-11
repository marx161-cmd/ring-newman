//! TEAM PILOT (2026-11-25, branch ab-team; shader-backdrop ring_newman.mp TODO.md "SHIPS A / B"): ONE planner for
//! ships A and B (ship0 / ship1), which fly SHIP P's body (ringbox-core sim/team.rs: thruster ship on pads).
//! The team's RULES choose the JOB (ringbox-core publishes it per ship: target body, station relative to it, push
//! direction, laser / nuke wanted, aim point, the route's waypoint); this pilot only FLIES it:
//!   shared  -- the predicted world (predict.rs Track, once per window, its own LOOK-AHEAD `TeamCfg.horizon_s`) and the jobs;
//!   per ship -- candidates (arrive at the station by t, then hold it; via the route's waypoint first; coast), each flown
//!              by the EXACT scorer = ship P's tracker (model.rs track_ff) on ship P's pad model (pad_step), the same body
//!              the core flies, with two noses (on the target the whole time / swung onto a big burn); then a sep-CMA
//!              polish of the winner's thrust knots. Ship 1 is planned knowing ship 0's planned path (separation cost).
//!   WORK score = time on station + nose inside the firing window + laser on (when wanted) + a nuke delivered (when
//!              wanted, earlier = more) - the costs (wreck, no-go zone, fuel tie, stage, too close to the other ship, the
//!              distance still to go). NO dance score: a ship without a job is not this pilot's (the host gives it to a
//!              dance pilot = ringbox_pilot::Autopilot on that ship's snapshot, snap::from_rb_for).
use crate::model::*;
use crate::plan::{self, Ctx, Wp};
use crate::predict::{ballistic, predict, Basis, Track};
use crate::snap::Snap;
use ringbox_core::consts as C;
use ringbox_core::{Rb, V};
use std::time::Instant;

/// the job a ship holds, as ringbox-core publishes it (w["ships"][sn]["job"])
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Job {
    pub kind: String,
    pub target: String,
    /// station - target position, station velocity - target velocity (world frame)
    pub rel: V3,
    pub vrel: V3,
    pub dir: Option<V3>,
    /// the route's waypoint round the star's keep-out (world point at the snapshot), None = straight there
    pub via: Option<V3>,
    pub laser: bool,
    pub nuke: bool,
    /// aim point - target position (None = the target's centre)
    pub aim_rel: Option<V3>,
    /// THE LOCK (2026-12-06, owner: once in range a ship works IN RELATION TO ITS MOON -- "further away", "swing around
    /// to the other side"): the side of the moon the ship should stand on, as the unit vector from the SHIP's place to
    /// the moon (= the push its beam gives), and the stand-off distance. Some = a lock job: the scorer pays for being
    /// in the FIRING CONE (not on one point) and the candidates include arcs round the moon.
    pub side: Option<V3>,
    pub dst: f64,
    /// the same side in THE MOON'S OWN FRAME (outward from the star, along the track, out of the orbit plane): the
    /// planner turns it with the moon's travel over its window (2026-12-07: a side fixed in space was 30-60 deg stale
    /// by the time a ship arrived)
    pub side_mf: Option<V3>,
    /// the plane normal side_mf was written in, when the core used its GOAL orbit's (2026-12-07: a moon being turned
    /// through standstill flips its own r x v -- decoding with that would put the station on the far side); None =
    /// the moon's own r x v, as before
    pub frame_n: Option<V3>,
}

#[derive(Clone, Debug, Default)]
pub struct TeamShipIn {
    pub name: String,
    pub ship: Option<Ship>,
    pub job: Option<Job>,
}

#[derive(Clone, Debug, Default)]
pub struct TeamSnap {
    /// the world (bodies = star + moons, the clock); its `ship` is unused
    pub snap: Snap,
    pub ships: Vec<TeamShipIn>,
    /// 2026-11-25 PAD PINCER (core TEAM_PINCER with the pads on): a trim pair is flown as ONE mirrored flight
    pub pincer: bool,
    /// 2026-11-26 CALL-P (core TEAM_CALL_P): the team's active call for ship P ("kind on target: why"), None = none.
    /// With the switch on, `ships` has a THIRD entry = ship P (a job only while it is called)
    pub call: Option<String>,
}

/// a team ship's flight state (core: w["ships"][sn]["att"]; before its first pad step the core's own default)
pub fn ship_state(rb: &mut Rb, w: &V, sn: &str) -> Option<Ship> {
    if !w.gk("ids").contains_str(sn) { return None; }
    if sn == C::PLAYER {                                  // (call-p: ship P's attitude is the core's _PLAYER)
        let p = rb._pp(w, &V::s(sn));
        let pl = rb._PLAYER.clone();
        return Some(Ship { x: p.xyz(), v: p.vxyz(), fw: pl.gk("fw").v3(), rt: pl.gk("rt").v3(), up: pl.gk("up").v3(), om: pl.gk("om").v3(),
                           boost_t: pl.gk("boost_t").f(), boost_until: pl.gk("boost_until").f(), now: rb.s.get_or("itime", 0.0).f() });
    }
    let p = rb._pp(w, &V::s(sn));
    let (x, v) = (p.xyz(), p.vxyz());
    let att = w.gk("ships").og(sn).og("att");
    let now = rb.s.get_or("itime", 0.0).f();
    if att.is_some() {
        return Some(Ship { x, v, fw: att.gk("fw").v3(), rt: att.gk("rt").v3(), up: att.gk("up").v3(), om: att.gk("om").v3(),
                           boost_t: att.gk("boost_t").f(), boost_until: att.gk("boost_until").f(), now });
    }
    let st = rb.part(w, 0).pt();
    let mut fw = unit(sub(v, st.vxyz()));
    if norm(fw) < 0.5 { fw = [1.0, 0.0, 0.0]; }
    let mut up = unit(sub([0.0, 0.0, 1.0], sc(fw, fw[2])));
    if norm(up) < 0.5 { up = unit(cross(fw, [1.0, 0.0, 0.0])); }
    Some(Ship { x, v, fw, rt: cross(fw, up), up, om: [0.0; 3], boost_t: -1e9, boost_until: -1e9, now })
}

fn v3o(v: &V) -> Option<V3> { if v.is_some() { Some(v.v3()) } else { None } }

/// the published job of team ship sn (None = no job: the dance pilot's)
pub fn job_of(w: &V, sn: &str) -> Option<Job> {
    let j = w.gk("ships").og(sn).og("job");
    if !j.is_dict() { return None; }
    Some(Job { kind: j.gk("kind").pystr(), target: j.gk("target").pystr(), rel: j.gk("rel").v3(), vrel: j.gk("vrel").v3(),
               dir: v3o(&j.g("dir")), via: v3o(&j.g("via")), laser: j.g("laser").truthy(), nuke: j.g("nuke").truthy(),
               aim_rel: v3o(&j.g("aim_rel")), side: v3o(&j.g("side")).map(unit).filter(|d| norm(*d) > 0.5),
               dst: { let d = j.g("dst"); if d.is_some() { d.f() } else { 0.0 } }, side_mf: v3o(&j.g("side_mf")),
               frame_n: v3o(&j.g("frame_n")).map(unit).filter(|d| norm(*d) > 0.5) })
}

/// the team's snapshot from the Rust world (ships in C::SHIPS order)
pub fn from_rb_team(rb: &mut Rb, t: f64) -> TeamSnap {
    let snap = crate::snap::from_rb(rb, t);
    let w = rb.s.g("w");
    let mut ships = vec![];
    for sn in C::SHIPS {
        let (ship, job) = if w.truthy() && w.g("sim").is_some() { (ship_state(rb, &w, sn), job_of(&w, sn)) } else { (None, None) };
        ships.push(TeamShipIn { name: sn.to_string(), ship, job });
    }
    let pincer = rb.pincer_on();
    // 2026-11-26 CALL-P: ship P is the third team ship (flown by this pilot only while the team has called it)
    let mut call = None;
    if rb.call_on() {
        let has = w.truthy() && w.g("sim").is_some();
        let (ship, job) = if has { (ship_state(rb, &w, C::PLAYER), job_of(&w, C::PLAYER)) } else { (None, None) };
        ships.push(TeamShipIn { name: C::PLAYER.to_string(), ship, job });
        let c = if has { w.g("call_p") } else { V::None };
        if c.is_dict() { call = Some(format!("{} on {}: {}", c.gk("kind").pystr(), c.gk("target").pystr(), c.gk("why").pystr())); }
    }
    TeamSnap { snap, ships, pincer, call }
}

// ---------------------------------------------------------------------------------------------- the mirrored pair
/// 2026-11-25 PAD PINCER (operator: "once the ships are at the moon and opposite side of the moon, they just need to
/// exactly mirror whatever thruster the other one fires"): both ships TRIM the same body, both within its station
/// distance + MIRROR_D of its centre and opposite each other within MIRROR_OPP_DEG -> ONE ship (the LEADER) is planned,
/// the other's plan is the leader's POINT MIRROR through the target's predicted centre (position, velocity, the thrust
/// that keeps it on the mirror point = 2 x the target's acceleration - the leader's total - the follower's gravity; the
/// nose on the centre). The follower's tracker (track_ff: feed-forward + the position / velocity feedback) pulls it
/// back onto the exact mirror point when the asymmetric world (the hole's pull is stronger on the near side) drifts it.
pub const MIRROR_D: f64 = 0.35;
pub const MIRROR_OPP_DEG: f64 = 35.0;
/// ... both at least this far outside the target's surface, and the follower within MIRROR_SNAP of the leader's
/// mirror point (a mirrored plan that would hit a body or enter the no-go zone is not used: the follower plans itself)
pub const MIRROR_SURF: f64 = 0.06;
pub const MIRROR_SNAP: f64 = 0.25;
/// the leader = the ship NEARER THE HOLE (the harder position: the stronger pull, the no-go zone; its exact plan pays
/// for those, the follower outside only tracks); switched only when the other is nearer by more than this
pub const MIRROR_LEAD_HYST: f64 = 0.05;

/// RINGBOX_TEAM_MIRROR=0 (tests): the pincer without the mirrored flight (each ship planned on its own)
fn mirror_off() -> bool {
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| std::env::var("RINGBOX_TEAM_MIRROR").map(|v| v == "0").unwrap_or(false))
}

/// -> Some((leader, follower)) when the two ships form a mirrored trim pair now
fn mirror_pair(ts: &TeamSnap, cur_lead: Option<usize>) -> Option<(usize, usize)> {
    if !ts.pincer || ts.ships.len() < 2 || mirror_off() { return None; }
    if ts.ships[2..].iter().any(|s| s.job.is_some()) { return None; }      // (call-p: ship P on the job = the trio's)
    let (a, b) = (&ts.ships[0], &ts.ships[1]);
    let (Some(sa), Some(sb), Some(ja), Some(jb)) = (&a.ship, &b.ship, &a.job, &b.job) else { return None };
    if ja.kind != "trim" || jb.kind != "trim" || ja.target != jb.target { return None; }
    let t = ts.snap.bodies.iter().find(|x| x.name == ja.target)?;
    let st = ts.snap.bodies.iter().find(|x| x.star)?;
    let (pa, pb) = (sub(sa.x, t.x), sub(sb.x, t.x));
    let (da, db) = (norm(pa), norm(pb));
    if da > norm(ja.rel) + MIRROR_D || db > norm(jb.rel) + MIRROR_D { return None; }
    let opp = 180.0 - (dot(pa, pb) / (da * db).max(1e-12)).clamp(-1.0, 1.0).acos().to_degrees();
    if opp > MIRROR_OPP_DEG { return None; }
    if da < t.r + MIRROR_SURF || db < t.r + MIRROR_SURF { return None; }
    let (ra, rb) = (norm(sub(sa.x, st.x)), norm(sub(sb.x, st.x)));
    let lead = match cur_lead {
        Some(0) if ra <= rb + MIRROR_LEAD_HYST => 0,
        Some(1) if rb <= ra + MIRROR_LEAD_HYST => 1,
        _ => if ra <= rb { 0 } else { 1 },
    };
    // the follower must already be near its mirror point: the feedback alone would cut a chord to a far one
    let (xl, xf) = if lead == 0 { (sa.x, sb.x) } else { (sb.x, sa.x) };
    if norm(sub(xf, sub(sc(t.x, 2.0), xl))) > MIRROR_SNAP { return None; }
    Some((lead, 1 - lead))
}

// ---------------------------------------------------------------------------------------------- the rotated trio
/// 2026-11-26 CALL-P THREE-SHIP TRIM (core sim/call_p.rs pincer3): A, B and ship P trim the same body from stations 120
/// deg apart in its plane. As the pair's mirror, ONE ship (the leader, nearest the hole) is planned and the other two
/// fly its flight ROTATED about the stations' plane normal by the angle between the leader's station and theirs (and
/// SCALED by the ratio of their station distances: ship P stands farther out for the camera)
/// (position, velocity, the thrust that keeps the rotated point: a_c + R (a_leader_total - a_c) - g_follower). Used
/// when all three are within their station distance + MIRROR_D of the centre, outside MIRROR_SURF, and each follower
/// within MIRROR_SNAP of its rotated point; a rotated path into a body / the no-go zone is not used.
pub type M3 = [[f64; 3]; 3];
fn mv(m: &M3, v: V3) -> V3 { [dot(m[0], v), dot(m[1], v), dot(m[2], v)] }
/// rotation about unit axis n by angle a (Rodrigues)
pub fn rot_m(n: V3, a: f64) -> M3 {
    let (c, s) = (a.cos(), a.sin());
    let t = 1.0 - c;
    [[c + n[0] * n[0] * t, n[0] * n[1] * t - n[2] * s, n[0] * n[2] * t + n[1] * s],
     [n[1] * n[0] * t + n[2] * s, c + n[1] * n[1] * t, n[1] * n[2] * t - n[0] * s],
     [n[2] * n[0] * t - n[1] * s, n[2] * n[1] * t + n[0] * s, c + n[2] * n[2] * t]]
}

/// -> Some((leader, [(follower, rotation)])) when the three ships form a trim trio now
fn rot_trio(ts: &TeamSnap, cur_lead: Option<usize>) -> Option<(usize, Vec<(usize, M3)>)> {
    if !ts.pincer || ts.ships.len() != 3 || mirror_off() { return None; }
    let mut sh = vec![];
    for si in ts.ships.iter() {
        let (Some(s), Some(j)) = (&si.ship, &si.job) else { return None };
        if j.kind != "trim" { return None; }
        sh.push((s, j));
    }
    if sh[1].1.target != sh[0].1.target || sh[2].1.target != sh[0].1.target { return None; }
    let t = ts.snap.bodies.iter().find(|x| x.name == sh[0].1.target)?;
    let st = ts.snap.bodies.iter().find(|x| x.star)?;
    for (s, j) in sh.iter() {
        let d = norm(sub(s.x, t.x));
        if d > norm(j.rel) + MIRROR_D || d < t.r + MIRROR_SURF { return None; }
    }
    let n = unit(cross(sh[0].1.rel, sh[1].1.rel));
    if norm(n) < 0.5 { return None; }
    let rs: Vec<f64> = sh.iter().map(|(s, _)| norm(sub(s.x, st.x))).collect();
    let mut lead = (0..3).min_by(|a, b| rs[*a].partial_cmp(&rs[*b]).unwrap_or(std::cmp::Ordering::Equal)).unwrap();
    if let Some(c) = cur_lead { if c < 3 && rs[c] <= rs[lead] + MIRROR_LEAD_HYST { lead = c; } }
    let rl = sh[lead].1.rel;
    let mut out = vec![];
    for f in 0..3 {
        if f == lead { continue; }
        let rf = sh[f].1.rel;
        let a = dot(cross(rl, rf), n).atan2(dot(rl, rf));
        // (ship P stands farther out for the camera: the rotation is scaled by the stations' distance ratio)
        let k = norm(rf) / norm(rl).max(1e-9);
        let m0 = rot_m(n, a);
        let m = [sc(m0[0], k), sc(m0[1], k), sc(m0[2], k)];
        let want = add(t.x, mv(&m, sub(sh[lead].0.x, t.x)));
        if norm(sub(sh[f].0.x, want)) > MIRROR_SNAP { return None; }
        out.push((f, m));
    }
    Some((lead, out))
}

/// a follower's plan = the leader's flight rotated by m about target k's predicted centre
fn rot_plan(tr: &Track, k: usize, lead: &TPlan, m: &M3, job: &Job) -> TPlan {
    let n = lead.af.len();
    let mut xs = Vec::with_capacity(n + 1);
    let mut vs = Vec::with_capacity(n + 1);
    for i in 0..=n.min(lead.xs.len() - 1) {
        let (c, vc) = (tr.p(i, k), tr.v(i, k));
        xs.push(add(c, mv(m, sub(lead.xs[i], c))));
        vs.push(add(vc, mv(m, sub(lead.vs[i], vc))));
    }
    let mut af = Vec::with_capacity(n);
    let mut aim = Vec::with_capacity(n);
    for i in 0..n {
        let ac = sc(sub(tr.v(i + 1, k), tr.v(i, k)), 1.0 / tr.h);
        let (xl, xf) = (lead.xs[i], xs[i]);
        let tot_l = add(lead.af[i], tr.grav(i, xl));
        af.push(sub(add(ac, mv(m, sub(tot_l, ac))), tr.grav(i, xf)));
        let mut d = unit(sub(tr.p(i, k), xf));
        if norm(d) < 0.5 { d = unit(mv(m, lead.aim[i])); }
        aim.push(d);
    }
    TPlan { t0: lead.t0, xs, vs, af, aim, job: job.clone() }
}

/// is a mirrored plan safe (no body hit with the planner's wreck margin, outside the no-go zone at every step)?
fn mirror_safe(tr: &Track, xs: &[V3]) -> bool {
    let ng = plan::no_go();
    for (i, x) in xs.iter().enumerate() {
        for k in 0..tr.nb {
            let d = norm(sub(*x, tr.p(i, k)));
            if d < tr.r[k] + SHIP_R + crate::events::WRECK_MARGIN { return false; }
            if k == tr.star && ng[0] > 0.0 && d < ng[0] { return false; }
        }
    }
    true
}

/// the follower's plan = the leader's flight mirrored through target k's predicted centre
fn mirror_plan(tr: &Track, k: usize, lead: &TPlan, job: &Job) -> TPlan {
    let n = lead.af.len();
    let mut xs = Vec::with_capacity(n + 1);
    let mut vs = Vec::with_capacity(n + 1);
    for i in 0..=n.min(lead.xs.len() - 1) {
        let (c, vc) = (tr.p(i, k), tr.v(i, k));
        xs.push(sub(sc(c, 2.0), lead.xs[i]));
        vs.push(sub(sc(vc, 2.0), lead.vs[i]));
    }
    let mut af = Vec::with_capacity(n);
    let mut aim = Vec::with_capacity(n);
    for i in 0..n {
        let ac = sc(sub(tr.v(i + 1, k), tr.v(i, k)), 1.0 / tr.h);
        let (xl, xf) = (lead.xs[i], xs[i]);
        af.push(sub(sub(sub(sc(ac, 2.0), lead.af[i]), tr.grav(i, xl)), tr.grav(i, xf)));
        let mut d = unit(sub(tr.p(i, k), xf));
        if norm(d) < 0.5 { d = sc(lead.aim[i], -1.0); }
        aim.push(d);
    }
    TPlan { t0: lead.t0, xs, vs, af, aim, job: job.clone() }
}

/// a team ship's pad as the core reads it (inputs["xb_ship0"] / ["xb_ship1"]): ship P's keys + "side", btn rb = laser,
/// btn y = nuke
pub fn pad_v(p: &Pad, nuke: bool) -> V {
    let d = crate::snap::pad_v(p);
    d.set("side", V::F(p.side));
    if nuke { d.gk("btn").set("y", V::I(1)); }
    d
}

// ---------------------------------------------------------------------------------------------- the planner
/// WORK weights (Claude's calls 2026-11-25, untuned): on station, nose on target, laser on, nuke delivered, distance
pub const W_ST: f64 = 1.0;
pub const W_NOSE: f64 = 0.5;
pub const W_LASER: f64 = 1.0;
pub const W_NUKE: f64 = 1.0;
pub const W_APP: f64 = 0.5;
/// on station: Gaussian in the distance from the station (the rules launch a nuke within 2 FIRE_TOL)
pub const ON_D: f64 = 2.0 * C::FIRE_TOL;
/// the firing window (core TEAM_FIRE_WIN) and the soft edge past it the scorer still pays a little for
pub const WIN_DEG: f64 = 10.0;
/// the nukes' window (core TEAM_NUKE_WIN)
pub const NUKE_WIN_DEG: f64 = 3.0;
pub const WIN_SOFT_DEG: f64 = 10.0;
/// the other ship: closer than SEP_D costs SEP_W x the share, closer than SEP_HIT = a wreck
pub const SEP_D: f64 = 0.1;
pub const SEP_W: f64 = 1.0;
pub const SEP_HIT: f64 = 2.0 * C::SHIP_R + 0.01;
/// the distance still to go costs d / (d + APP_D) per step (never saturates: a far ship still gains by closing in)
pub const APP_D: f64 = 3.0;
/// hold waypoints every HOLD_EVERY steps after the arrival
const HOLD_EVERY: usize = 30;
const ARRIVE_S: [f64; 12] = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 13.0, 16.0, 20.0];

#[derive(Clone, Copy, Debug)]
pub struct TeamCfg {
    /// the team pilot's own look-ahead (real s); ship P's planner keeps model.rs H_S = 6
    pub horizon_s: f64,
    pub replan_s: f64,
    pub cma_gens: usize,
    pub cma_lam: usize,
}
impl Default for TeamCfg {
    fn default() -> Self { TeamCfg { horizon_s: H_S, replan_s: 0.5, cma_gens: 6, cma_lam: 10 } }
}

#[derive(Clone, Debug)]
pub struct TPlan { pub t0: f64, pub xs: Vec<V3>, pub vs: Vec<V3>, pub af: Vec<V3>, pub aim: Vec<V3>, pub job: Job }

#[derive(Clone, Debug, Default)]
pub struct WFlight {
    pub xs: Vec<V3>, pub vs: Vec<V3>, pub fws: Vec<V3>, pub af: Vec<V3>, pub aim: Vec<V3>,
    pub score: f64, pub on: f64, pub nose: f64, pub laser: f64, pub nuke_at: Option<f64>, pub wreck: Option<usize>,
    pub nogo: f64, pub sep: f64, pub fuel: f64, pub stage: f64, pub app: f64, pub d_end: f64, pub burn_share: f64,
}

/// the knots per window: 10 for ship P's 6 s, the same knot spacing for longer windows
pub fn knots_for(n: usize) -> usize { 3 + ((7.0 * n as f64 / N as f64).round() as usize).max(7) }

/// (lock: the wanted side per step, world frame, + the stand-off)
struct JobTrack { st: Vec<V3>, vst: Vec<V3>, aim: Vec<V3>, k: usize, lock: Option<(Vec<V3>, f64)> }

/// THE LOCK's firing cone (core GOAL_FIRE_COS = 25 deg) and range (core: 1.6 x the stand-off), with soft edges for the
/// scorer; a ship closer than LOCK_R x the stand-off to its moon may plan arcs round it
pub const LOCK_CONE_IN: f64 = 20.0;
pub const LOCK_CONE_OUT: f64 = 45.0;
pub const LOCK_RANGE_IN: f64 = 1.4;
pub const LOCK_RANGE_OUT: f64 = 1.8;
pub const LOCK_R: f64 = 4.0;
const LOCK_ARC_S: [f64; 6] = [1.0, 1.5, 2.0, 3.0, 4.0, 5.5];

fn job_track(tr: &Track, k: usize, j: &Job) -> JobTrack {
    let ar = j.aim_rel.unwrap_or([0.0; 3]);
    let aim = (0..=tr.n).map(|i| add(tr.p(i, k), ar)).collect();
    // THE LOCK: the station = the moon's wanted side at the stand-off, riding with the moon AND turning with its travel
    // round the star (side_mf in the moon's own frame at each step; the core's own station is slewed for its rule-flown
    // ships -- the pilot plans the swing itself)
    if let (Some(d), true) = (j.side, j.dst > 0.0) {
        let sides: Vec<V3> = (0..=tr.n).map(|i| match j.side_mf {
            Some(c) if k != tr.star => {
                let r = sub(tr.p(i, k), tr.p(i, tr.star));
                let v = sub(tr.v(i, k), tr.v(i, tr.star));
                let rh = unit(r);
                let nh = j.frame_n.unwrap_or_else(|| unit(cross(r, v)));
                let th = unit(cross(nh, rh));
                if norm(rh) < 0.5 || norm(th) < 0.5 { d } else {
                    // (the core's moon_frame: rh, th = unit(n x rh), n3 = rh x th -- the same as before for n = r x v)
                    let n3 = cross(rh, th);
                    unit(add(add(sc(rh, c[0]), sc(th, c[1])), sc(n3, c[2])))
                }
            }
            _ => d,
        }).collect();
        let st: Vec<V3> = (0..=tr.n).map(|i| add(tr.p(i, k), sc(sides[i], -j.dst))).collect();
        let vst: Vec<V3> = (0..=tr.n).map(|i| {
            let (a, b) = (i.saturating_sub(1), (i + 1).min(tr.n));
            sc(sub(st[b], st[a]), 1.0 / ((b - a).max(1) as f64 * tr.h.max(1e-9)))
        }).collect();
        return JobTrack { st, vst, aim, k, lock: Some((sides, j.dst)) };
    }
    let st = (0..=tr.n).map(|i| add(tr.p(i, k), j.rel)).collect();
    let vst = (0..=tr.n).map(|i| add(tr.v(i, k), j.vrel)).collect();
    JobTrack { st, vst, aim, k, lock: None }
}

/// Rodrigues: v turned by ang about the unit axis
fn rot(v: V3, axis: V3, ang: f64) -> V3 {
    let (c, s) = (ang.cos(), ang.sin());
    add(add(sc(v, c), sc(cross(axis, v), s)), sc(axis, dot(axis, v) * (1.0 - c)))
}

/// per step: (big-burn blend 0..1, the burn axis) of a planned thrust schedule (plan.rs's BURN_LO / HI / LEAD_S rule)
fn burn_blend(ar: &[V3]) -> Vec<(f64, V3)> {
    let lead = (plan::BURN_LEAD_S / DT).round() as usize;
    (0..ar.len()).map(|i| {
        let (mut mx, mut ax) = (0.0f64, [0.0; 3]);
        for q in i..(i + lead + 1).min(ar.len()) {
            let m = norm(ar[q]);
            mx = mx.max(m);
            let e = m - plan::BURN_LO;
            if e > 0.0 { let u = sc(ar[q], e / m); ax = if dot(u, ax) >= 0.0 { add(ax, u) } else { sub(ax, u) }; }
        }
        let k = ((mx - plan::BURN_LO) / (plan::BURN_HI - plan::BURN_LO)).clamp(0.0, 1.0);
        (k * k * (3.0 - 2.0 * k), unit(ax))
    }).collect()
}

/// the EXACT work flight: knots c flown by ship P's tracker on ship P's pad model; nose on the aim point (bn = blended
/// onto big burns)
fn fly_work(cx: &Ctx, jt: &JobTrack, j: &Job, c: &[V3], bn: bool, others: &[Vec<V3>]) -> WFlight {
    let tr = cx.tr;
    let n = tr.n;
    let ar: Vec<V3> = (0..=n).map(|i| cx.bs.eval(&cx.bs.b, i, c)).collect();
    let big = if bn { burn_blend(&ar) } else { vec![] };
    let mut refs: Vec<(V3, V3, V3, V3)> = Vec::with_capacity(n + 1);
    let mut nb = 0usize;
    for i in 0..=n {
        let xr = add(cx.xb[i], cx.bs.eval(&cx.bs.gx, i, c));
        let vr = add(cx.vb[i], cx.bs.eval(&cx.bs.gv, i, c));
        let mut nd = unit(sub(jt.aim[i], xr));
        if norm(nd) < 0.5 { nd = refs.last().map(|r| r.3).unwrap_or(cx.ship0.fw); }
        if bn {
            let (k, u) = big[i];
            if k > 0.0 && norm(u) > 0.5 {
                let u = if dot(u, nd) >= 0.0 { u } else { sc(u, -1.0) };
                nd = unit(add(sc(nd, 1.0 - k), sc(u, k)));
                if k > 0.5 { nb += 1; }
            }
        }
        refs.push((xr, vr, ar[i], nd));
    }
    let aims: Vec<V3> = refs.iter().map(|r| r.3).collect();
    let mut s = cx.ship0.clone();
    let mut f = WFlight { xs: vec![s.x], vs: vec![s.v], fws: vec![s.fw], ..Default::default() };
    let (cw, cs) = (WIN_DEG.to_radians(), (WIN_DEG + WIN_SOFT_DEG).to_radians());
    let (mut on, mut nose, mut las, mut app, mut sep, mut thrust) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let ng = plan::no_go();
    let mut rs = Vec::with_capacity(n);
    let st_r = plan::stage_radius(tr);
    let mut stage = 0.0;
    let mut steps = 0usize;
    for i in 0..n {
        let (xr, vr, a_ff, nd) = refs[i];
        let (wf, alf) = if plan::nose_ff_on() { aim_rates(&aims, i) } else { ([0.0; 3], [0.0; 3]) };
        let pad = track_ff(&s, xr, vr, a_ff, Aim::Dir(nd), wf, alf, DT);
        let g = tr.grav(i, s.x);
        let a = pad_step(&mut s, &pad, DT, tr.h, g);
        thrust += norm(a);
        f.af.push(a); f.aim.push(nd); f.xs.push(s.x); f.vs.push(s.v); f.fws.push(s.fw);
        steps += 1;
        let i1 = i + 1;
        let d = norm(sub(s.x, jt.st[i1]));
        let o = match &jt.lock {
            // THE LOCK: in the firing cone behind the wanted push, inside the laser's range (soft edges)
            Some((sides, dst)) => {
                let (side, dst) = (sides[i1], *dst);
                let rel = sub(tr.p(i1, jt.k), s.x);
                let dm = norm(rel).max(1e-9);
                let ca = dot(rel, side) / dm;
                let (c1, c0) = (LOCK_CONE_IN.to_radians().cos(), LOCK_CONE_OUT.to_radians().cos());
                let cone = ((ca - c0) / (c1 - c0)).clamp(0.0, 1.0);
                let range = ((LOCK_RANGE_OUT * dst - dm) / ((LOCK_RANGE_OUT - LOCK_RANGE_IN) * dst)).clamp(0.0, 1.0);
                cone * range
            }
            None => (-(d / ON_D).powi(2)).exp(),
        };
        let ang = angle(s.fw, sub(jt.aim[i1], s.x));
        let win = if ang <= cw { 1.0 } else { ((cs - ang) / (cs - cw)).clamp(0.0, 1.0) };
        on += o;
        nose += o * win;
        if j.laser { las += o * win; }
        if j.nuke && f.nuke_at.is_none() && d < ON_D && ang <= NUKE_WIN_DEG.to_radians() { f.nuke_at = Some(i1 as f64 * DT); }
        app += d / (d + APP_D);
        rs.push(norm(sub(s.x, tr.p(i1, tr.star))));
        stage += (rs[rs.len() - 1] - st_r).max(0.0);
        for ot in others {                       // (call-p: the other team ships, one before)
            let od = norm(sub(s.x, ot[i1.min(ot.len() - 1)]));
            sep += ((SEP_D - od) / SEP_D).clamp(0.0, 1.0);
            if od < SEP_HIT { f.wreck = Some(i1); }
        }
        for k in 0..tr.nb {
            if norm(sub(s.x, tr.p(i1, k))) < tr.r[k] + SHIP_R + crate::events::WRECK_MARGIN { f.wreck = Some(i1); break; }
        }
        if f.wreck.is_some() { break; }
    }
    // a wreck holds its last state for the rest of the window (no credit there)
    let nn = n as f64;
    let (last_d, last_r) = (norm(sub(*f.xs.last().unwrap(), jt.st[steps])), *rs.last().unwrap_or(&10.0));
    let rest = (n - steps) as f64;
    app += rest * last_d / (last_d + APP_D);
    for _ in steps..n { rs.push(last_r); }
    f.on = on / nn; f.nose = nose / nn; f.laser = las / nn; f.app = app / nn; f.d_end = last_d;
    f.sep = SEP_W * sep / nn;
    f.fuel = crate::events::FUEL_TIE * thrust / nn;
    f.stage = plan::STAGE_W * stage / nn;
    f.nogo = if ng[0] > 0.0 && ng[1] > 0.0 { ng[1] * plan::nogo_cost(rs.iter().copied(), ng[0]) } else { 0.0 };
    f.burn_share = nb as f64 / (n + 1) as f64;
    let nuke = match (j.nuke, f.nuke_at) { (true, Some(t)) => W_NUKE * (1.0 - t / (nn * DT)), _ => 0.0 };
    let work = W_ST * f.on + W_NOSE * f.nose + W_LASER * f.laser + nuke;
    f.score = work - W_APP * f.app - if f.wreck.is_some() { crate::events::WRECK_COST } else { 0.0 } - f.fuel - f.stage - f.nogo - f.sep;
    f
}

/// candidates: (name, knots)
fn candidates(cx: &Ctx, jt: &JobTrack, j: &Job) -> Vec<(String, Vec<V3>)> {
    let n = cx.tr.n;
    let kk = cx.bs.k;
    let mut out: Vec<(String, Vec<V3>)> = vec![("coast".into(), vec![[0.0; 3]; kk])];
    let wp = |i: usize, p: V3, kind: &'static str| Wp { i, p, look: None, guess: 0.0, kind, body: usize::MAX, body2: usize::MAX, look_dir: None };
    let hold = |i0: usize| -> Vec<Wp> {
        let mut v: Vec<Wp> = (i0..=n).step_by(HOLD_EVERY).map(|i| wp(i, jt.st[i], "station")).collect();
        if v.last().map(|w| w.i != n).unwrap_or(true) { v.push(wp(n, jt.st[n], "station")); }
        v
    };
    let dv_end = sub(jt.vst[n], cx.vb[n]);
    let mut push = |name: String, wps: &[Wp]| {
        if let Some(c) = plan::solve_end(cx, wps, dv_end, false) { out.push((name, c)); }
        else if let Some(c) = plan::solve_end(cx, wps, dv_end, true) { out.push((format!("{name}~fit"), c)); }
    };
    for t in ARRIVE_S {
        let i = (t / DT).round() as usize;
        if i < 3 || i > n { continue; }
        push(format!("arrive{t}"), &hold(i));
    }
    // THE LOCK's moves: from where the ship is next to its moon, swing round it to the wanted side (the short way, and
    // the long way when the two are nearly opposite), the distance easing to the stand-off -- "swing around to the other
    // side", "further away" / "closer" in the moon's own frame
    if let Some((sides, dst)) = &jt.lock {
        let dst = *dst;
        let m0 = cx.tr.p(0, jt.k);
        let r0v = sub(cx.ship0.x, m0);
        let r0 = norm(r0v);
        if r0 > 1e-6 && r0 < LOCK_R * dst {
            let b0 = sc(r0v, 1.0 / r0);
            // (the swing ends where the side WILL be at the swing's own end; here: the side midway through the window)
            let bt = sc(sides[n / 2], -1.0);
            let th = angle(b0, bt);
            let mut axes: Vec<(V3, f64, &str)> = vec![];
            let ax = unit(cross(b0, bt));
            if norm(ax) > 0.5 {
                axes.push((ax, th, "arc"));
                if th > 2.2 { axes.push((sc(ax, -1.0), 2.0 * std::f64::consts::PI - th, "arc_long")); }
            } else if th > 1.0 {                              // straight across: either way round, about any axis across b0
                let mut a = unit(cross(b0, [0.0, 0.0, 1.0]));
                if norm(a) < 0.5 { a = unit(cross(b0, [1.0, 0.0, 0.0])); }
                axes.push((a, th, "arc"));
                axes.push((sc(a, -1.0), th, "arc_long"));
            }
            if th > 0.2 {
                for (axis, ang, nm) in axes {
                    for t in LOCK_ARC_S {
                        let it = ((t / DT).round() as usize).min(n);
                        if it < 6 { continue; }
                        let mut wps: Vec<Wp> = vec![];
                        let mut i = HOLD_EVERY / 2;
                        loop {
                            let ii = i.min(n);
                            if ii >= it {                    // arrived: hold the side as it turns with the moon
                                wps.push(wp(ii, jt.st[ii], "station"));
                            } else {
                                let u = ii as f64 / it as f64;
                                let f = u * u * (3.0 - 2.0 * u);
                                // the swing's own end point: the side at the arrival step
                                let be = sc(sides[it], -1.0);
                                let mut axe = unit(cross(b0, be));
                                if norm(axe) < 0.5 || dot(axe, axis) < 0.0 { axe = axis; }
                                let ange = if dot(axe, axis) > 0.99 && nm == "arc" { angle(b0, be) } else { ang };
                                let b = rot(b0, axe, ange * f);
                                wps.push(wp(ii, add(cx.tr.p(ii, jt.k), sc(b, r0 + (dst - r0) * f)), "station"));
                            }
                            if ii >= n { break; }
                            i += HOLD_EVERY / 2;
                        }
                        push(format!("{nm}{t}"), &wps);
                    }
                }
            }
        }
    }
    if let Some(v) = j.via {
        for t in [2.0, 4.0, 6.0, 10.0] {
            let i = (t / DT).round() as usize;
            if i < 3 || i + 2 * HOLD_EVERY > n { continue; }
            let mut w = vec![wp(i, v, "via")];
            w.extend(hold(i + 2 * HOLD_EVERY));
            push(format!("via{t}"), &w);
        }
    }
    out
}

struct Rng(u64);
impl Rng {
    fn u(&mut self) -> f64 {
        self.0 ^= self.0 >> 12; self.0 ^= self.0 << 25; self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545F4914F6CDD1D) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn n(&mut self) -> f64 { (-2.0 * self.u().ln()).sqrt() * (2.0 * std::f64::consts::PI * self.u()).cos() }
}

/// sep-CMA-ES on the knots (plan.rs's recipe), maximising the work score; returns the best knots + score
fn cma(c0: &[V3], gens: usize, lam: usize, seed: u64, best0: f64, eval: &dyn Fn(&[V3]) -> f64) -> (Vec<V3>, f64, usize) {
    let k = c0.len();
    let d = 3 * k;
    let mut m: Vec<f64> = c0.iter().flat_map(|c| c.iter().copied()).collect();
    let mut sigma = 0.15;
    let mut diag: Vec<f64> = vec![1.0; d];
    let mu = lam / 2;
    let mut w: Vec<f64> = (0..mu).map(|i| (mu as f64 + 0.5).ln() - ((i + 1) as f64).ln()).collect();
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
    let unpack = |x: &[f64]| -> Vec<V3> { (0..k).map(|j| [x[3 * j], x[3 * j + 1], x[3 * j + 2]]).collect() };
    for _ in 0..gens {
        let mut pop: Vec<(f64, Vec<f64>, Vec<f64>)> = Vec::with_capacity(lam);
        for _ in 0..lam {
            let y: Vec<f64> = (0..d).map(|j| diag[j].sqrt() * rng.n()).collect();
            let x: Vec<f64> = (0..d).map(|j| m[j] + sigma * y[j]).collect();
            let f = eval(&unpack(&x));
            evals += 1;
            if f > best_f { best_f = f; best = x.clone(); }
            pop.push((f, x, y));
        }
        pop.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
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
    (unpack(&best), best_f, evals)
}

/// one ship's plan in the shared window: -> (flight, winner name, burn nose, evals)
fn plan_ship(tr: &Track, bs: &Basis, ship: &Ship, j: &Job, other: &[Vec<V3>], cfg: &TeamCfg, seed: u64) -> Option<(WFlight, String, bool, usize)> {
    let k = if j.target == "star" { tr.star } else { tr.names.iter().position(|x| *x == j.target)? };
    let (xb, vb) = ballistic(tr, ship.x, ship.v);
    let lk = crate::look::Look { tg: vec![], n: tr.n };
    let cx = Ctx { t_abs: 0.0, tr, bs, xb, vb, ship0: ship.clone(), hits: vec![], stage_r: plan::stage_radius(tr), combo: None, fat_mem: vec![], lk: &lk, appts: &[], route: None, nose: 1.0 };
    let jt = job_track(tr, k, j);
    let mut best: Option<(WFlight, String, bool, Vec<V3>)> = None;
    let mut evals = 0;
    for (name, c) in candidates(&cx, &jt, j) {
        for bn in [false, true] {
            if bn && (0..=tr.n).step_by(6).all(|i| norm(bs.eval(&bs.b, i, &c)) <= plan::BURN_LO) { continue; }
            let f = fly_work(&cx, &jt, j, &c, bn, other);
            evals += 1;
            if best.as_ref().map(|b| f.score > b.0.score).unwrap_or(true) { best = Some((f, name.clone(), bn, c.clone())); }
        }
    }
    let (bf, name, bn, bc) = best?;
    if cfg.cma_gens > 0 {
        let ev = |c: &[V3]| fly_work(&cx, &jt, j, c, bn, other).score;
        let (c2, f2, e2) = cma(&bc, cfg.cma_gens, cfg.cma_lam, seed, bf.score, &ev);
        evals += e2;
        if f2 > bf.score {
            return Some((fly_work(&cx, &jt, j, &c2, bn, other), format!("{name}+cma"), bn, evals));
        }
    }
    Some((bf, name, bn, evals))
}

#[derive(Clone, Debug, Default)]
pub struct TeamStats {
    pub plans: u64,
    /// ms per plan of the pair (all ships with a job, one window)
    pub ms: Vec<f64>,
}

/// a prediction to check against the real world later: (abs time, body / ship name, predicted position)
pub type Pred = (f64, String, V3);

pub struct TeamPilot {
    pub cfg: TeamCfg,
    plans: Vec<Option<TPlan>>,
    last_req: f64,
    seed: u64,
    pub stats: TeamStats,
    pub last_summary: String,
    pub keep_labels: bool,
    pub labels: Vec<serde_json::Value>,
    pub labels_dir: Option<String>,
    /// the last window's end-of-window predictions (bodies of the track + each planned ship)
    pub preds: Vec<Pred>,
    /// the mirrored pair's leader (PAD PINCER), None = not paired
    pub mirror_lead: Option<usize>,
    /// windows planned as a mirrored pair
    pub mirror_plans: u64,
    /// (call-p) follower plans flown as the leader's rotation (three-ship trim)
    pub trio_plans: u64,
}

pub struct TeamOut {
    /// per ship (C::SHIPS order): Some((pad, nuke button)) = the team pilot flies it; None = no job (the dancer's)
    pub pads: Vec<Option<(Pad, bool)>>,
    /// a new plan was made this tick
    pub planned: bool,
}

fn r5(x: f64) -> f64 { (x * 1e5).round() / 1e5 }
fn jv(v: V3) -> serde_json::Value { serde_json::json!([r5(v[0]), r5(v[1]), r5(v[2])]) }

impl TeamPilot {
    pub fn new(cfg: TeamCfg) -> TeamPilot {
        TeamPilot { cfg, plans: vec![None, None], last_req: f64::NEG_INFINITY, seed: 0x5EED, stats: TeamStats::default(),
                    last_summary: String::new(), keep_labels: false, labels: vec![], labels_dir: None, preds: vec![],
                    mirror_lead: None, mirror_plans: 0, trio_plans: 0 }
    }
    pub fn n_steps(&self) -> usize { ((self.cfg.horizon_s / DT).round() as usize).max(30) }

    fn replan(&mut self, ts: &TeamSnap) {
        let t0 = Instant::now();
        let n = self.n_steps();
        let tr = predict(&ts.snap, n);
        let bs = Basis::new(knots_for(n), n, tr.h);
        let now = ts.snap.t;
        let mut planned: Vec<Option<Vec<V3>>> = vec![None; ts.ships.len()];
        let mut rows = vec![];
        self.preds = (0..tr.nb).map(|k| (now + n as f64 * DT, tr.names[k].clone(), tr.p(n, k))).collect();
        if self.plans.len() < ts.ships.len() { self.plans.resize(ts.ships.len(), None); }
        let pair = mirror_pair(ts, self.mirror_lead);
        let trio = if pair.is_none() { rot_trio(ts, self.mirror_lead) } else { None };
        self.mirror_lead = pair.map(|p| p.0).or(trio.as_ref().map(|t| t.0));
        let order: Vec<usize> = match (&pair, &trio) {
            (Some((l, f)), _) => { let mut o = vec![*l, *f]; o.extend(2..ts.ships.len()); o }
            (None, Some((l, fs))) => { let mut o = vec![*l]; o.extend(fs.iter().map(|x| x.0)); o }
            _ => (0..ts.ships.len()).collect(),
        };
        for &j in order.iter() {
            let si = &ts.ships[j];
            let (Some(ship), Some(job)) = (&si.ship, &si.job) else { self.plans[j] = None; continue; };
            if let Some((l, fs)) = &trio {                    // (call-p) the three-ship trim: the leader's flight rotated
                if let Some((_, m)) = fs.iter().find(|x| x.0 == j) {
                    let k = tr.names.iter().position(|x| *x == job.target);
                    if let (Some(k), Some(lp)) = (k, self.plans[*l].clone()) {
                        let rp = rot_plan(&tr, k, &lp, m, job);
                        if lp.t0 == now && mirror_safe(&tr, &rp.xs) {
                            rows.push(serde_json::json!({"ship": si.name, "job": {"kind": job.kind, "target": job.target, "rel": jv(job.rel),
                                "laser": job.laser, "nuke": job.nuke, "via": job.via.map(jv)}, "from": format!("rotation of {}", ts.ships[*l].name),
                                "ship0": {"x": jv(ship.x), "v": jv(ship.v), "fw": jv(ship.fw)}, "called": si.name == C::PLAYER}));
                            self.preds.push((now + (rp.xs.len() - 1) as f64 * DT, si.name.clone(), *rp.xs.last().unwrap()));
                            planned[j] = Some(rp.xs.clone());
                            self.plans[j] = Some(rp);
                            self.trio_plans += 1;
                            continue;
                        }
                    }
                }
            }
            if let Some((l, f)) = pair {
                if j == f {
                    let k = tr.names.iter().position(|x| *x == job.target);
                    if let (Some(k), Some(lp)) = (k, self.plans[l].clone()) {
                        let mp = mirror_plan(&tr, k, &lp, job);
                        if lp.t0 == now && mirror_safe(&tr, &mp.xs) {
                            rows.push(serde_json::json!({"ship": si.name, "job": {"kind": job.kind, "target": job.target, "rel": jv(job.rel),
                                "laser": job.laser, "nuke": job.nuke, "via": job.via.map(jv)}, "from": format!("mirror of {}", ts.ships[l].name),
                                "ship0": {"x": jv(ship.x), "v": jv(ship.v), "fw": jv(ship.fw)}}));
                            self.preds.push((now + (mp.xs.len() - 1) as f64 * DT, si.name.clone(), *mp.xs.last().unwrap()));
                            planned[j] = Some(mp.xs.clone());
                            self.plans[j] = Some(mp);
                            self.mirror_plans += 1;
                            continue;
                        }
                    }
                }
            }
            // the other ships: a plan made just now, else where it coasts (a dancer's path is not known here); ship P (the
            // third entry, call-p) only while it is on the job
            let others: Vec<Vec<V3>> = ts.ships.iter().enumerate().filter(|(q, o)| *q != j && (*q < 2 || o.job.is_some())).filter_map(|(q, o)| {
                planned[q].clone().or_else(|| o.ship.as_ref().map(|s| ballistic(&tr, s.x, s.v).0))
            }).collect();
            self.seed = self.seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let ts0 = Instant::now();
            let r = plan_ship(&tr, &bs, ship, job, &others, &self.cfg, self.seed);
            let ms = ts0.elapsed().as_secs_f64() * 1e3;
            match r {
                Some((f, name, bn, ev)) => {
                    rows.push(serde_json::json!({"ship": si.name, "job": {"kind": job.kind, "target": job.target, "rel": jv(job.rel),
                        "laser": job.laser, "nuke": job.nuke, "via": job.via.map(jv)}, "from": name, "burn_nose": bn, "evals": ev, "ms": r5(ms),
                        "score": {"total": r5(f.score), "on": r5(f.on), "nose": r5(f.nose), "laser": r5(f.laser), "nuke_at": f.nuke_at.map(r5),
                                  "wreck": f.wreck.map(|w| r5(w as f64 * DT)), "nogo": r5(f.nogo), "sep": r5(f.sep), "fuel": r5(f.fuel), "stage": r5(f.stage),
                                  "app": r5(f.app), "d_end": r5(f.d_end), "burn_share": r5(f.burn_share)},
                        "ship0": {"x": jv(ship.x), "v": jv(ship.v), "fw": jv(ship.fw)}}));
                    if si.name == C::PLAYER { if let Some(r) = rows.last_mut() { r["called"] = serde_json::json!(true); } }
                    self.preds.push((now + (f.xs.len() - 1) as f64 * DT, si.name.clone(), *f.xs.last().unwrap()));
                    planned[j] = Some(f.xs.clone());
                    self.plans[j] = Some(TPlan { t0: now, xs: f.xs, vs: f.vs, af: f.af, aim: f.aim, job: job.clone() });
                }
                None => { self.plans[j] = None; }
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        self.stats.plans += 1;
        self.stats.ms.push(ms);
        self.last_req = now;
        let mut label = serde_json::json!({"v": 1, "kind": "team", "t": now, "horizon_s": self.cfg.horizon_s, "n": n, "ms": r5(ms),
            "bodies": ts.snap.bodies.iter().map(|b| serde_json::json!([b.name, jv(b.x), jv(b.v), b.m, b.r])).collect::<Vec<_>>(),
            "ships": rows});
        if let Some(c) = &ts.call { label["call"] = serde_json::json!(c); }     // (call-p: ship P is on this job, not dancing)
        self.last_summary = format!("team plan {:.1} ms, {} ship(s){}", ms, label["ships"].as_array().map(|a| a.len()).unwrap_or(0),
                                    match (pair, &trio) { (Some((l, _)), _) => format!(", MIRRORED pair led by {}", ts.ships[l].name),
                                                          (None, Some((l, _))) => format!(", THREE-SHIP trio led by {}", ts.ships[*l].name),
                                                          _ => String::new() });
        if let Some(d) = &self.labels_dir { crate::autopilot::write_label_named(d, "team_", &label); }
        if self.keep_labels { self.labels.push(label); }
    }

    /// one frame: the pads of the ships that have a job (the others: None)
    pub fn tick(&mut self, ts: &TeamSnap) -> TeamOut {
        let now = ts.snap.t;
        if self.plans.len() < ts.ships.len() { self.plans.resize(ts.ships.len(), None); }
        let need = need_plan(&mut self.plans, ts);
        let any = ts.ships.iter().any(|s| s.job.is_some() && s.ship.is_some());
        let planned = any && (need || now - self.last_req >= self.cfg.replan_s);
        if planned { self.replan(ts); }
        let pads = pads_of(&self.plans, ts);
        TeamOut { pads, planned }
    }
}

/// does a ship need a new plan now (a job without a plan, a changed job, a plan run out)? Drops the plan of a ship
/// whose job ended. (TeamPilot::tick's rule, shared with TeamAsync.)
fn need_plan(plans: &mut [Option<TPlan>], ts: &TeamSnap) -> bool {
    let now = ts.snap.t;
    let mut need = false;
    for (j, si) in ts.ships.iter().enumerate() {
        match (&si.job, &plans[j]) {
            (None, _) => { plans[j] = None; }
            (Some(_), None) => need = si.ship.is_some(),
            (Some(jb), Some(p)) => {
                let end = (p.af.len() - 1) as f64 * DT;
                if jb.kind != p.job.kind || jb.target != p.job.target || now - p.t0 >= end { need = true; }
            }
        }
        if need { break; }
    }
    need
}

/// THE LIVE HOLD (2026-12-07, owner: "as soon as it is at the body, there is a correct position to push. And as soon
/// as it pushes, that vector will start to wander, which means the ship needs to adjust while the vector wanders in
/// real time on the real moon position"). A lock job's ship that is AT its moon -- inside the laser's range
/// (LOCK_RANGE_OUT x the stand-off) and already on the push side (within LOCK_CONE_OUT of the wanted side) -- is
/// flown THIS FRAME to the live spot: the real moon's position minus the push side (the core's, this frame) x the
/// stand-off, riding with the real moon's velocity, nose along the push. The plan (made on a gravity-only forecast
/// that knows nothing of our own lasers -- measured: the ship held station on a "ghost" C 0.5-1.8 away while the
/// real one was braked and fell in) only brings it there, and swings it round when the push turns past the cone.
/// -> (spot, spot velocity, push side) or None (fly the plan).
fn live_hold(ship: &Ship, job: &Job, ts: &TeamSnap) -> Option<(V3, V3, V3)> {
    let side = job.side?;
    if job.dst <= 0.0 { return None; }
    let b = ts.snap.bodies.iter().find(|b| b.name == job.target && !b.star)?;
    let rel = sub(b.x, ship.x);
    let dm = norm(rel);
    if dm < 1e-9 || dm > LOCK_RANGE_OUT * job.dst { return None; }
    if dot(rel, side) / dm < LOCK_CONE_OUT.to_radians().cos() { return None; }
    Some((sub(b.x, sc(side, job.dst)), b.v, side))
}

/// the pads of the ships with a job, flown on their plans by the tracker (TeamPilot::tick's, shared with TeamAsync)
fn pads_of(plans: &[Option<TPlan>], ts: &TeamSnap) -> Vec<Option<(Pad, bool)>> {
    let now = ts.snap.t;
    let mut pads = vec![];
    for (j, si) in ts.ships.iter().enumerate() {
        let (Some(ship), Some(job), Some(p)) = (&si.ship, &si.job, &plans[j]) else {
            pads.push(if si.job.is_some() { Some((Pad::default(), false)) } else { None });
            continue;
        };
        let f = ((now - p.t0) / DT).max(0.0);
        let i = (f.floor() as usize).min(p.af.len() - 1);
        let u = (f - i as f64).min(1.0);
        let i1 = (i + 1).min(p.xs.len() - 1);
        let lerp = |a: V3, b: V3| add(sc(a, 1.0 - u), sc(b, u));
        let (xr, vr) = (lerp(p.xs[i], p.xs[i1]), lerp(p.vs[i], p.vs[i1]));
        let aim = Aim::Dir(unit(lerp(p.aim[i], p.aim[(i + 1).min(p.aim.len() - 1)])));
        let (wf, alf) = if plan::nose_ff_on() { aim_rates(&p.aim, i) } else { ([0.0; 3], [0.0; 3]) };
        let mut pad = match live_hold(ship, job, ts) {
            Some((xs, vs, side)) => track_ff(ship, xs, vs, [0.0; 3], Aim::Dir(side), [0.0; 3], [0.0; 3], DT),
            None => track_ff(ship, xr, vr, p.af[i], aim, wf, alf, DT),
        };
        // the buttons: held whenever the job wants the weapon (the core lets it act only inside the firing window)
        pad.rb = job.laser;
        pads.push(Some((pad, job.nuke)));
    }
    pads
}

/// 2026-11-25 PHONE FLIGHT (branch phone-flight): the team pilot on its OWN THREAD. TeamPilot::tick plans inside the
/// frame (desktop: ~18 ms for both ships, a 30 fps frame has 33); the phone brain steps the world at 30 Hz on a slower
/// core and must never wait for a plan. Same planner, same pads: the frame keeps the last plans and flies them; a new
/// window (same rule as tick: a job without a plan / a changed job / a plan run out, else every replan_s) is planned on
/// the worker from that frame's snapshot and taken over when it is done (a plan is flown from its own t0, so the
/// frames it took are simply skipped over). The desktop keeps TeamPilot::tick.
pub struct TeamAsync {
    pub cfg: TeamCfg,
    plans: Vec<Option<TPlan>>,
    last_req: f64,
    pending: bool,
    tx: std::sync::mpsc::Sender<TeamSnap>,
    rx: std::sync::mpsc::Receiver<(Vec<Option<TPlan>>, String, f64)>,
    pub plans_made: u64,
    /// ms per plan of the pair (worker time), the last few hundred
    pub ms: Vec<f64>,
    pub last_summary: String,
}

impl TeamAsync {
    /// labels_dir: <dir>/team_YYYYMMDD.jsonl rows (None = no recording)
    pub fn new(cfg: TeamCfg, labels_dir: Option<String>) -> TeamAsync {
        let (tx, rx_w) = std::sync::mpsc::channel::<TeamSnap>();
        let (tx_w, rx) = std::sync::mpsc::channel();
        let _ = std::thread::Builder::new().name("ringbox-team".into()).spawn(move || {
            let mut tp = TeamPilot::new(cfg);
            tp.labels_dir = labels_dir;
            while let Ok(mut ts) = rx_w.recv() {
                while let Ok(newer) = rx_w.try_recv() { ts = newer; }          // only the newest snapshot counts
                let t0 = Instant::now();
                tp.replan(&ts);
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                if tx_w.send((tp.plans.clone(), tp.last_summary.clone(), ms)).is_err() { break; }
            }
        });
        TeamAsync { cfg, plans: vec![None, None], last_req: f64::NEG_INFINITY, pending: false, tx, rx, plans_made: 0, ms: vec![],
                    last_summary: String::new() }
    }

    /// one frame: take a finished plan, ask for a new one when due, the pads of the ships that have a job
    pub fn tick(&mut self, ts: &TeamSnap) -> TeamOut {
        let now = ts.snap.t;
        if self.plans.len() < ts.ships.len() { self.plans.resize(ts.ships.len(), None); }
        let mut planned = false;
        while let Ok((plans, summary, ms)) = self.rx.try_recv() {
            for (j, p) in plans.into_iter().enumerate() {
                if j >= self.plans.len() { self.plans.resize(j + 1, None); }
                // a ship whose job ended while the worker planned keeps no plan (need_plan drops it below anyway)
                self.plans[j] = if ts.ships.get(j).map(|s| s.job.is_some()).unwrap_or(false) { p } else { None };
            }
            self.pending = false;
            self.plans_made += 1;
            self.ms.push(ms);
            if self.ms.len() > 400 { self.ms.drain(..200); }
            self.last_summary = summary;
            planned = true;
        }
        let need = need_plan(&mut self.plans, ts);
        let any = ts.ships.iter().any(|s| s.job.is_some() && s.ship.is_some());
        if any && !self.pending && (need || now - self.last_req >= self.cfg.replan_s) {
            if self.tx.send(ts.clone()).is_ok() { self.pending = true; }
            self.last_req = now;
        }
        TeamOut { pads: pads_of(&self.plans, ts), planned }
    }

    /// (median, max) ms per plan over the kept window
    pub fn ms_stats(&self) -> (f64, f64) {
        let mut v = self.ms.clone();
        if v.is_empty() { return (f64::NAN, f64::NAN); }
        v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        (v[v.len() / 2], *v.last().unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rotation_maps_station_to_station() {
        // call-p trio: the leader's station rotated (and scaled) lands on the follower's
        let n = [0.0, 0.0, 1.0];
        let rl = [0.4, 0.0, 0.0];
        let a = 2.0 * std::f64::consts::PI / 3.0;
        let rf = [0.9 * a.cos(), 0.9 * a.sin(), 0.0];
        let ang = dot(cross(rl, rf), n).atan2(dot(rl, rf));
        let k = norm(rf) / norm(rl);
        let m0 = rot_m(n, ang);
        let m = [sc(m0[0], k), sc(m0[1], k), sc(m0[2], k)];
        let got = mv(&m, rl);
        assert!(norm(sub(got, rf)) < 1e-12, "{got:?} vs {rf:?}");
        // a pure rotation keeps lengths and the axis
        let v = mv(&m0, [0.3, -0.2, 0.7]);
        assert!((norm(v) - norm([0.3, -0.2, 0.7])).abs() < 1e-12 && (v[2] - 0.7).abs() < 1e-12);
    }
}
