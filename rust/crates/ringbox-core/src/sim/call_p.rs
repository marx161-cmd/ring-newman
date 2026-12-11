//! THE TEAM CALLS IN SHIP P (2026-11-26, branch call-p; NOT a sim.py port). Operator: ships A / B "when they feel
//! overwhelmed call in the ship P with a job request" -- extra muscle on the SAME job: "when they have a moon that
//! escalates in size they could TRIPLE TRIM it, or when a catch needs help, or an orbit change needs more force". NOT
//! P weighing a request against its dance reward: the team's rules say "this needs three", P joins, does the job, goes
//! back to dancing. Switch TEAM_CALL_P (rb.rs, off by default = every path as before; the thresholds: CallCfg).
//!
//! THE REQUEST (w["call_p"], one at a time; P must exist; CALL_COOL su after the last one):
//!   TRIM  -- the rules' trim (or the UPKEEP trim, the far flip's trim escape) of a moon above `trim_x` x its design
//!            mass, or a trim that has run `trim_t` su without being done. Released below `trim_x_off` x (when raised
//!            by mass), when the trim ends, or after `max_su`. P's role: the third beam of a 120-deg pincer.
//!   CATCH -- the hole world's BRAKE-THROUGH of C whose predicted lowest point with the TWO ships' push (flown at
//!            FF_EFF of it, the far flip's honest figure) comes within `catch_margin` of the guard floor, or is blocked
//!            -- and the same check with THREE ships passes. P's role: the third pusher on the line of action.
//!   PUSH  -- THE FAR FLIP (an orbit change: raise, flip, fall) that two ships cannot plan ("too heavy"), or whose
//!            two-ship plan takes longer than `push_t` su -- and a three-ship plan passes / is quicker.
//!   CATCH / PUSH are raised at the brake-through's 2-su check BEFORE it arms: the team waits (holding fire) until P is
//!   on station (`wait_su` at most, else the call is dropped and the old two-ship logic decides), then arms with three.
//!   They end when the star phase leaves brake / catch (C held), or after max(max_su, 1.5 x the planned time).
//! P ON THE JOB: ships_step publishes P's job (w["ships"]["shipP"]["job"], as A / B's) and fires P's lasers through the
//! team's rules (the button on its pad + the nose window, sim/team.rs team_fire_ok); player_step stops firing P's own
//! twin lasers while it is joined. The host gives P's pad to the team pilot (ringbox-pilot team.rs: a third team ship)
//! and the dance pilot stands aside.
//! THE PUSH the planners count: team_k(w) = 2 (A + B) unless P is on station on a CATCH / PUSH call (3), or a planner
//! asks "what if P helps" (CALL_K_PLAN = 3 while it checks). Off: always 2.0 -- `2.0 * F_LASER` exactly as before.
//! THREE-SHIP TRIM (pincer3_*): the stations 120 deg apart in the moon's orbit plane (R / A of pincer.rs pin_frame),
//! started so A and B each move 30 deg from their pincer; in position = the three beams (unit) sum to under
//! P3_SUM; fire = all three or none; the shares (sum 1, each 1/3 +- shr3) a least-squares fit of the net push onto the
//! orbit need (pincer.rs's servo over three shares; out-of-plane need cannot be steered); 3 F_LASER in all (1.5 x the
//! pair's grind).
#![allow(non_snake_case)]
use crate::consts::*;
use crate::dict;
use crate::np;
use crate::np::{add3, div3, dot3, norm3, scale3, sub3};
use crate::rb::Rb;
use crate::value::{V, V3};
use super::hole::NOGO_R;
use super::pincer::{PINCER_D_MIN, PINCER_D_SLACK, PINCER_MOON_PAD, PINCER_NOGO_PAD, PINCER_TAU, PINCER_TURN};

#[derive(Clone, Copy, Debug)]
pub struct CallCfg {
    /// TRIM: call at this x the design mass ...
    pub trim_x: f64,
    /// ... and release (a mass call) below this
    pub trim_x_off: f64,
    /// TRIM: call when a trim has run this long (su) without being done
    pub trim_t: f64,
    /// CATCH: call when the two-ship brake-through's predicted lowest point is within this of the guard floor (< 0 = no
    /// CATCH calls: measured 2026-11-26, ship P holds its station only 4-13 % of a brake-through, so the three-ship plan
    /// counts push that is not delivered -- and with FAR_FLIP 1 it replaced the safe far flip by a dipping brake-through)
    pub catch_margin: f64,
    /// PUSH: call when the two-ship far flip is planned longer than this (su)
    pub push_t: f64,
    /// any call ends after this (su; a push: at least 1.5 x its planned time)
    pub max_su: f64,
    /// no new call this long (su) after one ended
    pub cool_su: f64,
    /// CATCH / PUSH: the team waits at most this long (su) for P to come on station
    pub wait_su: f64,
    /// P is "on station" within this of its station
    pub on_st_d: f64,
    /// three-ship trim: each share in 1/3 +- this
    pub shr3: f64,
    /// TRIM: a trim must have run this long (su) before it may call (the modes' short UPKEEP trims churned)
    pub trim_min_run: f64,
    /// THE CAMERA: ship P's station is far enough out that the body it works on looks no bigger than this (apparent
    /// radius, deg; the look logic's screen half-angle is 26.6) -- at A / B's distance a heavy C fills the picture
    pub cam_deg: f64,
}
impl Default for CallCfg {
    fn default() -> Self {
        CallCfg { trim_x: 8.0, trim_x_off: 3.0, trim_t: 60.0, catch_margin: 0.5, push_t: 60.0, max_su: 240.0, cool_su: 30.0,
                  wait_su: 45.0, on_st_d: 0.25, shr3: 0.15, trim_min_run: 2.0, cam_deg: 14.0 }
    }
}

/// three-ship trim in position: the three unit vectors moon -> ship sum to under this ...
pub const P3_SUM: f64 = 0.35;
/// ... and no two of them closer than this (deg)
pub const P3_SEP_DEG: f64 = 80.0;
/// the station order: A -> 0, P -> 1, B -> 2 (A, B each 30 deg off their pincer stations)
pub const P3_K: [usize; 3] = [0, 2, 1];

fn unit(v: V3) -> V3 { let n = norm3(v); if n > 1e-12 { div3(v, n) } else { [0.0; 3] } }

/// the joint decision of the three this frame
#[derive(Clone, Debug)]
pub struct Pin3 {
    pub inpos: bool,
    pub fire: bool,
    /// shares, ship order [ship0, ship1, shipP]
    pub s: [f64; 3],
    /// beam directions (ship -> the moon's centre), same order
    pub fh: [V3; 3],
    /// the residual of the share fit (speed units / su of firing): the net push the fit did not want
    pub res: f64,
}

impl Rb {
    /// the call is possible at all (switch + pads + hole world)
    #[inline] pub fn call_on(&self) -> bool { self.TEAM_CALL_P && self.team_pads_on() && self.HOLE_WORLD }

    /// the active call (dict) or None
    pub fn call_active(&self, w: &V) -> V { if self.call_on() { w.g("call_p") } else { V::None } }

    /// ship P is on a team job now (its own lasers are off, its pad is the team pilot's)
    pub fn call_p_joined(&self, w: &V) -> bool {
        self.call_on() && w.g("call_p").is_dict() && w.gk("ids").contains_str(PLAYER)
    }

    /// may a new call be raised now (for `target`: a running call on the same body may be replaced)?
    pub fn call_ready(&mut self, w: &V, target: &V) -> bool {
        if !self.call_on() || !w.gk("ids").contains_str(PLAYER) { return false; }
        let c = w.g("call_p");
        if c.is_dict() && c.gk("target") != *target { return false; }
        if c.is_dict() { return true; }
        self.sim_t(w) >= w.get_or("call_cool_t", -1e9).f()
    }

    /// THE PUSH the team's planners count (in units of F_LASER): 2 = A + B; 3 while P is on station on a catch / push
    /// call or a planner checks "what if P helps" (CALL_K_PLAN)
    pub fn team_k(&self, w: &V) -> f64 {
        if self.CALL_K_PLAN > 0.0 { return self.CALL_K_PLAN; }
        if !self.call_on() { return 2.0; }
        let c = w.g("call_p");
        if c.is_dict() && !c.gk("kind").str_eq("trim") && c.get_or("on_st", false).truthy() && w.gk("ids").contains_str(PLAYER) { 3.0 } else { 2.0 }
    }

    /// RAISE a call: kind trim | catch | push, the body, P's role, why (+ extra keys)
    pub fn call_raise(&mut self, w: &V, kind: &str, target: &V, role: &str, why: String, plan_su: f64) {
        let t = self.sim_t(w);
        let old = w.g("call_p");
        if old.is_dict() { self.call_release(w, &format!("replaced by a {kind} call on {}", target.pystr()), false); }
        let c = dict! {"kind" => kind, "target" => target.clone(), "role" => role, "why" => why.clone(), "t0" => t,
                       "plan_su" => plan_su, "on_st" => false, "t_st" => V::None, "fire_fr" => 0, "fr" => 0, "J" => 0.0, "dm" => 0.0,
                       "armed" => false};
        w.set("call_p", c);
        w.gk("log").push(V::from(format!("TEAM CALLS SHIP P: {kind} on {} -- {why}; P's role: {role}", target.pystr())));
    }

    /// RELEASE the active call (logs who, why, how long, what P contributed); cool = start the cool-down
    pub fn call_release(&mut self, w: &V, why: &str, cool: bool) {
        let c = w.g("call_p");
        if !c.is_dict() { return; }
        let t = self.sim_t(w);
        let tgt = c.gk("target");
        let m = if w.gk("ids").contains(&tgt) { self._pp(w, &tgt).pt().m } else { 0.0 };
        let mt = self.mass_target(&tgt);
        let mt = if mt.truthy() { mt.f() } else { 1.0 };
        let fr = c.gk("fr").i().max(1) as f64;
        let st = if c.gk("t_st").is_some() { format!("first on station after {:.1} su (on station {:.0} % of the job)", c.gk("t_st").f() - c.gk("t0").f(),
                                                     100.0 * c.get_or("st_fr", V::I(0)).f() / fr) } else { "never on station".to_string() };
        let diag = if c.gk("kind").str_eq("trim") { String::new() } else {
            format!(" [frames: the job wanted the laser {:.0} %, P's beam lined up with the push {:.0} %, nose / button not ready {:.0} %]",
                    100.0 * c.get_or("d_want", V::I(0)).f() / fr, 100.0 * c.get_or("d_aim", V::I(0)).f() / fr, 100.0 * c.get_or("d_nose", V::I(0)).f() / fr) };
        w.gk("log").push(V::from(format!(
            "TEAM RELEASES SHIP P after {:.1} su ({} on {}): {why}; P {st}, fired {:.0} % of the job's frames ({:.1} su), beam impulse {:.4} (sum over its beams / the mass of {}), took off {:.2} design masses; {} now at {:.1} x{diag}",
            t - c.gk("t0").f(), c.gk("kind").pystr(), tgt.pystr(), 100.0 * c.gk("fire_fr").f() / fr, c.gk("fire_fr").f() * 0.02,
            if m > 0.0 { c.gk("J").f() / m } else { 0.0 }, tgt.pystr(), c.gk("dm").f() / mt, tgt.pystr(), m / mt)));
        w.set("call_p", V::None);
        if cool { w.set("call_cool_t", t + self.CALL_P.cool_su); }
        let ships = w.gk("ships");
        if ships.has(PLAYER) {
            let s = ships.gk(PLAYER);
            s.set("job", V::None);
            s.set("laser", false);
            s.set("pad_rb", false);
        }
        self._PLAYER.set("beam", V::None);
        let tm = w.gk("team");
        tm.set("p3_for", V::None);
    }

    /// per frame (ships_step, after the job is chosen): the TRIM trigger + every call's end conditions.
    /// T = the team's target, trim = the job is a trim, star_mode = a star mode drives the team.
    pub fn call_update(&mut self, w: &V, T: &V, trim: bool, star_mode: bool) {
        if !self.call_on() { return; }
        let t = self.sim_t(w);
        let c = w.g("call_p");
        let cfg = self.CALL_P;
        if c.is_dict() {
            c.set("fr", V::I(c.gk("fr").i() + 1));
            let kind = c.gk("kind").pystr();
            let tgt = c.gk("target");
            let age = t - c.gk("t0").f();
            let lim = if kind == "trim" { cfg.max_su } else { cfg.max_su.max(1.5 * c.get_or("plan_su", 0.0).f()) };
            let why: Option<String> = if !w.gk("ids").contains_str(PLAYER) { Some("ship P is lost".into()) }
                else if !w.gk("ids").contains(&tgt) { Some(format!("{} is gone", tgt.pystr())) }
                else if age > lim { Some(format!("time limit {lim:.0} su")) }
                // (a goal move's call: raised / released by _goal_step; when the goal step has not run for a while --
                //  an UPKEEP trim took the team -- P goes back to dancing: seen live 2026-12-07, P held for a whole trim)
                else if kind == "goal" { if t - c.get_or("t_seen", t).f() > 1.0 { Some("the goal move is paused".into()) } else { None } }
                else if kind == "trim" {
                    let mt = self.mass_target(&tgt);
                    let mx = if mt.truthy() { self._pp(w, &tgt).pt().m / mt.f() } else { 0.0 };
                    if !(trim && *T == tgt) { Some("the trim ended".into()) }
                    else if c.get_or("by", "mass").str_eq("mass") && mx < cfg.trim_x_off { Some(format!("{} is down to {mx:.1} x -- two ships finish it", tgt.pystr())) }
                    else { None }
                } else {
                    let _ = star_mode;
                    let st = w.g("star");
                    let ph = st.og("phase");
                    let star_kind = w.g("mode").is_some() && STAR_KINDS.iter().any(|k| w.g("mode").str_eq(k));
                    let busy = star_kind && (ph.str_eq("brake") || ph.str_eq("catch"));
                    let under_way = st.og("armed").truthy() || st.og("ff").truthy() || st.og("turning").truthy();
                    if !busy { Some(format!("the job is done ({})", if ph.is_some() { format!("star phase {}", ph.pystr()) } else { "no star job".into() })) }
                    else if !under_way && c.gk("t_st").is_none() && age > cfg.wait_su {
                        Some(format!("ship P did not reach its station in {:.0} su", cfg.wait_su))
                    } else { None }
                };
            if let Some(why) = why {
                self.call_release(w, &why, true);
            }
            return;
        }
        // THE TRIM TRIGGER
        if !(trim && T.is_some() && self.pincer_on() && self.call_ready(w, T)) { return; }
        if t - w.gk("team").get_or("t0", t).f() < cfg.trim_min_run { return; }
        let mt = self.mass_target(T);
        if !mt.truthy() { return; }
        let m = self._pp(w, T).pt().m;
        let mx = m / mt.f();
        let tm = w.gk("team");
        let run = t - tm.get_or("t0", t).f();
        if mx >= cfg.trim_x {
            self.call_raise(w, "trim", T, "the third beam of a 120-deg pincer",
                            format!("{} is at {mx:.1} x its design mass (call at {:.0} x)", T.pystr(), cfg.trim_x), 0.0);
            w.gk("call_p").set("by", "mass");
        } else if run >= cfg.trim_t && mx > self.TRIM_LO * 1.5 {
            self.call_raise(w, "trim", T, "the third beam of a 120-deg pincer",
                            format!("the trim of {} has run {run:.0} su and {} is still at {mx:.1} x", T.pystr(), T.pystr()), 0.0);
            w.gk("call_p").set("by", "time");
        }
    }

    /// ship P's station distance from T's centre: A / B's (d_stand), or farther so T fits the camera (cam_deg)
    pub fn call_p_d(&mut self, w: &V, T: &V) -> f64 {
        let r = self._pp(w, T).pt().r;
        self.d_stand(w, T).max(r / np::radians(self.CALL_P.cam_deg.clamp(3.0, 80.0)).sin())
    }

    /// is a point clear for a station (no-go zone, other moons)?
    fn p3_pt_clear(&mut self, w: &V, T: &V, p: V3) -> bool {
        let xs = self.part(w, 0).xyz();
        if self.HOLE_WORLD && norm3(sub3(p, xs)) < NOGO_R + PINCER_NOGO_PAD { return false; }
        for n in w.gk("ids").iter_vec().iter() {
            if n == T || !self.kind(n).str_eq("moon") { continue; }
            let q = self._pp(w, n).pt();
            if norm3(sub3(p, q.xyz())) < q.r + PINCER_MOON_PAD { return false; }
        }
        true
    }

    /// THE THREE STATIONS' directions this frame (world unit vectors, station order k = 0, 1, 2; ship order via P3_K).
    /// The angle phi of station 0 in the moon's plane is kept in w["team"]["p3phi"]; a new three-ship trim starts with
    /// A's current bearing - 30 deg; turned (PINCER_TURN rad / su) only when a station is not clear.
    pub fn pincer3_dirs(&mut self, w: &V, T: &V, hf: f64) -> [V3; 3] {
        let tm = w.gk("team");
        let (R, A, _N) = self.pin_frame(w, T);
        let xT = self._pp(w, T).xyz();
        let key = V::tuple(vec![T.clone(), tm.gk("t0"), w.gk("call_p").gk("t0")]);
        let mut phi = if tm.g("p3_for") == key && tm.g("p3phi").is_some() { tm.gk("p3phi").f() } else {
            let s0 = V::s(SHIPS[0]);
            let s1 = V::s(SHIPS[1]);
            let ids = w.gk("ids");
            let ph = if ids.contains(&s0) {
                let a = sub3(self._pp(w, &s0).xyz(), xT);
                dot3(a, A).atan2(dot3(a, R)) - np::radians(30.0)
            } else if ids.contains(&s1) {
                let a = sub3(self._pp(w, &s1).xyz(), xT);
                dot3(a, A).atan2(dot3(a, R)) + np::radians(150.0)
            } else { 0.0 };
            tm.set("p3_for", key);
            ph
        };
        let d = self.d_stand(w, T);
        let dirs = |ph: f64| -> [V3; 3] {
            let mut o = [[0.0; 3]; 3];
            for k in 0..3 {
                let a = ph + k as f64 * 2.0 * std::f64::consts::PI / 3.0;
                o[k] = unit(add3(scale3(R, a.cos()), scale3(A, a.sin())));
            }
            o
        };
        let dp = self.call_p_d(w, T);
        let mut clear = |me: &mut Rb, ph: f64| -> bool {
            dirs(ph).iter().enumerate().all(|(k, e)| me.p3_pt_clear(w, T, add3(xT, scale3(*e, if k == P3_K[2] { dp } else { d }))))
        };
        if !clear(self, phi) {
            let mut want = phi;
            for deg in [30.0f64, -30.0, 60.0, -60.0, 90.0] {
                if clear(self, phi + np::radians(deg)) { want = phi + np::radians(deg); break; }
            }
            let step = PINCER_TURN * hf;
            phi = if (want - phi).abs() <= step { want } else { phi + step * (want - phi).signum() };
        }
        tm.set("p3phi", phi);
        dirs(phi)
    }

    /// THE JOINT DECISION of the three this frame (trim of T; ships in [ship0, ship1, shipP] order)
    pub fn pincer3_fire(&mut self, w: &V, T: &V, need: V3, tau: f64) -> Pin3 {
        let pT = self._pp(w, T).pt();
        let (xT, rT, mT) = (pT.xyz(), pT.r, pT.m);
        let mut out = Pin3 { inpos: false, fire: false, s: [1.0 / 3.0; 3], fh: [[0.0; 3]; 3], res: 0.0 };
        let ids = w.gk("ids");
        let ships = [V::s(SHIPS[0]), V::s(SHIPS[1]), V::s(PLAYER)];
        if !ships.iter().all(|s| ids.contains(s)) { return out; }
        let d = self.d_stand(w, T);
        let dp = self.call_p_d(w, T);
        let mut sum = [0.0; 3];
        let mut near = true;
        let mut ua = [[0.0; 3]; 3];
        for k in 0..3 {
            let a = sub3(self._pp(w, &ships[k]).xyz(), xT);
            let da = norm3(a);
            near &= da >= rT + PINCER_D_MIN && da <= (if k == 2 { dp } else { d }) + PINCER_D_SLACK;
            ua[k] = unit(a);
            out.fh[k] = scale3(ua[k], -1.0);
            sum = add3(sum, ua[k]);
        }
        let sep_ok = (0..3).all(|i| ((i + 1)..3).all(|j| dot3(ua[i], ua[j]) <= np::radians(P3_SEP_DEG).cos()));
        out.inpos = near && sep_ok && norm3(sum) <= P3_SUM;
        if !out.inpos { return out; }
        out.fire = (0..3).all(|k| self.team_fire_ok(w, &ships[k], out.fh[k], "pad_rb"));
        // THE SHARES: net push rate = full x sum_k s_k f_k (sum s_k = 1); wanted = need / tau. s = 1/3 + B z, B a basis
        // of {sum = 0}; z = the (lightly damped) least-squares fit; clamped to 1/3 +- shr3 and renormalised
        let full = 3.0 * F_LASER * TRIM_RECOIL / np::pymax(mT, 1e-12);
        let want = div3(need, tau * full);
        let f = out.fh;
        let base = scale3(add3(add3(f[0], f[1]), f[2]), 1.0 / 3.0);
        let g = sub3(want, base);
        let (q2, q6) = (std::f64::consts::FRAC_1_SQRT_2, 1.0 / 6f64.sqrt());
        let b1 = [q2, -q2, 0.0];
        let b2 = [q6, q6, -2.0 * q6];
        let comb = |b: [f64; 3]| add3(add3(scale3(f[0], b[0]), scale3(f[1], b[1])), scale3(f[2], b[2]));
        let (c1, c2) = (comb(b1), comb(b2));
        let eps = 1e-3;
        let (a11, a12, a22) = (dot3(c1, c1) + eps, dot3(c1, c2), dot3(c2, c2) + eps);
        let (r1, r2) = (dot3(c1, g), dot3(c2, g));
        let det = a11 * a22 - a12 * a12;
        let (z1, z2) = if det.abs() > 1e-12 { ((a22 * r1 - a12 * r2) / det, (a11 * r2 - a12 * r1) / det) } else { (0.0, 0.0) };
        let shr = self.CALL_P.shr3;
        let mut s = [0.0; 3];
        for k in 0..3 { s[k] = (1.0 / 3.0 + b1[k] * z1 + b2[k] * z2).clamp(1.0 / 3.0 - shr, 1.0 / 3.0 + shr); }
        let ss: f64 = s.iter().sum();
        for k in 0..3 { s[k] /= ss; }
        out.s = s;
        let net = add3(add3(scale3(f[0], s[0]), scale3(f[1], s[1])), scale3(f[2], s[2]));
        out.res = norm3(sub3(net, want)) * full;
        out
    }

    /// the three-ship pincer's readout (per trim frame): frames / in position / fired together, a log line at the first
    /// joint shot and every PINCER_LOG_FRAMES
    pub fn pincer3_book(&mut self, w: &V, T: &V, pf: &Pin3) {
        let tm = w.gk("team");
        let key = V::tuple(vec![T.clone(), tm.gk("t0"), w.gk("call_p").gk("t0")]);
        if tm.g("p3_bk") != key {
            tm.set("p3_bk", key);
            for k in ["p3_n", "p3_in", "p3_f"] { tm.set(k, V::I(0)); }
            tm.set("p3_first", V::None);
        }
        let inc = |k: &str| { let c = tm.get_or(k, V::I(0)).i(); tm.set(k, V::I(c + 1)); };
        inc("p3_n");
        if pf.inpos { inc("p3_in"); }
        if pf.fire { inc("p3_f"); }
        let t = self.sim_t(w);
        let t0 = w.gk("call_p").gk("t0").f();
        let pct = |k: &str| 100.0 * tm.gk(k).f() / tm.gk("p3_n").f().max(1.0);
        let mx = { let mt = self.mass_target(T); let m = self._pp(w, T).pt().m; if mt.truthy() { m / mt.f() } else { -1.0 } };
        if pf.fire && tm.g("p3_first").is_none() {
            tm.set("p3_first", t);
            w.gk("log").push(V::from(format!("TEAM PINCER x3 on {}: A, B and ship P in position and firing together {:.1} sim units after the call ({mx:.1} x its design mass, shares {:.2} / {:.2} / {:.2})",
                T.pystr(), t - t0, pf.s[0], pf.s[1], pf.s[2])));
        }
        let n = tm.gk("p3_n").i();
        if n > 0 && n % super::pincer::PINCER_LOG_FRAMES == 0 {
            let need = norm3(self.moon_dv(w, T).v3());
            w.gk("log").push(V::from(format!("TEAM PINCER x3 on {}: {:.0} sim units into the call, fired together {:.0} % (in position {:.0} %), {mx:.1} x its design mass, orbit off {need:.3}, shares {:.2} / {:.2} / {:.2}",
                T.pystr(), t - t0, pct("p3_f"), pct("p3_in"), pf.s[0], pf.s[1], pf.s[2])));
        }
    }

    /// SHIP P's part of the team's frame (ships_step, after A / B): its station, its job, its lasers.
    ///   trim  -- the pincer3 station k = 1, fire with the joint decision (share s[2])
    ///   catch / push -- a third pusher on the line of action: the station behind T along the push direction d,
    ///           TEAM_ANG off it toward `side` (90 deg round d from A / B's pair), the same laser rule as A / B's push
    ///           (min(F_LASER h, half the need still left x the alignment)), never a nuke.
    /// Returns the need left after P's push.
    #[allow(clippy::too_many_arguments)]
    pub fn call_p_ship(&mut self, w: &V, T: &V, hf: f64, pin3: Option<&Pin3>, e3: Option<&[V3; 3]>, d: Option<V3>, side: Option<V3>,
                       need_dir: V3, mut needn: f64, aim_cos: f64, nuke_out: bool, star_go: bool) -> f64 {
        let c = w.g("call_p");
        let sn = V::s(PLAYER);
        if !c.is_dict() || !w.gk("ids").contains(&sn) || T.is_none() || *T != c.gk("target") { return needn; }
        let ships = w.gk("ships");
        let s = ships.gk(PLAYER);
        let pT = self._pp(w, T).pt();
        let (xT, vT) = (pT.xyz(), pT.vxyz());
        let aT = self.grav(w, &V::from(xT), T).v3();
        let ds = self.call_p_d(w, T);             // (THE CAMERA: far enough out to frame T)
        let rel = match (c.gk("kind").str_eq("trim"), e3, d) {
            (true, Some(e), _) => scale3(e[1], ds),
            (false, _, Some(dd)) => {
                let sd = side.unwrap_or([0.0, 0.0, 1.0]);
                let di = add3(scale3(dd, TEAM_ANG.cos()), scale3(sd, TEAM_ANG.sin()));
                scale3(di, -ds)
            }
            _ => { return needn; }
        };
        let prevS = w.gk("team").setdefault("prevS", V::new_dict());
        let vrel = if prevS.has(PLAYER) && hf > 0.0 { div3(sub3(rel, prevS.gk(PLAYER).v3()), hf) } else { [0.0; 3] };
        prevS.set(PLAYER, V::from(rel));
        let vrel = { let n = norm3(vrel); if n > V_CLOSE { scale3(vrel, V_CLOSE / n) } else { vrel } };
        let S = add3(xT, rel);
        let vS = add3(vT, vrel);
        let _ = aT;
        let kind = c.gk("kind").pystr();
        let jk = if kind == "trim" { "trim".to_string() } else { w.gk("team").g("mode").pystr() };
        self.team_job(w, &sn, &jk, T, S, vS, d);
        let x = self._pp(w, &sn).xyz();
        let on_st = norm3(sub3(x, S)) < self.CALL_P.on_st_d;
        if on_st && c.g("t_st").is_none() {
            c.set("t_st", self.sim_t(w));
            w.gk("log").push(V::from(format!("TEAM CALL: ship P on station at {} ({:.1} su after the call)", T.pystr(), self.sim_t(w) - c.gk("t0").f())));
        }
        c.set("on_st", on_st);
        if on_st { c.set("t_st_last", self.sim_t(w)); c.set("st_fr", V::I(c.get_or("st_fr", V::I(0)).i() + 1)); }
        let ph = self._plume_hit(w, T, &V::from(x));
        let pn_ = ph.at(1);
        let mut fire = false;
        let mut beam: Option<V3> = None;
        if kind == "trim" {
            if let Some(pf) = pin3 {
                self.team_job_weapons(w, &sn, true, false, Some(xT));
                self.team_count(w, &sn, "st_lw");
                if pf.inpos { self.team_count(w, &sn, "st_lr"); }
                if pf.fire {
                    self.team_count(w, &sn, "st_lf");
                    let fh = pf.fh[2];
                    let bp = if T.str_eq("C") && w.g("mode").is_some() && DUAL_KINDS.iter().any(|k| w.g("mode").str_eq(k))
                        && w.g("star").og("stage").str_eq("burn") { DUAL_BURN_POWER } else { 1.0 };
                    let lp = self.laser_push(w, T, &V::from(scale3(fh, super::p08_ships::laser_frac(&pf.s, 2) * F_LASER * hf * bp)), &V::F(1.0),
                                             &V::F(TRIM_RECOIL), &V::F(-1.0), &pn_, &V::F(TRIM_CONE));
                    let tm = w.gk("team");
                    for (k, v) in [("J", lp.at(0).f()), ("dm", lp.at(1).f())] {
                        tm.set(k, tm.get_or(k, 0.0).f() + v);
                        c.set(k, c.gk(k).f() + v);
                    }
                    fire = true;
                    beam = Some(sub3(xT, scale3(fh, pT.r)));
                }
            }
        } else {
            let fvec = sub3(xT, x);
            let fnn = norm3(fvec);
            let fh = div3(fvec, np::pymax(fnn, 1e-9));
            let fd_now = dot3(fh, need_dir);
            let aim_ok = needn > 0.0 && fd_now > aim_cos && !self._star_blocks(w, &V::from(x), &V::from(xT)).truthy();
            let want_l = needn > 0.0 && !nuke_out && star_go;
            self.team_job_weapons(w, &sn, want_l, false, Some(xT));
            if want_l { self.team_count(w, &sn, "st_lw"); }
            let ok = aim_ok && want_l && fnn < 1.6 * ds;
            if ok { self.team_count(w, &sn, "st_lr"); }
            let bump = |k: &str| c.set(k, V::I(c.get_or(k, V::I(0)).i() + 1));
            if want_l { bump("d_want"); }
            if want_l && aim_ok { bump("d_aim"); }
            if ok && !self.team_fire_ok(w, &sn, fh, "pad_rb") { bump("d_nose"); }
            if ok && self.team_fire_ok(w, &sn, fh, "pad_rb") {
                self.team_count(w, &sn, "st_lf");
                let mT = pT.m;
                let Jf = np::pymin(F_LASER * hf, 0.5 * mT * needn * np::pymax(fd_now, 0.0));
                let jd = self._PLAYER.gk("fw").v3();
                if Jf > 0.0 {
                    let lp = self.laser_push(w, T, &V::from(scale3(jd, Jf)), &V::F(1.0), &V::F(1.0), &V::F(-1.0), &pn_, &V::F(TRIM_CONE));
                    let (Jm, dm) = (lp.at(0).f(), lp.at(1).f());
                    let tm = w.gk("team");
                    tm.set("J", tm.get_or("J", 0.0).f() + Jm);
                    tm.set("dm", tm.get_or("dm", 0.0).f() + dm);
                    c.set("J", c.gk("J").f() + Jm);
                    c.set("dm", c.gk("dm").f() + dm);
                    needn = np::pymax(needn - Jm / mT, 0.0);
                }
                fire = true;
                beam = Some(ph.at(0).v3());
            }
        }
        if fire { c.set("fire_fr", V::I(c.gk("fire_fr").i() + 1)); }
        s.set("laser", fire);
        self._PLAYER.set("beam", match beam { Some(b) => V::from(b), None => V::None });
        needn
    }

    /// ship P is on station now, or was within `within` su (the 2-su arming check must not miss it between checks)
    pub fn call_p_near_station(&self, w: &V, within: f64) -> bool {
        let c = w.g("call_p");
        if !c.is_dict() { return false; }
        if c.get_or("on_st", false).truthy() { return true; }
        let tl = c.g("t_st_last");
        tl.is_some() && self.sim_t(w) - tl.f() <= within
    }

    /// a planner's check with ship P's push counted (CALL_K_PLAN = 3 while f runs)
    pub fn with_p<R>(&mut self, f: impl FnOnce(&mut Rb) -> R) -> R {
        let k0 = self.CALL_K_PLAN;
        self.CALL_K_PLAN = 3.0;
        let r = f(self);
        self.CALL_K_PLAN = k0;
        r
    }
}

/// (the default tau of the three-ship servo = the pair's)
pub const P3_TAU: f64 = PINCER_TAU;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn share_fit_balances_a_perfect_triad() {
        // a perfect triad needs equal shares for no net push; a need along station 0's beam raises share 0
        let e: [V3; 3] = [[1.0, 0.0, 0.0], [-0.5, 0.75f64.sqrt(), 0.0], [-0.5, -(0.75f64.sqrt()), 0.0]];
        let fit = |want: V3| -> [f64; 3] {
            let f = e;
            let base = scale3(add3(add3(f[0], f[1]), f[2]), 1.0 / 3.0);
            let g = sub3(want, base);
            let (q2, q6) = (std::f64::consts::FRAC_1_SQRT_2, 1.0 / 6f64.sqrt());
            let b1 = [q2, -q2, 0.0];
            let b2 = [q6, q6, -2.0 * q6];
            let comb = |b: [f64; 3]| add3(add3(scale3(f[0], b[0]), scale3(f[1], b[1])), scale3(f[2], b[2]));
            let (c1, c2) = (comb(b1), comb(b2));
            let (a11, a12, a22) = (dot3(c1, c1) + 1e-3, dot3(c1, c2), dot3(c2, c2) + 1e-3);
            let (r1, r2) = (dot3(c1, g), dot3(c2, g));
            let det = a11 * a22 - a12 * a12;
            let (z1, z2) = ((a22 * r1 - a12 * r2) / det, (a11 * r2 - a12 * r1) / det);
            let mut s = [0.0; 3];
            for k in 0..3 { s[k] = 1.0 / 3.0 + b1[k] * z1 + b2[k] * z2; }
            s
        };
        let s = fit([0.0; 3]);
        for k in 0..3 { assert!((s[k] - 1.0 / 3.0).abs() < 1e-9); }
        let s = fit([0.1, 0.0, 0.0]);
        assert!(s[0] > s[1] && s[0] > s[2]);
        let net = add3(add3(scale3(e[0], s[0]), scale3(e[1], s[1])), scale3(e[2], s[2]));
        assert!((net[0] - 0.1).abs() < 2e-3 && net[1].abs() < 1e-6);
        assert!((s.iter().sum::<f64>() - 1.0).abs() < 1e-9);
    }
}
