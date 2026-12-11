//! DUAL RING / POLAR RING ON THE GOAL STEP (2026-12-07, MODE REWORK; settled list item 20 in
//! shader-backdrop/docs/2026-11-22-hole-ringbox-merge-design.md). NOT a sim.py port.
//!
//! The two modes used to run inside the star sling's machinery (p05_star.rs: brake-through, catch, hold, the stage
//! machine) with its own need and its own stations -- the brake-through lost C into the hole in 5 of 18 seeds
//! (results/2026-12-07-modes). Now C gets a GOAL ORBIT per stage and the goal step (p04_modes.rs `_goal_step`:
//! one moon per ship, velocity to be gained, the honest laser, the collision watch, ship P's goal call) flies it:
//!   TURN   -- C's goal = the circle where it is, RETROGRADE (tilt 180 deg). The need (goal velocity - velocity) points
//!             against C's travel the whole way through standstill: one push, one direction (owner 2026-12-07).
//!   PLOW   -- (both modes) C held retrograde, head-on in the prograde ring, on DUAL_PLOW_LANES, outer first, one lane
//!             in when a lane stops feeding it; done at DUAL_FAT x its design mass, the prograde share under
//!             DUAL_INNER_MIN, or every lane swept. (Same rules as the old stage.)
//!   LIFT   -- goal = the burn lane DUAL_BURN_A.
//!   SWING  -- (POLAR) goal = the burn lane in the polar plane (_polar_n: the polar ring's own sense).
//!   BURN   -- C at the burn lane; the upkeep TRIM job grinds it back into the trim band (_mode_upkeep lets C be
//!             trimmed in this stage only); then KEEP.
//!   KEEP   -- goal = DUAL_KEEP_A in C's plane; the retro / polar ring feed (_feed_retro_update) runs from here.
//! Leaving either mode = RETURN (C's goal = its home orbit, prograde, flat: the same goal step turns it back).
//! A lost C: the stages wait; a new C arriving (the normal refill, untouched) starts again at TURN.
//! Nothing in here pushes anything: it only sets C's goal orbit and the stage; every push is the goal step's lasers.
#![allow(non_snake_case)]
use crate::consts::*;
use crate::np;
use crate::np::{cross3, dot3, norm3};
use crate::rb::Rb;
use crate::value::{V, V3};
use crate::dict;
use crate::pyfmt;


fn d_log(w: &V, s: String) { w.gk("log").push(V::from(s)); }
fn d_alive(w: &V, nm: &str) -> bool { w.gk("ids").contains_str(nm) }

impl Rb {
    /// the DUAL / POLAR state (w["dual"]) or None
    pub fn dual(&self, w: &V) -> V {
        let m = w.g("mode");
        if DUAL_KINDS.iter().any(|k| m.str_eq(k)) { w.g("dual") } else { V::None }
    }

    /// the current DUAL / POLAR stage name ("" outside the modes)
    pub fn dual_stage(&self, w: &V) -> String {
        let d = self.dual(w);
        if d.is_dict() { d.get_or("stage", "").pystr() } else { String::new() }
    }

    /// C's goal velocity still to be gained (|need|), the goal step's own measure; 0 without a goal
    pub fn dual_need_c(&mut self, w: &V) -> f64 {
        if !d_alive(w, "C") { return 0.0; }
        let r = self._form_need(w, &V::s("C"), &V::B(true));
        if r.at(0).is_some() { norm3(r.at(0).v3()) } else { 0.0 }
    }

    /// the goal list for C: a circle of size a in the plane with normal n (None = the ring plane, RETROGRADE)
    fn dual_goal_list(a: f64, n: Option<V3>) -> V {
        let (i, o) = match n {
            None => (180.0, 0.0),
            Some(n) => (np::degrees(n[2].clamp(-1.0, 1.0).acos()), np::pymod(np::degrees(n[0].atan2(-n[1])), 360.0)),
        };
        V::list(vec![V::F(a), V::F(0.0), V::F(i), V::F(o), V::F(0.0)])
    }

    fn dual_set_goal(&mut self, d: &V, a: f64) {
        let n = d.g("plane_n");
        d.set("goal_C", Self::dual_goal_list(a, if n.is_some() { Some(n.v3()) } else { None }));
        d.set("goal_a", V::F(a));
    }

    /// the goals the goal step works in DUAL / POLAR: A + B home (the horseshoe pair), C = the stage's goal
    pub fn dual_forms(&mut self, w: &V) -> V {
        let d = self.dual(w);
        let out = dict! {"A" => "home", "B" => "home"};
        if d.is_dict() && d.g("goal_C").is_some() && d_alive(w, "C") {
            out.set("C", d.gk("goal_C"));
        }
        out
    }

    /// entering DUAL / POLAR (from _mode_set)
    pub fn dual_enter(&mut self, w: &V, mode: &V) {
        let t = self.sim_t(w);
        let polar = mode.str_eq(MODE_POLAR);
        let d = dict! {"stage" => "turn", "t0" => t, "t_stage" => t, "polar" => polar, "plane_n" => V::None,
                       "lane_i" => V::I(0), "m_mark" => V::None, "t_mark" => t, "sweeps" => V::I(0),
                       "passed" => false, "burn_hold" => false};
        w.set("dual", d.clone());
        if polar {
            w.set("polar_sense", V::None);
            self._polar_sense_update(w);
        }
        if d_alive(w, "C") {
            let a = self.dual_a_now(w);
            self.dual_set_goal(&d, a);
            let (r, v) = self.dual_rel(w);
            if cross3(r, v)[2] < 0.0 {                      // C is retrograde already: no turn
                d.set("passed", true);
                d_log(w, format!("{}: C is retrograde already -- no turn", self.dual_name(w)));
            } else {
                d_log(w, format!("{}: TURN -- C's goal = the circle at a {} RETROGRADE; the ships push against its travel, \
                                  until it runs the other way (goal step, lasers only)", self.dual_name(w), pyfmt::fmt(a, ".2f")));
            }
        } else {
            d.set("stage", "wait");
            d_log(w, format!("{}: C is gone -- waiting for a new C", self.dual_name(w)));
        }
    }

    fn dual_name(&self, w: &V) -> String {
        if w.g("mode").str_eq(MODE_POLAR) { "POLAR RING".into() } else { "DUAL RING".into() }
    }

    fn dual_rel(&mut self, w: &V) -> (V3, V3) {
        let p = self._pp(w, &V::s("C")).pt();
        let s = self.part(w, 0).pt();
        (np::sub3(p.xyz(), s.xyz()), np::sub3(p.vxyz(), s.vxyz()))
    }

    /// C's orbit size now (two-body), clamped into the box the goals allow
    fn dual_a_now(&mut self, w: &V) -> f64 {
        let (r, v) = self.dual_rel(w);
        let mu = self.part(w, 0).pt().m + self._pp(w, &V::s("C")).pt().m;
        let inv = 2.0 / np::pymax(norm3(r), 1e-9) - dot3(v, v) / mu;
        let a = if inv > 1e-9 { 1.0 / inv } else { FREE_A_MAX_Q };
        np::pymin(np::pymax(a, self.nogo_floor(FREE_A_MIN_Q)), FREE_A_MAX_Q)
    }

    fn dual_to(&mut self, w: &V, d: &V, stage: &str, a: Option<f64>) {
        let t = self.sim_t(w);
        d.set("stage", stage);
        d.set("t_stage", V::F(t));
        if let Some(a) = a { self.dual_set_goal(d, a); }
        let rf = w.get_or("ring_frac", 1.0).f();
        let rr = w.get_or("ring_retro", 0.0).f();
        let rp = w.get_or("ring_polar", 0.0).f();
        // (the old stage line's shape -- ": PLOW (" etc. -- the harness reads it)
        d_log(w, format!("{}: {} (lane {}; prograde {} %, retro {} %, polar {} %)", self.dual_name(w), stage.to_uppercase(),
            pyfmt::fmt(d.get_or("goal_a", 0.0).f(), ".2f"), pyfmt::fmt(100.0 * (rf - rr - rp), ".0f"),
            pyfmt::fmt(100.0 * rr, ".0f"), pyfmt::fmt(100.0 * rp, ".0f")));
    }

    /// per sim step (from _mode_update): the stage machine. Sets C's goal orbit; pushes nothing.
    pub fn dual_update(&mut self, w: &V) {
        let d = self.dual(w);
        if !d.is_dict() { return; }
        let t = self.sim_t(w);
        let name = self.dual_name(w);
        let stage = d.get_or("stage", "turn").pystr();
        if !d_alive(w, "C") {
            if stage != "wait" {
                d.set("stage", "wait");
                d.set("goal_C", V::None);
                w.set("retro", V::None);
                d_log(w, format!("{name}: C is gone -- the stages wait for a new C"));
            }
            return;
        }
        if stage == "wait" {
            if !w.g("refill_catch").str_eq("C") {             // (the normal refill brings it in; then the turn)
                let a = self.dual_a_now(w);
                d.set("passed", false);
                d.set("plane_n", V::None);
                self.dual_to(w, &d, "turn", Some(a));
            }
            return;
        }
        let (r, v) = self.dual_rel(w);
        let rn = np::pymax(norm3(r), 1e-9);
        let mu = self.part(w, 0).pt().m;
        let pm = self._pp(w, &V::s("C")).pt().m;
        let mtv = self.mass_target(&V::s("C"));
        let ratio = if mtv.truthy() { pm / mtv.f() } else { 1.0 };
        let rf = w.get_or("ring_frac", 1.0).f();
        let pro = rf - w.get_or("ring_retro", 0.0).f();
        let a_now = 1.0 / np::pymax(2.0 / rn - dot3(v, v) / mu, 1e-6);
        let vr = dot3(v, r) / rn;
        let need = self.dual_need_c(w);
        let at_goal = |goal_a: f64| (a_now - goal_a).abs() < DUAL_LIFT_TOL && vr.abs() < DUAL_CIRC_VR;
        let ga = d.get_or("goal_a", a_now).f();
        match stage.as_str() {
            "turn" => {
                let lz = cross3(r, v)[2];
                if !d.g("passed").truthy() && lz < 0.0 {
                    d.set("passed", true);
                    d_log(w, format!("{name}: C through standstill at r {} -- retrograde now", pyfmt::fmt(rn, ".2f")));
                }
                if lz < 0.0 && need < GOAL_TURN_DONE {
                    w.set("retro", "C");
                    let share = if w.g("mode").str_eq(MODE_POLAR) { w.get_or("ring_polar_dom", 0.0).f() } else { w.get_or("ring_retro", 0.0).f() };
                    let rescue = rf > 0.0 && share / rf >= DUAL_RESCUE_SHARE;
                    d_log(w, format!("{name}: C caught retrograde at r {} after {} su (C {} % of its design mass){}",
                        pyfmt::fmt(rn, ".2f"), pyfmt::fmt(t - d.gk("t_stage").f(), ".1f"), pyfmt::fmt(100.0 * ratio, ".0f"),
                        if rescue { " -- the ring is mostly turned already: straight to KEEP" } else { "" }));
                    if rescue {
                        if d.g("polar").truthy() { d.set("swing_to", "keep"); self.dual_swing(w, &d, DUAL_KEEP_A); }
                        else { self.dual_to(w, &d, "keep", Some(DUAL_KEEP_A)); }
                    } else {
                        d.set("lane_i", V::I(0));
                        d.set("m_mark", V::None);
                        self.dual_to(w, &d, "plow", Some(DUAL_PLOW_LANES[0]));
                    }
                }
            }
            "plow" => {
                if !at_goal(ga) {                              // (on the way to the lane: no stall counting)
                    d.set("m_mark", V::None);
                    return;
                }
                if d.g("m_mark").is_none() { d.set("m_mark", V::F(pm)); d.set("t_mark", V::F(t)); }
                let mt = if mtv.truthy() { mtv.f() } else { pm };
                let mut done = ratio >= DUAL_FAT || pro < DUAL_INNER_MIN;
                if !done && t - d.gk("t_mark").f() > DUAL_STALL_T {
                    let stalled = pm - d.gk("m_mark").f() < DUAL_STALL_DM * mt;
                    d.set("m_mark", V::F(pm));
                    d.set("t_mark", V::F(t));
                    if stalled {
                        let li = d.gk("lane_i").i() as usize;
                        if li + 1 < DUAL_PLOW_LANES.len() {
                            d.set("lane_i", V::I(li as i64 + 1));
                            d.set("m_mark", V::None);
                            d_log(w, format!("{name}: lane {} swept (C {} %) -- plowing lane {}", pyfmt::fmt(DUAL_PLOW_LANES[li], ".2f"),
                                pyfmt::fmt(100.0 * ratio, ".0f"), pyfmt::fmt(DUAL_PLOW_LANES[li + 1], ".2f")));
                            self.dual_set_goal(&d, DUAL_PLOW_LANES[li + 1]);
                        } else {
                            done = ratio >= self.TRIM_HI + 0.5;
                        }
                    }
                }
                if done {
                    d_log(w, format!("{name}: plow done, C at {} % of its design mass (prograde {} %) -- lifting it to the burn lane",
                        pyfmt::fmt(100.0 * ratio, ".0f"), pyfmt::fmt(100.0 * pro, ".0f")));
                    self.dual_to(w, &d, "lift", Some(DUAL_BURN_A));
                }
            }
            "lift" => {
                if at_goal(ga) {
                    if d.g("polar").truthy() && d.g("plane_n").is_none() {
                        d.set("swing_to", "burn");
                        self.dual_swing(w, &d, DUAL_BURN_A);
                    } else {
                        self.dual_to(w, &d, "burn", None);
                    }
                }
            }
            "swing" => {
                let n = d.gk("plane_n");
                let al = self._plane_align(&n, &V::from(r), &V::from(v)).f();
                if al > POLAR_ALIGN.cos() && vr.abs() < 3.0 * DUAL_CIRC_VR {
                    self._plane_set(w, &V::s("C"), &n);
                    let nxt = d.get_or("swing_to", "burn").pystr();
                    let wd = self._polar_word(w);
                    d_log(w, format!("POLAR RING: C is in the polar plane (orbit a {}, {} % of its design mass, {}) -- {}",
                        pyfmt::fmt(a_now, ".2f"), pyfmt::fmt(100.0 * ratio, ".0f"), wd, nxt.to_uppercase()));
                    let a = if nxt == "keep" { Some(DUAL_KEEP_A) } else { None };
                    self.dual_to(w, &d, &nxt, a);
                }
            }
            "burn" => {
                if w.g("mode_trim").is_none() && ratio <= self.TRIM_HI {
                    self.dual_to(w, &d, "keep", Some(DUAL_KEEP_A));
                }
            }
            "keep" => {
                // (the old KEEP's hold: no trim and no new feed while C is clearly off its keep orbit)
                if !d.g("burn_hold").truthy() && need > DUAL_FEED_C_HI && w.g("feed").og("retro").is_none() {
                    d.set("burn_hold", true);
                } else if d.g("burn_hold").truthy() && need < DUAL_FEED_C_LO {
                    d.set("burn_hold", false);
                }
                self._feed_retro_update(w, &V::B(true));
            }
            _ => {}
        }
    }

    /// SWING (POLAR): C's goal = a circle of size a in the polar plane, in the polar ring's sense
    fn dual_swing(&mut self, w: &V, d: &V, a: f64) {
        let n = self._polar_n(w).v3();
        d.set("plane_n", V::from(n));
        self.dual_to(w, d, "swing", Some(a));
    }
}
