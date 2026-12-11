#![allow(unused_imports, unused_variables, unused_mut, unreachable_code)]
use crate::rb::{Api, Rb};
use crate::value::{V, V3};
use crate::consts::*;
use crate::np;
use crate::pyfmt;
use crate::{dict, list, tup};
use std::f64::consts::PI;

// ---------------------------------------------------------------- private helpers (p04_)
/// `x in (tuple of str)` for a V that may be None / non-str
fn p04_in(x: &V, set: &[&str]) -> bool {
    match x { V::S(s) => set.iter().any(|t| **s == **t), _ => false }
}
/// _cross(a, b) on numpy float64 (multiply, then subtract; no fma)
fn p04_cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
/// _clip(v, lim)
fn p04_clip(v: V3, lim: f64) -> V3 {
    let n = np::norm3(v);
    if n > lim { np::scale3(v, lim / n) } else { v }
}
/// _wrap(a)
fn p04_wrap(a: f64) -> f64 { np::pymod(a + PI, 2.0 * PI) - PI }
/// _free_clamp on floats; q_min = FREE_A_MIN_Q (hole world: NOGO_R -- Rb::p04_qmin)
fn p04_clamp(g: [f64; 5], q_min: f64) -> [f64; 5] {
    let [a, e, i, O, om] = g;
    let e = np::pymin(np::pymax(e, 0.0), FREE_E_MAX);
    let a = np::pymin(np::pymax(a, q_min / (1.0 - e)), FREE_A_MAX_Q / (1.0 + e));
    [a, e, np::pymin(np::pymax(i, 0.0), 180.0), np::pymod(O, 360.0), np::pymod(om, 360.0)]
}
fn p04_g5(g: &V) -> [f64; 5] { [g.atf(0), g.atf(1), g.atf(2), g.atf(3), g.atf(4)] }
fn p04_list5(g: [f64; 5]) -> V { V::list(g.iter().map(|x| V::F(*x)).collect()) }
/// _form_frame(g) -> (p, q, n)
pub(crate) fn p04_frame(g: &V) -> (V3, V3, V3) {
    let i = np::radians(g.atf(2));
    let O = np::radians(g.atf(3));
    let om = np::radians(g.atf(4));
    let n = [i.sin() * O.sin(), -i.sin() * O.cos(), i.cos()];
    let l = [O.cos(), O.sin(), 0.0];
    let p = np::add3(np::scale3(l, om.cos()), np::scale3(p04_cross(n, l), om.sin()));
    (p, p04_cross(n, p), n)
}
fn p04_sel_lbl(sel: &V) -> String { if sel.str_eq("AB") { "A+B".to_string() } else { sel.pystr() } }
/// sel[0] of a selection string
fn p04_sel0(sel: &V) -> V { sel.at(0) }
/// team.update(target=.., mode=.., cls=.., dir=None, [t0=..,] J=0.0, dm=0.0, prevS={})
fn p04_team(tm: &V, target: V, mode: V, cls: V, t0: Option<f64>) {
    let mut kv: Vec<(&str, V)> = vec![("target", target), ("mode", mode), ("cls", cls), ("dir", V::None)];
    if let Some(t) = t0 { kv.push(("t0", V::F(t))); }
    kv.push(("J", V::F(0.0)));
    kv.push(("dm", V::F(0.0)));
    kv.push(("prevS", V::new_dict()));
    tm.upd(&kv);
}
fn p04_log(w: &V, s: String) { w.gk("log").push(V::from(s)); }
fn p04_has_sim(w: &V) -> bool { !w.gk("sim").is_none() }
fn p04_in_ids(w: &V, nm: &V) -> bool { w.gk("ids").contains(nm) }

impl Rb {
    /// FREE goals' lowest periapsis: FREE_A_MIN_Q, NOGO_R in the hole world (sim/hole.rs)
    fn p04_qmin(&self) -> f64 { self.nogo_floor(FREE_A_MIN_Q) }
    fn p04_rel(&mut self, w: &V, nm: &V) -> (V3, V3) {
        let t = self._rel(w, nm);
        (t.at(0).v3(), t.at(1).v3())
    }
    fn p04_m(&mut self, w: &V, nm: &V) -> f64 { self._pp(w, nm).pt().m }

    /// `def _mode_set(w, mode, target=None):`  (reference line 2583)
    /// Change only the pair's TARGET BAND (and the coast flag); the world, bodies and clocks are untouched.
    pub fn _mode_set(&mut self, w: &V, mode: &V, target: &V) -> V {
        let old = w.get_or("mode", MODE_NORMAL);
        let mut mode: V = mode.clone();
        if p04_in(&mode, REMOVED_MODES) {
            p04_log(w, format!("MODE {} was removed (2026-11-05) -- normal", mode.pystr()));
            mode = V::s(MODE_NORMAL);
        }
        let star = { let s = w.g("star"); if s.truthy() { s } else { V::new_dict() } };
        let vC = V::s("C");
        // (2026-12-07: leaving DUAL / POLAR = RETURN -- C's home goal, prograde and flat, turns it back on the goal step;
        //  the old POLAR "unswing" through the star machinery is gone)
        if p04_in(&old, DUAL_KINDS) && !p04_in(&mode, DUAL_KINDS) && w.g("feed").og("retro").truthy() {
            self._feed_retro_end(w, &V::from(format!("{} left", HUD_NAMES().get_or(old.clone(), old.clone()).pystr())));
        }
        if p04_in(&old, STAR_KINDS) && !(p04_in(&mode, STAR_KINDS) || mode.str_eq(MODE_FREE)) && p04_has_sim(w)
            && p04_in_ids(w, &vC) && w.g("mode_resume").is_none()
            && { let (r, v) = self.p04_rel(w, &vC); p04_cross(r, v)[2] < 0.0 } && !star.g("abort").truthy()
        {
            if star.g("exit_to").truthy() {
                star.set("exit_to", mode.clone());
                return V::None;
            }
            if w.g("refill_catch").str_eq("C") {
                w.set("refill_catch", V::None);
            }
            let tz = -star.get_or("tz", 1.0).f();
            star.upd(&[("phase", V::s("brake")), ("sense", V::F(1.0)), ("tz", V::F(tz)), ("deep", V::B(false)),
                       ("allow", V::B(false)), ("last_check", V::F(-1e9)), ("plan", V::None), ("exit_to", mode.clone()),
                       ("dual", V::B(false)), ("stage", V::None), ("a_hold", V::None)]);
            if self.HOLE_WORLD {                             // the BRAKE-THROUGH's own flags (p05_hole_brake_update)
                star.upd(&[("turning", V::B(false)), ("armed", V::B(false)), ("lz0", V::None), ("turned", V::B(false)),
                    ("dipped", V::B(false)), ("rose", V::B(false)), ("blocked", V::B(false))]);
                if star.has("ff") || star.has("ffw") {          // (THE FAR FLIP: a new sling plans its own)
                    star.upd(&[("ff", V::None), ("ffw", V::None)]);
                }
            }
            w.set("star", star.clone());
            let t = self.sim_t(w);
            p04_team(&w.gk("team"), V::s("C"), V::s("star"), V::s("star"), Some(t));
            p04_log(w, format!("STAR SLING: C is retrograde -- one more sling to catch it PROGRADE, then {}", mode.pystr()));
            return V::None;
        }
        if !p04_in(&mode, STAR_KINDS) && w.g("mode_resume").is_none() {
            w.set("retro", V::None);
            self._plane_set(w, &vC, &V::None);
        }
        if mode.str_eq(MODE_NORMAL) && (p04_in(&old, FORM_MODES) || p04_in(&old, DUAL_KINDS)) && p04_has_sim(w) {
            mode = V::s(MODE_RETURN);
        }
        if !p04_in(&mode, DUAL_KINDS) {
            w.set("dual", V::None);
        }
        let f = w.g("farm");
        if old.str_eq(MODE_FARM) && !mode.str_eq(MODE_FARM) && f.truthy() && f.g("nuke").truthy() {
            let nm = f.gk("nuke");
            let live = p04_in_ids(w, &nm) || w.gk("nukes").contains(&nm);
            w.gk("nukes").pop(nm.clone());
            if p04_in_ids(w, &nm) {
                let k = self.id_index(w, &nm);
                self.sim_remove(w, k);
                w.gk("ids").remove_item(&nm);
            }
            if live {
                p04_log(w, format!("REFILL: charge {} scuttled with the abort", nm.pystr()));
            }
        }
        w.set("coast", V::B(false));
        if mode.str_eq(MODE_NORMAL) {
            w.set("mode_c_lo", V::F(PAIR_C_LO));
            w.set("mode_c_hi", V::F(PAIR_C_HI));
            w.set("mode_seen", V::B(false));
        } else if p04_in(&mode, DUAL_KINDS) {
            if !p04_has_sim(w) {
                return V::None;
            }
            w.set("mode", mode.clone());                     // (dual_enter reads the mode)
            self.dual_enter(w, &mode);
            p04_team(&w.gk("team"), V::None, V::None, V::None, None);
        } else if p04_in(&mode, STAR_KINDS) {
            w.set("retro", V::None);
            let t0 = if p04_has_sim(w) { self.sim_t(w) } else { 0.0 };
            w.set("star", dict! {"phase" => "brake", "allow" => false, "last_check" => -1e9, "plan" => V::None,
                "t0" => t0, "sense" => -1.0, "tz" => 1.0, "n" => V::I(0),
                "dual" => p04_in(&mode, DUAL_KINDS), "polar" => mode.str_eq(MODE_POLAR), "stage" => V::None, "a_hold" => V::None});
            self._plane_set(w, &vC, &V::None);
            if mode.str_eq(MODE_POLAR) {                     // 2026-11-21 POLAR SENSE: measured afresh
                w.set("polar_sense", V::None);
                self._polar_sense_update(w);
            }
            if p04_in(&mode, DUAL_KINDS) && p04_has_sim(w) && p04_in_ids(w, &vC) {
                let (r, v) = self.p04_rel(w, &vC);
                if p04_cross(r, v)[2] < 0.0 && np::hypot2(r[0], r[1]) >= STAR_FLAT_R {
                    w.set("retro", "C");
                    let t = self.sim_t(w);
                    w.gk("star").upd(&[("phase", V::s("hold")), ("allow", V::B(true)), ("t_hold", V::F(t))]);
                    let polar = mode.str_eq(MODE_POLAR);
                    let rf = w.get_or("ring_frac", 1.0).f();
                    let share = w.get_or(if polar { "ring_polar_dom" } else { "ring_retro" }, 0.0).f();
                    let rescue = rf > 0.0 && share / rf >= DUAL_RESCUE_SHARE;
                    w.gk("star").set("swing_to", "keep");
                    let st = w.gk("star");
                    let stage = if rescue { if polar { "swing" } else { "keep" } } else { "plow" };
                    self._dual_stage(w, &st, &V::s(stage), &V::None);
                    let mut msg = format!("{}: C is retrograde already -- holding, no sling", HUD_NAMES().gk(mode.clone()).pystr());
                    if rescue {
                        msg += &format!(" (ring {} % {}: straight to KEEP)", pyfmt::fmt(100.0 * share / rf, ".0f"),
                                        if polar { "polar" } else { "retrograde" });
                    }
                    p04_log(w, msg);
                }
            }
            let t0 = if p04_has_sim(w) { self.sim_t(w) } else { 0.0 };
            p04_team(&w.gk("team"), V::s("C"), V::s("star"), V::s("star"), Some(t0));
        } else if mode.str_eq(MODE_FARM) {
            let slot = if target.is_some() && !p04_in_ids(w, target) { target.clone() } else { self.refill_slot(w) };
            if slot.is_none() {
                p04_log(w, "REFILL: all three moons are alive -- no slot to fill".to_string());
                return V::None;
            }
            if !p04_has_sim(w) {
                return V::None;
            }
            let t = self.sim_t(w);
            let lt = self.lift_target(w, &slot);
            let phi = self._lift_phase(w, &lt, &V::F(1.0), &V::B(false), &V::None);
            w.set("farm", dict! {"phase" => "launch", "slot" => slot.clone(), "t0" => t, "phi" => phi,
                "launcher" => V::None, "nuke" => V::None});
            p04_team(&w.gk("team"), V::None, V::None, V::None, None);
        } else if mode.str_eq(MODE_ROSETTE) {
            if !p04_has_sim(w) {
                return V::None;
            }
            let t = self.sim_t(w);
            w.set("rosette", dict! {"phase" => "drop", "t0" => t});
            p04_team(&w.gk("team"), V::None, V::None, V::None, None);
        } else if p04_in(&mode, TRACK_MODES) {
            if !p04_has_sim(w) {
                return V::None;
            }
            let t = self.sim_t(w);
            w.set("form", dict! {"kind" => mode.clone(), "t0" => t, "assign" => V::new_dict(), "lock" => false, "locks" => V::I(0)});
            if mode.str_eq(MODE_FREE) {
                if w.pop_or("free_resume", false).truthy() && w.g("free_goals").truthy() {
                    p04_log(w, "FREE: resumed -- the stored goal orbits are kept".to_string());
                } else {
                    self.free_enter(w);
                }
            }
            p04_team(&w.gk("team"), V::None, V::None, V::None, None);
        }
        if !mode.str_eq(MODE_FREE) && w.g("feed").og("free").truthy() {
            self._feed_free_end(w, &V::from(format!("FREE left for {} -- the feed is dropped", mode.pystr())));
        }
        if !p04_in(&mode, TRACK_MODES) {
            w.set("form", V::None);
        }
        if !mode.str_eq(MODE_FARM) {
            w.set("farm", V::None);
        }
        if !mode.str_eq(MODE_ROSETTE) {
            w.set("rosette", V::None);
        }
        w.set("mode", mode.clone());
        let t0 = if p04_has_sim(w) { self.sim_t(w) } else { 0.0 };
        w.set("mode_t0", t0);
        let tm = w.gk("team");
        if !p04_in(&mode, STAR_KINDS) && tm.g("target").is_some() {
            tm.set("target", V::None);
            tm.set("mode", V::None);
        }
        let mut msg = format!("MODE {} -> {}", old.pystr(), mode.pystr());
        if mode.str_eq(MODE_STAR) { msg += ", brake C then catch retrograde"; }
        if p04_in(&mode, FORM_MODES) { msg += ", ships hold the goal orbits (tracker)"; }
        if mode.str_eq(MODE_RETURN) { msg += ", the tracker flies the moons home first"; }
        if mode.str_eq(MODE_FARM) { msg += &format!(", manual star lift for {}", w.gk("farm").gk("slot").pystr()); }
        if mode.str_eq(MODE_ROSETTE) { msg += ", A lead / B,C at 120/240 deg"; }
        p04_log(w, msg);
        V::None
    }

    /// `def _mode_update(w):`  (reference line 2716)
    /// Remote mode state machine. Only the target band changes; the same integrator and ships do the work.
    pub fn _mode_update(&mut self, w: &V) -> V {
        self.tr("_mode_update", w);
        if !p04_has_sim(w) {
            return V::None;
        }
        self._feed_retro_check(w);
        self._ring_upkeep(w);
        let mode = w.get_or("mode", MODE_NORMAL);
        if p04_in(&mode, DUAL_KINDS) {                       // (2026-12-07: C's goal per stage, sim/dual.rs)
            self.dual_update(w);
            return V::None;
        }
        if p04_in(&mode, STAR_KINDS) {
            self._star_update(w);
            return V::None;
        }
        if p04_in(&mode, TRACK_MODES) {
            self._form_update(w);
            return V::None;
        }
        if mode.str_eq(MODE_FARM) {
            self._farm_update(w);
            return V::None;
        }
        if mode.str_eq(MODE_ROSETTE) {
            self._rosette_update(w);
            return V::None;
        }
        let ps = self.pair_state(w);
        if ps.is_none() {
            if !mode.str_eq(MODE_NORMAL) {
                p04_log(w, "MODE aborted: a pair moon is gone".to_string());
                self._mode_set(w, &V::s(MODE_NORMAL), &V::None);
            }
            return V::None;
        }
        V::None
    }

    /// `def _ring_upkeep(w):`  (reference line 2752)
    pub fn _ring_upkeep(&mut self, w: &V) -> V {
        let md = w.get_or("mode", MODE_NORMAL);
        let pz = w.g("mode_resume");
        if pz.is_some() {
            if w.g("feed").is_some() {
                pz.set("fed", true);
            } else if md.str_eq(MODE_NORMAL) && !w.g("sys_req").truthy()
                && (pz.gk("fed").truthy() || self.sim_t(w) - pz.gk("t0").f() > PAUSE_MAX)
            {
                w.set("mode_resume", V::None);
                let t = self.sim_t(w);
                w.set("resume_t", t);
                w.set("sys_req", dict! {"want" => pz.gk("mode"), "left" => false});
                if pz.gk("mode").str_eq(MODE_FREE) {
                    w.set("free_resume", true);
                }
                p04_log(w, format!("UPKEEP: ring {} (RING {} %) -- back to {}",
                    if pz.gk("fed").truthy() { "fed" } else { "wait over" },
                    pyfmt::fmt(w.get_or("ring_frac", 1.0).f() * 100.0, ".0f"), pz.gk("mode").pystr()));
            }
            return V::None;
        }
        if p04_in(&md, UPKEEP_MODES) && w.g("mode_trim").is_none()
            && w.get_or("ring_frac", 1.0).f() - w.get_or("ring_retro", 0.0).f() < self.RING_PAUSE
            && !p04_in(&md, DUAL_KINDS)
            && !(md.str_eq(MODE_FREE) && FREE_FEED)
            && self.sim_t(w) - w.get_or("resume_t", -1e9).f() > RESUME_HOLD
            && !(p04_in(&md, STAR_KINDS) && p04_in(&w.g("star").og("phase"), &["plunge", "catch"]))
            && !w.g("star").og("ff").truthy()                 // (THE FAR FLIP under way: C is out on its long path)
        {
            let t = self.sim_t(w);
            w.set("mode_resume", dict! {"mode" => md.clone(), "t0" => t, "fed" => false});
            w.set("sys_req", dict! {"want" => MODE_NORMAL, "left" => false});
            p04_log(w, format!("UPKEEP: RING {} % -- {} pauses for a ring feed",
                pyfmt::fmt(w.get_or("ring_frac", 1.0).f() * 100.0, ".0f"), md.pystr()));
        }
        V::None
    }

    /// `def _mode_upkeep(w):`  (reference line 2785)
    pub fn _mode_upkeep(&mut self, w: &V) -> V {
        self.tr("_mode_upkeep", w);
        let md = w.get_or("mode", MODE_NORMAL);
        let tm = w.gk("team");
        let cur = w.g("mode_trim");
        if !p04_in(&md, UPKEEP_MODES) || !p04_has_sim(w) {
            w.set("mode_trim", V::None);
            return V::B(false);
        }
        let dz = self._danger_moons(w);
        if dz.truthy() {
            if cur.is_some() {
                w.set("mode_trim", V::None);
                // min(dz, key=dz.get): the first key with the smallest value
                let mut best: Option<(V, f64)> = None;
                for (k, v) in dz.items() {
                    let x = v.f();
                    if best.as_ref().map(|b| x < b.1).unwrap_or(true) { best = Some((k, x)); }
                }
                p04_log(w, format!("UPKEEP yields: {} is heading for the star -- the team rescues it first", best.unwrap().0.pystr()));
            }
            return V::B(false);
        }
        if cur.is_some() {
            if p04_in_ids(w, &cur) && tm.g("mode").str_eq("trim") && tm.g("target") == cur {
                if p04_in(&cur, PAIR) && self.pair_busy(w).truthy() {
                    w.set("mode_trim", V::None);
                    p04_team(&tm, V::None, V::None, V::None, None);
                    let th = self.pair_state(w).at(1).f();
                    p04_log(w, format!("UPKEEP pauses the trim of {}: the pair is inside its swap window ({} deg apart)",
                        cur.pystr(), pyfmt::fmt(np::degrees(th), ".0f")));
                    return V::B(false);
                }
                return V::B(true);
            }
            w.set("mode_trim", V::None);
            p04_team(&tm, V::None, V::None, V::None, None);
            p04_log(w, format!("UPKEEP done: {} goes on", md.pystr()));
            return V::B(false);
        }
        if p04_in(&md, STAR_KINDS) && w.g("star").og("phase").str_eq("catch") {
            return V::B(false);
        }
        if w.g("feed").og("retro").truthy() {
            return V::B(false);
        }
        if w.g("star").og("phase").str_eq("refill") {
            return V::B(false);
        }
        let dd = self.dual(w);
        let dstage = self.dual_stage(w);
        if dstage == "keep" && dd.g("burn_hold").truthy() {
            return V::B(false);
        }
        if !SHIPS.iter().all(|sn| p04_in_ids(w, &V::s(sn))) {
            return V::B(false);
        }
        if p04_in(&md, DUAL_KINDS) && self._pair_off(w).truthy() {
            return V::B(false);
        }
        if tm.g("mode").str_eq("fix") && p04_in(&tm.g("target"), PAIR) && p04_in_ids(w, &tm.g("target"))
            && self.pair_over_budget(w).is_none()
        {
            return V::B(false);
        }
        let dropped = w.get_or("trim_drop_t", V::new_dict());
        let busy = self.pair_busy(w);
        let mut fat: Vec<V> = Vec::new();
        for n in w.gk("ids").iter_vec() {
            if !self.kind(&n).str_eq("moon") { continue; }
            let mt = self.mass_target(&n);
            if !mt.truthy() { continue; }
            if !(self.p04_m(w, &n) > self.TRIM_HI * mt.f()) { continue; }
            if !(self.sim_t(w) - dropped.get_or(n.clone(), -1e9).f() > TRIM_RETRY) { continue; }
            if busy.truthy() && p04_in(&n, PAIR) { continue; }
            fat.push(n);
        }
        // DUAL / POLAR (sim/dual.rs): C is trimmed in BURN, and in KEEP once it is well over the band (DUAL_KEEP_TRIM_HI)
        // while it holds its keep orbit -- never in the turn, the plow, the lift or the swing (the plow fattens it on purpose)
        let vC = V::s("C");
        let keep_fat = dstage == "keep" && !dd.g("burn_hold").truthy()
            && p04_in_ids(w, &vC) && self.mass_target(&vC).truthy()
            && { let m = self.p04_m(w, &vC); m > DUAL_KEEP_TRIM_HI * self.mass_target(&vC).f() };
        if p04_in(&md, DUAL_KINDS) && !(dstage == "burn" || keep_fat) {
            fat.retain(|n| !n.str_eq("C"));
        }
        let over = if busy.truthy() { V::None } else { self.pair_over_budget(w) };
        if over.is_some() && self.sim_t(w) - dropped.get_or(over.clone(), -1e9).f() > TRIM_RETRY {
            fat = vec![over];
        }
        if fat.is_empty() {
            return V::B(false);
        }
        let mut T: Option<(V, f64)> = None;
        for n in fat.iter() {
            let x = self.p04_m(w, n) / self.mass_target(n).f();
            if T.as_ref().map(|b| x > b.1).unwrap_or(true) { T = Some((n.clone(), x)); }
        }
        let T = T.unwrap().0;
        w.set("mode_trim", T.clone());
        let t = self.sim_t(w);
        p04_team(&tm, T.clone(), V::s("trim"), V::s("trim"), Some(t));
        let pct = self.p04_m(w, &T) / self.mass_target(&T).f() * 100.0;
        p04_log(w, format!("UPKEEP in {}: {} at {} % of its design mass -- trimming it back to {} %, the formation waits",
            md.pystr(), T.pystr(), pyfmt::fmt(pct, ".0f"), pyfmt::fmt(self.TRIM_LO * 100.0, ".0f")));
        V::B(true)
    }

    /// `def _c_min_mass(w):`  (reference line 2857)
    pub fn _c_min_mass(&mut self, w: &V) -> V {
        V::F(MIN_MASS)
    }

    /// `def mode_press(w, kind):`  (reference line 2862)
    pub fn mode_press(&mut self, w: &V, kind: &V) -> V {
        let m = w.get_or("mode", MODE_NORMAL);
        if w.g("mode_resume").is_some() {
            p04_log(w, format!("UPKEEP: {} will not resume (button pressed)", w.gk("mode_resume").gk("mode").pystr()));
            w.set("mode_resume", V::None);
        }
        if kind.str_eq(MODE_STAR) && self.HOLE_WORLD {
            p04_log(w, "STAR SLING: no star here (the centre is a hole) -- button ignored".to_string());
        } else if p04_in(kind, DUAL_KINDS) {                 // (2026-12-07: through the request path, as FREE / NORMAL)
            if !p04_in_ids(w, &V::s("C")) {
                p04_log(w, format!("{}: C is gone -- button ignored", HUD_NAMES().get_or(kind.clone(), kind.clone()).pystr()));
            } else {
                w.set("sys_req", dict! {"want" => kind.clone(), "left" => false});
                p04_log(w, format!("MODE request -> {}", kind.pystr()));
            }
        } else if p04_in(kind, STAR_KINDS) {
            if !m.str_eq(MODE_NORMAL) {
                p04_log(w, "STAR SLING: button ignored -- press NORMAL first".to_string());
            } else if !p04_in_ids(w, &V::s("C")) {
                p04_log(w, "STAR SLING: C is gone -- nothing to brake".to_string());
            } else {
                self._mode_set(w, kind, &V::None);
            }
        } else if kind.str_eq(MODE_FREE) {
            if p04_in(&m, &[MODE_FARM, MODE_RETURN]) {
                p04_log(w, format!("FREE: waiting -- {} is running", m.pystr()));
                w.set("sys_req", dict! {"want" => kind.clone(), "left" => true});
            } else {
                w.set("sys_req", V::None);
                self._mode_set(w, kind, &V::None);
            }
        } else if kind.str_eq(MODE_FARM) {
            p04_log(w, "REFILL: no manual button any more (2026-11-05) -- the ships refill on their own".to_string());
        } else if p04_in(kind, REMOVED_MODES) {
            p04_log(w, format!("MODE {}: removed (2026-11-05 MODE STRIP) -- button ignored", kind.pystr()));
        } else if p04_in(kind, &[MODE_NORMAL, MODE_ROSETTE]) || p04_in(kind, FORM_MODES) {
            w.set("sys_req", dict! {"want" => kind.clone(), "left" => false});
            p04_log(w, format!("MODE request -> {}", kind.pystr()));
        }
        V::None
    }

    /// `def _ovt_state(w):`  (reference line 2896)
    pub fn _ovt_state(&mut self, w: &V) -> V {
        let st = self.part(w, 0).xyz();
        let ra = np::sub3(self._pp(w, &V::s(PAIR[0])).xyz(), st);
        let rb = np::sub3(self._pp(w, &V::s(PAIR[1])).xyz(), st);
        let phi = np::pymod(ra[1].atan2(ra[0]) - rb[1].atan2(rb[0]) + PI, 2.0 * PI) - PI;
        let a0 = self._orbit_a(w, &V::s(PAIR[0])).at(0).f();
        let a1 = self._orbit_a(w, &V::s(PAIR[1])).at(0).f();
        tup![phi, a0 - a1]
    }

    /// `def _farm_update(w):`  (reference line 2906)
    pub fn _farm_update(&mut self, w: &V) -> V {
        let f = w.g("farm");
        if !p04_has_sim(w) || f.is_none() {
            self._mode_set(w, &V::s(MODE_NORMAL), &V::None);
            return V::None;
        }
        let slot = f.gk("slot");
        let t = self.sim_t(w);
        if p04_in_ids(w, &slot) {
            p04_log(w, format!("REFILL: {} is back -- the normal team takes the catch (lasers only)", slot.pystr()));
            self._mode_set(w, &V::s(MODE_NORMAL), &V::None);
            w.set("refill_catch", slot.clone());
            p04_team(&w.gk("team"), slot.clone(), V::s("fix"), V::s("shape"), Some(t));
            return V::None;
        }
        // 2026-11-25 HOLE WORLD: the body ARRIVES FROM OUTSIDE (p03_world lift_star), so nobody has to fire a charge at the
        // hole to "lift" it. The old trigger sent a ship to the middle; with the team brain (which keeps out of the no-go
        // zone) that never happened: "REFILL: timed out", no feed moon, the ring ran empty. Now the arrival starts at once.
        if self.arrivals_on() {                          // (phone-flight: ARRIVALS = the same in the plain world)
            // (a short wait first, as the charge's flight used to give: right after a world starts the ring's grain count
            //  is not read back yet and the arrival would be refused as "no room in the ring")
            if t - f.gk("t0").f() < 3.0 || w.g("ring_alive").is_none() { return V::None; }
            let r = self.lift_star(w, &slot, &V::None);
            if r.is_none() {
                p04_log(w, "REFILL: no body can arrive now -- back to normal".to_string());
                self._mode_set(w, &V::s(MODE_NORMAL), &V::None);
            }
            return V::None;
        }
        if f.g("phase").str_eq("shot") && !p04_in_ids(w, &f.g("nuke")) {
            p04_log(w, "REFILL: charge missed the star -- no moon lifted (press REFILL to try again)".to_string());
            self._mode_set(w, &V::s(MODE_NORMAL), &V::None);
            return V::None;
        }
        if t - f.gk("t0").f() > FARM_TIMEOUT {
            p04_log(w, "REFILL: timed out -- back to normal".to_string());
            self._mode_set(w, &V::s(MODE_NORMAL), &V::None);
        }
        V::None
    }

    /// `def _rosette_update(w):`  (reference line 2930)
    pub fn _rosette_update(&mut self, w: &V) -> V {
        let f = w.g("rosette");
        if !p04_has_sim(w) || f.is_none() {
            self._mode_set(w, &V::s(MODE_NORMAL), &V::None);
            return V::None;
        }
        if !["A", "B", "C"].iter().all(|n| p04_in_ids(w, &V::s(n))) {
            p04_log(w, "ROSETTE aborted: A/B/C must all be present".to_string());
            self._mode_set(w, &V::s(MODE_NORMAL), &V::None);
            return V::None;
        }
        let st = self.part(w, 0).xyz();
        let ra = np::sub3(self._pp(w, &V::s("A")).xyz(), st);
        let rb = np::sub3(self._pp(w, &V::s("B")).xyz(), st);
        let rc = np::sub3(self._pp(w, &V::s("C")).xyz(), st);
        let ta = ra[1].atan2(ra[0]);
        let _rA = np::norm3(ra);
        let (rB, rC) = (np::norm3(rb), np::norm3(rc));
        let wrap = |a: f64| np::pymod(a + PI, 2.0 * PI) - PI;
        let eB = wrap(rb[1].atan2(rb[0]) - (ta + ROSETTE_ANG));
        let eC = wrap(rc[1].atan2(rc[0]) - (ta + 2.0 * ROSETTE_ANG));
        if f.g("phase").str_eq("drop") {
            if (rC - ROSETTE_A).abs() < ROSETTE_R_TOL {
                f.set("phase", "phase");
                p04_log(w, format!("ROSETTE: C is in the lane (r {}); phasing B/C around A", pyfmt::fmt(rC, ".2f")));
            }
        } else if f.g("phase").str_eq("phase") {
            if (rB - ROSETTE_A).abs() < ROSETTE_R_TOL && (rC - ROSETTE_A).abs() < ROSETTE_R_TOL
                && eB.abs() < ROSETTE_PHASE_TOL && eC.abs() < ROSETTE_PHASE_TOL
            {
                f.set("phase", "lock");
                p04_log(w, format!("ROSETTE LOCK: A lead, B {} deg, C {} deg from target",
                    pyfmt::fmt(np::degrees(eB), "+.1f"), pyfmt::fmt(np::degrees(eC), "+.1f")));
            }
        }
        if !f.g("phase").str_eq("lock") && self.sim_t(w) - f.gk("t0").f() > ROSETTE_TIMEOUT {
            p04_log(w, "ROSETTE: timed out; back to normal".to_string());
            self._mode_set(w, &V::s(MODE_NORMAL), &V::None);
        }
        V::None
    }

    /// `def _wrap(a):`  (reference line 2971)
    pub fn _wrap(&mut self, a: &V) -> V {
        V::F(p04_wrap(a.f()))
    }

    /// `def _forms(w, kind):`  (reference line 2991)
    pub fn _forms(&mut self, w: &V, kind: &V) -> V {
        if kind.str_eq(MODE_FREE) {
            let g = w.g("free_goals");
            return if g.truthy() { g } else { V::new_dict() };
        }
        if p04_in(kind, DUAL_KINDS) {
            return self.dual_forms(w);
        }
        FORMS().get_or(kind.clone(), V::new_dict())
    }

    /// `def _osc_goal(w, nm):`  (reference line 2998)
    pub fn _osc_goal(&mut self, w: &V, nm: &V) -> V {
        let (r, v) = self.p04_rel(w, nm);
        let mu = self.part(w, 0).pt().m + self.p04_m(w, nm);
        let rn = np::pymax(np::norm3(r), 1e-9);
        let inv_a = 2.0 / rn - np::dot3(v, v) / mu;
        let a = if inv_a > 1e-9 { 1.0 / inv_a } else { FREE_A_MAX_Q };
        let hv = p04_cross(r, v);
        let n = np::div3(hv, np::pymax(np::norm3(hv), 1e-12));
        let i = np::degrees(np::pymax(-1.0, np::pymin(1.0, n[2])).acos());
        let si = np::pymax(0.0, 1.0 - n[2].powf(2.0)).sqrt();
        let O = if si > 1e-3 { n[0].atan2(-n[1]) } else { 0.0 };
        let l = [O.cos(), O.sin(), 0.0];
        let ev = np::sub3(np::div3(p04_cross(v, hv), mu), np::div3(r, rn));
        let e = np::norm3(ev);
        let om = if e > 1e-3 { np::degrees(np::dot3(ev, p04_cross(n, l)).atan2(np::dot3(ev, l))) } else { 0.0 };
        p04_list5(p04_clamp([a, e, i, np::pymod(np::degrees(O), 360.0), np::pymod(om, 360.0)], self.p04_qmin()))
    }

    /// GOAL FIX (rb.rs GOAL_FIX): are the moons' goal orbits held by the normal orbit fix right now?
    pub fn goal_on(&self, w: &V) -> bool {
        w.g("mode").str_eq(MODE_FREE) && w.g("free_goals").truthy()
    }

    /// THE MOON'S OWN FRAME (2026-12-07, owner: "pinning it to that spot ... while not considering the moon rotating"):
    /// outward from the star / along the track / out of the orbit plane, at the moon's place now. A ship's side of its
    /// moon is kept in THIS frame, so "behind the moon on its track" stays true while the moon goes round.
    /// (2026-12-07: with a goal orbit the plane normal is the GOAL's -- the moon's own r x v flips sign when it goes
    ///  through standstill into the other direction, and every side kept in this frame would jump to the far side of
    ///  the moon at that very moment; the goal's normal stays put through the turn)
    /// THE V's side for one ship: the push direction d turned GOAL_V_ANG x sg about the moon's plane normal (taken across
    /// d; any axis across d when the push points out of the plane)
    pub fn v_side(&self, mf: &[V3; 3], d: V3, sg: f64) -> V3 {
        let n = mf[2];
        let mut ax = np::sub3(n, np::scale3(d, np::dot3(n, d)));
        if np::norm3(ax) < 1e-6 { ax = np::sub3(mf[0], np::scale3(d, np::dot3(mf[0], d))); }
        let ax = np::div3(ax, np::pymax(np::norm3(ax), 1e-12));
        let (c, sn) = ((sg * GOAL_V_ANG).cos(), (sg * GOAL_V_ANG).sin());
        let q = np::add3(np::add3(np::scale3(d, c), np::scale3(p04_cross(ax, d), sn)), np::scale3(ax, np::dot3(ax, d) * (1.0 - c)));
        np::div3(q, np::pymax(np::norm3(q), 1e-12))
    }

    /// the goal orbit's plane normal moon_frame uses for T, or None (its own r x v)
    pub fn moon_frame_goal_n(&mut self, w: &V, T: &V) -> Option<V3> {
        if !self.goal_step_on(w) { return None; }
        let g = self._form_goal(w, T, &V::None).at(0);
        if g.is_some() && !g.is_str() { Some(p04_frame(&g).2) } else { None }
    }

    pub fn moon_frame(&mut self, w: &V, T: &V) -> [V3; 3] {
        let (r, v) = self.p04_rel(w, T);
        let rh = np::div3(r, np::pymax(np::norm3(r), 1e-12));
        let nh = if let Some(n) = self.moon_frame_goal_n(w, T) {
            n
        } else {
            let k = p04_cross(r, v);
            let kn = np::norm3(k);
            if kn > 1e-12 { np::div3(k, kn) } else { [0.0, 0.0, 1.0] }
        };
        let t = p04_cross(nh, rh);
        let tn = np::norm3(t);
        let th = if tn > 1e-9 { np::div3(t, tn) } else { [-rh[1], rh[0], 0.0] };
        [rh, th, p04_cross(rh, th)]
    }
    pub fn to_moon_frame(f: &[V3; 3], d: V3) -> V3 { [np::dot3(d, f[0]), np::dot3(d, f[1]), np::dot3(d, f[2])] }
    pub fn from_moon_frame(f: &[V3; 3], c: V3) -> V3 {
        np::add3(np::add3(np::scale3(f[0], c[0]), np::scale3(f[1], c[1])), np::scale3(f[2], c[2]))
    }

    /// GOAL FIX: is the ONE-MOON-PER-SHIP goal step (below) the way orbits are worked right now? FREE (its goal orbits),
    /// RETURN and NORMAL (2026-12-06, user: "go ahead with normal as a goal layout" -- the home layout: A + B the
    /// horseshoe pair on their lane, C on its home circle, all through target_a as ever).
    pub fn goal_step_on(&self, w: &V) -> bool {
        let m = w.get_or("mode", MODE_NORMAL);
        self.goal_on(w) || m.str_eq(MODE_RETURN) || (self.GOAL_FIX && m.str_eq(MODE_NORMAL))
            || (p04_in(&m, DUAL_KINDS) && w.g("dual").is_dict())
    }

    /// GOAL FIX, COLLISION WATCH (consts.rs GOAL_WATCH_*): -> the moon to push and the direction, while an alert stands.
    /// A + B inside their horseshoe band are not judged (their own pull turns them round before they meet; the pair's
    /// lane target keeps the band).
    pub fn _goal_watch(&mut self, w: &V, moons: &[V]) -> Option<(V, V3, bool)> {
        let t = self.sim_t(w);
        let st = w.g("goal_alert");
        let due = st.is_none() || t - st.get_or("t", -1e9).f() >= GOAL_WATCH_EVERY;
        if due {
            let was = if st.is_some() && st.g("moon").is_some() { Some((st.gk("moon"), st.gk("other"), st.gk("sign").f())) } else { None };
            let m_star = self.part(w, 0).pt().m;
            let n = (GOAL_WATCH_H / GOAL_WATCH_DT).round() as usize;
            let run = |r: V3, v: V3, mu: f64| -> Vec<V3> {
                (0..=n).map(|k| super::kepler::kp_propagate(r, v, k as f64 * GOAL_WATCH_DT, mu).0).collect()
            };
            let pass = |a: &[V3], b: &[V3]| -> (f64, usize) {
                let mut best = (f64::INFINITY, 0usize);
                for k in 0..a.len() {
                    let d = np::norm3(np::sub3(a[k], b[k]));
                    if d < best.0 { best = (d, k); }
                }
                best
            };
            let mut st8: Vec<(V, V3, V3, f64, f64, Vec<V3>)> = Vec::new();   // name, r, v, mass, radius, path
            for nm in moons.iter() {
                let (r, v) = self.p04_rel(w, nm);
                let p = self._pp(w, nm).pt();
                st8.push((nm.clone(), r, v, p.m, p.r, run(r, v, m_star + p.m)));
            }
            let ps = self.pair_state(w);
            let lo = w.get_or("mode_c_lo", PAIR_C_LO).f() - PAIR_HYST;
            let hi = w.get_or("mode_c_hi", PAIR_C_HI).f() + PAIR_HYST;
            let pair_ok = ps.is_some() && lo <= ps.at(0).f() && ps.at(0).f() <= hi;
            // the tightest pass: (room = distance - radii, i, j, step)
            let mut worst: Option<(f64, usize, usize, usize)> = None;
            for i in 0..st8.len() {
                for j in (i + 1)..st8.len() {
                    if pair_ok && p04_in(&st8[i].0, PAIR) && p04_in(&st8[j].0, PAIR) { continue; }
                    let (d, k) = pass(&st8[i].5, &st8[j].5);
                    let room = d - st8[i].4 - st8[j].4;
                    let same = was.as_ref().map(|x| (x.0 == st8[i].0 && x.1 == st8[j].0) || (x.0 == st8[j].0 && x.1 == st8[i].0)).unwrap_or(false);
                    let lim = if same { GOAL_CLEAR_OFF } else { GOAL_CLEAR_ON };
                    if room < lim && worst.map(|x| room < x.0).unwrap_or(true) { worst = Some((room, i, j, k)); }
                }
            }
            let new = dict! {"t" => t};
            match worst {
                Some((room, i, j, k)) => {
                    let (a, b) = if st8[i].3 <= st8[j].3 { (i, j) } else { (j, i) };       // a = the lighter: it dodges
                    let keep = was.as_ref().filter(|x| x.0 == st8[a].0 && x.1 == st8[b].0).map(|x| x.2);
                    let sign = match keep {
                        Some(s) => s,
                        None => {
                            let vh = np::div3(st8[a].2, np::pymax(np::norm3(st8[a].2), 1e-9));
                            let mu = m_star + st8[a].3;
                            let fwd = pass(&run(st8[a].1, np::add3(st8[a].2, np::scale3(vh, 0.02)), mu), &st8[b].5).0;
                            let back = pass(&run(st8[a].1, np::sub3(st8[a].2, np::scale3(vh, 0.02)), mu), &st8[b].5).0;
                            let s = if fwd >= back { 1.0 } else { -1.0 };
                            p04_log(w, format!("GOAL WATCH: {} and {} would pass {} apart in {} su -- the ships push {} {} to widen it",
                                st8[a].0.pystr(), st8[b].0.pystr(), pyfmt::fmt(room, ".2f"),
                                pyfmt::fmt(k as f64 * GOAL_WATCH_DT, ".1f"), st8[a].0.pystr(), if s > 0.0 { "ahead" } else { "back" }));
                            s
                        }
                    };
                    new.set("moon", st8[a].0.clone());
                    new.set("other", st8[b].0.clone());
                    new.set("sign", sign);
                    new.set("dv", if keep.is_some() { st.get_or("dv", 0.0).f() } else { 0.0 });
                }
                None => {
                    if let Some(x) = was.as_ref() {
                        p04_log(w, format!("GOAL WATCH: {} and {} are clear -- back to the goal orbits", x.0.pystr(), x.1.pystr()));
                    }
                }
            }
            w.set("goal_alert", new);
        }
        let st = w.g("goal_alert");
        if st.is_none() || st.g("moon").is_none() { return None; }
        let T = st.gk("moon");
        if !p04_in_ids(w, &T) { return None; }
        let (_, v) = self.p04_rel(w, &T);
        Some((T, np::scale3(np::div3(v, np::pymax(np::norm3(v), 1e-9)), st.gk("sign").f()),
              st.get_or("dv", 0.0).f() < GOAL_DODGE_DV))
    }

    /// GOAL FIX, ONE MOON PER SHIP (2026-12-06, user: "go ahead with one moon per ship"): each ship takes its own moon
    /// and works its goal orbit with the normal orbit fix's own quantities -- the push = moon_dv (the steepest way down
    /// orbit_err to the goal orbit), fired only where on the orbit a push pays (push_eff >= EFF_MIN of the best point),
    /// through the real laser (_beam_follow: range, aim cone, line of sight, F_LASER). A ship keeps its moon until
    /// another one is 1.5 x further off; a ship left over joins the furthest-off moon as the second beam (the two
    /// stand TEAM_ANG either side of the push). A / B less than 60 deg apart are left alone (the pair gate). A moon in
    /// DANGER hands the frame back to the normal job path (false).
    pub fn _goal_step(&mut self, w: &V, h: &V) -> bool {
        self.tr("_goal_step", w);
        let free = self.goal_on(w);
        let mut f = w.g("form");
        if f.is_none() {                                     // (NORMAL has no formation record: the assignments live here)
            f = w.g("goal_team");
            if f.is_none() {
                f = dict! {"assign" => V::new_dict()};
                w.set("goal_team", f.clone());
            }
        }
        let moons: Vec<V> = if free {
            w.gk("free_goals").keys().into_iter().filter(|nm| p04_in_ids(w, nm)).collect()
        } else {
            ["A", "B", "C"].iter().map(|n| V::s(n)).filter(|nm| p04_in_ids(w, nm)).collect()
        };
        let dq = self.danger_q();
        // THE TURN (2026-12-07): a moon whose goal orbit runs AGAINST its own motion (DUAL / POLAR's C into retrograde,
        // RETURN's C back to prograde) goes through standstill on purpose -- its periapsis is near 0 for a moment, and
        // the danger rescue would take it off the goal step mid-turn (measured: it did, and C hit A). It stays exempt
        // from that moment until it runs with its goal and its velocity to be gained is under GOAL_TURN_DONE; the
        // goal's own need holds it up meanwhile (goal velocity - velocity includes cancelling its fall).
        let tl = w.setdefault("goal_turning", V::list(vec![]));
        let mut turning: Vec<V> = tl.iter_vec().into_iter().filter(|nm| moons.contains(nm)).collect();
        for nm in moons.iter() {
            let n_g = match self.moon_frame_goal_n(w, nm) { Some(n) => n, None => { turning.retain(|x| x != nm); continue; } };
            let (r, v) = self.p04_rel(w, nm);
            let with = np::dot3(p04_cross(r, v), n_g) > 0.0;
            let was = turning.contains(nm);
            if !with && !was {
                turning.push(nm.clone());
            } else if with && was {
                let nd = self._form_need(w, nm, &V::B(false));
                let left = if nd.at(0).is_some() { np::norm3(nd.at(0).v3()) } else { 0.0 };
                if left < GOAL_TURN_DONE { turning.retain(|x| x != nm); }
            }
        }
        w.set("goal_turning", V::list(turning.clone()));
        for nm in moons.iter() {
            if turning.contains(nm) { continue; }
            if self.peri(w, nm).f() < dq { return false; }
        }
        let pair_near = self.pair_busy(w).truthy();           // (the pair gate; a member parking / crossing in is exempt)
        // (moon, push, its length, a push pays here, a push still pays a little here, the gate)
        let mut need: Vec<(V, V3, f64, bool, bool, f64)> = Vec::new();
        for nm in moons.iter() {
            if pair_near && p04_in(nm, PAIR) && !self.pair_exempt(w, nm).truthy() { continue; }
            // THE NEED. RINGBOX_GOAL_NEED=vg (2026-12-07, owner: "there's a vector the planet has right now, and an
            // imaginary vector where we'd be pushing towards optimally ... the ships should aim at a point through the
            // planet slowly shifting their position accordingly while firing") = VELOCITY TO BE GAINED: the velocity the
            // goal orbit has at the moon's place minus the velocity it has (_form_need, the old formation tracker's own
            // need -- sound; only its delivery was fake). No efficiency gate: the difference is a push wanted now.
            // Unset / other = the steepest descent of orbit_err (moon_dv) with its gate.
            // DEFAULT since 2026-12-07 04:30 (measured: C tilted 30 deg in 7 su against 57; RINGBOX_GOAL_NEED=grad = the old way)
            let vg = std::env::var("RINGBOX_GOAL_NEED").map(|v| v != "grad").unwrap_or(true);
            // (THE PAIR, while one of the two is far off the shared lane: the pair's own rules steer -- the lane entry,
            //  one first then the other, through target_a and the steepest-descent need. Measured 2026-12-07 on 18
            //  runs: velocity-to-be-gained sends both to the lane at once and loses a moon in 6 of 18.)
            let pair_rules = p04_in(nm, PAIR) && w.g("pair_lane").is_some() && self.pair_entry(w).is_some();
            if vg && !pair_rules {
                let r = self._form_need(w, nm, &V::B(false));
                if r.at(0).is_some() {
                    let dv = r.at(0).v3();
                    need.push((nm.clone(), dv, np::norm3(dv), true, true, 0.0));
                    continue;
                }
            }
            let dv = self.moon_dv(w, nm).v3();
            let pe = self.push_eff(w, nm);
            let (now, best) = (pe.at(0).f(), pe.at(1).f());
            let n = np::norm3(dv);
            let k = np::pymax(0.0, np::pymin(1.0, (n - GOAL_EFF_NEAR) / (GOAL_EFF_FAR - GOAL_EFF_NEAR)));
            let em = EFF_MIN + (GOAL_EFF_FLOOR - EFF_MIN) * k;      // far off: nearly anywhere; near the goal: picky
            need.push((nm.clone(), dv, n, now >= em * best, now >= 0.5 * em * best, em));
        }
        need.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        let n_of = |nm: &V| -> f64 { need.iter().find(|e| &e.0 == nm).map(|e| e.2).unwrap_or(0.0) };
        let ships: Vec<V> = SHIPS.iter().map(|s| V::s(s)).filter(|s| p04_in_ids(w, s)).collect();
        let asg = f.gk("assign");
        let mut cur: Vec<V> = ships.iter().map(|sn| {
            let a = asg.g(sn.clone());
            let top = need.first().map(|e| e.2).unwrap_or(0.0);
            let join = top > 4.0 * COAST_DV && top > GOAL_JOIN_X * n_of(&a);     // its own moon is nearly there: help
            if a.is_some() && n_of(&a) > 0.5 * COAST_DV && !join { a } else { V::None }
        }).collect();
        if cur.len() == 2 && cur[0].is_some() && cur[0] == cur[1] { cur[1] = V::None; }
        for i in 0..cur.len() {
            let free_best = need.iter().find(|e| !cur.contains(&e.0) && e.2 > COAST_DV).map(|e| (e.0.clone(), e.2));
            if let Some((nm, n)) = free_best {
                if cur[i].is_none() || n > GOAL_SWITCH_X * n_of(&cur[i]) { cur[i] = nm; }
            }
        }
        for i in 0..cur.len() {                              // a ship left over: the second beam on the furthest-off moon
            if cur[i].is_none() {
                if let Some(e) = need.first() {
                    if e.2 > 4.0 * COAST_DV { cur[i] = e.0.clone(); }
                }
            }
        }
        let mut dodge: Option<V> = None;
        if let Some((T, dir, push)) = self._goal_watch(w, &moons) {   // COLLISION WATCH: every ship on the moon that dodges
            need = vec![(T.clone(), np::scale3(dir, GOAL_DODGE_DV), GOAL_DODGE_DV, push, push, -1.0)];   // budget spent: hold fire
            for c in cur.iter_mut() { *c = T.clone(); }
            dodge = Some(T);
        }
        // THE TEAM CALLS SHIP P (consts.rs GOAL_CALL_*; sim/call_p.rs): raise / release, then P's own beam job
        let vp = V::s(PLAYER);
        if self.call_on() && p04_in_ids(w, &vp) {
            let t = self.sim_t(w);
            let c = w.g("call_p");
            // (P's moon: the furthest-off one NO team ship works -- three moons, three ships -- else the furthest-off)
            let top = need.iter().find(|e| !cur.contains(&e.0) && e.2 > GOAL_CALL_ON).cloned().or_else(|| need.first().cloned());
            if c.is_dict() && c.gk("kind").str_eq("goal") {
                let tgt = c.gk("target");
                let n_t = need.iter().find(|e| e.0 == tgt).map(|e| e.2);
                let why = match n_t {
                    None => Some(format!("{} needs no push now", tgt.pystr())),
                    Some(n) if n < GOAL_CALL_OFF && dodge.is_none() => Some(format!("{} is on its goal orbit", tgt.pystr())),
                    // (2026-12-07: P STAYS with the moon it was called to -- no re-targeting; measured before: 158-175
                    //  calls per 6 runs of ~4 su each, P hardly fired)
                    Some(_) => if t - c.gk("t0").f() > GOAL_CALL_MAX { Some(format!("time limit {:.0} su", GOAL_CALL_MAX)) } else { None },
                };
                if let Some(why) = why {
                    // FILMING FIRST (owner 2026-12-07: "ship P is still supposed to get nice shots to the music ... it
                    // shouldn't be doing more orbital house keeping than filming"): after a call P dances at least as
                    // long as it helped (GOAL_CALL_REST at least) before the next call -- never more than half its time
                    let age = t - c.gk("t0").f();
                    self.call_release(w, &why, false);
                    w.set("call_cool_t", V::F(t + np::pymax(age, GOAL_CALL_REST)));
                }
            }
            if !w.g("call_p").is_dict() {
                if let Some(e) = &top {
                    // (a dodge may call at once; a move only after P's rest)
                    if dodge.is_some() && t < w.get_or("call_cool_t", -1e9).f() { w.set("call_cool_t", V::F(t)); }
                    if (e.2 > GOAL_CALL_ON || dodge.is_some()) && self.call_ready(w, &e.0) {
                        let why = if dodge.is_some() { format!("{} must get out of another moon's way", e.0.pystr()) }
                                  else { format!("{} is {} off its goal orbit (speed units)", e.0.pystr(), pyfmt::fmt(e.2, ".3f")) };
                        self.call_raise(w, "goal", &e.0, "a third beam: the other end of the push line, or the line across it", why, 0.0);
                    }
                }
            }
            let c = w.g("call_p");
            if c.is_dict() && c.gk("kind").str_eq("goal") {
                c.set("fr", V::I(c.gk("fr").i() + 1));
                c.set("t_seen", t);
                let T = c.gk("target");
                if let Some(e) = need.iter().find(|e| e.0 == T).cloned() {
                    let sp = w.gk("ships").gk(PLAYER);
                    if e.2 > 1e-9 {
                        let d = np::div3(e.1, e.2);
                        let on: Vec<usize> = (0..cur.len()).filter(|i| cur[*i] == T).collect();
                        let xp = self._pp(w, &vp).xyz();
                        let xt = self._pp(w, &T).xyz();
                        let fhp = np::sub3(xt, xp);
                        // (one team ship on the moon: P joins it in THE V -- behind the moon, GOAL_V_ANG off the push
                        //  line on the side nearer to P, firing too; 2026-12-07, it used to take the far end of the line)
                        let mut want = if on.len() == 1 {
                            let mf = self.moon_frame(w, &T);
                            let dst = self.call_p_d(w, &T);
                            let at = |g: f64| np::norm3(np::sub3(np::sub3(xt, np::scale3(self.v_side(&mf, d, g), dst)), xp));
                            let g = if at(1.0) <= at(-1.0) { 1.0 } else { -1.0 };
                            self.v_side(&mf, d, g)
                        } else if on.is_empty() { d } else {
                            let (r, v) = self.p04_rel(w, &T);
                            let k = p04_cross(r, v);
                            let mut q = np::sub3(k, np::scale3(d, np::dot3(k, d)));
                            if np::norm3(q) < 1e-6 * np::pymax(np::norm3(k), 1e-12) { q = np::sub3(v, np::scale3(d, np::dot3(v, d))); }
                            np::div3(q, np::pymax(np::norm3(q), 1e-12))
                        };
                        if on.len() >= 2 && np::dot3(want, fhp) < 0.0 { want = np::scale3(want, -1.0); }   // the nearer end
                        sp.set("sd", V::from(want));
                        sp.set("side_want", V::from(want));
                        sp.set("dst_goal", self.call_p_d(w, &T));
                    }
                    let onl = sp.g("laser").truthy();
                    // (RINGBOX_GOAL_P_NOFIRE=1: the harness's check -- P comes and stands, its laser stays off)
                    let fire = e.2 > (if onl { 0.5 * COAST_DV } else { COAST_DV }) && (e.3 || (onl && e.4))
                        && std::env::var("RINGBOX_GOAL_P_NOFIRE").is_err();
                    self._beam_follow(w, h, &vp, &T, &V::from(e.1), &V::None, &V::B(fire));
                    self._PLAYER.set("beam", sp.g("beam"));
                    if std::env::var("RINGBOX_GOAL_TRACE").is_ok() && t - sp.get_or("tr_t", -1e9).f() >= 0.5 {
                        sp.set("tr_t", t);
                        let xp = self._pp(w, &vp).xyz();
                        let xt = self._pp(w, &T).xyz();
                        let f = np::sub3(xt, xp);
                        let fnn = np::norm3(f);
                        let sdv = sp.g("sd");
                        let foll = if sdv.is_some() { np::degrees(np::pymax(-1.0, np::pymin(1.0, np::dot3(np::div3(f, np::pymax(fnn, 1e-9)), sdv.v3()))).acos()) } else { -1.0 };
                        let pushoff = if e.2 > 1e-9 { np::degrees(np::pymax(-1.0, np::pymin(1.0, np::dot3(np::div3(f, np::pymax(fnn, 1e-9)), np::div3(e.1, e.2)))).acos()) } else { -1.0 };
                        let fw = self._PLAYER.gk("fw").v3();
                        let nose = np::degrees(np::pymax(-1.0, np::pymin(1.0, np::dot3(np::div3(f, np::pymax(fnn, 1e-9)), fw))).acos());
                        eprintln!("GP {:.1} {} fire {} laser {} pad_rb {} job {} dist {:.2} dst {:.2} side_off {:.0} push_off {:.0} nose_off {:.0} on {}",
                            t, T.pystr(), fire as i32, sp.g("laser").truthy() as i32, sp.get_or("pad_rb", false).truthy() as i32, sp.g("job").is_dict() as i32,
                            fnn, sp.get_or("dst_goal", 0.0).f(), foll, pushoff, nose, cur.iter().filter(|x| **x == T).count());
                    }
                    if sp.g("laser").truthy() { c.set("fire_fr", V::I(c.gk("fire_fr").i() + 1)); }
                }
            }
        }
        for (i, sn) in ships.iter().enumerate() {
            let T = cur[i].clone();
            asg.set(sn.clone(), T.clone());
            let s = w.gk("ships").gk(sn.clone());
            if T.is_none() {
                s.set("laser", false);
                s.set("beam", V::None);
                s.set("sd", V::None);
                s.set("side_want", V::None);
                continue;
            }
            let e = need.iter().find(|e| e.0 == T).unwrap().clone();
            let dup = cur.iter().filter(|x| **x == T).count() > 1;
            let mut dv = e.1;
            // (2026-12-06, owner: "have them be together and shoot from opposing sides ... that's still a safe way to move
            //  them around too"): two ships on one moon stand on OPPOSITE sides along the push axis; the honest beam's own
            //  aim gate lets only the ship BEHIND the push fire (moving without grinding)
            // the station's side of the moon: slewed toward the push's far side at GOAL_SLEW, round the moon
            let dn = np::norm3(dv);
            let same = s.g("sd_T") == T;
            // (the side held from the last frame, carried in the moon's own frame: it has turned with the moon's travel)
            let mf = self.moon_frame(w, &T);
            let prev = { let c = s.g("sd_mf"); if c.is_some() && same { V::from(Self::from_moon_frame(&mf, c.v3())) } else { s.g("sd") } };
            if dn > 1e-9 {
                // (two ships on one moon's push = THE V (owner 2026-12-07): both BEHIND the moon, side by side, GOAL_V_ANG
                //  either side of the push line in the moon's plane, both firing -- ship 0 takes the side nearer to where
                //  it stands and keeps it while it stays on this moon, ship 1 the other. Nobody stands in front of the
                //  moon. The pincer (opposite sides) is the trim's, sim/pincer.rs.)
                let mut want = np::div3(dv, dn);
                if dup {
                    let sg = if i == 0 {
                        let kept = s.g("v_sign");
                        if same && kept.is_some() { kept.f() } else {
                            let xs = self._pp(w, sn).xyz();
                            let xt = self._pp(w, &T).xyz();
                            let dst = self.d_stand(w, &T);
                            let at = |g: f64| np::norm3(np::sub3(np::sub3(xt, np::scale3(self.v_side(&mf, want, g), dst)), xs));
                            if at(1.0) <= at(-1.0) { 1.0 } else { -1.0 }
                        }
                    } else {
                        -w.gk("ships").gk(ships[0].clone()).get_or("v_sign", 1.0).f()
                    };
                    s.set("v_sign", sg);
                    want = self.v_side(&mf, want, sg);
                } else {
                    s.set("v_sign", V::None);
                }
                s.set("side_want", V::from(want));              // (the lock: what the team pilot gets, unslewed)
                let sd = if prev.is_some() && same {
                    let p = prev.v3();
                    let c = np::pymax(-1.0, np::pymin(1.0, np::dot3(p, want)));
                    let ang = c.acos();
                    let step = GOAL_SLEW * h.f();
                    if ang <= step { want } else {
                        let mut ax = p04_cross(p, want);
                        if np::norm3(ax) < 1e-6 {
                            let (r, v) = self.p04_rel(w, &T);
                            ax = p04_cross(r, v);
                        }
                        let an = np::norm3(ax);
                        if an > 1e-12 {
                            let q = self._rot(&V::from(p), &V::from(np::div3(ax, an)), &V::F(step)).v3();
                            np::div3(q, np::pymax(np::norm3(q), 1e-12))
                        } else { want }
                    }
                } else { want };
                s.set("sd", V::from(sd));
                s.set("sd_mf", V::from(Self::to_moon_frame(&mf, sd)));
                s.set("sd_T", T.clone());
            } else if prev.is_some() && same {
                s.set("sd", prev.clone());                      // (nothing wanted: the held side still turns with the moon)
            } else if !same {
                s.set("sd_mf", V::None);
                s.set("sd", V::None);
                s.set("side_want", V::None);
            }
            s.set("dodge", V::B(dodge.is_some() || e.5 == 0.0));   // (a dodge and a velocity-to-be-gained need: the cone rule, no line search)
            let on = s.gk("laser").truthy();
            let big = e.2 > (if on { 0.5 * COAST_DV } else { COAST_DV });
            let fire = big && (e.3 || (on && e.4));
            {   // GOAL STAT (ship frames): work = its moon is off; eff = the orbit point pays; then _beam_follow's reasons
                let gs = w.setdefault("goal_stat", V::new_dict());
                let far = e.2 > GOAL_EFF_NEAR;                  // (split: the MOVE vs the fine hold near the goal)
                for k in [if big { "work" } else { "rest" }, if big && !fire { "wait_eff" } else { "" },
                          if big && far { "work_far" } else { "" }, if big && far && !fire { "wait_eff_far" } else { "" },
                          if big && far && fire { "want_far" } else { "" }] {
                    if !k.is_empty() { gs.set(k, gs.get_or(k, 0.0).f() + 1.0); }
                }
                gs.set("far_now", V::B(big && far));
            }
            self._beam_follow(w, h, sn, &T, &V::from(dv), &V::None, &V::B(fire));
            if std::env::var("RINGBOX_GOAL_TRACE").is_ok() {    // (debug trace, one line per ship every 0.2 su)
                let t = self.sim_t(w);
                let lt = s.get_or("tr_t", -1e9).f();
                if t - lt >= 0.2 {
                    s.set("tr_t", t);
                    let sp = self._pp(w, sn).pt();
                    let q = self._pp(w, &T).pt();
                    let f = np::sub3(q.xyz(), sp.xyz());
                    let fnn = np::norm3(f);
                    let want = if dn > 1e-9 { np::div3(dv, dn) } else { [0.0; 3] };
                    let sdv = s.g("sd");
                    let a_sd = if sdv.is_some() { np::degrees(np::pymax(-1.0, np::pymin(1.0, np::dot3(sdv.v3(), want))).acos()) } else { -1.0 };
                    let a_fh = np::degrees(np::pymax(-1.0, np::pymin(1.0, np::dot3(np::div3(f, np::pymax(fnn, 1e-9)), want))).acos());
                    let dst = self.d_stand(w, &T);
                    let foll = if sdv.is_some() { np::degrees(np::pymax(-1.0, np::pymin(1.0, np::dot3(np::div3(f, np::pymax(fnn, 1e-9)), sdv.v3()))).acos()) } else { -1.0 };
                    eprintln!("GF {:.1} {} {} fire {} foll {:.0} sd_off {:.0} beam_off {:.0} dist_x {:.2} need {:.4} eff_ok {} dup {}", t, sn.pystr(), T.pystr(), fire as i32, foll, a_sd, a_fh, fnn / np::pymax(dst, 1e-9), e.2, e.3 as i32, dup as i32);
                    let raw = np::div3(e.1, np::pymax(e.2, 1e-12));
                    let (rm, vm) = self.p04_rel(w, &T);
                    let pe = self.push_eff(w, &T);
                    eprintln!("GT {:.1} {} {} need {:.4} fire {} laser {} dup {} sd_off {:.0} beam_off {:.0} dist {:.2} dstand {:.2} want [{:.2},{:.2},{:.2}] raw [{:.2},{:.2},{:.2}] ang {:.0} z {:.2} vz {:.2} eff {:.2}",
                        t, sn.pystr(), T.pystr(), e.2, fire as i32, s.gk("laser").truthy() as i32, dup as i32, a_sd, a_fh, fnn, dst, want[0], want[1], want[2],
                        raw[0], raw[1], raw[2], np::degrees(rm[1].atan2(rm[0])), rm[2], vm[2], pe.at(0).f() / np::pymax(pe.at(1).f(), 1e-12));
                }
            }
            if dodge.is_some() && s.gk("laser").truthy() {   // the dodge's budget: the speed change really delivered
                let ga = w.g("goal_alert");
                if ga.is_some() {
                    let m = self.p04_m(w, &T);
                    ga.set("dv", ga.get_or("dv", 0.0).f() + s.get_or("pw", 0.0).f() * F_LASER * h.f() / np::pymax(m, 1e-30));
                }
            }
        }
        {   // FOLLOW THE ACTION (ringbox-pilot snap.rs team_rb): what the goal step is working on, for the dancer's
            // look -- w["team"] has no target while the goal step runs, so ship P never knew the workers were at work
            let fired = ships.iter().enumerate().find(|(_, sn)| w.gk("ships").gk((*sn).clone()).g("laser").truthy()).map(|(i, _)| cur[i].clone());
            let prim = match (&dodge, fired) {
                (Some(d), _) => d.clone(),
                (None, Some(m)) if m.is_some() => m,
                _ => need.iter().find(|e| cur.contains(&e.0)).map(|e| e.0.clone()).unwrap_or(V::None),
            };
            if prim.is_some() {
                let on: Vec<V> = ships.iter().enumerate().filter(|(i, _)| cur[*i] == prim).map(|(_, sn)| sn.clone()).collect();
                w.set("goal_show", dict! {"target" => prim, "mode" => if dodge.is_some() { "dodge" } else { "goal" },
                                           "ships" => V::list(on), "t" => self.sim_t(w)});
            } else {
                w.set("goal_show", V::None);
            }
        }
        {   // GOAL STAT: one log line every 50 su (the harness reads the last one)
            let gs = w.setdefault("goal_stat", V::new_dict());
            let t = self.sim_t(w);
            if t - gs.get_or("t_log", -1e9).f() >= 50.0 {
                gs.set("t_log", t);
                let g = |k: &str| gs.get_or(k, 0.0).f() as i64;
                p04_log(w, format!("GOAL STAT ship-frames: work {} rest {} | wait_eff {} far {} aim {} blocked {} nose {} fired {} | work_far {} wait_eff_far {} want_far {} fired_far {}",
                    g("work"), g("rest"), g("wait_eff"), g("far"), g("aim"), g("blocked"), g("nose"), g("fired"),
                    g("work_far"), g("wait_eff_far"), g("want_far"), g("fired_far")));
            }
        }
        true
    }

    /// `def _free_clamp(g):`  (reference line 3017)
    pub fn _free_clamp(&mut self, g: &V) -> V {
        p04_list5(p04_clamp(p04_g5(g), self.p04_qmin()))
    }

    /// `def _free_paired(w):`  (reference line 3024)
    pub fn _free_paired(&mut self, w: &V) -> V {
        let fg = w.g("free_goals");
        let (gA, gB) = (fg.og("A"), fg.og("B"));
        if gA.is_none() || gB.is_none() {
            return V::B(false);
        }
        let (a0, b0) = (gA.atf(0), gB.atf(0));
        if (a0 - b0).abs() > FREE_PAIR_DA * 0.5 * (a0 + b0) || np::pymax(gA.atf(1), gB.atf(1)) > FREE_PAIR_E {
            return V::B(false);
        }
        let (nA, nB) = (p04_frame(&gA).2, p04_frame(&gB).2);
        V::B(np::dot3(nA, nB) >= np::radians(FREE_PAIR_DEG).cos())
    }

    /// `def _free_goal_eff(w, nm, g):`  (reference line 3036)
    pub fn _free_goal_eff(&mut self, w: &V, nm: &V, g: &V) -> V {
        let g = V::tuple(g.iter_vec());
        if p04_in(nm, PAIR) && self._free_paired(w).truthy() {
            let ps = self.pair_state(w);
            let fg = w.gk("free_goals");
            let am = 0.5 * (fg.gk("A").atf(0) + fg.gk("B").atf(0));
            let a = if ps.is_some() {
                let (C, th, da, mA, mB, mu) = (ps.atf(0), ps.atf(1), ps.atf(2), ps.atf(4), ps.atf(5), ps.atf(6));
                let (lo, hi) = (PAIR_C_LO, PAIR_C_HI);
                let C_t = np::pymin(np::pymax(C, lo + PAIR_AIM), hi - PAIR_AIM);
                let hs = self._hs_f(&V::F(th)).f();
                let da_t = np::copysign(am * np::pymax(0.0, 8.0 * mu / 3.0 * (C_t - hs)).sqrt(), if da != 0.0 { da } else { 1.0 });
                if nm.str_eq(PAIR[0]) { am + da_t * mB / (mA + mB) } else { am - da_t * mA / (mA + mB) }
            } else {
                am
            };
            let gA = fg.gk("A");
            return tup![a, 0.0, gA.at(2), gA.at(3), 0.0];
        }
        g
    }

    /// `def free_enter(w):`  (reference line 3056)
    pub fn free_enter(&mut self, w: &V) -> V {
        let fg = V::new_dict();
        for nm in ["A", "B", "C"] {
            let vn = V::s(nm);
            if p04_in_ids(w, &vn) {
                let g = self._osc_goal(w, &vn);
                fg.set(nm, g);
            }
        }
        if fg.has("A") && fg.has("B") {
            let (gA, gB) = (fg.gk("A"), fg.gk("B"));
            let (nA, nB) = (p04_frame(&gA).2, p04_frame(&gB).2);
            if (gA.atf(0) - gB.atf(0)).abs() < 0.15 && np::dot3(nA, nB) > np::radians(10.0).cos() {
                let am = 0.5 * (gA.atf(0) + gB.atf(0));
                fg.set("A", p04_list5(p04_clamp([am, 0.0, gA.atf(2), gA.atf(3), 0.0], self.p04_qmin())));
                fg.set("B", fg.gk("A").shallow_copy());
            }
        }
        w.set("free_goals", fg.clone());
        w.set("free_map", true);
        let fs = w.g("free_sel");
        w.set("free_sel", if p04_in(&fs, FREE_SEL) { fs } else { V::s("AB") });
        let parts: Vec<String> = fg.items().iter().map(|(nm, g)| format!("{} a {} e {} i {}", nm.pystr(),
            pyfmt::fmt(g.atf(0), ".2f"), pyfmt::fmt(g.atf(1), ".2f"), pyfmt::fmt(g.atf(2), ".0f"))).collect();
        let paired = self._free_paired(w).truthy();
        p04_log(w, format!("FREE: goals = the current orbits -- {}{}", parts.join(", "), if paired { " (A+B paired)" } else { "" }));
        V::None
    }

    /// `def _free_ref(w, sel):`  (reference line 3074)
    pub fn _free_ref(&mut self, w: &V, sel: &V) -> V {
        V::s(if sel.str_eq("C") { "A" } else { "C" })
    }

    /// `def _free_ratio(w, sel):`  (reference line 3079)
    pub fn _free_ratio(&mut self, w: &V, sel: &V) -> V {
        let fg = w.g("free_goals");
        let rf = self._free_ref(w, sel);
        let (me, rg) = (fg.og(p04_sel0(sel)), fg.og(rf));
        if me.is_none() || rg.is_none() {
            return V::None;
        }
        V::F((me.atf(0) / rg.atf(0)).powf(1.5))
    }

    /// `def free_cycle(w, step=1):`  (reference line 3087)
    pub fn free_cycle(&mut self, w: &V, step: &V) -> V {
        let fg = { let g = w.g("free_goals"); if g.truthy() { g } else { V::new_dict() } };
        let live: Vec<&str> = FREE_SEL.iter().copied().filter(|s| s.chars().all(|c| fg.has(c.to_string().as_str()))).collect();
        if live.is_empty() {
            return V::None;
        }
        let sel = w.get_or("free_sel", "AB");
        let k = live.iter().position(|s| sel.str_eq(s)).unwrap_or(0) as i64;
        let nsel = live[np::imod(k + step.i(), live.len() as i64) as usize];
        w.set("free_sel", nsel);
        p04_log(w, format!("FREE: editing {}", p04_sel_lbl(&V::s(nsel))));
        V::None
    }

    /// `def free_apply(w, da=0.0, de=0.0, di=0.0, dn=0.0, snap=0, dw=0.0, reset=False, snap_near=False):`  (reference line 3099)
    pub fn free_apply(&mut self, w: &V, da: &V, de: &V, di: &V, dn: &V, snap: &V, dw: &V, reset: &V, snap_near: &V) -> V {
        let fg = w.g("free_goals");
        if !fg.truthy() {
            return V::None;
        }
        let sel = w.get_or("free_sel", "AB");
        let cand_names: Vec<V> = if sel.str_eq("AB") { vec![V::s("A"), V::s("B")] } else { vec![sel.clone()] };
        let names: Vec<V> = cand_names.into_iter().filter(|n| fg.has(n.clone())).collect();
        if names.is_empty() {
            return V::None;
        }
        let mut g = p04_g5(&fg.gk(names[0].clone()));
        if reset.truthy() {
            g = [g[0], 0.0, 0.0, 0.0, 0.0];
        }
        g[0] += da.f();
        g[1] += de.f();
        g[2] += di.f();
        g[3] += dn.f();
        g[4] += dw.f();
        let rname = self._free_ref(w, &sel);
        let rf = fg.g(rname);
        let mut snapped = false;
        if rf.is_some() && (snap.truthy() || snap_near.truthy()) {
            let r0 = rf.atf(0);
            let P = (g[0] / r0).powf(1.5);
            let q: Option<f64> = if snap.truthy() {
                let up = snap.f() > 0.0;
                let cand: Vec<f64> = FREE_RATIOS.iter().copied().filter(|&q| if up { q > P * 1.001 } else { q < P * 0.999 }).collect();
                if cand.is_empty() { None } else if up {
                    let mut m = cand[0]; for &c in &cand[1..] { if c < m { m = c; } } Some(m)
                } else {
                    let mut m = cand[0]; for &c in &cand[1..] { if c > m { m = c; } } Some(m)
                }
            } else {
                let mut q = FREE_RATIOS[0];
                let mut kq = (q / P - 1.0).abs();
                for &c in &FREE_RATIOS[1..] { let kc = (c / P - 1.0).abs(); if kc < kq { q = c; kq = kc; } }
                if (q / P - 1.0).abs() <= FREE_SNAP_TOL { Some(q) } else { None }
            };
            if let Some(q) = q {
                g[0] = r0 * q.powf(2.0 / 3.0);
                snapped = true;
            }
        }
        let g = p04_clamp(g, self.p04_qmin());
        for n in names.iter() {
            fg.set(n.clone(), p04_list5(g));
        }
        if p04_in(&sel, &["A", "B"]) && fg.has("A") && fg.has("B") {
            let other = if sel.str_eq("A") { "B" } else { "A" };
            let go = fg.gk(other);
            let gl = p04_list5(g);
            let (no, nm_) = (p04_frame(&go).2, p04_frame(&gl).2);
            if (g[0] - go.atf(0)).abs() < FREE_PAIR_DA * go.atf(0) && np::dot3(no, nm_) > np::radians(FREE_PAIR_DEG).cos()
                && g[1] < FREE_PAIR_E && go.atf(1) < FREE_PAIR_E && !self._free_paired(w).truthy()
            {
                fg.set(sel.clone(), go.shallow_copy());
            }
        }
        let t = self.sim_t(w);
        w.set("free_t_edit", t);
        if snap.truthy() || dw.truthy() || reset.truthy() || snapped {
            let r = self._free_ratio(w, &sel);
            let mut msg = format!("FREE: {} a {} e {} i {} node {} peri {}", p04_sel_lbl(&sel), pyfmt::fmt(g[0], ".2f"),
                pyfmt::fmt(g[1], ".2f"), pyfmt::fmt(g[2], ".0f"), pyfmt::fmt(g[3], ".0f"), pyfmt::fmt(g[4], ".0f"));
            if r.truthy() {
                msg += &format!(" (period {} x {})", pyfmt::fmt(r.f(), ".3f"), self._free_ref(w, &sel).pystr());
            }
            p04_log(w, msg);
        }
        V::None
    }

    /// `def free_chip_rect(canvas, i):`  (reference line 3156)
    pub fn free_chip_rect(&mut self, canvas: &V, i: &V) -> V {
        let r = self._hud_rect(canvas, &V::B(true));
        let (x0, y0, W, H) = (r.atf(0), r.atf(1), r.atf(2), r.atf(3));
        let un = W / 120.0;
        let cw = W / FREE_CHIPS.len() as f64;
        let yb = y0 + H + un;
        let i = i.i();
        tup![x0 + i as f64 * cw + 0.6 * un, yb, x0 + (i + 1) as f64 * cw - 0.6 * un, yb + FREE_CHIP_H * un]
    }

    /// `def free_chip_at(canvas, xy):`  (reference line 3165)
    pub fn free_chip_at(&mut self, canvas: &V, xy: &V) -> V {
        for (i, nm) in FREE_CHIPS.iter().enumerate() {
            let r = self.free_chip_rect(canvas, &V::I(i as i64));
            let (a, b, c, d) = (r.atf(0), r.atf(1), r.atf(2), r.atf(3));
            let (x, y) = (xy.atf(0), xy.atf(1));
            if a <= x && x <= c && b <= y && y <= d {
                return V::s(nm);
            }
        }
        V::None
    }

    /// `def free_chip(w, nm):`  (reference line 3174)
    pub fn free_chip(&mut self, w: &V, nm: &V) -> V {
        let fg = { let g = w.g("free_goals"); if g.truthy() { g } else { V::new_dict() } };
        if p04_in(nm, &["A", "B", "C"]) {
            if fg.has(nm.clone()) {
                w.set("free_sel", nm.clone());
            }
        } else if nm.str_eq("AB") {
            if self._free_paired(w).truthy() || (fg.has("A") && fg.has("B")) {
                w.set("free_sel", "AB");
            }
        } else if nm.str_eq("ROUND") {
            let sel = w.get_or("free_sel", "AB");
            let ns: Vec<V> = if sel.str_eq("AB") { vec![V::s("A"), V::s("B")] } else { vec![sel.clone()] };
            for n in ns {
                if fg.has(n.clone()) {
                    let o = fg.gk(n.clone());
                    fg.set(n, p04_list5(p04_clamp([o.atf(0), 0.0, o.atf(2), o.atf(3), o.atf(4)], self.p04_qmin())));
                }
            }
            let t = self.sim_t(w);
            w.set("free_t_edit", t);
            p04_log(w, format!("FREE: {} round (e 0)", p04_sel_lbl(&sel)));
        } else if nm.str_eq("RES") {
            self.free_resonate(w);
        } else if nm.str_eq("MENU") {
            self.hud_menu_toggle(w);
        }
        V::None
    }

    /// `def free_resonate(w):`  (reference line 3194)
    pub fn free_resonate(&mut self, w: &V) -> V {
        let fg = { let g = w.g("free_goals"); if g.truthy() { g } else { V::new_dict() } };
        let mut groups: Vec<Vec<&str>> = Vec::new();
        if self._free_paired(w).truthy() && fg.has("A") && fg.has("B") {
            groups.push(vec!["A", "B"]);
        } else {
            for n in ["A", "B"] { if fg.has(n) { groups.push(vec![n]); } }
        }
        if fg.has("C") {
            groups.push(vec!["C"]);
        }
        if groups.len() < 2 {
            p04_log(w, "FREE: RESONATE needs two orbits".to_string());
            return V::None;
        }
        let a0: Vec<f64> = groups.iter().map(|g| fg.gk(g[0]).atf(0)).collect();
        let mut rats: Vec<f64> = RES_RATIOS.iter().map(|&(p, q)| p as f64 / q as f64).collect();
        rats.extend(RES_RATIOS.iter().filter(|&&(p, q)| p != q).map(|&(p, q)| q as f64 / p as f64));
        // (the `order` dict of the reference is built but never read)
        fn ratio_order(x: f64) -> Option<i64> {
            let mut best: Option<i64> = None;
            for p in 1..7i64 {
                for q in 1..7i64 {
                    if (p as f64 / q as f64 - x).abs() < 1e-6 && best.map(|b| p + q < b).unwrap_or(true) {
                        best = Some(p + q);
                    }
                }
            }
            best.map(|b| b - 2)
        }
        let ng = groups.len();
        let mut best: Option<(f64, Vec<f64>)> = None;
        for rf in 0..ng {
            let mut opts: Vec<Vec<(f64, f64)>> = Vec::new();
            for k in 0..ng {
                if k == rf {
                    opts.push(vec![(a0[k], 0.0)]);
                    continue;
                }
                let mut cand: Vec<(f64, f64)> = Vec::new();
                for &P in rats.iter() {
                    let ak = a0[rf] * P.powf(2.0 / 3.0);
                    let ch = (ak / a0[k] - 1.0).abs();
                    if ch <= RES_MAX_CHANGE {
                        cand.push((ak, ch));
                    }
                }
                cand.sort_by(|x, y| x.1.partial_cmp(&y.1).unwrap_or(std::cmp::Ordering::Equal));
                cand.truncate(5);
                opts.push(cand);
            }
            // combos(0): the cartesian product, opts[0] outermost
            let mut combos: Vec<Vec<(f64, f64)>> = vec![Vec::new()];
            for o in opts.iter().rev() {
                let mut nxt = Vec::new();
                for c in o.iter() {
                    for rest in combos.iter() {
                        let mut v = vec![*c];
                        v.extend(rest.iter().copied());
                        nxt.push(v);
                    }
                }
                combos = nxt;
            }
            for combo in combos.iter() {
                let sizes: Vec<f64> = combo.iter().map(|c| c.0).collect();
                let n = sizes.len();
                let mut close = false;
                'o: for i in 0..n { for j in (i + 1)..n { if (sizes[i] - sizes[j]).abs() < RES_MIN_SEP { close = true; break 'o; } } }
                if close { continue; }
                let chs: Vec<f64> = combo.iter().map(|c| c.1).collect();
                let mut score = np::py_sum(&chs);
                let mut ok = true;
                for i in 0..n {
                    for j in (i + 1)..n {
                        match ratio_order((sizes[j] / sizes[i]).powf(1.5)) {
                            None => { ok = false; break; }
                            Some(o) => { score += RES_W_ORDER * o as f64; }
                        }
                    }
                    if !ok { break; }
                }
                if ok && best.as_ref().map(|b| score < b.0).unwrap_or(true) {
                    best = Some((score, sizes));
                }
            }
        }
        let Some((_, sizes)) = best else {
            p04_log(w, format!("FREE: RESONATE found no close resonant setup (sizes would move > {} % or orbits meet)",
                pyfmt::fmt(RES_MAX_CHANGE * 100.0, ".0f")));
            return V::None;
        };
        for (g, &a) in groups.iter().zip(sizes.iter()) {
            for n in g.iter() {
                let old = fg.gk(*n);
                fg.set(*n, p04_list5(p04_clamp([a, old.atf(1), old.atf(2), old.atf(3), old.atf(4)], self.p04_qmin())));
            }
        }
        let t = self.sim_t(w);
        w.set("free_t_edit", t);
        let lbl: Vec<String> = groups.iter().map(|g| g.join("+")).collect();
        let mut pairs: Vec<String> = Vec::new();
        for i in 0..ng {
            for j in (i + 1)..ng {
                let x = (sizes[j] / sizes[i]).powf(1.5);
                let mut pq: Option<(i64, i64)> = None;
                for p in 1..7i64 {
                    for q in 1..7i64 {
                        if (p as f64 / q as f64 - x).abs() < 1e-6 && pq.map(|b| p + q < b.0 + b.1).unwrap_or(true) {
                            pq = Some((p, q));
                        }
                    }
                }
                let pq = pq.expect("ValueError: min() arg is an empty sequence");
                pairs.push(format!("{}:{} {}:{}", lbl[j], lbl[i], pq.0, pq.1));
            }
        }
        let sz: Vec<String> = lbl.iter().zip(sizes.iter()).map(|(l, a)| format!("{} {}", l, pyfmt::fmt(*a, ".2f"))).collect();
        p04_log(w, format!("FREE: RESONATE -- {} | sizes {}", pairs.join(", "), sz.join(", ")));
        V::None
    }

    /// `def free_input(w, xb, edges, dt):`  (reference line 3282)
    pub fn free_input(&mut self, w: &V, xb: &V, edges: &V, dt: &V) -> V {
        if !w.g("free_goals").truthy() {
            return V::None;
        }
        if edges.contains_str("rb") || edges.contains_str("lb") {
            let st = if edges.contains_str("rb") { 1 } else { -1 };
            self.free_cycle(w, &V::I(st));
        }
        let dz = |v: f64| if v.abs() < FREE_DZ { 0.0 } else { v };
        let ls = { let x = xb.g("ls"); if x.truthy() { x } else { list![0.0, 0.0] } };
        let rs = { let x = xb.g("rs"); if x.truthy() { x } else { list![0.0, 0.0] } };
        let (lx, ly, rx, ry) = (dz(ls.atf(0)), -dz(ls.atf(1)), dz(rs.atf(0)), -dz(rs.atf(1)));
        let snap: i64 = if edges.contains_str("hat_up") { 1 } else if edges.contains_str("hat_down") { -1 } else { 0 };
        let dw = FREE_STEP_W * ((edges.contains_str("hat_right") as i64 - edges.contains_str("hat_left") as i64) as f64);
        let reset = edges.contains_str("y");
        if !(lx != 0.0 || ly != 0.0 || rx != 0.0 || ry != 0.0 || snap != 0 || dw != 0.0 || reset) {
            return V::None;
        }
        let dt = dt.f();
        self.free_apply(w, &V::F(FREE_RATE_A * ly * dt), &V::F(FREE_RATE_E * lx * dt), &V::F(FREE_RATE_I * ry * dt),
                        &V::F(FREE_RATE_N * rx * dt), &V::I(snap), &V::F(dw), &V::B(reset), &V::B(false));
        V::None
    }

    /// `def _free_hud_text(w):`  (reference line 3300)
    pub fn _free_hud_text(&mut self, w: &V) -> V {
        let fg = w.g("free_goals");
        let sel = w.get_or("free_sel", "AB");
        let f = w.g("form");
        let mut l1 = format!("FREE {}", p04_sel_lbl(&sel));
        if self._free_paired(w).truthy() { l1 += " SHOE"; }
        if f.og("lock").truthy() { l1 += " LOCK"; }
        let g = fg.og(p04_sel0(&sel));
        if g.is_none() {
            return list![l1, "-", "-"];
        }
        let l2 = format!("A{} E{} I{}", pyfmt::fmt(g.atf(0), ".2f"), pyfmt::fmt(g.atf(1), ".2f"), pyfmt::fmt(g.atf(2), "3.0f"));
        let r = self._free_ratio(w, &sel);
        let mut l3 = format!("N{} W{}", pyfmt::fmt(g.atf(3), "3.0f"), pyfmt::fmt(g.atf(4), "3.0f"));
        if r.truthy() {
            l3 += &format!(" {}{}", self._free_ref(w, &sel).pystr(), pyfmt::fmt(r.f(), "5.2f"));
        }
        list![l1, l2, l3]
    }

    /// `def _form_frame(g):`  (reference line 3315)
    pub fn _form_frame(&mut self, g: &V) -> V {
        let (p, q, n) = p04_frame(g);
        tup![p, q, n]
    }

    /// `def _form_M(w, nm, g):`  (reference line 3324)
    pub fn _form_M(&mut self, w: &V, nm: &V, g: &V) -> V {
        V::F(self.p04_form_M(w, nm, g))
    }
    fn p04_form_M(&mut self, w: &V, nm: &V, g: &V) -> f64 {
        let (p, q, _) = p04_frame(g);
        let (r, _) = self.p04_rel(w, nm);
        let nu = np::dot3(r, q).atan2(np::dot3(r, p));
        let e = g.atf(1);
        let E = 2.0 * ((1.0 - e).sqrt() * (0.5 * nu).sin()).atan2((1.0 + e).sqrt() * (0.5 * nu).cos());
        E - e * E.sin()
    }

    /// `def _form_goal(w, nm, kind=None):`  (reference line 3333)
    pub fn _form_goal(&mut self, w: &V, nm: &V, kind: &V) -> V {
        let kind = if kind.truthy() { kind.clone() } else { w.g("mode") };
        let g = self._forms(w, &kind).g(nm.clone());
        if g.is_none() || !p04_in_ids(w, nm) || !p04_has_sim(w) {
            return tup![V::None, V::None];
        }
        if kind.str_eq(MODE_FREE) {
            let ge = self._free_goal_eff(w, nm, &g);
            return tup![ge, V::None];
        }
        if g.str_eq("home") {
            let g = tup![w.gk("home").get_or(nm.clone(), PAIR_A), 0.0, 0.0, 0.0, 0.0];
            if nm.str_eq("B") && p04_in_ids(w, &V::s("A")) {
                let mb = self.p04_form_M(w, &V::s("B"), &g);
                let ma = self.p04_form_M(w, &V::s("A"), &g);
                return tup![g.clone(), p04_wrap(mb - ma - PI)];
            }
            return tup![g, V::None];
        }
        if kind.str_eq(MODE_WEAVE) && WEAVE_PHASE().has(nm.clone()) && p04_in_ids(w, &V::s("A")) {
            let m1 = self.p04_form_M(w, nm, &g);
            let gA = FORMS().gk(kind.clone()).gk("A");
            let m2 = self.p04_form_M(w, &V::s("A"), &gA);
            let ph = p04_wrap(m1 - m2 - np::radians(WEAVE_PHASE().gk(nm.clone()).f()));
            return tup![g, ph];
        }
        tup![g, V::None]
    }

    /// `def _form_need(w, nm, base=False):`  (reference line 3351)
    pub fn _form_need(&mut self, w: &V, nm: &V, base: &V) -> V {
        let gp = self._form_goal(w, nm, &V::None);
        let (g, ph) = (gp.at(0), gp.at(1));
        if g.is_none() {
            return tup![V::None, V::None];
        }
        let (mut a, e) = (g.atf(0), g.atf(1));
        if ph.is_some() && !base.truthy() {
            a *= 1.0 + np::pymax(-FORM_R_OFF, np::pymin(FORM_R_OFF, FORM_K_PH * ph.f()));
        }
        let (p, q, _) = p04_frame(&g);
        let (r, v) = self.p04_rel(w, nm);
        let mu = self.part(w, 0).pt().m + self.p04_m(w, nm);
        let nu = np::dot3(r, q).atan2(np::dot3(r, p));
        let sl = a * (1.0 - e * e);
        let X = np::scale3(np::add3(np::scale3(p, nu.cos()), np::scale3(q, nu.sin())), sl / (1.0 + e * nu.cos()));
        let mut Vv = np::add3(np::scale3(p, -nu.sin()), np::scale3(q, e + nu.cos()));
        let rn = np::pymax(np::norm3(r), 1e-9);
        let s = (mu * np::pymax(2.0 / rn - 1.0 / a, 0.0)).sqrt() / np::pymax(np::norm3(Vv), 1e-12);
        Vv = np::scale3(Vv, s);
        let out = np::sub3(np::add3(Vv, p04_clip(np::scale3(np::sub3(X, r), FORM_K_POS), FORM_VR_MAX)), v);
        tup![out, ph]
    }

    /// `def _form_update(w):`  (reference line 3373)
    pub fn _form_update(&mut self, w: &V) -> V {
        self.tr("_form_update", w);
        let (f, kind) = (w.g("form"), w.g("mode"));
        let ids = w.gk("ids");
        let goaled: Vec<V> = self._forms(w, &kind).keys().into_iter().filter(|nm| ids.contains(nm)).collect();
        if f.is_none() || goaled.is_empty() {
            p04_log(w, format!("FORMATION {}: no goaled moon left -- back to normal", kind.pystr()));
            self._mode_set(w, &V::s(MODE_NORMAL), &V::None);
            return V::None;
        }
        let (mut ev, mut pv) = (0.0f64, 0.0f64);
        for nm in goaled.iter() {
            let r = self._form_need(w, nm, &V::B(true));
            let (err, ph) = (r.at(0), r.at(1));
            ev = np::pymax(ev, np::norm3(err.v3()));
            pv = np::pymax(pv, if ph.is_some() { ph.f().abs() } else { 0.0 });
        }
        f.set("err", ev);
        f.set("ph", pv);
        if kind.str_eq(MODE_RETURN) && self.goal_step_on(w) {
            // GOAL FIX: home = every moon's orbit back (the orbit fix's own measure) and the pair inside its band; no
            // "B opposite A" (the horseshoe has no fixed phase)
            let t = self.sim_t(w) - f.gk("t0").f();
            let mut worst = 0.0f64;
            for nm in ["A", "B", "C"] {
                let vn = V::s(nm);
                if p04_in_ids(w, &vn) { worst = np::pymax(worst, np::norm3(self.moon_dv(w, &vn).v3())); }
            }
            if (worst < 2.0 * D_SHAPE && !self._pair_off(w).truthy()) || t > RETURN_MAX {
                p04_log(w, format!("RETURN {} after {} su (worst orbit error {}) -- normal",
                    if t <= RETURN_MAX { "done" } else { "timed out" }, pyfmt::fmt(t, ".0f"), pyfmt::fmt(worst, ".3f")));
                self._mode_set(w, &V::s(MODE_NORMAL), &V::None);
            }
            return V::None;
        }
        if kind.str_eq(MODE_RETURN) {
            let t = self.sim_t(w) - f.gk("t0").f();
            if (ev < 1.5 * FORM_LOCK_V && pv < RETURN_PH) || t > RETURN_MAX {
                p04_log(w, format!("RETURN {} after {} su (speed error {}, B {} deg off opposite A) -- normal",
                    if t <= RETURN_MAX { "done" } else { "timed out" }, pyfmt::fmt(t, ".0f"), pyfmt::fmt(ev, ".3f"),
                    pyfmt::fmt(np::degrees(pv), ".0f")));
                self._mode_set(w, &V::s(MODE_NORMAL), &V::None);
            }
            return V::None;
        }
        if !f.gk("lock").truthy() && ev < FORM_LOCK_V && pv < FORM_LOCK_PH {
            let locks = f.gk("locks");
            let nl = match locks { V::I(i) => V::I(i + 1), x => V::F(x.f() + 1.0) };
            f.set("lock", true);
            f.set("locks", nl);
            let dt = self.sim_t(w) - f.gk("t0").f();
            p04_log(w, format!("FORMATION {} LOCK #{} after {} su (worst speed error {}, phase {} deg)",
                kind.pystr(), f.gk("locks").pystr(), pyfmt::fmt(dt, ".0f"), pyfmt::fmt(ev, ".3f"),
                pyfmt::fmt(np::degrees(pv), ".1f")));
        } else if f.gk("lock").truthy() && (ev > 3.0 * FORM_LOCK_V || pv > 3.0 * FORM_LOCK_PH) {
            f.set("lock", false);
            p04_log(w, format!("FORMATION {} lost the lock (speed error {}, phase {} deg)",
                kind.pystr(), pyfmt::fmt(ev, ".3f"), pyfmt::fmt(np::degrees(pv), ".1f")));
        }
        V::None
    }

}
