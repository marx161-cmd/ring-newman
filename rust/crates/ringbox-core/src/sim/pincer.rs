//! THE PAD PINCER (2026-11-25, branch pincer; NOT a sim.py port). Operator: "they're too dumb to grind down C with
//! thrusters ... why don't they do the pincer as before?", then "they need to communicate for this, and they can do
//! position control while doing a pincer, just the ship on the side they wanna move must pulse its laser carefully",
//! "they can do the pincer in any of the 360 degrees and push and pull that way", "they just need to exactly mirror
//! whatever thruster the other one fires".
//! With the pads on (TEAM_PADS) and TEAM_PINCER, a TRIM (the rules' trim, the UPKEEP trim, the far flip's trim escape)
//! is ONE JOINT DECISION OF THE PAIR per frame:
//!   - the AXIS: the two stations are the moon's centre +- u x d_stand, u a unit vector kept in the moon's own frame
//!     (R radial / A along the track / N the plane normal) so it does not have to chase the orbit. It rests on the
//!     radial axis (the 2026-10-26 pincer) and leans toward the moon's orbit need (moon_dv) as far as that need asks
//!     (full lean at PINCER_LEAN_FULL), turned at most PINCER_TURN rad / su in that frame, and only while the pair is
//!     IN POSITION (a balanced pincer on a slightly wrong axis beats chasing the axis and losing the pair). A turn that
//!     would put a station inside the no-go zone or near another moon is not made; a current axis that does falls
//!     back toward the radial one.
//!   - IN POSITION = the RELATION of the two ships, not two parking spots: opposite each other through the moon's
//!     centre within PINCER_OPP_DEG, both between the moon's surface (+ a margin) and d_stand + PINCER_D_SLACK.
//!   - FIRE = both or neither: both buttons held, both noses within TEAM_FIRE_WIN of the moon's CENTRE, in position.
//!     The beams go through the centre (their pushes cancel), the plume still leaves where the plume rule wants
//!     (_plume_hit's normal = the jet), so the debris goes where it went before.
//!   - THE STEER: the beam SHARE (s0 / 1 - s0, the total -- and so the mass taken off -- unchanged) is servoed so that
//!     the pair's net push is the moon's orbit need over PINCER_TAU su, bounded to 0.5 +- PINCER_SHR (no bang-bang);
//!     solved on the REAL beam directions, so it also cancels what it can of the imperfect opposition. The residual
//!     (net push the servo did not want) is booked in the team dict ("pin_res") for the readout.
//! Off (the default): nothing here is called; every path as before.
#![allow(non_snake_case)]
use crate::consts::*;
use crate::np;
use crate::np::{add3, cross3, div3, dot3, norm3, scale3, sub3};
use crate::rb::Rb;
use crate::value::{V, V3};
use super::hole::NOGO_R;

/// the axis leans fully onto the orbit need at this need (speed units); below, in proportion
pub const PINCER_LEAN_FULL: f64 = 0.02;
/// the axis turns at most this fast in the moon's frame (rad per sim unit), and only while the pair is in position
pub const PINCER_TURN: f64 = 0.15;
/// in position: opposite through the centre within this (deg)
pub const PINCER_OPP_DEG: f64 = 12.0;
/// in position: no farther from the centre than d_stand + this
pub const PINCER_D_SLACK: f64 = 0.25;
/// in position: no closer to the centre than the moon's radius + this
pub const PINCER_D_MIN: f64 = 0.03;
/// the share servo: the need is delivered over this many sim units of firing ...
pub const PINCER_TAU: f64 = 8.0;
/// ... with ship 0's share kept in 0.5 +- this
pub const PINCER_SHR: f64 = 0.2;
/// the keep-out of a station: this far outside the no-go radius, this far outside another moon's surface
pub const PINCER_NOGO_PAD: f64 = 0.15;
pub const PINCER_MOON_PAD: f64 = 0.12;
/// the trim is dropped for an orbit repair only when the orbit is off by more than this (the servo holds the rest)
pub const PINCER_ORBIT_MAX: f64 = 0.25;

fn unit(v: V3) -> V3 { let n = norm3(v); if n > 1e-12 { div3(v, n) } else { [0.0; 3] } }

/// the joint decision of one frame
pub struct PinFire {
    /// both ships in position (the relation)
    pub inpos: bool,
    /// both fire this frame
    pub fire: bool,
    /// ship 0's share (ship 1: 1 - s0)
    pub s0: f64,
    /// beam directions (ship -> the moon's centre), unit
    pub fh: [V3; 2],
}

impl Rb {
    /// the pincer is on (switch + the pads)
    #[inline] pub fn pincer_on(&self) -> bool { self.TEAM_PINCER && self.team_pads_on() }

    /// the moon's frame (R radial in its plane, A along the track, N its plane normal)
    pub(crate) fn pin_frame(&mut self, w: &V, T: &V) -> (V3, V3, V3) {
        let xT = self._pp(w, T).xyz();
        let r = sub3(xT, self.part(w, 0).xyz());
        let n_plv = self._plane_n(w, T);
        let Nh = if n_plv.is_none() { [0.0, 0.0, 1.0] } else { n_plv.v3() };
        let mut Rh = if n_plv.is_none() { [r[0], r[1], 0.0] } else { sub3(r, scale3(Nh, dot3(r, Nh))) };
        Rh = div3(Rh, np::pymax(norm3(Rh), 1e-12));
        (Rh, cross3(Nh, Rh), Nh)
    }

    /// is the station pair xT +- u d clear (no-go zone, other moons)?
    fn pin_clear(&mut self, w: &V, T: &V, u: V3, d: f64) -> bool {
        let xT = self._pp(w, T).xyz();
        let xs = self.part(w, 0).xyz();
        let ids = w.gk("ids").iter_vec();
        for sg in [1.0, -1.0] {
            let p = add3(xT, scale3(u, sg * d));
            if self.HOLE_WORLD && norm3(sub3(p, xs)) < NOGO_R + PINCER_NOGO_PAD { return false; }
            for n in ids.iter() {
                if n == T || !self.kind(n).str_eq("moon") { continue; }
                let q = self._pp(w, n).pt();
                if norm3(sub3(p, q.xyz())) < q.r + PINCER_MOON_PAD { return false; }
            }
        }
        true
    }

    /// THE AXIS for this frame (world unit vector; ship 0 sits at +u, ship 1 at -u). Kept in w["team"]["pax"] as its
    /// components in the moon's frame; turned toward the wanted lean by at most PINCER_TURN x hf, only while `paired`.
    /// `need` = the moon's orbit need (speed units), `rest` = the resting axis in the moon's frame ([1, 0, 0] radial; the
    /// dual ring's burn / keep: [0, 1, 0] along the track, where its stations were); a rest axis whose stations are not
    /// clear is swung in the plane by 30 / 60 / 90 deg until they are.
    pub fn pincer_axis(&mut self, w: &V, T: &V, hf: f64, paired: bool, need: V3, rest: V3) -> V3 {
        let tm = w.gk("team");
        let (R, A, N) = self.pin_frame(w, T);
        let to_w = |l: V3| unit(add3(add3(scale3(R, l[0]), scale3(A, l[1])), scale3(N, l[2])));
        let to_l = |g: V3| [dot3(g, R), dot3(g, A), dot3(g, N)];
        let key = V::tuple(vec![T.clone(), tm.gk("t0")]);
        let mut cur: V3 = if tm.g("pax_for") == key && tm.g("pax").is_some() { tm.gk("pax").v3() } else {
            // a new trim: start on the rest axis (radial: ship 0 outside, as TRIM_P phi 0 / 180)
            tm.set("pax_for", key);
            rest
        };
        let d = self.d_stand(w, T);
        // the rest axis, swung in the plane until its stations are clear
        let mut rest_c = rest;
        for deg in [0.0f64, 30.0, -30.0, 60.0, -60.0, 90.0] {
            let a = deg.to_radians();
            let c = unit(add3(scale3(rest, a.cos()), scale3([-rest[1], rest[0], 0.0], a.sin())));
            if self.pin_clear(w, T, to_w(c), d) { rest_c = c; break; }
        }
        // the wanted axis: the rest axis, leaning onto the need (the sign of each kept on the current side: u ~ -u)
        let nn = norm3(need);
        let rad_l = if dot3(rest_c, cur) >= 0.0 { rest_c } else { scale3(rest_c, -1.0) };
        let mut want = rad_l;
        if nn > 1e-9 {
            let mut nl = unit(to_l(need));
            if dot3(nl, cur) < 0.0 { nl = scale3(nl, -1.0); }
            let k = (nn / PINCER_LEAN_FULL).clamp(0.0, 1.0);
            want = unit(add3(scale3(rad_l, 1.0 - k), scale3(nl, k)));
            if norm3(want) < 0.5 { want = nl; }
        }
        let cur_ok = self.pin_clear(w, T, to_w(cur), d);
        if !cur_ok { want = rad_l; }
        if paired || !cur_ok {
            let ang = dot3(cur, want).clamp(-1.0, 1.0).acos();
            let step = PINCER_TURN * hf;
            let nxt = if ang <= step { want } else {
                // rotate cur toward want by `step` in their common plane
                let perp = unit(sub3(want, scale3(cur, dot3(cur, want))));
                if norm3(perp) < 0.5 { cur } else { unit(add3(scale3(cur, step.cos()), scale3(perp, step.sin()))) }
            };
            if !cur_ok || self.pin_clear(w, T, to_w(nxt), d) { cur = nxt; }
        }
        tm.set("pax", V::from(cur));
        to_w(cur)
    }

    /// THE JOINT DECISION of the pair this frame (pads on, trim of T): in position, fire, the shares, the beams.
    /// `servo_s0` = an external share (the dual ring's burn servo) instead of the pincer's own.
    /// `need` = the moon's orbit need, delivered over `tau` su of firing with ship 0's share in 0.5 +- `shr`.
    pub fn pincer_fire(&mut self, w: &V, T: &V, ships: &[V], need: V3, tau: f64, shr: f64) -> PinFire {
        let pT = self._pp(w, T).pt();
        let (xT, rT, mT) = (pT.xyz(), pT.r, pT.m);
        let mut out = PinFire { inpos: false, fire: false, s0: 0.5, fh: [[0.0; 3]; 2] };
        let ids = w.gk("ids");
        if ships.len() != 2 || !ships.iter().all(|s| ids.contains(s)) { return out; }
        let x0 = self._pp(w, &ships[0]).xyz();
        let x1 = self._pp(w, &ships[1]).xyz();
        let (a, b) = (sub3(x0, xT), sub3(x1, xT));
        let (da, db) = (norm3(a), norm3(b));
        out.fh = [unit(neg(a)), unit(neg(b))];
        let d = self.d_stand(w, T);
        let opp = 180.0 - np::degrees((dot3(a, b) / np::pymax(da * db, 1e-12)).clamp(-1.0, 1.0).acos());
        let near = |x: f64| x >= rT + PINCER_D_MIN && x <= d + PINCER_D_SLACK;
        out.inpos = opp <= PINCER_OPP_DEG && near(da) && near(db);
        if !out.inpos { return out; }
        let (f0, f1) = (out.fh[0], out.fh[1]);
        out.fire = self.team_fire_ok(w, &ships[0], f0, "pad_rb") && self.team_fire_ok(w, &ships[1], f1, "pad_rb");
        // THE STEER: net push rate = full x (s0 f0 + (1 - s0) f1); wanted = need / PINCER_TAU
        let full = 2.0 * F_LASER * TRIM_RECOIL / np::pymax(mT, 1e-12);
        let df = sub3(f0, f1);
        let dd = dot3(df, df);
        let s0 = if dd > 1e-9 {
            let want = div3(need, tau * full);
            (dot3(sub3(want, f1), df) / dd).clamp(0.5 - shr, 0.5 + shr)
        } else { 0.5 };
        out.s0 = s0;
        out
    }

    /// the pincer's readout (once per trim frame): frames, in position, fired together (w["team"] pin_n / pin_in /
    /// pin_f, reset per job) + a log line at the first joint shot and every PINCER_LOG_SU of the job
    pub fn pincer_book(&mut self, w: &V, T: &V, pf: &PinFire) {
        let tm = w.gk("team");
        let key = V::tuple(vec![T.clone(), tm.gk("t0")]);
        if tm.g("pin_bk") != key {
            tm.set("pin_bk", key);
            for k in ["pin_n", "pin_in", "pin_f"] { tm.set(k, V::I(0)); }
            tm.set("pin_first", V::None);
        }
        let inc = |k: &str| { let c = tm.get_or(k, V::I(0)).i(); tm.set(k, V::I(c + 1)); };
        inc("pin_n");
        if pf.inpos { inc("pin_in"); }
        if pf.fire { inc("pin_f"); }
        let t = self.sim_t(w);
        let t0 = tm.gk("t0").f();
        let pct = |k: &str| 100.0 * tm.gk(k).f() / tm.gk("pin_n").f().max(1.0);
        let mx = { let mt = self.mass_target(T); let m = self._pp(w, T).pt().m; if mt.truthy() { 100.0 * m / mt.f() } else { -1.0 } };
        if pf.fire && tm.g("pin_first").is_none() {
            tm.set("pin_first", t);
            w.gk("log").push(V::from(format!("TEAM PINCER on {}: paired and firing together {:.1} sim units after the job began ({:.0} % of its design mass, shares {:.2} / {:.2})",
                T.pystr(), t - t0, mx, pf.s0, 1.0 - pf.s0)));
        }
        let n = tm.gk("pin_n").i();
        if n > 0 && n % PINCER_LOG_FRAMES == 0 {
            let need = norm3(self.moon_dv(w, T).v3());
            w.gk("log").push(V::from(format!("TEAM PINCER on {}: {:.0} sim units in, fired together {:.0} % of the trim (in position {:.0} %), {:.0} % of its design mass, orbit off {:.3}, shares {:.2} / {:.2}",
                T.pystr(), t - t0, pct("pin_f"), pct("pin_in"), mx, need, pf.s0, 1.0 - pf.s0)));
        }
    }
}

/// a pincer log line every this many trim frames (500 = 10 su at 1x)
pub const PINCER_LOG_FRAMES: i64 = 500;

#[inline] fn neg(v: V3) -> V3 { [-v[0], -v[1], -v[2]] }
