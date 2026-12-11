//! TEAM PADS (2026-11-25, NOT a sim.py port; shader-backdrop ring_newman.mp TODO.md "SHIPS A / B", branch ab-team):
//! ships A / B (ship0 / ship1) become THE SAME SHIP AS SHIP P -- main drive PLAYER_A along the nose, manoeuvring
//! thruster pairs at nose and tail (THRUSTER_SHIP x the main drive each, slide / turn shared per pair) -- flown from
//! their OWN virtual pads (inputs["xb_ship0"] / ["xb_ship1"], ship P's keys + "side", btn rb = laser, btn y = nuke).
//! The team's RULES keep choosing the JOB (which body, which push / catch / break-up, when, the route); they no longer
//! thrust the ships: every place that kicked a ship now PUBLISHES the job (w["ships"][sn]["job"]) and keeps the wanted
//! acceleration only as a readout ("a_rule"). Weapons go out along the NOSE: a laser acts only while its button is held
//! and the nose is within TEAM_FIRE_WIN deg of the target; a nuke launches along the nose when its button is pressed
//! and the nose is inside TEAM_NUKE_WIN deg (3) of its aim point (the rules still decide THAT a nuke is due and its yield).
//! Switches (rb.rs): TEAM_PADS (off by default; only meaningful with HOLE_WORLD -- or TEAM_PLAIN, the phone's plain
//! world, 2026-11-25 phone-flight -- and THRUSTER_SHIP > 0) and TEAM_PUBLISH
//! (publish the jobs + the weapon readouts while the rules still fly: the "today's ships" readout). Both off = the
//! world exactly as before (no key written, no arithmetic changed; checked by the ringbox-teamtest team_ref hashes).
#![allow(non_snake_case)]
use crate::consts::*;
use crate::np;
use crate::np::{add3, cross3, div3, dot3, norm3, scale3, sub3};
use crate::rb::Rb;
use crate::value::{V, V3};
use crate::dict;

#[inline] fn xbdz(v: f64) -> f64 { if v.abs() < XB_DZ { 0.0 } else { v } }
/// sim.py _rot (as p01_top.rs p01_rot: the same arithmetic order as ship P's player step)
fn rot(v: V3, axis: V3, ang: f64) -> V3 {
    let (c, sn) = (ang.cos(), ang.sin());
    add3(add3(scale3(v, c), scale3(cross3(axis, v), sn)), scale3(scale3(axis, dot3(axis, v)), 1.0 - c))
}
fn unit(v: V3) -> V3 { let n = norm3(v); if n > 1e-12 { div3(v, n) } else { [0.0; 3] } }

impl Rb {
    /// ships A / B fly on their pads (TEAM_PADS + HOLE_WORLD + THRUSTER_SHIP > 0); TEAM_PLAIN (phone-flight) = also in
    /// the plain world
    #[inline] pub fn team_pads_on(&self) -> bool { self.TEAM_PADS && (self.HOLE_WORLD || self.TEAM_PLAIN) && self.THRUSTER_SHIP > 0.0 }
    /// the jobs are published (pads on, or the readout switch)
    #[inline] pub fn team_publish_on(&self) -> bool { self.team_pads_on() || self.TEAM_PUBLISH }

    /// THE ENGINE for a team ship at a rule's kick site: pads off = the old direct kick (identical arithmetic);
    /// pads on = no kick, the rule's wanted acceleration kept as a readout only. Returns true when it kicked.
    pub fn team_kick(&mut self, w: &V, sn: &V, p: &V, a: V3, h: f64) -> bool {
        if self.team_pads_on() {
            w.gk("ships").gk(sn.clone()).set("a_rule", V::from(a));
            return false;
        }
        p.pmut(|q| { q.vx += a[0] * h; q.vy += a[1] * h; q.vz += a[2] * h; });
        true
    }

    /// 2026-11-25 HOLE WORLD (user: "why are they crashing into moons? do they know about them growing?"): a ship's
    /// station sits D_STAND from the moon's CENTRE -- tuned for moons of radius ~0.08 (0.22 of room). A moon that
    /// grew (the POLAR / DUAL RING plow: C at 50x its mass = radius 0.27) left 0.026 = exactly the crash margin: the
    /// rules parked the ships on its surface (10 wrecks in one live polar ring). Here the station keeps that room:
    /// max(D_STAND, radius + D_STAND_ROOM). The firing ranges that are multiples of D_STAND use it too. Outside the
    /// hole world: D_STAND, unchanged.
    /// (phone-flight: the same room for the PAD ships of the plain world -- TEAM_PLAIN with the pads on; the rules'
    /// own ships keep D_STAND.)
    pub fn d_stand(&mut self, w: &V, T: &V) -> f64 {
        if !self.HOLE_WORLD && !(self.TEAM_PLAIN && self.team_pads_on()) { return D_STAND; }
        let k = self.id_index(w, T);
        let r = self.part(w, k).pt().r;
        D_STAND.max(r + D_STAND_ROOM)
    }

    /// may a nuke with flight time tf (sim units) be launched this frame? Its BLAST must land on a beat (rb.rs BEAT_AHEAD);
    /// without beats ahead: the host's plain gate.
    pub fn beat_blast_ok(&self, tf: f64) -> bool {
        if self.BEAT_AHEAD.is_empty() { return self.BEAT_GATE; }
        let tf_s = tf / (SIM_RATE * self.SIM_SPEED).max(1e-6);
        self.BEAT_AHEAD.iter().any(|b| (b - tf_s).abs() <= self.BEAT_WIN)
    }

    /// every frame before the rules run (ships_step top): the jobs of the last frame are cleared; a site re-publishes
    pub fn team_jobs_clear(&mut self, w: &V) {
        if !self.team_publish_on() { return; }
        let ships = w.gk("ships");
        for sn in SHIPS {
            if ships.has(*sn) { ships.gk(*sn).set("job", V::None); }
        }
        if self.call_on() && ships.has(PLAYER) { ships.gk(PLAYER).set("job", V::None); }   // (call-p: ship P's job too)
    }

    /// PUBLISH ship sn's job: `kind` (fix / feed / demolish / trim / star / farm / herd / beam ...), the target body
    /// (a name, "star" for a station round the star), the station S / its velocity vS (world frame, stored relative to
    /// the target: rel = S - xT, vrel = vS - vT), the push direction d (unit, or None) and the route's next waypoint
    /// (world point) when the way to the station must go round the star's keep-out. Weapons: set later by
    /// team_job_weapons. Returns the job dict (None when not publishing).
    pub fn team_job(&mut self, w: &V, sn: &V, kind: &str, target: &V, S: V3, vS: V3, d: Option<V3>) -> V {
        if !self.team_publish_on() { return V::None; }
        let k = self.id_index(w, target);
        let pt = self.part(w, k).pt();
        let (xT, vT) = (pt.xyz(), pt.vxyz());
        let x = self._pp(w, sn).xyz();
        let rt = self._route(w, &V::from(x), &V::from(S));
        let via = if rt.at(1).truthy() { rt.at(0) } else { V::None };
        let job = dict! {"kind" => kind, "target" => target.clone(), "rel" => V::from(sub3(S, xT)), "vrel" => V::from(sub3(vS, vT)),
                         "dir" => match d { Some(v) => V::from(v), None => V::None }, "via" => via,
                         "laser" => false, "nuke" => false, "aim_rel" => V::None, "t" => self.sim_t(w)};
        w.gk("ships").gk(sn.clone()).set("job", job.clone());
        job
    }

    /// the job's weapons this frame: laser wanted / nuke wanted, and the point to aim at (world, stored relative to the
    /// target); + the readout counters (frames wanted / delivered) the harness reads
    pub fn team_job_weapons(&mut self, w: &V, sn: &V, laser: bool, nuke: bool, aim: Option<V3>) {
        if !self.team_publish_on() { return; }
        let s = w.gk("ships").gk(sn.clone());
        let job = s.g("job");
        if job.is_none() { return; }
        if laser { job.set("laser", true); }
        if nuke { job.set("nuke", true); }
        if let Some(p) = aim {
            let tk = self.id_index(w, &job.gk("target"));
            let xT = self.part(w, tk).xyz();
            job.set("aim_rel", V::from(sub3(p, xT)));
        }
    }

    /// readout counter += 1 (int) on ship sn ("st_lw" laser frames wanted, "st_lf" fired, "st_nw" nuke frames wanted,
    /// "st_nl" nukes launched, "st_nb" frames a due nuke waited for the nose / the button, "st_lr" frames the RULES would
    /// fire the laser -- the station / geometry right -- before the nose gate)
    pub fn team_count(&mut self, w: &V, sn: &V, key: &str) {
        if !self.team_publish_on() { return; }
        let s = w.gk("ships").gk(sn.clone());
        let c = s.get_or(key, V::I(0)).i();
        s.set(key, V::I(c + 1));
    }

    /// may ship sn fire along `dir` now (pads on: the button held + the nose within TEAM_FIRE_WIN deg; pads off: always)
    pub fn team_fire_ok(&mut self, w: &V, sn: &V, dir: V3, btn: &str) -> bool {
        if !self.team_pads_on() { return true; }
        let s = w.gk("ships").gk(sn.clone());
        if !s.get_or(btn, false).truthy() { return false; }
        let fw = if sn.str_eq(PLAYER) { self._PLAYER.gk("fw").v3() } else {   // (call-p: ship P's nose is _PLAYER's)
            let att = s.g("att");
            if att.is_none() { return false; }
            att.gk("fw").v3()
        };
        let d = unit(dir);
        let win = if btn == "pad_y" { self.TEAM_NUKE_WIN } else { self.TEAM_FIRE_WIN };
        norm3(d) > 0.5 && dot3(fw, d) >= np::radians(win).cos()
    }

    /// the nose of ship sn (pads on), None otherwise
    pub fn team_nose(&self, w: &V, sn: &V) -> Option<V3> {
        if !self.team_pads_on() { return None; }
        let att = w.gk("ships").gk(sn.clone()).g("att");
        if att.is_none() { None } else { Some(att.gk("fw").v3()) }
    }

    /// the attitude of ship sn, made on first use: the nose along its motion round the star, the horizon level
    fn team_att(&mut self, w: &V, sn: &V) -> V {
        let s = w.gk("ships").gk(sn.clone());
        let a = s.g("att");
        if a.is_some() { return a; }
        let p = self._pp(w, sn).pt();
        let st = self.part(w, 0).pt();
        let mut fw = unit(sub3(p.vxyz(), st.vxyz()));
        if norm3(fw) < 0.5 { fw = [1.0, 0.0, 0.0]; }
        let mut up = unit(sub3([0.0, 0.0, 1.0], scale3(fw, fw[2])));
        if norm3(up) < 0.5 { up = unit(cross3(fw, [1.0, 0.0, 0.0])); }
        let rt = cross3(fw, up);
        let att = dict! {"fw" => V::from(fw), "rt" => V::from(rt), "up" => V::from(up), "om" => V::zeros3(),
                         "boost_t" => -1e9, "boost_until" => -1e9};
        s.set("att", att.clone());
        att
    }

    /// ONE FRAME OF SHIP sn's PAD (ship P's thruster-ship player step, p01_top.rs, boost included, no flight modes; dt =
    /// real s, h = sim units): turn from the thruster pairs, then the thrust kick. xb = the pad dict (None = all zero).
    /// Also stores the weapon buttons for this frame's ships_step ("pad_rb", "pad_y").
    pub fn team_pad_step(&mut self, w: &V, sn: &V, xb: &V, dt: f64, h: f64, now: f64) {
        if !self.team_pads_on() { return; }
        let ships = w.gk("ships");
        if !ships.has(sn.clone()) { return; }
        let s = ships.gk(sn.clone());
        if !w.gk("ids").contains(sn) {
            s.pop("att");
            return;
        }
        let att = self.team_att(w, sn);
        let g = |k: &str| -> V { if xb.is_dict() { xb.g(k) } else { V::None } };
        let f2 = |v: V| -> [f64; 2] { if v.truthy() { [v.at(0).f(), v.at(1).f()] } else { [0.0, 0.0] } };
        let (ls, rs) = (f2(g("ls")), f2(g("rs")));
        let fv = |v: V| if v.is_some() { v.f() } else { 0.0 };
        let (rt_t, lt_t, side) = (fv(g("rt")), fv(g("lt")), fv(g("side")).clamp(-1.0, 1.0));
        let btn = g("btn");
        let bt = |k: &str| btn.is_dict() && btn.get_or(k, V::I(0)).i() != 0;
        s.set("pad_rb", V::B(bt("rb")));
        s.set("pad_y", V::B(bt("y")));
        let ts = self.THRUSTER_SHIP;
        let (t_pitch, t_yaw, t_vert) = (xbdz(ls[1]), -xbdz(rs[0]), -xbdz(rs[1]));
        let (n_ud, t_ud) = ((t_vert + t_pitch).clamp(-1.0, 1.0), (t_vert - t_pitch).clamp(-1.0, 1.0));
        let (n_lr, t_lr) = ((side - t_yaw).clamp(-1.0, 1.0), (side + t_yaw).clamp(-1.0, 1.0));
        let acc = scale3([0.5 * (n_ud - t_ud), 0.5 * (t_lr - n_lr), xbdz(ls[0])], 2.0 * ts * PLAYER_ROT_ACC);
        let om0 = add3(att.gk("om").v3(), scale3(acc, dt));
        let om = [om0[0].clamp(-PLAYER_ROT_MAX, PLAYER_ROT_MAX), om0[1].clamp(-PLAYER_ROT_MAX, PLAYER_ROT_MAX),
                  om0[2].clamp(-PLAYER_ROT_MAX, PLAYER_ROT_MAX)];
        let (mut fw, mut rt, mut up) = (att.gk("fw").v3(), att.gk("rt").v3(), att.gk("up").v3());
        if om[0] != 0.0 { let (a, b) = (rot(fw, rt, om[0] * dt), rot(up, rt, om[0] * dt)); fw = a; up = b; }
        if om[1] != 0.0 { let (a, b) = (rot(fw, up, om[1] * dt), rot(rt, up, om[1] * dt)); fw = a; rt = b; }
        if om[2] != 0.0 { let (a, b) = (rot(rt, fw, om[2] * dt), rot(up, fw, om[2] * dt)); rt = a; let _ = b; }
        fw = div3(fw, np::pymax(norm3(fw), 1e-9));
        rt = sub3(rt, scale3(fw, dot3(rt, fw)));
        rt = div3(rt, np::pymax(norm3(rt), 1e-9));
        up = cross3(rt, fw);
        att.upd(&[("fw", V::from(fw)), ("rt", V::from(rt)), ("up", V::from(up)), ("om", V::from(om))]);
        // THRUST (Newtonian): RT forward, LT back, LB = boost (ship P's: x PLAYER_BOOST[0] for [1] s, cool-down [2])
        if bt("lb") && now - att.gk("boost_t").f() > PLAYER_BOOST[2] {
            att.set("boost_t", now);
            att.set("boost_until", V::F(now + PLAYER_BOOST[1]));
        }
        let mut thr = rt_t - lt_t;
        if now < att.gk("boost_until").f() { thr = np::pymax(thr, 1.0) * PLAYER_BOOST[0]; }
        let a = add3(scale3(fw, thr * PLAYER_A),
                     add3(scale3(up, (n_ud + t_ud) * ts * PLAYER_A), scale3(rt, (n_lr + t_lr) * ts * PLAYER_A)));
        let p = self._pp(w, sn);
        p.pmut(|q| { q.vx += a[0] * h; q.vy += a[1] * h; q.vz += a[2] * h; });
        s.set("a", V::from(a));
        let ts_ = s.get_or("thrust_sum", 0.0).f();
        s.set("thrust_sum", ts_ + norm3(a) * h);
    }
}
