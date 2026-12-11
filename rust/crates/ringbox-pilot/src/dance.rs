//! 2026-11-22 DANCE MODEL (shader-backdrop-dance ringbox_dance/DESIGN.md): the optimizer dancer's winners -> a small
//! model that PROPOSES plans; the exact scorer (plan.rs fly_b + the switch cost against KEEP) picks among the model's
//! proposals + the cheap analytic candidates (coast, settle, home, leave, KEEP, the re-solved seeds).
//!   OBS v1 (this file, `encode`): ONE function used by the dataset builder (examples/dance_dataset.rs) AND live, so
//!   training and flight see the same numbers. Frame: star-centred, turned about z so shipP sits on +x (the world is
//!   symmetric about the ring axis; the thrust knots are learned in the same frame and turned back).
//!   OUT v1: M proposals x (thrust knots K x 3 in that frame | LOOK SLOTS x body-slot logits | nose class 3) + M
//!   proposal logits. Weights: a plain MLP (dense + ReLU), RINGBOX_PILOT_DANCE=<file.rbdm> (format: `Mlp::load`).
//! Switches: RINGBOX_PILOT_DANCE unset = the optimizer exactly as before (no model, no code path change);
//! RINGBOX_PILOT_DANCE_ONLY=1 = the model replaces the beam, the CMA polish and fatigue's free flybys.
use crate::look::{Look, Rank};
use crate::model::*;
use crate::plan::{Req, K};
use crate::predict::Track;

pub const OBS_VERSION: u32 = 1;
/// body slots: the star, the three moons, the extra slots (D, E, F = the feed moon)
pub const SLOTS: [&str; 7] = ["star", "A", "B", "C", "D", "E", "F"];
pub const NBS: usize = SLOTS.len();
/// timeline of the predicted geometry: every TL_STRIDE steps (0.25 s) over the window
pub const TL_STRIDE: usize = 15;
pub const TL_N: usize = N / TL_STRIDE;            // 24
/// hits timeline bins (50 ms) over the window
pub const HB: usize = 120;
/// look slots of the output (0.5 s each)
pub const LS: usize = 12;
pub const M_PROP: usize = 4;
pub const SRCS: [&str; 4] = ["accents", "live", "replay", "none"];
pub const TEAM_MODES: [&str; 5] = ["fix", "trim", "star", "feed", "demolish"];
/// per body slot: present, x 3, v 3, log m, r, rel to ship 3, |rel|, surface d, fatigue F, passes in memory, watch,
/// orbit (cos inc, e, a), RESCUE reserved 4 (home radius, orbit error, heat, m / m0: zero until the phone plumbs them)
pub const BODY_F: usize = 24;
pub const G_F: usize = 12;
pub const SHIP_F: usize = 21;
pub const TEAM_F: usize = 42;
pub const D_OBS: usize = G_F + SHIP_F + NBS * BODY_F + TL_N * 3 * (1 + NBS) + 2 * HB + TEAM_F;
pub const OUT_PER: usize = K * 3 + LS * (NBS + 1) + 3;
pub const D_OUT: usize = M_PROP * OUT_PER + M_PROP;

#[inline] fn rz(c: f64, s: f64, v: V3) -> V3 { [c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]] }
#[inline] pub fn rz_inv(c: f64, s: f64, v: V3) -> V3 { [c * v[0] - s * v[1], s * v[0] + c * v[1], v[2]] }

/// the frame's turn (cos, sin of shipP's azimuth round the star)
pub fn frame(req: &Req) -> (f64, f64) {
    let s = &req.snap;
    let st = s.bodies.iter().find(|b| b.star).map(|b| b.x).unwrap_or([0.0; 3]);
    let x = s.ship.as_ref().map(|p| sub(p.x, st)).unwrap_or([1.0, 0.0, 0.0]);
    let r = (x[0] * x[0] + x[1] * x[1]).sqrt();
    if r < 1e-9 { (1.0, 0.0) } else { (x[0] / r, x[1] / r) }
}

pub fn slot_of(name: &str) -> Option<usize> { SLOTS.iter().position(|s| *s == name) }

fn push3(o: &mut Vec<f32>, v: V3, k: f64) { for q in v { o.push((q * k) as f32); } }

/// OBS v1 of one replan (see the module doc). tr = predict(snap, N), xb = the ballistic ship over the window, lk =
/// look::build(snap, tr, req.watch) -- plan() has all three already.
pub fn encode(req: &Req, tr: &Track, xb: &[V3], lk: &Look) -> Vec<f32> {
    let s = &req.snap;
    let ship = s.ship.as_ref().expect("encode needs a ship");
    let (c, sn) = frame(req);
    let si = s.bodies.iter().position(|b| b.star).unwrap_or(0);
    let (stx, stv, stm) = (s.bodies[si].x, s.bodies[si].v, s.bodies[si].m);
    let P = |x: V3| rz(c, sn, sub(x, stx));
    let Vv = |v: V3| rz(c, sn, sub(v, stv));
    let mut o: Vec<f32> = Vec::with_capacity(D_OBS);
    // ---- G: global + music + combo memory
    o.push((s.su_per_s / 0.6) as f32);
    for k in SRCS { o.push((req.src == k) as u8 as f32); }
    o.push((req.hits.len() as f64 / 20.0) as f32);
    o.push(req.hits.iter().map(|h| h.1).sum::<f64>() as f32);
    match req.combo {
        Some(m) => { o.push(1.0); o.push(((s.t - m.t_abs) / 10.0) as f32); o.push(m.w as f32); o.push(m.beat as u8 as f32); o.push(m.dv as f32); }
        None => { for _ in 0..5 { o.push(0.0); } }
    }
    // ---- S: shipP
    push3(&mut o, P(ship.x), 0.25);
    push3(&mut o, Vv(ship.v), 1.0);
    push3(&mut o, rz(c, sn, ship.fw), 1.0);
    push3(&mut o, rz(c, sn, ship.up), 1.0);
    push3(&mut o, rz(c, sn, ship.rt), 1.0);
    push3(&mut o, rz(c, sn, ship.om), 1.0);
    o.push(((ship.boost_until - ship.now).max(0.0) / BOOST_S) as f32);
    o.push(((ship.boost_t + BOOST_COOL - ship.now).max(0.0) / BOOST_COOL) as f32);
    o.push((norm(sub(ship.x, stx)) / 4.0) as f32);
    // ---- B: body slots
    let watch = |id: &str| lk.tg.iter().find(|t| t.id == id).map(|t| t.w0).unwrap_or(0.0);
    for nm in SLOTS {
        match s.bodies.iter().find(|b| b.name == nm) {
            None => { for _ in 0..BODY_F { o.push(0.0); } }
            Some(b) => {
                o.push(1.0);
                push3(&mut o, P(b.x), 0.25);
                push3(&mut o, Vv(b.v), 1.0);
                o.push(((b.m.max(1e-12).log10() + 4.0) / 4.0) as f32);
                o.push((b.r * 5.0) as f32);
                let d = rz(c, sn, sub(b.x, ship.x));
                push3(&mut o, d, 0.25);
                o.push((norm(d) / 4.0) as f32);
                o.push(((norm(d) - b.r) / 4.0) as f32);
                let (mut f, mut np) = (0.0, 0.0);
                for (t, pn, w) in &req.passes {
                    if pn == nm { f += w.min(1.0) * (-(s.t - t).max(0.0) / crate::events::FATIGUE_COOL_S).exp(); np += 1.0; }
                }
                o.push(f as f32);
                o.push((np / 4.0) as f32);
                o.push((watch(nm) / 30.0) as f32);
                if b.star {
                    for _ in 0..3 { o.push(0.0); }
                } else {
                    let (x, v) = (sub(b.x, stx), sub(b.v, stv));
                    let mu = stm + b.m;
                    let h = cross(x, v);
                    let hn = norm(h).max(1e-12);
                    let ev = sub(sc(cross(v, h), 1.0 / mu), sc(x, 1.0 / norm(x).max(1e-9)));
                    let en = 0.5 * dot(v, v) - mu / norm(x).max(1e-9);
                    let a = if en < 0.0 { -mu / (2.0 * en) } else { 20.0 };
                    o.push((h[2] / hn) as f32);
                    o.push(norm(ev).min(2.0) as f32);
                    o.push((a.min(20.0) / 4.0) as f32);
                }
                for _ in 0..4 { o.push(0.0); }            // RESCUE reserved (home radius, orbit error, heat, m / m0)
            }
        }
    }
    // ---- T: predicted geometry timeline: ship ballistic, then each body slot relative to it
    let idx: Vec<Option<usize>> = SLOTS.iter().map(|nm| tr.names.iter().position(|x| x == nm)).collect();
    for q in 1..=TL_N {
        let i = q * TL_STRIDE;
        let xs = xb[i.min(xb.len() - 1)];
        let sx = tr.p(i, tr.star);
        push3(&mut o, rz(c, sn, sub(xs, sx)), 0.25);
        for k in &idx {
            match k { Some(k) => push3(&mut o, rz(c, sn, sub(tr.p(i, *k), xs)), 0.25), None => { for _ in 0..3 { o.push(0.0); } } }
        }
    }
    // ---- H: hits timeline (weight, weight x offset in the bin)
    let mut hb = vec![0.0f64; 2 * HB];
    let bw = H_S / HB as f64;
    for (t, w) in &req.hits {
        let b = (t / bw).floor();
        if b < 0.0 || b >= HB as f64 { continue; }
        let k = b as usize;
        hb[k] += w;
        hb[HB + k] += w * (t / bw - b - 0.5);
    }
    for v in hb { o.push(v as f32); }
    // ---- L: the farming team + the look targets
    let tm = &s.team;
    o.push(tm.racing as u8 as f32);
    o.push(tm.at_work() as u8 as f32);
    let known = TEAM_MODES.contains(&tm.mode.as_str());
    for k in TEAM_MODES { o.push((tm.mode == k) as u8 as f32); }
    o.push((!known && !tm.mode.is_empty()) as u8 as f32);
    o.push(tm.feed as u8 as f32); o.push(tm.farm as u8 as f32); o.push(tm.herd as u8 as f32);
    for nm in SLOTS { o.push((tm.target.as_deref() == Some(nm)) as u8 as f32); }
    for sn_ in ["ship0", "ship1"] {
        match tm.ships.iter().find(|x| x.name == sn_) {
            Some(x) => { o.push(1.0); push3(&mut o, rz(c, sn, sub(x.x, ship.x)), 0.25); o.push(x.laser as u8 as f32); }
            None => { for _ in 0..5 { o.push(0.0); } }
        }
    }
    o.push((tm.nukes.len() as f64 / 4.0) as f32);
    match tm.nukes.iter().min_by(|a, b| norm(sub(a.x, ship.x)).partial_cmp(&norm(sub(b.x, ship.x))).unwrap()) {
        Some(n) => push3(&mut o, rz(c, sn, sub(n.x, ship.x)), 0.25),
        None => { for _ in 0..3 { o.push(0.0); } }
    }
    // look targets: availability share over the window + watch time, per kind
    let mut kind = |pred: &dyn Fn(&crate::look::Tgt) -> bool| {
        let (mut av, mut w0) = (0.0f64, 0.0f64);
        for t in lk.tg.iter().filter(|t| pred(t)) {
            let a = if t.on.is_empty() { 1.0 } else { t.on.iter().filter(|x| **x).count() as f64 / t.on.len() as f64 };
            av = av.max(a);
            w0 = w0.max(t.w0);
        }
        o.push(av as f32);
        o.push((w0 / 30.0) as f32);
    };
    kind(&|t| t.rank == Rank::Team);
    kind(&|t| t.id == "swap");
    kind(&|t| t.id.starts_with("align:"));
    kind(&|t| t.ring);
    kind(&|t| t.rank == Rank::Event && t.id != "swap" && !t.id.starts_with("align:"));
    debug_assert_eq!(o.len(), D_OBS);
    assert_eq!(o.len(), D_OBS, "dance obs layout");
    o
}

/// the TARGET of a winner (dataset): knots turned into the frame (K x 3), look slots (body slot + 1, 0 = none) from
/// the waypoints' looks (time, body name), the nose class (0 interest, 1 near, 2 burn)
pub fn target(req: &Req, c_world: &[V3], looks: &[(f64, String)], near: bool, burn: bool) -> (Vec<f32>, Vec<i32>, i32) {
    let (c, s) = frame(req);
    let mut y = Vec::with_capacity(K * 3);
    for k in 0..K { push3(&mut y, rz(c, s, c_world.get(k).copied().unwrap_or([0.0; 3])), 1.0); }
    let mut ls = vec![0i32; LS];
    for (t, nm) in looks {
        let q = (t / (H_S / LS as f64)).floor();
        if q < 0.0 || q >= LS as f64 { continue; }
        if let Some(k) = slot_of(nm) { ls[q as usize] = k as i32 + 1; }
    }
    (y, ls, if burn { 2 } else if near { 1 } else { 0 })
}

// ------------------------------------------------------------------------------------------------ the MLP
/// a plain MLP: x' = (x - mean) / std; dense + ReLU ... dense (last linear). File (little endian):
/// b"RBDM" u32 version(1) u32 d_obs u32 d_out u32 n_layers, then n_layers x (u32 rows, u32 cols), then f32 mean[d_obs],
/// std[d_obs], then per layer W[rows x cols] (row-major, rows = out) + b[rows].
pub struct Mlp { pub d_in: usize, pub d_out: usize, mean: Vec<f32>, std: Vec<f32>, layers: Vec<(usize, usize, Vec<f32>, Vec<f32>)> }

impl Mlp {
    pub fn load(path: &str) -> Result<Mlp, String> {
        let b = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        let u = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]) as usize;
        if b.len() < 20 || &b[0..4] != b"RBDM" || u(4) != 1 { return Err(format!("{path}: not a RBDM v1 file")); }
        let (d_in, d_out, nl) = (u(8), u(12), u(16));
        if d_in != D_OBS || d_out != D_OUT { return Err(format!("{path}: dims {d_in} -> {d_out}, this build wants {D_OBS} -> {D_OUT}")); }
        let mut o = 20;
        let mut dims = vec![];
        for _ in 0..nl { dims.push((u(o), u(o + 4))); o += 8; }
        let mut f = |n: usize| -> Vec<f32> { let v = (0..n).map(|k| f32::from_le_bytes([b[o + 4 * k], b[o + 4 * k + 1], b[o + 4 * k + 2], b[o + 4 * k + 3]])).collect(); o += 4 * n; v };
        let mean = f(d_in);
        let std = f(d_in);
        let mut layers = vec![];
        for (r, c) in dims { let w = f(r * c); let bb = f(r); layers.push((r, c, w, bb)); }
        Ok(Mlp { d_in, d_out, mean, std, layers })
    }
    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut h: Vec<f32> = x.iter().zip(&self.mean).zip(&self.std).map(|((x, m), s)| (x - m) / s).collect();
        let n = self.layers.len();
        for (li, (r, c, w, b)) in self.layers.iter().enumerate() {
            let mut y = b.clone();
            for i in 0..*r {
                let row = &w[i * c..(i + 1) * c];
                let mut acc = 0.0f32;
                for j in 0..*c { acc += row[j] * h[j]; }
                y[i] += acc;
                if li + 1 < n && y[i] < 0.0 { y[i] = 0.0; }
            }
            h = y;
        }
        h
    }
}

/// the model, once per process (RINGBOX_PILOT_DANCE); None = not configured or unreadable (logged once)
pub fn model() -> Option<&'static Mlp> {
    static M: std::sync::OnceLock<Option<Mlp>> = std::sync::OnceLock::new();
    M.get_or_init(|| {
        let p = std::env::var("RINGBOX_PILOT_DANCE").ok().filter(|p| !p.is_empty())?;
        match Mlp::load(&p) {
            Ok(m) => { eprintln!("autopilot: DANCE MODEL {p} ({} layers)", m.layers.len()); Some(m) }
            Err(e) => { eprintln!("autopilot: DANCE MODEL not loaded: {e}"); None }
        }
    }).as_ref()
}
pub fn only() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("RINGBOX_PILOT_DANCE_ONLY").map(|v| v.trim() == "1").unwrap_or(false))
}

/// one decoded proposal: world-frame knots, looks (step, track index), nose class, the proposal's logit
pub struct Prop { pub c: Vec<V3>, pub looks: Vec<(usize, usize)>, pub nose: usize, pub logit: f32 }

pub fn decode(req: &Req, tr: &Track, out: &[f32]) -> Vec<Prop> {
    let (c, s) = frame(req);
    let idx: Vec<Option<usize>> = SLOTS.iter().map(|nm| tr.names.iter().position(|x| x == nm)).collect();
    (0..M_PROP).map(|m| {
        let o = &out[m * OUT_PER..(m + 1) * OUT_PER];
        let cw: Vec<V3> = (0..K).map(|k| rz_inv(c, s, [o[3 * k] as f64, o[3 * k + 1] as f64, o[3 * k + 2] as f64])).collect();
        let mut looks = vec![];
        for q in 0..LS {
            let l = &o[K * 3 + q * (NBS + 1)..K * 3 + (q + 1) * (NBS + 1)];
            let am = (0..=NBS).max_by(|a, b| l[*a].partial_cmp(&l[*b]).unwrap()).unwrap();
            if am > 0 {
                if let Some(Some(k)) = idx.get(am - 1) {
                    let i = (((q as f64 + 0.5) * H_S / LS as f64) / DT).round() as usize;
                    looks.push((i.min(N), *k));
                }
            }
        }
        let nz = &o[K * 3 + LS * (NBS + 1)..];
        let nose = (0..3).max_by(|a, b| nz[*a].partial_cmp(&nz[*b]).unwrap()).unwrap();
        Prop { c: cw, looks, nose, logit: out[M_PROP * OUT_PER + m] }
    }).collect()
}
