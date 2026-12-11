//! INTENT ROUTE smoke run (2026-11-28): the same synthetic world as `synth`, planned with the pad rolled forward into
//! a Route -- held gas, a right turn, nose down then released, and a stereo target -- next to the plan with no route.
//! Prints what flew, how far from the human's path, and how long the plan took. `cargo run --release --example intent_route`
use ringbox_pilot::model::{Pad, Ship};
use ringbox_pilot::plan::{move_station, plan, rollout_route, Budget, Req, Route};
use ringbox_pilot::snap::{Body, Snap};

fn circ(name: &str, a: f64, ph: f64, m: f64, r: f64) -> Body {
    let v = ((1.0 + m) / a).sqrt();
    let p = ph.to_radians();
    Body { name: name.into(), star: false, x: [a * p.cos(), a * p.sin(), 0.0], v: [-v * p.sin(), v * p.cos(), 0.0], m, r }
}

fn snap() -> Snap {
    let rp = 3.5;
    let vc = (1.0f64 / rp).sqrt();
    Snap {
        t: 100.0, su_per_s: 0.6, star_mode: 0, manual: false, team: Default::default(),
        bodies: vec![
            Body { name: "star".into(), star: true, x: [0.0; 3], v: [0.0; 3], m: 1.0, r: 0.22 },
            circ("A", 1.78, 320.0, 2e-4, 0.065), circ("B", 1.62, 140.0, 4e-4, 0.085), circ("C", 2.55, 250.0, 3e-5, 0.075),
        ],
        ship: Some(Ship { x: [rp, 0.0, 0.05], v: [0.0, vc, 0.0], fw: [0.0, 1.0, 0.0], rt: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0],
                          om: [0.0; 3], boost_t: -1e9, boost_until: -1e9, now: 50.0 }),
    }
}

fn run(name: &str, pad: Pad, mv: &str, target: &str, k: f64) {
    let s = snap();
    let hits: Vec<(f64, f64)> = (1..12).map(|q| (0.5 * q as f64 + 0.013, 0.2)).collect();
    let mut route: Route = rollout_route(&s, pad, ringbox_pilot::plan::INTENT_FADE_AT);
    route.w_path = 4.0 * (0.35 + 0.65 * k);
    route.w_tgt = 6.0 * (1.0 - k).powf(1.5) + 0.5;
    route.reward_scale = 0.15;
    route.att = 1.0 - 0.5 * k;              // near window is always 1.0
    route.near = 1.0;
    route.nose = 2.0;
    route.sw = 1.6;
    route.mv = match mv { "aim" => "aim", "lock" => "lock", "climb" => "climb", "sling" => "sling", _ => "" };
    route.target = target.to_string();
    if !mv.is_empty() {
        if let Some((st, sv, m2, nm)) = move_station(&s, mv, target) {
            route.station = Some(st);
            route.station_v = Some(sv);
            route.mv = m2;
            route.target = nm;
        }
    }
    let t0 = std::time::Instant::now();
    let b = Budget::intent(0.1, 1);
    let rep = plan(&Req { id: 7, snap: s.clone(), hits: hits.clone(), src: "test", seeds: vec![], budget: b, keep: None, combo: None,
                          passes: vec![], watch: vec![], appts: vec![], exec: serde_json::Value::Null, route: Some(route.clone()) });
    let ms = t0.elapsed().as_secs_f64() * 1e3;
    let off = rep.plan.as_ref().map(|p| route.mean_off(p.t0, &p.xs)).unwrap_or(f64::NAN);
    let end = rep.plan.as_ref().map(|p| {
        let q = p.xs.last().unwrap();
        (q[0] * q[0] + q[1] * q[1] + q[2] * q[2]).sqrt()
    }).unwrap_or(f64::NAN);
    let nose = rep.plan.as_ref().map(|p| {
        let (mut acc, mut n2) = (0.0, 0);
        for (i, a) in p.aim.iter().enumerate() {
            if let Some((_, Some(rl))) = route.at(p.t0 + i as f64 * (1.0 / 60.0)) {
                let d = (a[0] * rl[0] + a[1] * rl[1] + a[2] * rl[2]).clamp(-1.0, 1.0);
                acc += d.acos().to_degrees();
                n2 += 1;
            }
        }
        if n2 > 0 { acc / n2 as f64 } else { f64::NAN }
    }).unwrap_or(f64::NAN);
    println!("{name:22} -> {:<10} nose {nose:.0} deg off his, off {off:.3} su, r_end {end:.2}, {ms:.0} ms {} | {}", rep.label["winner"]["from"].as_str().unwrap_or("?"),
             rep.label["work"]["ms"], rep.summary.split(" | ").last().unwrap_or(""));
    // the same request with no route (today's planner) for the comparison
    let rep0 = plan(&Req { id: 8, snap: s, hits, src: "test", seeds: vec![], budget: b, keep: None, combo: None,
                           passes: vec![], watch: vec![], appts: vec![], exec: serde_json::Value::Null, route: None });
    println!("{:22}    no-route plan -> {:<10} score {:.3}", "", rep0.label["winner"]["from"].as_str().unwrap_or("?"),
             rep0.label["score"]["total"].as_f64().unwrap_or(f64::NAN));
}

fn main() {
    let z = Pad::default();
    let only = std::env::args().nth(1).unwrap_or_default();
    if only == "slight" { run("slight gas 0.25", Pad { rt: 0.25, ..z }, "", "", 0.5); return; }
    run("no input (hold)", Pad { ..z }, "", "", 0.5);
    run("gas held", Pad { rt: 1.0, ..z }, "", "", 0.5);
    run("brake held", Pad { lt: 1.0, ..z }, "", "", 0.5);
    run("slight gas 0.25", Pad { rt: 0.25, ..z }, "", "", 0.5);
    run("right turn (yaw +)", Pad { rs: [1.0, 0.0], ..z }, "", "", 0.5);
    run("nose down (pitch -)", Pad { ls: [0.0, -0.7], ..z }, "", "", 0.5);
    run("short gas tap", Pad { rt: 1.0, ..z }, "", "", 0.15);
    run("aim at C, k 0.5", Pad { ..z }, "aim", "C", 0.5);
    run("lock C, k 0.2", Pad { ..z }, "lock", "C", 0.2);
    run("climb out", Pad { rt: 0.6, ..z }, "climb", "", 0.5);
}
