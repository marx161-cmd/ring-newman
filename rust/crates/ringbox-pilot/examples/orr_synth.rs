//! smoke run for the ORRERY layer (orrery.rs): synth.rs' ringbox + line-up appointments on some hits. Prints the plan
//! without and with them: with them the winner should carry "orr" waypoints and land "orr" events.
use ringbox_pilot::model::Ship;
use ringbox_pilot::orrery::Appt;
use ringbox_pilot::plan::{plan, Budget, Req};
use ringbox_pilot::snap::{Body, Snap};

fn circ(name: &str, a: f64, ph: f64, m: f64, r: f64) -> Body {
    let v = ((1.0 + m) / a).sqrt();
    let p = ph.to_radians();
    Body { name: name.into(), star: false, x: [a * p.cos(), a * p.sin(), 0.0], v: [-v * p.sin(), v * p.cos(), 0.0], m, r }
}

/// a straight standing tube through c along the unit direction u
fn tube(t: f64, c: [f64; 3], u: [f64; 3], id: u32) -> Appt {
    let n = 9;
    Appt { t, pts: (0..n).map(|k| { let s = (k as f64 - 4.0) * 0.5; [c[0] + u[0] * s, c[1] + u[1] * s, c[2] + u[2] * s] }).collect(),
           vel: vec![[0.0; 3]; n], x_out: vec![0.08; n], x_in: vec![0.03; n], size: vec![0.15; n], w: std::env::var("ORR_W").ok().and_then(|s| s.parse().ok()).unwrap_or(1.0), id }
}

fn main() {
    let rp = 3.5f64;
    let vc = (1.0f64 / rp).sqrt();
    let snap = Snap {
        t: 100.0, su_per_s: 0.6, star_mode: 0, manual: false, team: Default::default(),
        bodies: vec![
            Body { name: "star".into(), star: true, x: [0.0; 3], v: [0.0; 3], m: 1.0, r: 0.22 },
            circ("A", 1.78, 320.0, 2e-4, 0.065), circ("B", 1.62, 140.0, 4e-4, 0.085), circ("C", 2.55, 250.0, 3e-5, 0.075),
        ],
        ship: Some(Ship { x: [rp, 0.0, 0.05], v: [0.0, vc, 0.0], fw: [0.0, 1.0, 0.0], rt: [1.0, 0.0, 0.0], up: [0.0, 0.0, 1.0],
                          om: [0.0; 3], boost_t: -1e9, boost_until: -1e9, now: 50.0 }),
    };
    let hits: Vec<(f64, f64)> = (1..12).map(|k| (0.5 * k as f64 + 0.013, 0.2)).collect();
    // the ship coasts along +y at ~0.32 su / s: tubes a little off that path at three of the hits
    let appts = vec![
        tube(2.013, [3.40, 0.70, 0.05], [0.0, 0.0, 1.0], 1),
        tube(3.513, [3.25, 1.20, 0.05], [1.0, 0.0, 0.0], 2),
        tube(5.013, [3.10, 1.75, 0.20], [0.0, 0.6, 0.8], 3),
    ];
    for (name, ap) in [("WITHOUT appointments", vec![]), ("WITH appointments", appts)] {
        let t0 = std::time::Instant::now();
        let rep = plan(&Req { id: 7, snap: snap.clone(), hits: hits.clone(), src: "test", seeds: vec![], budget: Budget::DESKTOP, keep: None,
                              combo: None, passes: vec![], watch: vec![], appts: ap, exec: serde_json::Value::Null, route: None });
        println!("{name}  ({:.0} ms)\n  {}", t0.elapsed().as_secs_f64() * 1e3, rep.summary);
        println!("  winner {}", rep.label["winner"]["wps"]);
        println!("  work {}", rep.label["work"]);
        let ev = rep.label["score"]["events"].as_array().cloned().unwrap_or_default();
        let orr: Vec<_> = ev.iter().filter(|e| e.to_string().contains("\"orr\"")).collect();
        println!("  events {} of which orrery {}: {}", ev.len(), orr.len(), serde_json::json!(orr));
    }
}
