//! 2026-11-22 DANCE MODEL dataset builder + exam (shader-backdrop-dance ringbox_dance/DESIGN.md). Uses dance::encode,
//! the SAME observation the live hook computes, so training and flight see identical numbers.
//!   dance_dataset build <out prefix> <tag> <labels.jsonl>...
//!       every NON-KEEP label with a snapshot -> <out>.x.f32 [n, D_OBS], <out>.yc.f32 [n, K*3] (knots in the frame),
//!       <out>.yl.i32 [n, LS + 2] (look slots, nose class, from class), <out>.meta.jsonl (one line per row)
//!   dance_dataset exam [--phone] [--stride S] [--limit N] <labels.jsonl>...
//!       re-plans every S-th non-keep label from its snapshot (no running plan, no seeds) with whatever pilot the env
//!       configures (RINGBOX_PILOT_DANCE[_ONLY] or none = the optimizer) -> one JSON line per row on stdout
use ringbox_pilot::dance;
use ringbox_pilot::model::*;
use ringbox_pilot::plan::{plan, Budget, ComboMem, Req};
use ringbox_pilot::snap::{Body, Snap};
use std::io::{BufRead, Write};

fn v3(v: &serde_json::Value) -> V3 { [v[0].as_f64().unwrap_or(0.0), v[1].as_f64().unwrap_or(0.0), v[2].as_f64().unwrap_or(0.0)] }

fn team_of(t: &serde_json::Value) -> ringbox_pilot::Team {
    if !t.is_object() { return Default::default(); }
    ringbox_pilot::Team {
        racing: t["racing"].as_bool().unwrap_or(false), target: t["target"].as_str().map(|s| s.to_string()),
        mode: t["mode"].as_str().unwrap_or("").into(), feed: t["feed"].as_bool().unwrap_or(false),
        farm: t["farm"].as_bool().unwrap_or(false), herd: t["herd"].as_bool().unwrap_or(false),
        ships: t["ships"].as_array().map(|a| a.iter().map(|s| ringbox_pilot::TeamShip { name: s[0].as_str().unwrap_or("").into(),
            x: v3(&s[1]), v: v3(&s[2]), laser: s[3].as_bool().unwrap_or(false), beam: if s[4].is_array() { Some(v3(&s[4])) } else { None } }).collect()).unwrap_or_default(),
        nukes: t["nukes"].as_array().map(|a| a.iter().map(|n| ringbox_pilot::Nuke { x: v3(&n[0]), v: v3(&n[1]),
            target: n[2].as_str().unwrap_or("").into(), age: n[3].as_f64().unwrap_or(0.0) }).collect()).unwrap_or_default(),
    }
}

fn src_of(s: &str) -> &'static str { dance::SRCS.iter().copied().find(|x| *x == s).unwrap_or("none") }

/// the Req the live pilot had (minus the running plan and its seeds, which labels do not carry)
fn req_of(l: &serde_json::Value, id: u64, budget: Budget) -> Req {
    let s = &l["ship"];
    let now = 50.0;
    let t = l["t"].as_f64().unwrap();
    let snap = Snap {
        t, su_per_s: l["su_per_s"].as_f64().unwrap(), manual: false, star_mode: l["star_mode"].as_i64().unwrap_or(0), team: team_of(&l["team"]),
        bodies: l["bodies"].as_array().unwrap().iter().map(|b| Body { name: b[0].as_str().unwrap().into(), star: b[0] == "star",
            x: v3(&b[1]), v: v3(&b[2]), m: b[3].as_f64().unwrap(), r: b[4].as_f64().unwrap() }).collect(),
        ship: Some(Ship { x: v3(&s["x"]), v: v3(&s["v"]), fw: v3(&s["fw"]), rt: v3(&s["rt"]), up: v3(&s["up"]), om: v3(&s["om"]),
            boost_t: now - BOOST_COOL + s["boost_cool"].as_f64().unwrap_or(0.0).max(0.0),
            boost_until: now + s["boost_left"].as_f64().unwrap_or(0.0), now }),
    };
    let sc = &l["score"];
    let combo = sc["combo_mem"].as_array().map(|m| ComboMem { t_abs: t + m[0].as_f64().unwrap_or(0.0), w: m[1].as_f64().unwrap_or(0.0),
                                                              beat: m[2].as_bool().unwrap_or(false), dv: m[3].as_f64().unwrap_or(0.0) });
    let passes = sc["fat_mem"].as_array().map(|a| a.iter().map(|p| (t + p[0].as_f64().unwrap_or(0.0), p[1].as_str().unwrap_or("").to_string(), p[2].as_f64().unwrap_or(0.0))).collect()).unwrap_or_default();
    let watch = sc["targets"].as_array().map(|a| a.iter().filter(|x| x[2].as_f64().unwrap_or(0.0) > 0.0)
        .map(|x| (x[0].as_str().unwrap_or("").to_string(), x[2].as_f64().unwrap_or(0.0))).collect()).unwrap_or_default();
    let hits = l["hits"].as_array().unwrap().iter().map(|h| (h[0].as_f64().unwrap(), h[1].as_f64().unwrap())).collect();
    Req { id, snap, hits, src: src_of(l["src"].as_str().unwrap_or("none")), seeds: vec![], budget, keep: None, combo, passes, watch, appts: vec![], exec: serde_json::Value::Null, route: None }
}

const FROM: [&str; 8] = ["beam", "seed", "coast", "settle", "home", "leave", "free", "model"];

fn rows(files: &[String]) -> impl Iterator<Item = (String, usize, serde_json::Value)> + '_ {
    files.iter().flat_map(|f| {
        let fh = std::fs::File::open(f).unwrap_or_else(|e| panic!("{f}: {e}"));
        let f = f.clone();
        std::io::BufReader::new(fh).lines().enumerate().filter_map(move |(i, line)| {
            let line = line.ok()?;
            if line.contains("\"keep\": true") || line.contains("\"keep\":true") { return None; }
            let l: serde_json::Value = serde_json::from_str(&line).ok()?;
            if l["ship"].is_null() || l["winner"].is_null() { return None; }
            Some((f.clone(), i, l))
        })
    })
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a.get(1).map(|s| s.as_str()) {
        Some("build") => {
            let (out, tag) = (&a[2], &a[3]);
            let mut fx = std::io::BufWriter::new(std::fs::File::create(format!("{out}.x.f32")).unwrap());
            let mut fc = std::io::BufWriter::new(std::fs::File::create(format!("{out}.yc.f32")).unwrap());
            let mut fl = std::io::BufWriter::new(std::fs::File::create(format!("{out}.yl.i32")).unwrap());
            let mut fm = std::io::BufWriter::new(std::fs::File::create(format!("{out}.meta.jsonl")).unwrap());
            let mut n = 0usize;
            for (f, i, l) in rows(&a[4..]) {
                let req = req_of(&l, 1, Budget::DESKTOP);
                let tr = ringbox_pilot::predict::predict(&req.snap, N);
                let sh = req.snap.ship.as_ref().unwrap();
                let (xb, _) = ringbox_pilot::predict::ballistic(&tr, sh.x, sh.v);
                let lk = ringbox_pilot::look::build(&req.snap, &tr, &req.watch);
                let x = dance::encode(&req, &tr, &xb, &lk);
                let w = &l["winner"];
                let c: Vec<V3> = w["c"].as_array().unwrap().iter().map(v3).collect();
                let looks: Vec<(f64, String)> = w["wps"].as_array().unwrap().iter().filter_map(|p| {
                    let nm = p[5].as_str()?;
                    if nm.is_empty() { return None; }
                    Some((p[0].as_f64().unwrap_or(0.0), nm.to_string()))
                }).collect();
                let (yc, mut yl, nose) = dance::target(&req, &c, &looks, w["near_nose"].as_bool().unwrap_or(false), w["burn_nose"].as_bool().unwrap_or(false));
                yl.push(nose);
                let from = w["from"].as_str().unwrap_or("");
                yl.push(FROM.iter().position(|x| *x == from).map(|k| k as i32).unwrap_or(-1));
                for v in &x { fx.write_all(&v.to_le_bytes()).unwrap(); }
                for v in &yc { fc.write_all(&v.to_le_bytes()).unwrap(); }
                for v in &yl { fl.write_all(&v.to_le_bytes()).unwrap(); }
                let sc = &l["score"];
                writeln!(fm, "{}", serde_json::json!({"tag": tag, "file": f, "line": i, "wall": l["wall"], "t": l["t"], "from": from, "src": l["src"],
                    "total": sc["total"], "landed": sc["landed"], "look": sc["look"].get(0), "n_hits": l["hits"].as_array().map(|h| h.len())})).unwrap();
                n += 1;
            }
            eprintln!("dance_dataset: {n} rows, D_OBS {}, K*3 {}, LS+2 {}", dance::D_OBS, ringbox_pilot::plan::K * 3, dance::LS + 2);
            std::fs::write(format!("{out}.shape.json"), serde_json::json!({"n": n, "d_obs": dance::D_OBS, "d_out": dance::D_OUT, "k3": ringbox_pilot::plan::K * 3,
                "ls": dance::LS, "nbs": dance::NBS, "m": dance::M_PROP, "obs_version": dance::OBS_VERSION, "from": FROM}).to_string()).unwrap();
        }
        Some("exam") => {
            let mut budget = Budget::DESKTOP;
            let (mut stride, mut limit, mut k) = (1usize, usize::MAX, 2usize);
            while k < a.len() && a[k].starts_with("--") {
                match a[k].as_str() {
                    "--phone" => { budget = Budget::PHONE; k += 1; }
                    "--stride" => { stride = a[k + 1].parse().unwrap(); k += 2; }
                    "--limit" => { limit = a[k + 1].parse().unwrap(); k += 2; }
                    _ => panic!("unknown {}", a[k]),
                }
            }
            let out = std::io::stdout();
            let mut o = out.lock();
            for (j, (f, i, l)) in rows(&a[k..]).enumerate().filter(|(j, _)| j % stride == 0).take(limit) {
                let req = req_of(&l, j as u64 + 1, budget);
                let t0 = std::time::Instant::now();
                let rep = plan(&req);
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                let sc = &rep.label["score"];
                writeln!(o, "{}", serde_json::json!({"j": j, "file": f, "line": i, "teacher_total": l["score"]["total"], "teacher_from": l["winner"]["from"],
                    "total": sc["total"], "landed": sc["landed"], "look": sc["look"].get(0), "from": rep.label["winner"]["from"],
                    "wreck": sc["wreck"], "stage": sc["stage"], "fatigue": sc["fatigue"], "ms": ms})).unwrap();
            }
        }
        _ => { eprintln!("usage: dance_dataset build <out> <tag> <files..> | exam [--phone] [--stride S] [--limit N] <files..>"); std::process::exit(2); }
    }
}
