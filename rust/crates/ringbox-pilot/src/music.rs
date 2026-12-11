//! The hits the pilot plans on: PILOT_RHYTHM=accents (the live PILOT mode, user design 2026-11-20): the song pack's
//! summed accents first (pilot-core rhythm.rs), the LIVE accents (pilot-core live.rs reader, started by the host)
//! projected two bars ahead as the fallback, nothing = coast. Times are the host monotonic clock.
//! 2026-11-21 REPLAY (user's idea: silence / podcasts / quiet passages left the dancer with nothing to hit): no song
//! pack and no live accents (or the host's music gate says "not music") for REPLAY_AFTER_S -> a SILENT REPLAY of a
//! cached analysed song (a random features_v2 pack, the folder the desktop's song_replay.py shuffles; its summed
//! accents as the hits, played on the monotonic clock, the next random pack at its end). Real music (a song pack, or
//! live accents while the gate does not say "not music") takes over again at once.
use pilot_core::live::LiveAccents;
use pilot_core::rhythm::{self, Hits, RhythmCfg};
use pilot_core::Log;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

/// Ready = (the pack's accents, its own beat grid if it has one)
enum Slot { Loading, Ready(Arc<Hits>, Option<Arc<Hits>>), Missing }

pub struct Music {
    cfg: RhythmCfg,
    live: Option<LiveAccents>,
    log: Log,
    sync: bool,
    slots: Arc<Mutex<HashMap<String, Slot>>>,
    last: Option<(f64, Option<(String, f64)>)>,
    pub src: &'static str,
    /// the host's music gate: Some(false) = not music (desktop: the synthetic clock is running), None = unknown
    pub hint: Option<bool>,
    replay_dir: Option<String>,
    files: Arc<Mutex<Option<Vec<String>>>>,
    listing: bool,
    /// (pack, monotonic start: None until its hits are loaded)
    rep: Option<(String, Option<f64>)>,
    quiet_since: f64,
    seed: u64,
    /// how many of the last window's hits are beat-grid fillers (a quiet stretch of the song)
    pub grid_n: usize,
}

/// a beat of the pack's grid with no accent within this (s) either side becomes a hit (a quiet stretch)
pub const QUIET_GAP_S: f64 = 1.0;

pub const REPLAY_AFTER_S: f64 = 5.0;
/// a replayed pack sparser than this (accents per s) is skipped
pub const REPLAY_MIN_RATE: f64 = 0.4;
/// a replayed song ends this long after its last hit

const REPLAY_TAIL_S: f64 = 2.0;

pub const LIVE_BEAT_DEFAULT: f64 = 0.5;

impl Music {
    pub fn new(cfg: RhythmCfg, live: Option<LiveAccents>, log: Log, sync: bool, replay_dir: Option<String>) -> Music {
        Music { cfg, live, log, sync, slots: Arc::new(Mutex::new(HashMap::new())), last: None, src: "none", hint: None,
                replay_dir: replay_dir.filter(|d| !d.is_empty()), files: Arc::new(Mutex::new(None)), listing: false, rep: None,
                quiet_since: f64::NAN, seed: 0x9E37_79B9_7F4A_7C15, grid_n: 0 }
    }

    fn slot_missing(&self, key: &str) -> bool { matches!(self.slots.lock().unwrap().get(key), Some(Slot::Missing)) }

    /// the replayed song now: (pack, position s) -- None while the folder is listed / the pack loads
    fn replay_song(&mut self, now: f64) -> Option<(String, f64)> {
        let dir = self.replay_dir.clone()?;
        if !self.listing {
            self.listing = true;
            let (files, log) = (self.files.clone(), self.log.clone());
            let job = move || {
                let mut v: Vec<String> = std::fs::read_dir(&dir).map(|rd| rd.filter_map(|e| e.ok())
                    .map(|e| e.path().to_string_lossy().into_owned()).filter(|p| p.ends_with(".npz")).collect()).unwrap_or_default();
                v.sort();
                log(&format!("autopilot: replay folder {dir}: {} packs", v.len()));
                *files.lock().unwrap() = Some(v);
            };
            if self.sync { job(); } else { std::thread::spawn(job); }
        }
        for _ in 0..4 {
            if self.rep.is_none() {
                let pick = {
                    let f = self.files.lock().unwrap();
                    let f = f.as_ref()?;
                    if f.is_empty() { return None; }
                    self.seed ^= self.seed << 13; self.seed ^= self.seed >> 7; self.seed ^= self.seed << 17;
                    f[(self.seed ^ (now * 1e6) as u64) as usize % f.len()].clone()
                };
                (self.log)(&format!("autopilot: no music -- silent REPLAY of {}", rhythm::basename(&pick)));
                self.rep = Some((pick, None));
            }
            let key = self.rep.as_ref().unwrap().0.clone();
            if self.slot_missing(&key) { self.rep = None; continue; }       // unreadable: the next random one
            let hs = self.pack(&key)?;                                     // loading
            if hs.rate_per_s < REPLAY_MIN_RATE || hs.t.is_empty() { self.rep = None; continue; }   // too sparse to dance to
            let lead = (hs.t[0] - 1.0).max(0.0);                            // no silent intro: 1 s before its first hit
            let t0 = *self.rep.as_mut().unwrap().1.get_or_insert(now - lead);
            let pos = now - t0;
            if pos > hs.t.last().copied().unwrap_or(0.0) + REPLAY_TAIL_S { self.rep = None; continue; }   // its end: next
            return Some((key, pos));
        }
        None
    }

    fn pack(&mut self, key: &str) -> Option<Arc<Hits>> {
        let start = {
            let mut m = self.slots.lock().unwrap();
            match m.get(key) {
                Some(Slot::Ready(h, _)) => return Some(h.clone()),
                Some(_) => false,
                None => { m.insert(key.to_string(), Slot::Loading); true }
            }
        };
        if start {
            let (slots, cfg, k, log) = (self.slots.clone(), self.cfg.clone(), key.to_string(), self.log.clone());
            let job = move || {
                let (sh, s, why) = rhythm::load_song_hits_accents(&cfg, &k);
                log(&format!("autopilot: rhythm {s} for {} ({why}){}", rhythm::basename(&k),
                             if sh.is_none() { ": live accents fallback" } else { "" }));
                let grid = if sh.is_some() { rhythm::load_song_beats(&cfg, &k).map(Arc::new) } else { None };
                slots.lock().unwrap().insert(k, match sh { Some(h) => Slot::Ready(Arc::new(h), grid), None => Slot::Missing });
            };
            if self.sync { job(); } else { std::thread::spawn(job); }
            if let Some(Slot::Ready(h, _)) = self.slots.lock().unwrap().get(key) { return Some(h.clone()); }
        }
        None
    }

    fn grid(&self, key: &str) -> Option<Arc<Hits>> {
        match self.slots.lock().unwrap().get(key) { Some(Slot::Ready(_, g)) => g.clone(), _ => None }
    }

    /// QUIET STRETCH filler (2026-11-25; user: a song's intro / breakdown left the dancer with nothing to hit, it
    /// coasted and fell inward): the pack's accents in [p0, p1] plus every beat of the pack's own grid that has NO
    /// accent within QUIET_GAP_S of it. Depends on the song only (not on the window), so replans agree. Returns the
    /// merged (t, w), sorted, and how many are grid beats.
    fn with_grid(hs: &Hits, grid: Option<&Hits>, p0: f64, p1: f64) -> (Vec<f64>, Vec<f32>, usize) {
        let (t, w) = hs.between(p0, p1);
        let Some(g) = grid else { return (t, w, 0) };
        let (gt, gw) = g.between(p0, p1);
        let mut all: Vec<(f64, f32)> = t.iter().copied().zip(w.iter().copied()).collect();
        let mut n = 0;
        for (b, bw) in gt.iter().zip(gw.iter()) {
            let i = pilot_core::clock::searchsorted(&hs.t, *b, false);
            let near = (i < hs.t.len() && hs.t[i] - b < QUIET_GAP_S) || (i > 0 && b - hs.t[i - 1] < QUIET_GAP_S);
            if !near { all.push((*b, *bw)); n += 1; }
        }
        all.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        (all.iter().map(|x| x.0).collect(), all.iter().map(|x| x.1).collect(), n)
    }

    /// stop the live-accents reader (a hot reload's old pilot)
    pub fn close(&self) { if let Some(l) = &self.live { l.stop(); } }

    fn beat_s(bpm: f64) -> f64 { if bpm > 30.0 && bpm < 300.0 { 60.0 / bpm } else { LIVE_BEAT_DEFAULT } }

    /// upcoming hits in [now, now + h] as (monotonic s, weight) + the hits that FIRED since the last call (lights)
    pub fn tick(&mut self, song: &Option<(String, f64)>, bpm: f64, now: f64, h: f64) -> (Vec<(f64, f64)>, Vec<(f64, f64)>) {
        let prev = self.last.take();
        let mut eff = song.clone();
        let mut pack = eff.as_ref().and_then(|(k, _)| self.pack(k));
        let mut src = "accents";
        let beat = Self::beat_s(bpm);
        let recent = self.live.as_ref().map(|l| l.recent(now, 2.0 * 4.0 * beat)).unwrap_or_default();
        if pack.is_some() {
            self.quiet_since = f64::NAN;
            self.rep = None;
        } else if self.hint != Some(false) && !recent.is_empty() {
            self.quiet_since = f64::NAN;                                   // real music: live accents, at once
            if self.rep.take().is_some() { (self.log)("autopilot: music again -- replay off"); }
        } else {
            if self.quiet_since.is_nan() { self.quiet_since = now; }
            if now - self.quiet_since >= REPLAY_AFTER_S {
                if let Some(r) = self.replay_song(now) {
                    pack = self.pack(&r.0);
                    eff = Some(r);
                    src = "replay";
                }
            }
        }
        self.last = Some((now, eff.clone()));
        if let (Some(hs), Some((key, pos))) = (pack, &eff) {
            self.src = src;
            let grid = self.grid(key);
            let (t, w, ng) = Self::with_grid(&hs, grid.as_deref(), *pos, pos + h);
            if (ng > 0) != (self.grid_n > 0) {
                (self.log)(if ng > 0 { "autopilot: quiet stretch of the song -- its beat grid fills in" } else { "autopilot: the song's own hits again" });
            }
            self.grid_n = ng;
            let up = t.iter().zip(w.iter()).map(|(a, b)| (now + (a - pos), *b as f64)).collect();
            let mut fired = vec![];
            if let Some((pn, Some((pk, ppos)))) = &prev {
                if pk == key && *pos >= *ppos && pos - ppos < 1.0 {
                    let (t, w) = hs.between(*ppos, *pos);
                    fired = t.iter().zip(w.iter()).map(|(a, b)| (pn + (a - ppos), *b as f64)).collect();
                }
            }
            return (up, fired);
        }
        self.grid_n = 0;
        if self.live.is_none() || self.hint == Some(false) || recent.is_empty() { self.src = "none"; return (vec![], vec![]); }
        self.src = "live";
        let (ht, hw) = rhythm::project_live(&recent, beat, 0.0, h);
        let up = ht.iter().zip(hw.iter()).map(|(a, b)| (now + a, *b as f64)).collect();
        let pn = prev.map(|p| p.0).unwrap_or(now);
        let fired = recent.iter().filter(|(ago, _)| *ago <= now - pn).map(|(ago, w)| (now - ago, *w)).collect();
        (up, fired)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn h(t: &[f64], w: f32) -> Hits { Hits { t: t.to_vec(), w: vec![w; t.len()], rate_per_s: 1.0 } }
    #[test]
    fn quiet_stretch_gets_the_beats_busy_stretch_does_not() {
        let acc = h(&[10.0, 10.5, 11.0, 11.5, 12.0], 1.0);                       // drums from 10 s on
        let grid = h(&(0..30).map(|k| k as f64 * 0.5).collect::<Vec<_>>(), 0.5);  // beats every 0.5 s
        let (t, w, n) = Music::with_grid(&acc, Some(&grid), 0.0, 6.0);            // the intro: beats only
        assert_eq!(n, 12); assert_eq!(t.len(), 12); assert!(w.iter().all(|x| *x == 0.5));
        let (t, _, n) = Music::with_grid(&acc, Some(&grid), 10.0, 12.01);         // the drums: no filler
        assert_eq!(n, 0); assert_eq!(t.len(), 5);
        let (a, _, _) = Music::with_grid(&acc, Some(&grid), 6.0, 12.0);           // the same song time, two windows
        let (b, _, _) = Music::with_grid(&acc, Some(&grid), 8.0, 14.0);
        let both = |v: &Vec<f64>| v.iter().copied().filter(|x| *x >= 8.0 && *x < 12.0).collect::<Vec<_>>();
        assert_eq!(both(&a), both(&b));
        let (t, _, n) = Music::with_grid(&acc, None, 0.0, 6.0);                   // no grid in the pack: as before
        assert_eq!((t.len(), n), (0, 0));
    }
}
