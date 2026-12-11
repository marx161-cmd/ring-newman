//! `ringbox_rs.Core`: the RINGBOX world (ringbox-core) for the desktop renderer. sim.py keeps its GPU plumbing (the
//! renderer's compute-stage api: kernels, textures, run, render_uniform); this module drives it from Rust through
//! that same api object. Installed by shaders/_lib/ringbox_rust.py when RINGBOX_RUST=1.
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PySet, PyString, PyTuple};
use ringbox_core::{tup, Api, Arr, Clock, Rb, V};
use std::collections::HashMap;

/// Python object -> V (api.inputs, save metadata)
fn to_v(o: &Bound<'_, PyAny>) -> PyResult<V> {
    if o.is_none() { return Ok(V::None); }
    if o.is_instance_of::<PyBool>() { return Ok(V::B(o.extract()?)); }
    if o.is_instance_of::<PyInt>() { return Ok(V::I(o.extract()?)); }
    if o.is_instance_of::<PyFloat>() { return Ok(V::F(o.extract()?)); }
    if o.is_instance_of::<PyString>() { return Ok(V::from(o.extract::<String>()?)); }
    if let Ok(t) = o.downcast::<PyTuple>() { return Ok(V::tuple(t.iter().map(|x| to_v(&x)).collect::<PyResult<_>>()?)); }
    if let Ok(l) = o.downcast::<PyList>() { return Ok(V::list(l.iter().map(|x| to_v(&x)).collect::<PyResult<_>>()?)); }
    if let Ok(d) = o.downcast::<PyDict>() {
        let out = V::new_dict();
        for (k, v) in d.iter() { out.set(to_v(&k)?, to_v(&v)?); }
        return Ok(out);
    }
    if let Ok(s) = o.downcast::<PySet>() { return Ok(V::set_from(s.iter().map(|x| to_v(&x)).collect::<PyResult<_>>()?)); }
    if o.hasattr("dtype")? && o.hasattr("shape")? {
        let shape: Vec<usize> = o.getattr("shape")?.extract()?;
        if shape.is_empty() {   // numpy scalar / 0-d
            let item = o.call_method0("item")?;
            return to_v(&item);
        }
        let kind: String = o.getattr("dtype")?.getattr("kind")?.extract()?;
        let flat: Vec<f64> = o.call_method1("astype", ("float64",))?.call_method0("ravel")?.call_method0("tolist")?.extract()?;
        let dtype = match kind.as_str() { "f" => "f8", "i" => "i8", "u" => "u4", "b" => "?", _ => "f8" };
        return Ok(V::arr(Arr { dtype, shape, data: flat }));
    }
    if o.hasattr("item")? { return to_v(&o.call_method0("item")?); }
    Ok(V::handle(&o.repr()?.to_string()))
}

/// V -> Python object (uniform values, state)
fn to_py(py: Python<'_>, v: &V, objs: &HashMap<String, Py<PyAny>>) -> PyResult<Py<PyAny>> {
    Ok(match v {
        V::None | V::Sim(_) | V::P(..) => py.None(),
        V::B(b) => PyBool::new(py, *b).to_owned().into_any().unbind(),
        V::I(i) => i.into_pyobject(py)?.into_any().unbind(),
        V::F(x) => x.into_pyobject(py)?.into_any().unbind(),
        V::S(s) => PyString::new(py, s).into_any().unbind(),
        V::H(h) => objs.get(&**h).map(|o| o.clone_ref(py)).unwrap_or_else(|| py.None()),
        V::T(t) => {
            let items = t.iter().map(|x| to_py(py, x, objs)).collect::<PyResult<Vec<_>>>()?;
            PyTuple::new(py, items)?.into_any().unbind()
        }
        V::L(_) | V::Q(_) => {
            let items = v.iter_vec().iter().map(|x| to_py(py, x, objs)).collect::<PyResult<Vec<_>>>()?;
            PyList::new(py, items)?.into_any().unbind()
        }
        V::D(_) => {
            let d = PyDict::new(py);
            for (k, x) in v.items() { d.set_item(to_py(py, &k, objs)?, to_py(py, &x, objs)?)?; }
            d.into_any().unbind()
        }
        V::Set(_) => {
            let items = v.iter_vec().iter().map(|x| to_py(py, x, objs)).collect::<PyResult<Vec<_>>>()?;
            PySet::new(py, &items)?.into_any().unbind()
        }
        V::A(a) => {
            let a = a.borrow();
            let items: Vec<f64> = a.data.clone();
            PyTuple::new(py, items)?.into_any().unbind()
        }
    })
}

/// The renderer's compute-stage api, seen from Rust.
struct PyApi<'a, 'py> {
    py: Python<'py>,
    api: &'a Bound<'py, PyAny>,
    objs: &'a mut HashMap<String, Py<PyAny>>,
    err: &'a mut Option<PyErr>,
}
impl<'a, 'py> PyApi<'a, 'py> {
    fn obj(&self, h: &V) -> Bound<'py, PyAny> {
        let k = h.as_str();
        self.objs.get(k).unwrap_or_else(|| panic!("unknown GPU handle {k}")).bind(self.py).clone()
    }
    fn ok<T>(&mut self, r: PyResult<T>) -> Option<T> {
        match r { Ok(x) => Some(x), Err(e) => { if self.err.is_none() { *self.err = Some(e); } None } }
    }
}
impl<'a, 'py> Api for PyApi<'a, 'py> {
    fn kernel(&mut self, path: &str, name: &str) -> V {
        let r = self.api.call_method1("kernel", (path, name));
        let key = format!("kernel:{name}");
        if let Some(k) = self.ok(r) { self.objs.insert(key.clone(), k.unbind()); }
        V::handle(&key)
    }
    fn texture2d(&mut self, key: &str, size: (i64, i64), fmt: &str, nearest: bool) -> V {
        let kw = PyDict::new(self.py);
        let _ = kw.set_item("nearest", nearest);
        let r = self.api.call_method("texture2d", (size, fmt), Some(&kw));
        if let Some(t) = self.ok(r) { self.objs.insert(key.to_string(), t.unbind()); }
        V::handle(key)
    }
    fn ctx_texture(&mut self, key: &str, size: (i64, i64), comps: i64, dtype: &str) -> V {
        let kw = PyDict::new(self.py);
        let _ = kw.set_item("dtype", dtype);
        let r = self.api.getattr("ctx").and_then(|c| c.call_method("texture", (size, comps), Some(&kw)));
        if let Some(t) = self.ok(r) { self.objs.insert(key.to_string(), t.unbind()); }
        V::handle(key)
    }
    fn tex_filter_nearest(&mut self, tex: &V) {
        let t = self.obj(tex);
        let r = self.py.import("moderngl").and_then(|m| m.getattr("NEAREST")).and_then(|n| t.setattr("filter", (n.clone(), n)));
        self.ok(r);
    }
    fn tex_write(&mut self, tex: &V, data: &[u8], viewport: Option<(i64, i64, i64, i64)>) {
        let t = self.obj(tex);
        let b = PyBytes::new(self.py, data);
        let r = match viewport {
            None => t.call_method1("write", (b,)),
            Some(vp) => { let kw = PyDict::new(self.py); let _ = kw.set_item("viewport", vp); t.call_method("write", (b,), Some(&kw)) }
        };
        self.ok(r);
    }
    fn tex_read(&mut self, tex: &V) -> Vec<u8> {
        let t = self.obj(tex);
        let r = t.call_method0("read").and_then(|b| b.extract::<Vec<u8>>());
        self.ok(r).unwrap_or_default()
    }
    fn tex_info(&mut self, tex: &V) -> (i64, i64, i64, String) {
        let t = self.obj(tex);
        let r = (|| -> PyResult<(i64, i64, i64, String)> {
            let (w, h): (i64, i64) = t.getattr("size")?.extract()?;
            Ok((w, h, t.getattr("components")?.extract()?, t.getattr("dtype")?.extract()?))
        })();
        self.ok(r).unwrap_or((0, 0, 0, String::new()))
    }
    fn tex_release(&mut self, tex: &V) { let t = self.obj(tex); let r = t.call_method0("release"); self.ok(r); }
    fn expose(&mut self, uniform: &str, tex: &V) { let t = self.obj(tex); let r = self.api.call_method1("expose", (uniform, t)); self.ok(r); }
    fn run(&mut self, kernel: &V, groups: (i64, i64, i64), images: &[(i64, V)], samplers: &[(i64, V)], uniforms: &V) {
        let py = self.py;
        let r = (|| -> PyResult<()> {
            let k = self.obj(kernel);
            let im = PyDict::new(py);
            for (u, t) in images { im.set_item(*u, self.obj(t))?; }
            let kw = PyDict::new(py);
            kw.set_item("images", im)?;
            if !samplers.is_empty() {
                let sm = PyDict::new(py);
                for (u, t) in samplers { sm.set_item(*u, self.obj(t))?; }
                kw.set_item("samplers", sm)?;
            }
            kw.set_item("uniforms", to_py(py, uniforms, self.objs)?)?;
            self.api.call_method("run", (k, groups), Some(&kw))?;
            Ok(())
        })();
        self.ok(r);
    }
    fn render_uniform(&mut self, name: &str, value: &V) {
        let r = to_py(self.py, value, self.objs).and_then(|v| self.api.call_method1("render_uniform", (name, v)).map(|_| ()));
        self.ok(r);
    }
}

/// time.monotonic() / time.time() from Python's own `time` module: the core sees exactly the clock sim.py would
/// (and a test harness that fakes `time` fakes both worlds alike)
struct PyClock;
impl Clock for PyClock {
    fn monotonic(&self) -> f64 {
        Python::attach(|py| py.import("time").and_then(|t| t.call_method0("monotonic")).and_then(|v| v.extract()).unwrap_or(0.0))
    }
    fn time(&self) -> f64 {
        Python::attach(|py| py.import("time").and_then(|t| t.call_method0("time")).and_then(|v| v.extract()).unwrap_or(0.0))
    }
}

#[pyclass(unsendable)]
struct Core {
    rb: Rb,
    objs: HashMap<String, Py<PyAny>>,
}

impl Core {
    fn with_api<R>(&mut self, api: &Bound<'_, PyAny>, f: impl FnOnce(&mut Rb, &mut dyn Api) -> R) -> PyResult<R> {
        let py = api.py();
        let mut err = None;
        let r = {
            let mut a = PyApi { py, api, objs: &mut self.objs, err: &mut err };
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&mut self.rb, &mut a)));
            match res {
                Ok(r) => r,
                Err(p) => {
                    let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
                    return Err(pyo3::exceptions::PyRuntimeError::new_err(format!("ringbox core panicked: {msg}")));
                }
            }
        };
        if let Some(e) = err { return Err(e); }
        Ok(r)
    }
    fn sync_inputs(&mut self, api: &Bound<'_, PyAny>) -> PyResult<()> {
        self.rb.inputs = to_v(&api.getattr("inputs")?)?;
        Ok(())
    }
}

#[pymethods]
impl Core {
    #[new]
    fn new() -> Self {
        let mut rb = Rb::new(Box::new(PyClock));
        rb.rb_B = rb.ringbrain_init_state();
        Core { rb, objs: HashMap::new() }
    }
    /// sim.setup(api); grains(n) -> (P bytes, V bytes) = numpy's _grains_init + the free-slot scatter
    fn setup(&mut self, api: &Bound<'_, PyAny>, grains: Py<PyAny>) -> PyResult<()> {
        self.rb.grains_hook = Some(Box::new(move |n: i64| {
            Python::attach(|py| {
                let r = grains.call1(py, (n,)).expect("grains callback");
                r.extract::<(Vec<u8>, Vec<u8>)>(py).expect("grains callback result")
            })
        }));
        self.sync_inputs(api)?;
        self.with_api(api, |rb, a| { rb.setup(a); })
    }
    /// sim.step(api, dt)
    fn step(&mut self, api: &Bound<'_, PyAny>, dt: f64) -> PyResult<()> {
        self.sync_inputs(api)?;
        self.with_api(api, |rb, a| { rb.step(a, &V::F(dt)); })
    }
    /// sim.save_world(api) -> (meta dict, pickled py bytes)
    fn save_world(&mut self, py: Python<'_>, api: &Bound<'_, PyAny>) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let mv = self.with_api(api, |rb, a| rb.save_world(a))?;
        let meta = mv.at(0);
        let blob = ringbox_core::pickle::dumps(&mv.at(1));
        Ok((to_py(py, &meta, &self.objs)?, PyBytes::new(py, &blob).into_any().unbind()))
    }
    /// sim.load_world(api, meta, py) with py given as pickle bytes
    fn load_world(&mut self, api: &Bound<'_, PyAny>, meta: &Bound<'_, PyAny>, blob: Vec<u8>) -> PyResult<String> {
        let m = to_v(meta)?;
        let pyv = ringbox_core::pickle::loads(&blob).map_err(pyo3::exceptions::PyValueError::new_err)?;
        let r = self.with_api(api, |rb, a| rb.load_world(a, &m, &pyv))?;
        Ok(r.pystr())
    }
    /// sim.fresh_state(api)
    fn fresh_state(&mut self, api: &Bound<'_, PyAny>) -> PyResult<String> {
        Ok(self.with_api(api, |rb, a| rb.fresh_state(a))?.pystr())
    }
    /// 2026-11-23 ring_newman.mp (shader-backdrop): the host couples the world's speed to the orrery's time warp, so it
    /// sets SIM_SPEED to ANY value (the SPEED_LADDER is for the remote's buttons). Clamped to 0.02 ..= SPEED_MAX; the
    /// step takes ceil(speed) sub-steps as with a ladder stop. Binding only, ringbox-core unchanged. Returns the value set.
    fn set_speed(&mut self, speed: f64) -> f64 {
        let v = if speed.is_finite() { speed.clamp(0.02, self.rb.SPEED_MAX) } else { 1.0 };
        self.rb.SIM_SPEED = v;
        v
    }
    /// 2026-11-23 HOLE WORLD (shader-backdrop ring_newman.mp; ringbox-core sim/hole.rs, design SETTLED 19): on = the
    /// star sling becomes a BRAKE-THROUGH and every planner keeps moon / ship paths outside NOGO_R (the shadow's edge).
    /// Off by default (ctrl_ringbox, the phone). Not saved with the world: the host sets it after Core(). Returns it.
    fn set_hole_world(&mut self, on: bool) -> bool {
        self.rb.HOLE_WORLD = on;
        on
    }
    /// the hole-world setting as it is now
    fn hole_world(&self) -> bool { self.rb.HOLE_WORLD }
    /// 2026-11-25 THE FAR FLIP (ringbox-core sim/far_flip.rs, branch far-flip): 0 = off (default), 1 = a blocked
    /// brake-through (heavy C) is replaced by RAISE C -> FLIP it at its far point (nukes + lasers) -> CATCH it on the other
    /// side; 2 = the far flip whenever it has a safe plan (tests). Hole world only; not saved with the world. Returns it.
    fn set_far_flip(&mut self, mode: u8) -> u8 { self.rb.FAR_FLIP = mode.min(2); self.rb.FAR_FLIP }
    /// the far-flip setting as it is now
    fn far_flip(&self) -> u8 { self.rb.FAR_FLIP }
    /// 2026-11-25 THE PAD PINCER (ringbox-core sim/pincer.rs, branch pincer): on = with the team pads on, every TRIM is
    /// one joint decision of the pair (both lasers or none, in position = opposite each other through the moon, beams
    /// through its centre, the axis free in 3D and leaning onto the moon's orbit need, the beam share servoed on that
    /// need) and the team pilot flies a trim pair as ONE mirrored flight. Off by default; not saved with the world.
    fn set_team_pincer(&mut self, on: bool) -> bool { self.rb.TEAM_PINCER = on; on }
    /// 2026-12-07 MODE REWORK (core rb.rs GOAL_FIX): FREE / RETURN / NORMAL orbit moves by the goal step -- real
    /// lasers, velocity to be gained, one moon per ship, the collision watch, ship P callable. False = as before.
    fn set_goal_fix(&mut self, on: bool) -> bool { self.rb.GOAL_FIX = on; on }
    /// the learned brain (job picks + knobs) on / off for THIS core (rb.rs NO_BRAIN; the shared brain_on file untouched)
    fn set_brain(&mut self, on: bool) -> bool { self.rb.NO_BRAIN = !on; on }
    /// THE TRIM BAND (x a moon's design mass): a trim starts above `hi` and grinds down to `lo`. Returns (hi, lo).
    /// (The A + B pair keeps its own budget, PAIR_BUDGET: the horseshoe breaks near 143 % of the pair's design mass.)
    fn set_trim(&mut self, hi: f64, lo: f64) -> (f64, f64) {
        self.rb.TRIM_HI = hi.clamp(1.02, 3.0);
        self.rb.TRIM_LO = lo.clamp(0.5, self.rb.TRIM_HI - 0.05);
        (self.rb.TRIM_HI, self.rb.TRIM_LO)
    }
    /// the pad-pincer setting as it is now
    fn team_pincer(&self) -> bool { self.rb.TEAM_PINCER }
    /// 2026-11-26 THE TEAM CALLS IN SHIP P (ringbox-core sim/call_p.rs, branch call-p): on = the team's rules raise a
    /// request for a third ship (TRIPLE TRIM of a heavy moon, a CATCH that needs help, an orbit change = a PUSH that
    /// needs more force); while it is on, ship P is the team pilot's third ship (TeamPilot.tick_core gives 3 pads) and
    /// its dance pilot stands aside (Autopilot.set_job). Off by default; not saved. Thresholds (None = keep): trim_x,
    /// trim_x_off, trim_t, catch_margin, push_t, max_su, cool_su, wait_su, on_st_d, shr3, cam_deg. Returns it.
    #[pyo3(signature = (on, trim_x=None, trim_x_off=None, trim_t=None, catch_margin=None, push_t=None, max_su=None, cool_su=None, wait_su=None, on_st_d=None, shr3=None, cam_deg=None))]
    #[allow(clippy::too_many_arguments)]
    fn set_team_call_p(&mut self, on: bool, trim_x: Option<f64>, trim_x_off: Option<f64>, trim_t: Option<f64>, catch_margin: Option<f64>,
                       push_t: Option<f64>, max_su: Option<f64>, cool_su: Option<f64>, wait_su: Option<f64>, on_st_d: Option<f64>, shr3: Option<f64>,
                       cam_deg: Option<f64>) -> bool {
        self.rb.TEAM_CALL_P = on;
        let c = &mut self.rb.CALL_P;
        for (dst, v) in [(&mut c.trim_x, trim_x), (&mut c.trim_x_off, trim_x_off), (&mut c.trim_t, trim_t), (&mut c.catch_margin, catch_margin),
                         (&mut c.push_t, push_t), (&mut c.max_su, max_su), (&mut c.cool_su, cool_su), (&mut c.wait_su, wait_su),
                         (&mut c.on_st_d, on_st_d), (&mut c.shr3, shr3), (&mut c.cam_deg, cam_deg)] {
            if let Some(x) = v { *dst = x; }
        }
        if !on {
            let w = self.rb.s.g("w");
            if w.truthy() && w.g("call_p").is_dict() { self.rb.call_release(&w, "the switch went off", false); }
        }
        on
    }
    /// the call-p setting as it is now
    fn team_call_p(&self) -> bool { self.rb.TEAM_CALL_P }
    /// the active call (dict: kind, target, role, why, t0, on_st, armed, fr, fire_fr, J, dm ...) or None
    fn call_p(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let w = self.rb.s.g("w");
        let c = if w.truthy() && self.rb.call_on() { w.g("call_p") } else { V::None };
        to_py(py, &c, &self.objs)
    }
    /// 2026-11-25 THRUSTER SHIP (ringbox-core rb.rs THRUSTER_SHIP): s > 0 = ship P turns and slides with nose + tail
    /// manoeuvring thrusters, each s x the main drive; 0 = the plain ship. Also tells the pilot's own ship model
    /// (ringbox-pilot model.rs), which must fly the same physics. Returns the value set.
    fn set_thruster_ship(&mut self, s: f64) -> f64 {
        let v = if s.is_finite() { s.clamp(0.0, 1.0) } else { 0.0 };
        self.rb.THRUSTER_SHIP = v;
        ringbox_pilot::model::set_thruster_ship(v);
        v
    }
    /// 2026-11-25 TEAM PADS (ringbox-core sim/team.rs, branch ab-team): on = ships A / B fly ship P's thruster body from
    /// their own virtual pads (api.inputs["xb_ship0"] / ["xb_ship1"]: ship P's keys + "side", btn rb = laser, btn y =
    /// nuke) and the rules only PUBLISH their jobs. Only meaningful with set_hole_world(True) and set_thruster_ship(s > 0).
    /// Off by default; not saved with the world. Returns it.
    fn set_team_pads(&mut self, on: bool) -> bool { self.rb.TEAM_PADS = on; on }
    /// the team ships' firing windows (deg): lasers (TEAM_FIRE_WIN, 10) and nukes (TEAM_NUKE_WIN, 3). Returns them.
    fn set_team_windows(&mut self, laser_deg: f64, nuke_deg: f64) -> (f64, f64) {
        self.rb.TEAM_FIRE_WIN = laser_deg.clamp(0.5, 90.0);
        self.rb.TEAM_NUKE_WIN = nuke_deg.clamp(0.5, 90.0);
        (self.rb.TEAM_FIRE_WIN, self.rb.TEAM_NUKE_WIN)
    }
    /// BEAT (per frame): gate = nukes may launch this frame. `pulse` is IGNORED since 2026-12-07 (owner: the laser
    /// pulse is drawn only, never physics -- kept in the signature so older hosts still call this).
    /// ahead = seconds from now to the next beats, win = tolerance (s): a nuke launches when its blast lands on one.
    #[pyo3(signature = (pulse, gate, ahead=Vec::new(), win=0.06))]
    fn set_beat(&mut self, pulse: f64, gate: bool, ahead: Vec<f64>, win: f64) {
        let _ = pulse;
        self.rb.BEAT_GATE = gate;
        self.rb.BEAT_AHEAD = ahead;
        self.rb.BEAT_WIN = win.max(0.0);
    }
    /// publish the jobs (+ the weapon readouts) while the rules still fly (measurement only). Returns it.
    fn set_team_publish(&mut self, on: bool) -> bool { self.rb.TEAM_PUBLISH = on; on }
    /// the published job per team ship: {ship: None | {kind, target, rel, vrel, dir, via, laser, nuke, aim_rel}}
    fn team_jobs(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let d = PyDict::new(py);
        let w = self.rb.s.g("w");
        for sn in ringbox_core::consts::SHIPS {
            let j = if w.truthy() && w.g("ships").truthy() { w.gk("ships").og(*sn).og("job") } else { V::None };
            d.set_item(*sn, to_py(py, &j, &self.objs)?)?;
        }
        if self.rb.call_on() {                            // (call-p: ship P's job while it is called)
            let j = if w.truthy() && w.g("ships").truthy() { w.gk("ships").og(ringbox_core::consts::PLAYER).og("job") } else { V::None };
            d.set_item(ringbox_core::consts::PLAYER, to_py(py, &j, &self.objs)?)?;
        }
        Ok(d.into_any().unbind())
    }
    /// 2026-11-26 FRAME RECORDER (ring_newman ringhost.py, read-only, per frame): {"cam": the camera mode (COCKPIT = the
    /// human flies ship P), "mode", "phase" (star), "it" (the core's own clock itime), "b": [[name, x, y, z, vx, vy, vz,
    /// m, r]...] every body (world frame), "s": {ship: {"x", "v", "fw", "up", "om", "boost" (bool), "las" (bool),
    /// "beam": [x, y, z] | None (the beam's end point), "hit": body name at the beam's end | None, "job": [kind, target]
    /// | None}} for shipP / ship0 / ship1 alive}. None before the world exists.
    fn frame_rec(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        use ringbox_core::consts::{PLAYER, SHIPS};
        let w = self.rb.s.g("w");
        if w.is_none() || w.g("sim").is_none() { return Ok(py.None()); }
        let d = PyDict::new(py);
        d.set_item("cam", self.rb.CAM_MODE.to_string())?;
        d.set_item("mode", to_py(py, &w.g("mode"), &self.objs)?)?;
        d.set_item("phase", to_py(py, &w.g("star").og("phase"), &self.objs)?)?;
        let it = self.rb.s.get_or("itime", 0.0).f();
        d.set_item("it", it)?;
        let mut bl: Vec<(String, [f64; 3], f64)> = vec![];
        let bodies = PyList::empty(py);
        for b in self.rb.bodies(&w).iter_vec() {
            let k = b.at(5).i() as usize;
            let p = self.rb.part(&w, k).pt();
            let nm = b.at(0).pystr();
            bl.push((nm.clone(), p.xyz(), p.r));
            bodies.append((nm, p.x, p.y, p.z, p.vx, p.vy, p.vz, p.m, p.r))?;
        }
        d.set_item("b", bodies)?;
        let ships = PyDict::new(py);
        let ids = w.gk("ids");
        let mut names: Vec<&str> = vec![PLAYER];
        names.extend(SHIPS.iter());
        for sn in names {
            if !ids.contains_str(sn) { continue; }
            let p = self.rb._pp(&w, &V::s(sn)).pt();
            let sd = w.gk("ships").og(sn);
            let e = PyDict::new(py);
            e.set_item("x", (p.x, p.y, p.z))?;
            e.set_item("v", (p.vx, p.vy, p.vz))?;
            let att = if sn == PLAYER { self.rb._PLAYER.clone() } else { sd.og("att") };
            if att.is_dict() {
                for k in ["fw", "up", "om"] { if att.g(k).is_some() { let v = att.gk(k).v3(); e.set_item(k, (v[0], v[1], v[2]))?; } }
                e.set_item("boost", it < att.get_or("boost_until", -1e9).f())?;
            }
            let las = sd.og("laser").truthy();
            e.set_item("las", las)?;
            let bm = if sn == PLAYER { if las { self.rb._PLAYER.g("beam") } else { V::None } } else { sd.og("beam") };
            if bm.is_some() && las {
                let q = bm.v3();
                e.set_item("beam", (q[0], q[1], q[2]))?;
                let hit = bl.iter().filter(|(n, _, _)| n != sn && !n.starts_with("ship"))
                    .map(|(n, x, r)| (n, (((q[0] - x[0]).powi(2) + (q[1] - x[1]).powi(2) + (q[2] - x[2]).powi(2)).sqrt() - r).abs()))
                    .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
                if let Some((n, dd)) = hit { if dd < 0.05 { e.set_item("hit", n.clone())?; } }
            }
            let j = sd.og("job");
            if j.is_dict() { e.set_item("job", (j.gk("kind").pystr(), j.gk("target").pystr()))?; }
            ships.set_item(sn, e)?;
        }
        d.set_item("s", ships)?;
        Ok(d.into_any().unbind())
    }
    /// 2026-12-07 MOVES LOG (ring_newman ringhost.py `_moves_log`; owner: "let's rather extend the log to be more
    /// detailed ... and save most of it too, if not all of it"): read-only, a few times per second. {"t" sim time,
    /// "mode", "moons": {name: {"now": [a, e, i, node, peri] (the orbit it is on), "goal": [...] | None, "need" (speed
    /// units: goal orbit's velocity here minus its own in FREE / RETURN, else the orbit error), "mass_x" (x design),
    /// "r"}}, "ships": {name: {"moon" | None, "las", "dist_x" (distance to its moon / the stand-off), "off_deg" (its
    /// beam line against the wanted push)}}, "call": {"kind", "target", "age"} | None, "dodge": [moon, other] | None,
    /// "lines": the core's log lines since the last call (taken out of its buffer)}. None before the world exists.
    fn goal_status(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        use ringbox_core::consts::{PLAYER, SHIPS};
        let w = self.rb.s.g("w");
        if w.is_none() || w.g("sim").is_none() { return Ok(py.None()); }
        let d = PyDict::new(py);
        let t = self.rb.sim_t(&w);
        d.set_item("t", t)?;
        d.set_item("mode", to_py(py, &w.g("mode"), &self.objs)?)?;
        let ids = w.gk("ids");
        let track = self.rb.goal_on(&w) || w.g("mode").str_eq("return");
        let moons = PyDict::new(py);
        let mut need_of: Vec<(String, [f64; 3])> = vec![];
        for nm in ["A", "B", "C"] {
            let vn = V::s(nm);
            if !ids.contains(&vn) { continue; }
            let e = PyDict::new(py);
            let now = self.rb._osc_goal(&w, &vn);
            e.set_item("now", (now.atf(0), now.atf(1), now.atf(2), now.atf(3), now.atf(4)))?;
            let g = if self.rb.goal_on(&w) { w.gk("free_goals").g(vn.clone()) } else { V::None };
            if g.is_some() { e.set_item("goal", (g.atf(0), g.atf(1), g.atf(2), g.atf(3), g.atf(4)))?; }
            let mut nv = [0.0; 3];
            if track {
                let r = self.rb._form_need(&w, &vn, &V::B(false));
                if r.at(0).is_some() { nv = r.at(0).v3(); }
            } else {
                nv = self.rb.moon_dv(&w, &vn).v3();
            }
            e.set_item("need", (nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]).sqrt())?;
            let p = self.rb._pp(&w, &vn).pt();
            let mt = self.rb.mass_target(&vn);
            e.set_item("mass_x", if mt.truthy() { p.m / mt.f() } else { 0.0 })?;
            let st = self.rb.part(&w, 0).pt();
            e.set_item("r", ((p.x - st.x).powi(2) + (p.y - st.y).powi(2) + (p.z - st.z).powi(2)).sqrt())?;
            moons.set_item(nm, e)?;
            need_of.push((nm.to_string(), nv));
        }
        d.set_item("moons", moons)?;
        let ships = PyDict::new(py);
        let f = { let f = w.g("form"); if f.is_some() { f } else { w.g("goal_team") } };
        let c = w.g("call_p");
        let mut names: Vec<&str> = SHIPS.iter().copied().collect();
        names.push(PLAYER);
        for sn in names {
            if !ids.contains_str(sn) { continue; }
            let e = PyDict::new(py);
            let sd = w.gk("ships").og(sn);
            let tgt = if sn == PLAYER { if c.is_dict() { c.gk("target") } else { V::None } }
                      else if f.is_some() { f.og("assign").og(sn) } else { V::None };
            e.set_item("las", sd.og("laser").truthy())?;
            if tgt.is_some() && ids.contains(&tgt) {
                e.set_item("moon", tgt.pystr())?;
                let p = self.rb._pp(&w, &V::s(sn)).pt();
                let q = self.rb._pp(&w, &tgt).pt();
                let fv = [q.x - p.x, q.y - p.y, q.z - p.z];
                let fnn = (fv[0] * fv[0] + fv[1] * fv[1] + fv[2] * fv[2]).sqrt().max(1e-9);
                let dst = { let o = sd.og("dst_goal"); if o.is_some() && sn == PLAYER { o.f() } else { self.rb.d_stand(&w, &tgt) } };
                e.set_item("dist_x", fnn / dst.max(1e-9))?;
                if let Some((_, nv)) = need_of.iter().find(|x| tgt.str_eq(&x.0)) {
                    let nn = (nv[0] * nv[0] + nv[1] * nv[1] + nv[2] * nv[2]).sqrt();
                    if nn > 1e-9 {
                        let ca = ((fv[0] * nv[0] + fv[1] * nv[1] + fv[2] * nv[2]) / (fnn * nn)).clamp(-1.0, 1.0);
                        e.set_item("off_deg", ca.acos().to_degrees())?;
                    }
                }
            }
            ships.set_item(sn, e)?;
        }
        d.set_item("ships", ships)?;
        if c.is_dict() {
            let e = PyDict::new(py);
            e.set_item("kind", c.gk("kind").pystr())?;
            e.set_item("target", c.gk("target").pystr())?;
            e.set_item("age", t - c.gk("t0").f())?;
            d.set_item("call", e)?;
        }
        let ga = w.g("goal_alert");
        if ga.is_some() && ga.g("moon").is_some() { d.set_item("dodge", (ga.gk("moon").pystr(), ga.gk("other").pystr()))?; }
        let lines: Vec<String> = std::mem::take(&mut self.rb.stderr_lines);
        d.set_item("lines", lines)?;
        Ok(d.into_any().unbind())
    }
    /// Read-only probe for headless checks (changes nothing in the world): sim time, mode, star phase, the moons'
    /// positions / velocities (star frame) and masses, ring mass + fraction, and the log lines printed since the last
    /// probe (taken out of the core's line buffer, which otherwise only grows on the desktop).
    fn probe(&mut self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let d = PyDict::new(py);
        let lines = std::mem::take(&mut self.rb.stderr_lines);
        d.set_item("lines", lines)?;
        let w = self.rb.s.g("w");
        if w.is_none() || w.g("sim").is_none() {
            return Ok(d.into_any().unbind());
        }
        d.set_item("t", self.rb.sim_t(&w))?;
        d.set_item("mode", to_py(py, &w.g("mode"), &self.objs)?)?;
        let star = w.g("star");
        if star.truthy() {
            for k in ["phase", "stage", "sense", "allow"] {
                d.set_item(k, to_py(py, &star.g(k), &self.objs)?)?;
            }
        }
        d.set_item("ring_frac", to_py(py, &w.g("ring_frac"), &self.objs)?)?;
        d.set_item("ring_mass", to_py(py, &w.g("ring_mass"), &self.objs)?)?;
        let st = self.rb.part(&w, 0).pt();
        let moons = PyDict::new(py);
        for nm in w.gk("ids").iter_vec() {
            let k = self.rb.id_index(&w, &nm);
            if k == 0 { continue; }
            let p = self.rb.part(&w, k).pt();
            let x = [p.x - st.x, p.y - st.y, p.z - st.z];
            let v = [p.vx - st.vx, p.vy - st.vy, p.vz - st.vz];
            moons.set_item(nm.pystr(), (x[0], x[1], x[2], v[0], v[1], v[2], p.m))?;
        }
        d.set_item("bodies", moons)?;
        let ships = PyDict::new(py);
        let sh = w.g("ships");
        if sh.truthy() {
            for (k, s) in sh.items() {
                let e = PyDict::new(py);
                for f in ["laser", "a"] {
                    e.set_item(f, to_py(py, &s.g(f), &self.objs)?)?;
                }
                ships.set_item(to_py(py, &k, &self.objs)?, e)?;
            }
        }
        d.set_item("ships", ships)?;
        Ok(d.into_any().unbind())
    }
    /// the GPU objects by api.state key (save states read / write their images in Python)
    fn textures(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        let d = PyDict::new(py);
        for (k, o) in &self.objs { d.set_item(k, o.clone_ref(py))?; }
        Ok(d.into_any().unbind())
    }
    /// api.state[key] as a Python value (handles -> their GPU objects)
    fn state(&self, py: Python<'_>, key: &str) -> PyResult<Py<PyAny>> { to_py(py, &self.rb.s.g(key), &self.objs) }
    // ---- 2026-11-21 FREE MODE mouse grab (shader-backdrop ctrl_ringbox.mp/freegrab.py): the desktop input layer drives the
    // SAME core functions the phone brain's touch layer calls (free_apply / free_chip) -- no core change, binding only.
    /// FREE editor view for the hit-test: {mode, free_map, free_sel, free_goals, paired, rect = _hud_rect(canvas, big)}
    fn free_view(&mut self, py: Python<'_>, canvas: (f64, f64)) -> PyResult<Py<PyAny>> {
        let w = self.rb.s.g("w");
        let d = V::new_dict();
        if w.truthy() {
            d.set("mode", w.g("mode"));
            d.set("free_map", w.get_or("free_map", true));
            d.set("free_sel", w.get_or("free_sel", "AB"));
            d.set("free_goals", w.g("free_goals"));
            let pr = if w.g("free_goals").truthy() { self.rb._free_paired(&w) } else { V::B(false) };
            d.set("paired", pr);
        }
        d.set("rect", self.rb._hud_rect(&tup![canvas.0, canvas.1], &V::B(true)));
        to_py(py, &d, &self.objs)
    }
    /// sim.free_apply(w, da, de, di, dn, snap_near=...) on the core's world (the phone touch's call)
    #[pyo3(signature = (da=0.0, de=0.0, di=0.0, dn=0.0, snap_near=false))]
    fn free_apply(&mut self, da: f64, de: f64, di: f64, dn: f64, snap_near: bool) {
        let w = self.rb.s.g("w");
        if w.truthy() {
            self.rb.free_apply(&w, &V::F(da), &V::F(de), &V::F(di), &V::F(dn), &V::I(0), &V::F(0.0), &V::B(false), &V::B(snap_near));
        }
    }
    /// sim.free_chip(w, nm): A / B / C / AB select, ROUND, RES, MENU (the phone's chip tap)
    fn free_chip(&mut self, nm: &str) {
        let w = self.rb.s.g("w");
        if w.truthy() {
            self.rb.free_chip(&w, &V::s(nm));
        }
    }
    // ---- 2026-11-21 MAP MENU (ctrl_ringbox.mp/freegrab.py): the desktop's clicks on the minimap / the menu
    /// sim.hud_menu_tap(w, canvas, xy, dry) -> (taken, (kind, arg) or None)
    #[pyo3(signature = (canvas, xy, dry=false))]
    fn hud_menu_tap(&mut self, canvas: (f64, f64), xy: (f64, f64), dry: bool) -> (bool, Option<(String, String)>) {
        let w = self.rb.s.g("w");
        if !w.truthy() {
            return (false, None);
        }
        self.rb.hud_menu_tap(&w, &tup![canvas.0, canvas.1], xy, dry)
    }
    /// 2026-11-25 ring_newman (its own minimap, no ringbox HUD block to tap): open / close the MAP MENU directly
    fn hud_menu_toggle(&mut self) {
        let w = self.rb.s.g("w");
        if w.truthy() { self.rb.hud_menu_toggle(&w); }
    }
    /// the mode's HUD name + its phase, uncut (ring_newman's minimap readout); "" before the world exists
    fn hud_mode_text(&mut self) -> String {
        let w = self.rb.s.g("w");
        if w.truthy() { self.rb._hud_mode_text(&w) } else { String::new() }
    }
    /// sim units until a wrecked player ship (shipP) is rebuilt (default 10 = ships A / B's)
    fn set_player_rebuild(&mut self, v: f64) { self.rb.PLAYER_REBUILD = v.max(0.0); }
    /// how far ship P's lasers reach, world units (default 3.0)
    fn set_player_laser_reach(&mut self, v: f64) { self.rb.PLAYER_LASER_REACH = v.max(0.1); }
    /// how far the pad's "aim" [x, y] may swing ship P's lasers off the nose, radians (0 = off)
    fn set_player_aim_max(&mut self, v: f64) { self.rb.PLAYER_AIM_MAX = v.clamp(0.0, 0.6); }
    fn hud_menu_open(&self) -> bool { self.rb._HUD.g("menu").is_some() }
    /// the core's HUD on / off in memory only (the shared HUD file is not written): the menu needs it on
    fn hud_force(&mut self, on: bool) { self.rb._HUD.set("on", ringbox_core::V::B(on)); }
    /// sim.hud_menu_lists(slots): the save slots for the SAVE / LOAD pages (newest first)
    fn hud_menu_lists(&mut self, slots: Vec<String>) {
        self.rb.hud_menu_lists(&slots);
    }
}

// ------------------------------------------------------------------------------------------------ AUTOPILOT
/// `ringbox_rs.Autopilot`: shipP's optimizer pilot (crate ringbox-pilot) for the desktop input layer
/// ctrl_ringbox.mp/autopilot.py. tick_core(core, ...) reads the Rust world; tick(snap_dict, ...) takes the Python
/// world's snapshot. Both -> {"pad": xb dict | None, "uniforms": [(name, tuple)], "src", "summary", "plans"}.
#[pyclass(unsendable)]
struct Autopilot {
    ap: ringbox_pilot::Autopilot,
}

fn stderr_log() -> pilot_core::Log {
    std::sync::Arc::new(|m: &str| eprintln!("ringbox: {m}"))
}

fn v3_of(o: &Bound<'_, PyAny>) -> PyResult<[f64; 3]> {
    let v: Vec<f64> = o.extract()?;
    Ok([v[0], v[1], v[2]])
}

fn snap_of(d: &Bound<'_, PyDict>) -> PyResult<ringbox_pilot::Snap> {
    let g = |k: &str| -> PyResult<Bound<'_, PyAny>> {
        d.get_item(k)?.ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(k.to_string()))
    };
    let mut bodies = vec![];
    for b in g("bodies")?.try_iter()? {
        let b = b?;
        bodies.push(ringbox_pilot::Body {
            name: b.get_item(0)?.extract()?, star: b.get_item(1)?.extract()?, x: v3_of(&b.get_item(2)?)?,
            v: v3_of(&b.get_item(3)?)?, m: b.get_item(4)?.extract()?, r: b.get_item(5)?.extract()?,
        });
    }
    let sh = g("ship")?;
    let ship = if sh.is_none() { None } else {
        let s = sh.downcast::<PyDict>()?;
        let f = |k: &str| -> PyResult<Bound<'_, PyAny>> { s.get_item(k)?.ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(k.to_string())) };
        Some(ringbox_pilot::ShipSt {
            x: v3_of(&f("x")?)?, v: v3_of(&f("v")?)?, fw: v3_of(&f("fw")?)?, rt: v3_of(&f("rt")?)?, up: v3_of(&f("up")?)?,
            om: v3_of(&f("om")?)?, boost_t: f("boost_t")?.extract()?, boost_until: f("boost_until")?.extract()?, now: f("now")?.extract()?,
        })
    };
    // 2026-11-21 TWO JOBS: the farming team's job state (autopilot.py snap_py "team"; missing = no team info)
    let team = match d.get_item("team")? {
        Some(t) if !t.is_none() => team_of(t.downcast::<PyDict>()?)?,
        _ => ringbox_pilot::Team::default(),
    };
    Ok(ringbox_pilot::Snap { t: g("t")?.extract()?, su_per_s: g("su_per_s")?.extract()?, bodies, ship,
                             manual: g("manual")?.extract()?, star_mode: g("star_mode")?.extract()?, team })
}

/// team = {racing, target (str | None), mode (str | None), feed, farm, herd, ships: [(name, x, v, laser, beam | None)],
/// nukes: [(x, v, target, age)]}
fn team_of(t: &Bound<'_, PyDict>) -> PyResult<ringbox_pilot::Team> {
    let b = |k: &str| -> PyResult<bool> { Ok(match t.get_item(k)? { Some(v) if !v.is_none() => v.is_truthy()?, _ => false }) };
    let st = |k: &str| -> PyResult<Option<String>> { Ok(match t.get_item(k)? { Some(v) if !v.is_none() => Some(v.str()?.to_string()), _ => None }) };
    let mut out = ringbox_pilot::Team { racing: b("racing")?, target: st("target")?, mode: st("mode")?.unwrap_or_default(),
                                        feed: b("feed")?, farm: b("farm")?, herd: b("herd")?, ships: vec![], nukes: vec![] };
    if let Some(sh) = t.get_item("ships")? {
        for s in sh.try_iter()? {
            let s = s?;
            let bm = s.get_item(4)?;
            out.ships.push(ringbox_pilot::TeamShip { name: s.get_item(0)?.extract()?, x: v3_of(&s.get_item(1)?)?, v: v3_of(&s.get_item(2)?)?,
                                                     laser: s.get_item(3)?.is_truthy()?, beam: if bm.is_none() { None } else { Some(v3_of(&bm)?) } });
        }
    }
    if let Some(nk) = t.get_item("nukes")? {
        for n in nk.try_iter()? {
            let n = n?;
            out.nukes.push(ringbox_pilot::Nuke { x: v3_of(&n.get_item(0)?)?, v: v3_of(&n.get_item(1)?)?, target: n.get_item(2)?.str()?.to_string(),
                                                 age: n.get_item(3)?.extract()? });
        }
    }
    Ok(out)
}

impl Autopilot {
    fn out(&mut self, py: Python<'_>, snap: &ringbox_pilot::Snap, song: Option<(String, f64)>, bpm: f64) -> PyResult<Py<PyAny>> {
        let o = self.ap.tick(snap, &song, bpm);
        let d = PyDict::new(py);
        match &o.pad {
            None => d.set_item("pad", py.None())?,
            Some(p) => {
                let x = PyDict::new(py);
                x.set_item("ls", (p.ls[0], p.ls[1]))?;
                x.set_item("rs", (p.rs[0], p.rs[1]))?;
                x.set_item("rt", p.rt)?;
                x.set_item("lt", p.lt)?;
                x.set_item("side", p.side)?;
                let b = PyDict::new(py);
                b.set_item("lb", p.lb as i64)?;
                b.set_item("rb", p.rb as i64)?;
                x.set_item("btn", b)?;
                d.set_item("pad", x)?;
            }
        }
        let l = o.lights;
        let u = vec![
            ("u_apLight", (l.pulse, l.ship, l.flash, 1.0)),
            ("u_apStarCol", (l.star_col[0], l.star_col[1], l.star_col[2], 0.0)),
            ("u_apShipCol", (l.ship_col[0], l.ship_col[1], l.ship_col[2], 0.0)),
            ("u_apShipP", (l.ship_p[0], l.ship_p[1], l.ship_p[2], ringbox_pilot::lights::SHIP_RANGE)),
        ];
        d.set_item("uniforms", u)?;
        d.set_item("src", self.ap.src())?;
        d.set_item("summary", self.ap.last_summary.clone())?;
        d.set_item("plans", self.ap.plans)?;
        d.set_item("plan_age", o.plan_age)?;
        d.set_item("reflex", self.ap.reflex_now())?;     // SHIPP-FIX 4: "out" | "hole" while the reflex flies, else None
        Ok(d.into_any().unbind())
    }
}

/// n points evenly off a per-step lane (INTENT readouts)
fn sample_v3(v: &[[f64; 3]], n: usize) -> Vec<[f64; 3]> {
    let m = v.len();
    if m == 0 || n == 0 { return vec![]; }
    (0..n).map(|j| v[((j as f64 / (n.max(2) - 1) as f64) * (m - 1) as f64).round() as usize]).collect()
}

/// INTENT (2026-11-28): a sampled path -> {"t0", "dt", "xs": [[x, y, z], ...], "look": [...]} or None
fn path_out(py: Python<'_>, p: Option<(f64, f64, Vec<[f64; 3]>, Vec<[f64; 3]>)>) -> PyResult<Py<PyAny>> {
    match p {
        None => Ok(py.None()),
        Some((t0, dt, xs, look)) => {
            let d = PyDict::new(py);
            d.set_item("t0", t0)?;
            d.set_item("dt", dt)?;
            d.set_item("xs", xs.iter().map(|v| (v[0], v[1], v[2])).collect::<Vec<_>>())?;
            d.set_item("look", look.iter().map(|v| (v[0], v[1], v[2])).collect::<Vec<_>>())?;
            Ok(d.into_any().unbind())
        }
    }
}

#[pymethods]
impl Autopilot {
    /// cfg keys: drums_dir, derived_dir, labels_dir (None = off), live_path (None = no live accents), config_path,
    /// threaded (True), replan_s (0.5), budget ("desktop" | "phone"), keep_labels (False), replay_dir (silent REPLAY
    /// packs; default RINGBOX_PILOT_REPLAY_DIR or ~/.local/share/shader-backdrop/features_v2; "" = off)
    #[new]
    fn new(cfg: &Bound<'_, PyDict>) -> PyResult<Self> {
        let s = |k: &str| -> PyResult<Option<String>> { Ok(match cfg.get_item(k)? { Some(v) if !v.is_none() => Some(v.extract()?), _ => None }) };
        let threaded = match cfg.get_item("threaded")? { Some(v) => v.extract()?, None => true };
        let replan_s = match cfg.get_item("replan_s")? { Some(v) => v.extract()?, None => 0.5 };
        let budget = if s("budget")?.as_deref() == Some("phone") { ringbox_pilot::plan::Budget::PHONE } else { ringbox_pilot::plan::Budget::DESKTOP };
        // DEEP SEARCH: search_s > 0 = a time budget on search_threads threads (ringbox-pilot plan.rs Budget::deep)
        let search_s: f64 = match cfg.get_item("search_s")? { Some(v) => v.extract()?, None => 0.0 };
        let search_threads: usize = match cfg.get_item("search_threads")? { Some(v) => v.extract()?, None => 1 };
        let budget = if search_s > 0.0 { ringbox_pilot::plan::Budget::deep(search_s, search_threads) } else { budget };
        let log = stderr_log();
        let rhythm = pilot_core::rhythm::RhythmCfg { drums_dir: s("drums_dir")?.unwrap_or_default(), v2_dir: None, derived_dir: s("derived_dir")? };
        let live = match s("live_path")? {
            Some(p) => {
                let l = pilot_core::live::LiveAccents::idle();
                pilot_core::live::spawn_shm_reader(&l, p, s("config_path")?.unwrap_or_default(), log.clone());
                Some(l)
            }
            None => None,
        };
        // silent REPLAY packs: cfg replay_dir, else RINGBOX_PILOT_REPLAY_DIR, else the features_v2 folder song_replay.py
        // shuffles; "" = off
        let replay_dir = match s("replay_dir")? {
            Some(d) => Some(d),
            None => Some(std::env::var("RINGBOX_PILOT_REPLAY_DIR").unwrap_or_else(|_| {
                format!("{}/.local/share/shader-backdrop/features_v2", std::env::var("HOME").unwrap_or_default())
            })),
        }.filter(|d| !d.is_empty());
        let mut ap = ringbox_pilot::Autopilot::new(ringbox_pilot::Cfg { rhythm, labels_dir: s("labels_dir")?, log, threaded, replan_s, budget, replay_dir }, live);
        ap.keep_labels = match cfg.get_item("keep_labels")? { Some(v) => v.extract()?, None => false };
        Ok(Autopilot { ap })
    }
    /// one frame on the Rust world (RINGBOX_RUST=1): now = time.monotonic(), song = inputs["song"], bpm = u_beat_bpm
    #[pyo3(signature = (core, now, song=None, bpm=0.0))]
    fn tick_core(&mut self, py: Python<'_>, core: &mut Core, now: f64, song: Option<(String, f64)>, bpm: f64) -> PyResult<Py<PyAny>> {
        let mut snap = ringbox_pilot::snap::from_rb(&mut core.rb, now);
        if self.ap.force_fly { snap.manual = false; }      // INTENT: the cockpit's camera + pad are the human's, the flying is the pilot's
        self.out(py, &snap, song, bpm)
    }
    /// 2026-11-25 TEAM PADS: one frame for ANY of the three ships as its own (who = "shipP" | "ship0" | "ship1";
    /// snap::from_rb_for). manual=True = the ship is not this pilot's now (the team pilot flies it): the pilot steps aside
    /// as for the manual cockpit and replans from wherever the ship is when it gets it back.
    #[pyo3(signature = (core, now, who, song=None, bpm=0.0, manual=false))]
    fn tick_core_for(&mut self, py: Python<'_>, core: &mut Core, now: f64, who: &str, song: Option<(String, f64)>, bpm: f64, manual: bool) -> PyResult<Py<PyAny>> {
        let mut snap = ringbox_pilot::snap::from_rb_for(&mut core.rb, now, who);
        if manual { snap.manual = true; }
        self.out(py, &snap, song, bpm)
    }
    /// one frame on the Python world's snapshot dict (autopilot.py builds it)
    #[pyo3(signature = (snap, song=None, bpm=0.0))]
    fn tick(&mut self, py: Python<'_>, snap: &Bound<'_, PyDict>, song: Option<(String, f64)>, bpm: f64) -> PyResult<Py<PyAny>> {
        let snap = snap_of(snap)?;
        self.out(py, &snap, song, bpm)
    }
    fn preempt(&mut self) { self.ap.preempt(); }
    /// 2026-11-26 CALL-P: kind (trim | catch | push) = the TEAM flies this pilot's ship now (the pilot stands aside, its
    /// plans dropped; the safety reflex stays armed on a trim job -- its pad then comes back in "pad" and wins); None =
    /// the ship is the dance pilot's again (it replans from the real ship). Call it before tick_core, every frame.
    #[pyo3(signature = (kind=None))]
    fn set_job(&mut self, kind: Option<String>) { self.ap.on_job = kind; }
    /// >>> INTENT ROUTE (2026-11-28): the pad no longer flies the ship -- it paints a likely path. `pad` = the pad AS
    /// INTERPRETED, in the core's own convention (what player_step reads: ls / rs / rt / lt / side / btn.lb); None = no
    /// intent (the planner forgets the route and is today's planner again). `mv` + `target` = the gate's recognised move
    /// ("aim" | "lock" | "climb" | "sling" | "") and its body. `w_path` = cost per su of mean distance from the path,
    /// `w_tgt` = reward for ending the window at the move's station, `reward` = the dance / teacher rewards' scale,
    /// `fade` = the held input fades out from this many s into the 6 s horizon (so a path settles). Re-rolled every replan.
    #[pyo3(signature = (pad=None, mv="", target="", w_path=0.0, w_tgt=0.0, reward=1.0, fade=1.2, att=0.0,
                        near=0.0, sw=1.0, nose=1.0, cone=0.436, wall=1.0))]
    fn set_intent(&mut self, pad: Option<&Bound<'_, PyDict>>, mv: &str, target: &str, w_path: f64, w_tgt: f64, reward: f64,
                  fade: f64, att: f64, near: f64, sw: f64, nose: f64, cone: f64, wall: f64) {
        let Some(p) = pad else {
            if self.ap.intent.take().is_some() { self.ap.intent_route = None; }
            return;
        };
        let num = |d: &Bound<'_, PyDict>, k: &str| -> f64 {
            d.get_item(k).ok().flatten().and_then(|v| v.extract::<f64>().ok()).unwrap_or(0.0)
        };
        let stick = |d: &Bound<'_, PyDict>, k: &str| -> [f64; 2] {
            match d.get_item(k).ok().flatten() {
                Some(v) => v.extract::<(f64, f64)>().map(|q| [q.0, q.1]).unwrap_or([0.0, 0.0]),
                None => [0.0, 0.0],
            }
        };
        let lb = match p.get_item("btn").ok().flatten() {
            Some(b) => match b.get_item("lb") { Ok(v) => !v.is_none() && v.is_truthy().unwrap_or(false), Err(_) => false },
            None => false,
        };
        let m: &'static str = match mv { "aim" => "aim", "lock" => "lock", "climb" => "climb", "sling" => "sling", _ => "" };
        self.ap.intent = Some(ringbox_pilot::autopilot::IntentReq {
            pad: ringbox_pilot::Pad { ls: stick(p, "ls"), rs: stick(p, "rs"), rt: num(p, "rt"), lt: num(p, "lt"), lb, rb: false,
                                      side: num(p, "side") },
            mv: m, target: target.to_string(), w_path, w_tgt, reward_scale: reward, fade_at: fade, att, near, sw, nose, cone, wall_k: wall });
    }
    /// INTENT: the manual cockpit's camera / HUD stay the human's, but this pilot plans and flies ship P (the host hands
    /// its pad to the core as the cockpit pad). off = as before (the cockpit is manual, the pilot stands aside).
    fn set_force_fly(&mut self, on: bool) { self.ap.force_fly = on; }
    /// INTENT: the route last handed to a plan, sampled to n points -> {"t0", "dt", "xs", "look"} or None
    #[pyo3(signature = (n=13))]
    fn intent_path(&self, py: Python<'_>, n: usize) -> PyResult<Py<PyAny>> { path_out(py, self.ap.intent_samples(n)) }
    /// INTENT: the route actually being flown (the running plan), sampled to n points -> as intent_path
    #[pyo3(signature = (n=13))]
    fn plan_path(&self, py: Python<'_>, n: usize) -> PyResult<Py<PyAny>> { path_out(py, self.ap.plan_samples(n)) }
    /// INTENT: how far the last adopted plan really flew from his path (su, mean over the window; NaN = none yet)
    fn intent_off(&self) -> f64 { self.ap.last_intent_off }
    /// INTENT: the adopted plan's near-window mean distance from his path (su; NaN = none yet)
    fn intent_near(&self) -> f64 { self.ap.last_intent_near }
    /// INTENT: who won the last plan -- "keep" or the candidate family ("route", "tgt", "route_tgt", "coast", ...)
    fn intent_from(&self) -> String { self.ap.last_from.clone() }
    /// INTENT: the intent path's own applied thrust (su/su^2) sampled to n points -- the gas he asked for, per sample
    #[pyo3(signature = (n=13))]
    fn intent_thrust(&self, n: usize) -> Vec<(f64, f64, f64)> {
        match self.ap.intent_route.as_ref() {
            Some(r) => crate::sample_v3(&r.as_, n).into_iter().map(|v| (v[0], v[1], v[2])).collect(),
            None => vec![],
        }
    }
    /// INTENT: the replan period (s) and the search's time budget (s on `threads`; 0 = the fixed budget)
    fn set_replan(&mut self, replan_s: f64) { self.ap.replan(replan_s.max(0.02)); }
    fn set_search(&mut self, search_s: f64, threads: usize) { self.ap.search(search_s, threads); }
    // <<< INTENT ROUTE
    /// CALL-P readout: (jobs taken, s on jobs, ship P lost on a job)
    fn job_stats(&self) -> (u64, f64, u64) { (self.ap.job_n, self.ap.job_s, self.ap.job_lost) }
    /// SHIPP-FIX 1 (2026-11-26): on = a wreck / rebuild drops ship P's stale plans (off = as before)
    fn set_clear_on_wreck(&mut self, on: bool) { self.ap.clear_on_wreck = on; }
    /// SHIPP-FIX 2 (2026-11-26): a new plan starts from the running plan only while the real ship is within tol of it
    /// (sim units), else from the REAL ship; mode "track" | "coast" | "shift". tol < 0 = off (as before)
    #[pyo3(signature = (tol, mode="track"))]
    fn set_anchor(&mut self, tol: f64, mode: &str) -> PyResult<()> {
        let m = match mode { "track" => ringbox_pilot::autopilot::Anchor::Track, "coast" => ringbox_pilot::autopilot::Anchor::Coast,
                             "shift" => ringbox_pilot::autopilot::Anchor::Shift,
                             _ => return Err(pyo3::exceptions::PyValueError::new_err("set_anchor: mode track | coast | shift")) };
        self.ap.anchor = if tol >= 0.0 { Some((tol, m)) } else { None };
        Ok(())
    }
    /// SHIPP-FIX 2 readout: (plans started from the real ship, from the plan, the last gap measured)
    fn anchor_stats(&self) -> (u64, u64, f64) { (self.ap.anchor_real, self.ap.anchor_plan, self.ap.anchor_gap) }
    /// SHIPP-FIX 4 (2026-11-26): ship P's per-frame SAFETY REFLEX (ringbox-pilot reflex.rs). on = False: as before.
    /// OUT beyond out_r moving out faster than out_vr (until coming back at back_vr; a trusted plan may reach
    /// out_r + out_soft); HOLE when the coast low point within look_su sim units is under low_r (until above low_ok);
    /// a plan the ship follows within trust_gap whose path is clear silences it; max_s = give up after (real s)
    /// (a trusted plan may pass the hole down to plan_floor = the no-go radius)
    #[pyo3(signature = (on, out_r=6.3, out_vr=0.02, out_soft=0.6, back_vr=0.02, low_r=1.3, low_ok=1.45, look_su=1.5, trust_gap=0.3, max_s=8.0, plan_floor=1.05))]
    #[allow(clippy::too_many_arguments)]
    fn set_reflex(&mut self, on: bool, out_r: f64, out_vr: f64, out_soft: f64, back_vr: f64, low_r: f64, low_ok: f64, look_su: f64,
                  trust_gap: f64, max_s: f64, plan_floor: f64) {
        self.ap.reflex = ringbox_pilot::reflex::ReflexCfg { on, out_r, out_vr, out_soft, back_vr, low_r, low_ok, plan_floor, look_su, trust_gap, max_s };
    }
    /// SHIPP-FIX 4: the reflex's take-over / let-go events since the last call (JSON strings: ev on|off, kind out|hole,
    /// t = the pilot clock, r, speed, s = how long, r_ext, gave_up, lost)
    fn take_reflex_events(&mut self) -> Vec<String> { self.ap.reflex_events.drain(..).map(|v| v.to_string()).collect() }
    /// ORRERY layer (ringbox-pilot orrery.rs; shader-backdrop ring_newman.mp): the drum hits ahead as
    /// [(absolute pilot time = the `now` clock of tick_core, weight)] -- the host looks its line-up bake up for these
    fn upcoming_hits(&self) -> Vec<(f64, f64)> { self.ap.upcoming_hits() }
    /// ORRERY layer: appointments for hits ahead. n tubes of k points each, flat lists: t (n) absolute pilot time,
    /// pts / vel (n * k * 3; ringbox world su, su / s), x_out / x_in / size (n * k), w (n), ids (n).
    #[pyo3(signature = (t, k, pts, vel, x_out, x_in, size, w, ids))]
    #[allow(clippy::too_many_arguments)]
    fn add_appointments(&mut self, t: Vec<f64>, k: usize, pts: Vec<f64>, vel: Vec<f64>, x_out: Vec<f64>, x_in: Vec<f64>,
                        size: Vec<f64>, w: Vec<f64>, ids: Vec<u32>) -> PyResult<usize> {
        let n = t.len();
        if k < 2 || pts.len() != n * k * 3 || vel.len() != n * k * 3 || x_out.len() != n * k || x_in.len() != n * k
            || size.len() != n * k || w.len() != n || ids.len() != n {
            return Err(pyo3::exceptions::PyValueError::new_err("add_appointments: array sizes do not match n, k"));
        }
        let v3 = |a: &Vec<f64>, j: usize, q: usize| [a[(j * k + q) * 3], a[(j * k + q) * 3 + 1], a[(j * k + q) * 3 + 2]];
        let mut out = Vec::with_capacity(n);
        for j in 0..n {
            out.push(ringbox_pilot::orrery::Appt {
                t: t[j], pts: (0..k).map(|q| v3(&pts, j, q)).collect(), vel: (0..k).map(|q| v3(&vel, j, q)).collect(),
                x_out: x_out[j * k..(j + 1) * k].to_vec(), x_in: x_in[j * k..(j + 1) * k].to_vec(),
                size: size[j * k..(j + 1) * k].to_vec(), w: w[j], id: ids[j],
            });
        }
        self.ap.add_appts(out);
        Ok(self.ap.n_appts())
    }
    fn clear_appointments(&mut self) { self.ap.clear_appts(); }
    /// ring_newman: a look target counts in full anywhere inside the picture (ringbox-pilot look.rs SCREEN_HALF)
    fn set_screen_rule(&self, on: bool) { ringbox_pilot::look::set_screen_rule(on); }
    /// ring_newman flight style (ringbox-pilot plan.rs FLIGHT STYLE; all 0 = off): a cost on fast nose turns above
    /// spin_free_dps (deg / s), and a wished distance from the star range_r +- range_tol (ringbox units; 0 = none)
    fn set_flight_style(&self, spin_w: f64, spin_free_dps: f64, range_r: f64, range_tol: f64, range_w: f64) {
        ringbox_pilot::plan::set_flight_style([spin_w, spin_free_dps.to_radians(), range_r, range_tol, range_w]);
    }
    /// ring_newman: the teacher's NO-GO ZONE round the star (ringbox-pilot plan.rs): radius (ringbox units) + cost weight
    fn set_no_go(&self, r: f64, w: f64) { ringbox_pilot::plan::set_no_go(r, w); }
    /// TOO BIG loses look points: apparent radius up to full x the screen half-angle = full value, half x = half,
    /// 1 x = nothing; the team at work is framed as one group. (0, 0) = off (ringbox-pilot look.rs).
    fn set_frame_big(&self, full: f64, half: f64) { ringbox_pilot::look::set_frame_big(full, half); }
    /// the outside ORRERY as a look target: its value next to the moons' 0.45 (ringbox-pilot look.rs). 0 = off.
    fn set_orrery_look(&self, v: f64) { ringbox_pilot::look::set_orrery_look(v); }
    /// look values of a moon nobody works on and of the ring (the worked moon keeps 0.45); negative = the defaults
    fn set_rest_look(&self, idle_moon: f64, ring: f64) { ringbox_pilot::look::set_rest_look(idle_moon, ring); }
    /// true = a sight line through the ring's sheet sees nothing (look targets, line-ups); look.rs ring_blocked
    fn set_ring_blocks(&self, on: bool) { ringbox_pilot::look::set_ring_blocks(on); }
    /// false = no fly events for a moon lining up with the star / hole (events.rs)
    fn set_star_pairs(&self, on: bool) { ringbox_pilot::events::set_star_pairs(on); }
    /// the outside orrery's bodies for the next seconds: t0 (pilot clock), dt between samples, per body (radius,
    /// [[x, y, z], ...]) in ringbox world coordinates. Empty list = none (ringbox-pilot orrery.rs Outside).
    fn set_outside(&self, t0: f64, dt: f64, bodies: Vec<(f64, Vec<[f64; 3]>)>) {
        ringbox_pilot::orrery::set_outside(if bodies.is_empty() { None } else {
            Some(ringbox_pilot::orrery::Outside { t0, dt, bodies: bodies.into_iter().map(|(r, pos)| ringbox_pilot::orrery::OutBody { r, pos }).collect() }) });
    }
    /// factors on a moon's close pass and on ring / gap crossings as fly events (1 = the plain ringbox)
    fn set_event_weights(&self, close: f64, ring: f64) { ringbox_pilot::events::set_event_weights(close, ring); }
    /// the switch cost x clamp(the running plan's fly rewards still ahead / full, floor, 1); full 0 = off
    fn set_switch_worth(&self, full: f64, floor: f64) { ringbox_pilot::plan::set_switch_worth(full, floor); }
    /// TWO KINDS AT ONCE: a landed hit with a second, different kind on screen counts x this (1 = off)
    fn set_dual(&self, x: f64) { ringbox_pilot::plan::set_dual(x); }
    /// THE BOX WALL: beyond r from the star a flight pays w x (deepest step + mean), full depth at r + soft (0 = off)
    fn set_wall(&self, r: f64, soft: f64, w: f64) { ringbox_pilot::plan::set_wall(r, soft, w); }
    /// THE WATCHING MOVES (vantage, follow, dodge, reposition) on / off + the PROSPECT weight (0 = off)
    fn set_moves(&self, on: bool, prospect_w: f64) { ringbox_pilot::plan::set_moves(on, prospect_w); }
    /// EMPTY VIEW: cost w x the share of a flight spent looking at nothing, beyond free_s seconds per stretch (0 = off)
    fn set_empty_look(&self, w: f64, free_s: f64) { ringbox_pilot::look::set_empty_look(w, free_s); }
    /// 2026-12-07 THE CAMERA REWORK (look.rs set_camera, plan.rs set_camera_w): SHOTS (shot_w for a subject held
    /// shot_full_s), THE HOLE as a subject (hole_val), ORBITING THE HOLE (orbit_w for orbit_full rad swept inside
    /// orbit_rmax). All 0 = as before.
    /// behind_w = a body passing BEHIND the hole (its light wrapped round the shadow) as an event (orrery.rs).
    /// team_x = the team at work is worth this many times its look value (the director's WORKERS shot).
    /// cut_w = a change of subject that does not fall on a drum hit costs this (cuts on the beat).
    #[pyo3(signature = (shot_w=0.0, shot_full_s=0.0, hole_val=0.0, orbit_w=0.0, orbit_rmax=2.6, orbit_full=1.5, behind_w=0.0, team_x=1.0, cut_w=0.0))]
    fn set_camera(&self, shot_w: f64, shot_full_s: f64, hole_val: f64, orbit_w: f64, orbit_rmax: f64, orbit_full: f64, behind_w: f64, team_x: f64, cut_w: f64) {
        ringbox_pilot::orrery::set_behind_w(behind_w);
        ringbox_pilot::look::set_camera(shot_full_s, hole_val, team_x);
        ringbox_pilot::plan::set_camera_w([shot_w.max(0.0), orbit_w.max(0.0), orbit_rmax, orbit_full, cut_w.max(0.0)]);
    }
    /// line-up waypoints tried per drum hit (default 6); 0 = no cap
    fn set_cands_cap(&self, n: usize) { ringbox_pilot::orrery::set_cands_cap(n); }
    /// THE DODGE: keep-out round the outside bodies = k x radius + pad (ringbox units), cost weight w (0 = off)
    fn set_outside_keep(&self, k: f64, pad: f64, w: f64) { ringbox_pilot::orrery::set_outside_keep(k, pad, w); }
    /// w = a fly-by's fly-event weight (0 = off); bonus = extra for big line-ups (x (1 + bonus) at a quarter screen)
    fn set_outside_reward(&self, w: f64, bonus: f64) { ringbox_pilot::orrery::set_outside_reward(w, bonus); }
    /// the stage's free margin beyond the ring / the moons' reach (default 1.5); negative = the default
    fn set_stage_free(&self, v: f64) { ringbox_pilot::plan::set_stage_free(v); }
    /// EVENTS SPIKE (ringbox-pilot look.rs EvCfg): the team's look value by what it does -- baselines routine / path /
    /// big, the peak `hot` (also the look factor's ceiling: 1.667 = x3), the spike's decay time tau (s). on = false: as before.
    fn set_event_look(&self, on: bool, routine: f64, path: f64, big: f64, hot: f64, tau: f64) {
        ringbox_pilot::look::set_event_look(ringbox_pilot::look::EvCfg { on, routine, path, big, hot, tau });
    }
    /// SHADOW FILL weight: a cost for the share of the screen the hole's shadow covers (ringbox-pilot plan.rs). 0 = off.
    fn set_shadow_fill(&self, w: f64) { ringbox_pilot::plan::set_shadow_fill(w); }
    /// ring_newman: shadow_r > 0 = look targets behind the hole (that radius round the star) are not seen;
    /// ring_dwell_w > 0 = a cost for sitting inside the ring's sheet (ringbox-pilot look.rs / plan.rs). 0 = off.
    fn set_hole_view(&self, shadow_r: f64, ring_dwell_w: f64) {
        ringbox_pilot::look::set_hole_shadow(shadow_r);
        ringbox_pilot::plan::set_ring_dwell(ring_dwell_w);
    }
    /// the host's music gate: False = not music (the synthetic clock runs), None = unknown (the pilot's own rule)
    #[pyo3(signature = (h=None))]
    fn music_hint(&mut self, h: Option<bool>) { self.ap.set_music_hint(h); }
    /// stop the live-accents reader (sim.py hot reload: the old layer's pilot)
    fn close(&self) { self.ap.close(); }
    fn resume(&mut self) { self.ap.resume(); }
    /// the kept labels as JSON strings (keep_labels=True), cleared
    fn take_labels(&mut self) -> Vec<String> { self.ap.labels.drain(..).map(|v| v.to_string()).collect() }
    /// the realized show so far (JSON): hits, landed, kinds, near misses, wrecks
    fn report(&self) -> String { self.ap.stats.json().to_string() }
}

/// 2026-11-25 TEAM PILOT (ringbox-pilot team.rs): ONE planner for ships A / B; flies a ship only while it has a job
#[pyclass(unsendable)]
struct TeamPilot {
    tp: ringbox_pilot::team::TeamPilot,
}

#[pymethods]
impl TeamPilot {
    /// cfg keys: horizon_s (6.0: its own look-ahead), replan_s (0.5), cma_gens (6), cma_lam (10), labels_dir (None = no
    /// plan recording; else <dir>/team_YYYYMMDD.jsonl, one row per plan), keep_labels (False)
    #[new]
    fn new(cfg: &Bound<'_, PyDict>) -> PyResult<Self> {
        let f = |k: &str, d: f64| -> PyResult<f64> { Ok(match cfg.get_item(k)? { Some(v) if !v.is_none() => v.extract()?, _ => d }) };
        let c = ringbox_pilot::team::TeamCfg { horizon_s: f("horizon_s", ringbox_pilot::model::H_S)?, replan_s: f("replan_s", 0.5)?,
                                               cma_gens: f("cma_gens", 6.0)? as usize, cma_lam: f("cma_lam", 10.0)? as usize };
        let mut tp = ringbox_pilot::team::TeamPilot::new(c);
        tp.labels_dir = match cfg.get_item("labels_dir")? { Some(v) if !v.is_none() => Some(v.extract()?), _ => None };
        tp.keep_labels = match cfg.get_item("keep_labels")? { Some(v) => v.extract()?, None => false };
        Ok(TeamPilot { tp })
    }
    /// one frame on the Rust world: [pad dict | None] per team ship (ship0, ship1). A pad = the ship is the team pilot's
    /// (set it as api.inputs["xb_<ship>"]); None = no job: give the ship to its dance pilot (Autopilot.tick_core_for).
    fn tick_core(&mut self, py: Python<'_>, core: &mut Core, now: f64) -> PyResult<Py<PyAny>> {
        let ts = ringbox_pilot::team::from_rb_team(&mut core.rb, now);
        let o = self.tp.tick(&ts);
        let l = PyList::empty(py);
        for p in o.pads {
            match p {
                None => l.append(py.None())?,
                Some((pad, nuke)) => l.append(to_py(py, &ringbox_pilot::team::pad_v(&pad, nuke), &HashMap::new())?)?,
            }
        }
        Ok(l.into_any().unbind())
    }
    /// a dance pilot's pad (Autopilot output dict "pad") as the core's team-ship pad dict (adds "side")
    #[staticmethod]
    fn pad_for_core(py: Python<'_>, pad: &Bound<'_, PyDict>) -> PyResult<Py<PyAny>> {
        let g2 = |k: &str| -> PyResult<[f64; 2]> { let t: (f64, f64) = pad.get_item(k)?.map(|v| v.extract()).transpose()?.unwrap_or((0.0, 0.0)); Ok([t.0, t.1]) };
        let g = |k: &str| -> PyResult<f64> { Ok(pad.get_item(k)?.map(|v| v.extract()).transpose()?.unwrap_or(0.0)) };
        let (mut lb, mut rb) = (false, false);
        if let Some(b) = pad.get_item("btn")? {
            let b = b.downcast::<PyDict>()?;
            lb = b.get_item("lb")?.map(|v| v.extract::<i64>()).transpose()?.unwrap_or(0) != 0;
            rb = b.get_item("rb")?.map(|v| v.extract::<i64>()).transpose()?.unwrap_or(0) != 0;
        }
        let p = ringbox_pilot::Pad { ls: g2("ls")?, rs: g2("rs")?, rt: g("rt")?, lt: g("lt")?, lb, rb, side: g("side")? };
        to_py(py, &ringbox_pilot::team::pad_v(&p, false), &HashMap::new())
    }
    /// the kept plan rows as JSON strings (keep_labels=True), cleared
    fn take_labels(&mut self) -> Vec<String> { self.tp.labels.drain(..).map(|v| v.to_string()).collect() }
    /// plans made, and ms per plan (median, max) as JSON
    fn report(&self) -> String {
        let mut v = self.tp.stats.ms.clone();
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = if v.is_empty() { f64::NAN } else { v[v.len() / 2] };
        serde_json_lite(self.tp.stats.plans, med, v.last().copied().unwrap_or(f64::NAN))
    }
    #[getter]
    fn summary(&self) -> String { self.tp.last_summary.clone() }
    /// (mirrored pair plans, three-ship rotated plans) so far
    fn formation_plans(&self) -> (u64, u64) { (self.tp.mirror_plans, self.tp.trio_plans) }
}

fn serde_json_lite(n: u64, med: f64, mx: f64) -> String {
    let j = |x: f64| if x.is_finite() { format!("{x:.3}") } else { "null".to_string() };
    format!("{{\"plans\": {n}, \"ms_median\": {}, \"ms_max\": {}}}", j(med), j(mx))
}

#[pymodule]
fn ringbox_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Core>()?;
    m.add_class::<Autopilot>()?;
    m.add_class::<TeamPilot>()?;
    Ok(())
}
