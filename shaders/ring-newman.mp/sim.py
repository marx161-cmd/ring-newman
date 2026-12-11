"""binary_hole_music.mp -- the beat-locked auto camera on the shared director (merged 2026-11-12, scope.md).

Thin: the shared director (director/) drives the phases, rests and uniforms; the alignment
solver (director/align.py) picks the events -- occultations (incl. a body BEHIND the hole = the lensing shot, a body in
front of it), rows (incl. through the hole) -- and bh_ephemeris.py mirrors the rails and declares the hole as a target
(E.HOLE, E.HOLE_CAM_MIN, rest_anchor = the hole). State buffer = B (camera + clocks). Debug: bh_music_now.txt here.
The previous hole-centred director (sim.py + bh_shots.py up to commit 14e478e) is in git.

2026-11-14: per-song palettes (director/palette.py, shared with binary_orrery_music) and the remote's d-pad --
RIGHT = next palette, LEFT = AUTO on/off (the shader's own stick / touch camera takes over while it is off) --
through director/pad.py, which merges the remote's buttons with the controller's hat the way the renderer does.
"""
import importlib
import os
import sys

_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_DIR))
for p in (_ROOT, _DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import director.pose, director.warp, director.songclock, director.trains
import director.engine, director.align
import director.pad, director.palette
import bh_ephemeris
importlib.reload(director.pose)
importlib.reload(director.warp)
importlib.reload(director.songclock)
importlib.reload(director.trains)
importlib.reload(director.atlas)
importlib.reload(director.atlas_match)
importlib.reload(director.flight)
importlib.reload(director.flight_dir)
import director.webplay; importlib.reload(director.webplay)
importlib.reload(director.engine)
importlib.reload(director.align)
importlib.reload(director.pad)
importlib.reload(director.palette)
E = importlib.reload(bh_ephemeris)
import ringhost
importlib.reload(ringhost)

from director.engine import Director
from director import align, pad, palette

if os.environ.get("PILOT") == "1":
    import pilot.rhythm, pilot.lifted.pose, pilot.lifted.warp, pilot.driver
    importlib.reload(pilot.rhythm)
    importlib.reload(pilot.lifted.pose)
    importlib.reload(pilot.lifted.warp)
    importlib.reload(pilot.driver)
    _D = pilot.driver.Pilot(E, tag="ring_newman", log=lambda m: print(m, flush=True))
else:
    _D = Director(E, align, state_buffer="B", debug_file=os.path.join(_DIR, "bh_music_now.txt"),
                  tag="ring_newman", log=lambda m: print(m, flush=True),
                  rhythm=True, clock_direct=True)

_PAL = palette.Palette(_DIR, "ring_newman")

FREE_CAM_AUTO = False

def setup(api):
    _D.setup(api)
    if not FREE_CAM_AUTO:
        st = api.state.get("pilot") or api.state.get("director") or {}
        if st.get("auto"):
            _D.toggle_auto(api, api.state)
    _PAL.setup(api)
    ringhost.setup(api)
    api.state.update(pad_dpad_prev=(0, 0))

def step(api, dt):
    _D.step(api, dt)
    left, right = pad.dpad(api)
    if left:
        _D.toggle_auto(api, api.state)
    if right and not palette.PALETTE_OFF:
        _PAL.advance(api, auto=False)
    _PAL.step(api, dt)
    ringhost.step(api, dt)
