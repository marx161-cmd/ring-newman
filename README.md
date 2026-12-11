# Ring Newman

The [Ringbox](https://github.com/marx161-cmd/audio-reactive-shaders) world — moons on REBOUND orbits, a ring of
about two million gravitating grains, three ships that fly, laser and nuke on the music — moved inside the
binary-hole orrery: the Ringbox star is replaced by a spinning, charged (Kerr-Newman) black hole, and everything is
seen through its exact light paths. Gravity-wise the hole is the old star; the light bends as around the hole.

A shader for the [audio-reactive-shaders](https://github.com/marx161-cmd/audio-reactive-shaders) renderer.
Proof of concept, not maintained.

## What is in here

| path | what |
|---|---|
| `shaders/ring-newman.mp/` | the shader: lensed picture (`image.glsl`, `buffer_*.glsl`, `common.glsl`), `ringmap.comp` (grains -> ring-plane map), `ringhost.py` (hosts the Rust world, the ships' pilots, cockpit, minimap), `sim.py` (the music camera director), `bh_ephemeris.py` (the orrery's orbits) |
| `tools/ring_tubes/` | the line-up bake: for every moment of the orrery's 2,880-beat loop, the lensed light paths along which two bodies line up; ship P's planner books those moments as shots |
| `tools/kn_analytic/kn_analytic.py` | the float64 Kerr-Newman light paths the bake traces (from [kn-analytic](https://github.com/marx161-cmd/kn-analytic)) |
| `rust/` | the Python module `ringbox_rs`: Ringbox core + ship P's planner + the team pilot of ships A and B |
| `fetch_bake.py` | downloads the bake (~360 MB) |

## Install

1. Clone [audio-reactive-shaders](https://github.com/marx161-cmd/audio-reactive-shaders) and set up its renderer.
   Ring Newman also uses its `shaders/ringbox.mp` (the ring's compute kernels) and `director/`.
2. Copy `shaders/ring-newman.mp` into its `shaders/` and `tools/ring_tubes` + `tools/kn_analytic` into its `tools/`.
3. Textures: in the audio-reactive-shaders checkout, `python3 download_data.py binaryhole`.
4. The bake: `python3 fetch_bake.py`.
5. The Rust module: see `rust/README.md` (`cargo build --release`, copy `libringbox_rs.so` to
   `~/.local/lib/ring-newman/ringbox_rs.so`).

Without the bake ship P still flies, without the orrery line-ups as targets. Without the Rust module the shader
does not start.

Textures: about 1.3 GB (mostly the binary orrery's two planet atlases). On a Ryzen 5 8600G + RX 9060 XT it runs at
about 17-30 fps; the world step on the CPU (~50 ms in the first minutes) is the limit.

## What it does on screen

The camera is the binary-hole director: shots on the orrery's line-ups, bodies behind the hole and the hole itself,
cut on drum hits when a song pack is known. VIEW switches to ship P's view or its cockpit (fly it with an Xbox-style
pad); the minimap (bottom left) shows the ring, the moons and the three ships, its menu switches the flight modes.
Ship P is flown by its own planner (Rust, a deep search over the next seconds that books the line-up shots from the
bake); ships A and B are flown by one team pilot that works the moons (trims, catches, pincers) with lasers and
beat-timed nukes.

Not included: the experimental cockpit assists (flight assist, intent route, phone / Joy-Con tilt) and the flight
recorders that trained them; their switches stay off.

## Credits

- REBOUND (Hanno Rein et al., GPL-3.0) for the moons, via the Ringbox core.
- Kerr-Newman light paths: S. E. Gralla, A. Lupsasca, *Null geodesics of the Kerr exterior*, Phys. Rev. D 101,
  044032 (2020), see [kn-analytic](https://github.com/marx161-cmd/kn-analytic).
- Textures (planet maps, sky, disk) and their credits: the
  [audio-reactive-shaders-data](https://huggingface.co/datasets/marx161-cmd/audio-reactive-shaders-data) card.

Licence: GPL-3.0-or-later (`LICENSE`).
