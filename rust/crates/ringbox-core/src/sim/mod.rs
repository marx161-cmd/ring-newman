//! sim.py, split by line range of the reference file (each file = `impl Rb { ... }` for its functions).
pub mod p01_top;       // sim.py    1-1028  skin, cameras, HUD, player, ride, grains setting, pack_update
pub mod p02_ring;      // sim.py 1029-1844  ring pull, gauge consts, pilot MLP, knobs, size params, camera()
pub mod p03_world;     // sim.py 1845-2582  new_world, resolver, tidal, phys_step, lift, grav, pair
pub mod p04_modes;     // sim.py 2583-3465  mode set/update/upkeep, farm/rosette update, free mode, forms
pub mod p05_star;      // sim.py 3466-4451  star sling / dual, orbit error, planned fix, ql, team_need
pub mod p06_tools;     // sim.py 4452-5141  pushes, ablate, shatter, detonate, wreck, spring, route, herd, dive
pub mod p07_feed;      // sim.py 5142-6140  feed lanes / scoop / retro / free / demolish / plunge, race
pub mod p08_ships;     // sim.py 6141-6760  ships_step, flares
pub mod p09_state;     // sim.py 6761-7123  grains, reset, setup, save/load, pick, grab, moonlets, speed
pub mod p10_step;      // sim.py 7124-end   step()
pub mod hand;          // _lib/hand.py
pub mod kepler;        // _lib/kepler.py
pub mod gravskin;      // gravskin.py
pub mod losslog;       // losslog.py
pub mod ringbrain;     // ringbrain.py
pub mod hole;          // (not sim.py) 2026-11-23 HOLE WORLD: the no-go radius + the star sling's BRAKE-THROUGH
pub mod far_flip;      // (not sim.py) 2026-11-25 THE FAR FLIP: a heavy C raised, flipped at its far point, caught on the other side
pub mod pincer;        // (not sim.py) 2026-11-25 THE PAD PINCER: the trim pair's joint fire, free axis, share servo (TEAM_PINCER)
pub mod call_p;        // (not sim.py) 2026-11-26 THE TEAM CALLS IN SHIP P: a third ship for heavy work (TEAM_CALL_P)
pub mod dual;          // (not sim.py) 2026-12-07 DUAL / POLAR RING on the goal step: C's goal orbit per stage
pub mod team;          // (not sim.py) 2026-11-25 TEAM PADS: ships A / B on pads with ship P's body, the rules publish jobs
