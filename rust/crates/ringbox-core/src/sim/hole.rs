//! HOLE WORLD (2026-11-23, NOT a sim.py port): the ringbox hosted by the black hole of shader-backdrop
//! `shaders/ring_newman.mp` (design: docs/2026-11-22-hole-ringbox-merge-design.md, SETTLED 19). Gravity, grains, the
//! crash radius and Roche are unchanged -- the hole IS the star gravity-wise. What changes, only while `Rb::HOLE_WORLD`
//! is on (off by default = ctrl_ringbox / the phone exactly as before):
//!   - ONE NO-GO RADIUS, `NOGO_R` (the shadow's edge, 1.0 ringbox units, + a small margin): every planner that plans a
//!     moon or ship path near the centre refuses a path that dips inside it, like a blocked plan.
//!   - the STAR SLING becomes a BRAKE-THROUGH (p05_star.rs: the ships brake C and push on through standstill into
//!     retrograde where it is; no dive past the middle).
#![allow(unused_imports, unused_variables, unused_mut, unreachable_code)]
use crate::rb::Rb;
use crate::value::V;
use crate::consts::*;

/// the no-go radius about the star (ringbox units): the hole's shadow edge 1.0 + 0.05 margin
pub const NOGO_R: f64 = 1.05;
/// DELIBERATE SINK (0 = off, the default): > 0 turns C onto an orbit whose low point is here (inside the ring, e.g. 2.1
/// or 1.8, outside the A/B lane at ~1.45), so C sinks through the grains and climbs back before the catch. Measured
/// 2026-11-23 (headless, 6 runs at 1.8 / 2.1): a retrograde pass through the ring makes C 4-11x heavier, the HOLD then
/// cannot lift it out of the ring's edge (C grew to 33-46x), the way back is refused (the ships cannot turn that mass
/// before it falls) and in 2 runs C was lost. Off: the ships turn C where it is (it barely sinks: the push takes
/// ~0.3 su) and the catch / hold / exits work as after a sling.
pub const HOLE_SINK_Q: f64 = 0.0;
/// the BRAKE-THROUGH keeps C's predicted lowest point this far outside NOGO_R (it pushes C outward rather than let it
/// fall closer)
pub const HOLE_BRAKE_GUARD: f64 = 0.2;

impl Rb {
    /// a planner's periapsis / radius floor: max(x, NOGO_R) in the hole world, x otherwise
    #[inline]
    pub fn nogo_floor(&self, x: f64) -> f64 {
        if self.HOLE_WORLD { x.max(NOGO_R) } else { x }
    }

    /// 2026-11-25 (phone-flight): every lift is an ARRIVAL from outside -- the hole world always, the plain world when the
    /// host sets ARRIVALS (rb.rs). Used by lift_star, REFILL (_farm_update), the farm launcher (_farm_step) and the catch.
    #[inline]
    pub fn arrivals_on(&self) -> bool {
        self.HOLE_WORLD || self.ARRIVALS
    }

    /// the team's DANGER rule threshold (a moon whose periapsis is below it is rescued first): DANGER_Q, or NOGO_R in the
    /// hole world (a moon heading into the shadow is in danger)
    #[inline]
    pub fn danger_q(&self) -> f64 {
        self.nogo_floor(DANGER_Q)
    }

    /// The ships' no-fly radius about the star applies NOGO_R (hole world) -- except while the team works AT the star:
    /// a star lift (w["farm"]) or a star herd (w["herd"]) stations the ships inside the zone by design (the moon supply
    /// until comets exist, SETTLED 8; left as it is).
    pub fn hole_ships_keep(&self, w: &V) -> bool {
        self.HOLE_WORLD && !w.g("farm").truthy() && !w.g("herd").truthy()
    }
}
