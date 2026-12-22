# ADR-0009: The twin in other simulators — doors, drawers, MJCF, OpenUSD, URDF

- Status: accepted
- Date: 2026-12-22

## Context

A phone scan should be a scene you can drop into MuJoCo or Isaac Sim, with
loose things loose, and with cupboard doors and drawers that open. The
masses and frictions must be usable without pretending they were measured.

## Decision

### Doors and drawers come from the scan's colour (`bonk-scene::articulate`)

LiDAR does not show them: fused depth of a run of cupboards is one smooth
sheet. The dark gaps between fronts are in the colour.

1. A **front** is a flat upright surface ending under a horizontal top.
2. Its rectified colour is cut in two along the dark straight line that
   spans it best, then each half again, until no line spans.
3. A low wide **panel** is a drawer. A tall one is a door, hinged away from
   its handle.

A front is an object with a `joint`. `bonk joints` and the page's object
list correct it, and what the user set survives finding them again.

### One plan, four worlds

`ScenePlan` decides what is loose, cloth, hinged or room. The live Rapier
world and all three exporters are built from it, so they cannot disagree.

- **Boxes, not meshes.** Bodies are merged voxels. MuJoCo would replace a
  mesh by its convex hull, which turns a room into a solid lump.
- **σ is exported** with each mass and friction, to randomise over.
- **Cloth** is a flexcomp in MJCF. In USD it is a rigid body marked
  `bonk:soft`, in URDF a rigid body.
- **A slab under the room** catches what falls through holes in the scan.
- **URDF has no way to stop a door colliding with its cupboard,** so there
  the room is cut away around each front.

`scripts/check-exports.py` loads the files in MuJoCo and in OpenUSD's own
physics parser and tries them: nothing may leave the room, loose things
must stay put, every front must open and close.

## Consequences

- What no scan sees is assumed, and named so in the code: a drawer's box,
  board thickness, handle stand-off, and the friction in runners and hinges.
- A big real scan makes a big file, and runs slower than real time in
  MuJoCo (GAPS.md).
