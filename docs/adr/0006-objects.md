# ADR-0006: Scanned objects — segmentation, identification, rigid and cloth bodies

- Status: accepted
- Date: 2026-12-19

## Context

A sock lying on the floor must not become part of the floor. It should be
its own body, shaped like the real sock and behaving like fabric. The same
goes for a mug on the desk. We need this on any scan, on a phone, with no
model downloads.

## Decision

### Segmentation is geometric and runs everywhere (`bonk-scene::segment`)

1. **Support planes:**
   - A plane is a horizontal layer of the voxel field whose connected
     top-surface region is at least **0.12 m²**. That is a floor, desk,
     shelf or side table, but not a keyboard or a book (about 0.06 m²).
   - Each plane is flood-filled across its whole layer, so the floor
     *under* a sock stays floor.
2. **Candidates:** 26-connected components of the remaining voxels.
3. **An object** is a candidate that:
   - fits in 0.8 m;
   - rests on a plane;
   - **supports nothing.** A plane voxel above the candidate (within
     3 voxels, or 16 cm for posts taller than 25 cm) means a leg or a
     wall. Real scans rarely close the joint between a leg and the table
     top.
4. **Splats** belong to the object whose voxels contain them, plus
   non-flat splats in the plane layer under its footprint. This keeps a
   moved sock from leaving its lower half behind.
5. **A geometric guess** seeds the material:
   - `fabric`: thin (under 4.5 cm), wider than 10 cm, with a lumpy top
     (column-height spread over 3 mm), which separates socks from
     keyboards and books;
   - `ball`: roughly isotropic;
   - `object`: everything else.

### Identification replaces the guess, the user overrides everything

- Every object records `label_source`, in increasing priority:
  `given` < `geometry` < `model{model, confidence}` < `user`.
- On the phone, Apple Vision classifies the best keyframe crop of each
  segment. Rust chooses that crop (`classification_requests`: the largest
  and most centred projection), so the logic is testable.
- `category_for_label` maps classifier words to physical categories
  (sock, towel, shirt → fabric; shoe; ball; mug; …).
- The playground's object list lets the user relabel anything, and the
  physics follows the label.

### Physics (`bonk-physics::objects`)

- Movable objects leave the static voxel field; floor voxels under them
  stay.
- **Rigid** objects: one dynamic body whose collider is the convex hull of
  the object's own surfels (1 cm downsample). Mass is the estimate (or the
  user's override). The body starts asleep and is lifted just clear of its
  support, so nothing twitches on load.
- **Fabric becomes cloth:**
  - particles every 2.5 cm sampled from the scanned surface;
  - springs to neighbours (stretch and shear) plus weaker 2-ring springs
    (bending);
  - cloth doesn't collide with cloth.
- **Rendering:** splats ride on *bones*. A rigid object is one bone; each
  cloth particle is a bone, and its splats skin to the nearest particle.
  The GPU and the depth-sort worker apply the same transform.

## Consequences

- Tests show segmentation separates the right things:
  - on the ideal fixture: both socks, the shoe, the ball, keyboard, mug,
    books and monitor, each one segment (IoU > 0.6);
  - on a synthetic *phone scan* of the same room: 9 objects, both socks
    as fabric, the ball as a ball, and no desk legs;
  - the floor under each sock stays solid.
- **Geometry can't tell a sock from a flat cloth bag**, which is why
  Vision and user labels exist. The label vocabulary of Apple's classifier
  hasn't been checked against a real phone.
- **Limits:**
  - objects thinner than one voxel (paper, cables) stay part of their
    support;
  - two touching objects become one segment;
  - the surface under a moved object was never scanned, so it shows as a
    hole (GAPS.md). Rearranging fills it in (ADR-0010).
