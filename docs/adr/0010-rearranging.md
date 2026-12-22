# ADR-0010: Rearranging a scanned room, and lighting it

- Status: accepted
- Date: 2026-12-22

## Context

Drag the sofa, take the bookshelf away, try the room by lamplight: on a
real scan, in the browser, without a model or a server.

## Decision

### Furniture is cut out of the floor plan (`bonk-scene::arrange`)

Furniture in a real room touches, so 3D connectivity gives one lump. Height
tells it apart: the floor plan is split where the top surface steps by more
than 5 cm.

- Small patches join the neighbour they share most border with.
- So does a part that shares 60 % of its outline (walls aside) with one
  neighbour: the back of a sofa. A bedside table shares about a third.
- Everything standing on a part goes with it.
- What still comes out in pieces is selected by tapping each piece.

A piece is splats plus voxels, not a mesh. It keeps the scan's look, and
physics runs in the new room at once.

### What was behind is made up

The floor and wall behind furniture were never scanned. The colour around
the hole is carried inwards, with the texture of a nearby patch over it.
Edges (a window frame) are not copied. The wall ends where it is seen to end,
under a sloping roof too, and a window behind the furniture stays open.

### Seeing inside

A scanned room has a ceiling and four walls. Fused surfels point at the side
they were seen from, so what is seen from behind is left out, as in a doll's
house, and taps go through it. The normals are smoothed first
(`bonk-scene::facing`): in a short scan one surfel in ten points backwards.
Whether a cloud has such normals is decided by whether neighbours agree
(99 % on real scans), not by whether most point up: floor and ceiling cancel
out.

Training a look turns splats any way that fits the photos, and with that the
room stayed shut. So when a look is added, each splat gets the side of the
nearest surfel: its axes swap places until the third points there, which does
not change how it looks, nor the file format.

A scan opens this way, as from outside it is the back of a wall.

### Lamps

Each splat gets a byte of light per lamp, with shadows cast by the voxels.
The mood turns down the scan's own light and adds the lamps on top.

## Consequences

- The light of the scan stays in the colours: a sunlit patch of floor stays
  bright by lamplight, and moved furniture keeps the shading it had.
- Moved furniture is hollow where the scan did not see it.
- A wardrobe that reaches 2 m counts as wall and stays.
