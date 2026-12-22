# Fixtures

Small, synthetic, committed on purpose. **No real scans ever go in this repo**
(standing rule): real captures stay on the device that made them.

| File | What | Made by |
|---|---|---|
| `desk.spz` | 77,005-splat synthetic desk corner in a tilted Z-up "capture" frame, **SPZ v4** (zstd) | `bonk fixture -o desk.ply`, then PlayCanvas `splat-transform` v3.13.1 (official Niantic encoder): `splat-transform desk.ply desk.spz` |
| `desk.voxel.json` + `.bin` | PlayCanvas sparse voxel octree at 2 cm (engine frame) | `splat-transform desk.ply --voxel-size 0.02 desk.voxel.json` |
| `desk.gravity.json` | Gravity vector in the capture frame (`source: synthetic`) | `bonk fixture` |
| `desk.objects.json` | Object table (world frame): desk, keyboard, mug, books, monitor | `bonk fixture` |
| `room.bonk` | A synthetic phone scan of a messy room, its objects told apart, for the Lab's tests | `bonk scan-fixture --clutter -o room.bonkcap`, then `bonk fuse room.bonkcap --cell 0.012 -o fixtures/room.bonk` |
| `desk.bonk` | The same desk as a bundle, for the [Lab](../docs/LAB.md)'s tests | `bonk import fixtures/desk.spz --gravity fixtures/desk.gravity.json -o fixtures/desk.bonk` |

`crates/bonk-scene/tests/interop.rs` checks that the upstream SPZ decodes to
our generator's splats within quantisation, and that the upstream voxels
register with them (and that 2–3 voxel drift is caught).

To regenerate (needs Node ≥ 20 and a WebGPU-capable machine for the voxels):

```sh
cargo run --release -p bonk-cli -- fixture -o /tmp/desk.ply
npx -y @playcanvas/splat-transform@3.13.1 -w /tmp/desk.ply fixtures/desk.spz
npx -y @playcanvas/splat-transform@3.13.1 -w /tmp/desk.ply --voxel-size 0.02 fixtures/desk.voxel.json
cp /tmp/desk.gravity.json /tmp/desk.objects.json fixtures/
```
