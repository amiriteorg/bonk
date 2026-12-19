# Phase 1 retro: the magic moment

## Done-when, checked

| Criterion | Result |
|---|---|
| A sphere falls, rolls off the real desk and lands on the real floor | `ball_lands_on_desk` and `ball_rolls_off_desk_onto_floor` |
| No tunnelling at 30 m/s; ShramkoGSFPV's 50k-pass test ported as a bench | `bonk bench tunnel`: 0 of 50,000 (CI gate); `tunnel-rigid`: 0 of 2,010 |
| Click to spawn, drag to throw | Ball and crate tools: a click drops, a drag throws up to 30 m/s |
| 50 dominoes across a real keyboard | "Keyboard dominoes" button. `fifty_dominoes_fall_across_the_keyboard` checks that they stand within 1.2 cm of the key tops and that all 50 fall |
| 500 active rigid bodies at 60 fps, recorded in BENCH.md | 60.0 fps, 3.5 ms physics (M5 Pro, Chrome). A mid-range GPU is still open |
| Dominoes demo on a Scaniverse scan of the developer's own desk, as a README GIF | **Open.** The README GIF is the synthetic fixture and is labelled as such (GAPS) |

## What surprised us

1. **Rapier's native `Voxels` collider panics with two balls** (0.35.3 and
   0.36.1). A compound of greedy-merged boxes is exact, stable, and turns
   31k voxels into 159 boxes on the desk. The repro is in `docs/repro/`.
2. **CCD wasn't the problem; pile-ups were.** Isolated 30 m/s throws never
   tunnelled, even with our guard off. 300 balls into a 12 cm strip pushed
   ~12% through, because the bodies shove each other through over several
   steps. The swept guard covers single-step jumps; pile-ups remain a gap.
3. **Voxel grid phase matters as much as voxel size.**
   - A surface lying exactly on a voxel boundary doubles in thickness.
   - Just 0.2 mm of SPZ quantisation flipped the fixture's wall onto a
     boundary: +29% voxels, and a scene that baked differently depending on
     the encoder.
   - We now align each axis's grid phase so that horizontal tops sit just
     under a boundary (so things rest within ~4 mm of the real surface) and
     walls sit mid-voxel.
   - A regression test pins this.
4. **A desk-scale domino chain is tiny.** Fifty dominoes across a 44 cm
   keyboard are 1.5 cm tall and 2.3 mm thick. They are stable at 120 Hz
   with Rapier's `length_unit = 0.1`. The whole chain falls in about a
   second, so the README GIF is in 4× slow motion.
5. **Occlusion needs two depths.** Using the collision proxy as scene depth
   correctly hides virtual objects behind real ones. Testing splats against
   the same proxy, though, cut dark halos around the mug, so splats now
   test only against virtual meshes.
