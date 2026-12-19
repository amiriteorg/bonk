# Bonk Scan (iOS)

A native LiDAR scanner for iPhone Pro and iPad Pro. You walk around a room, it
picks keyframes from ARKit, and the embedded Bonk playground fuses them in
WASM. When you tap **Finish**, the scan becomes a playable physics twin, right
on the phone. Apple Vision then names the objects in it, and you can play
with the twin in 3D or in AR, on top of the real room. Nothing leaves the
device.

- **AR session.** `ARWorldTrackingConfiguration` with `worldAlignment = .gravity`
  and `environmentTexturing = .automatic`. Gravity comes from ARKit's
  gravity-aligned world frame. Scene reconstruction (`.mesh`) is turned on
  where supported, for occlusion in AR. The session keeps running after
  Finish, so the twin stays in the same world frame.
  - **While scanning:** `frameSemantics = [.sceneDepth, .smoothedSceneDepth]`.
    Smoothed depth is used when it is available.
  - **After Finish (play):** the session is re-run with
    `frameSemantics = [.personSegmentationWithDepth]` and no reset options,
    so tracking, the world frame and the reconstruction mesh are kept.
    Scene depth has no consumer after Finish, so it is dropped. Scene depth
    and person segmentation are never requested together, so the app never
    depends on the device supporting the combination.
  - Real-world occlusion (`sceneUnderstanding.options.occlusion`) is on only
    after Finish. While scanning it would hide the coverage tiles, which sit
    2 mm above surfaces that the coarse reconstruction mesh only roughly
    matches.
- **Keyframes.** A frame becomes a keyframe when all of these hold:
  - tracking is `.normal`;
  - the camera has moved more than 3 cm or turned more than 3°;
  - at least 0.2 s has passed since the last keyframe;
  - fewer than 4 frames are waiting for the web side.
- **Web view.**
  - The playground (`web/`) is bundled and served via the custom scheme
    `bonk://app/` (a `WKURLSchemeHandler`). It is not loaded from `file://`,
    because ES modules and WASM don't work there.
  - The web view stays at one place in the view hierarchy and is never
    hidden, so it keeps fusing frames while you scan and keeps running
    physics in AR. Only its frame and z-order change.
  - **While scanning** it is a live 3D preview: a rounded picture-in-picture
    card (4:3, 40% of the screen width, bottom right, above the buttons) over
    the camera. Tapping the card toggles a larger card (70% width). The card
    is a preview only: it does not take touches.
  - On Finish, the AR view is removed and the web view is shown full screen
    (the "3D" view). In AR play it sits under the camera view.
- **Scan feedback (while scanning).**
  - **Coverage overlay.** The web side posts the fused surface as tiles
    (≤ 1 Hz). Swift draws each tile as a small translucent square on the real
    surface (side `tile`, facing the normal, 2 mm above it, unlit, opacity
    0.45), coloured by quality: red (q < 0.34), amber (q < 0.67), green.
    All tiles of one colour are one `LowLevelMesh`, so the overlay is three
    entities however many tiles there are. The quads are built on a
    background task; the main actor only copies them into the mesh buffers.
    At most one build runs at a time and the latest message wins. The
    **Coverage** toggle shows or hides it. It is hidden after Finish.
  - **Quality HUD** (top, safe-area aware, material background): a ring for
    `quality` with `goodPct` in the middle, the current `hint` (animated when
    it changes), "Detail ≈ N mm · N.N m² · 182k surfels · N frames", and the
    ARKit tracking state as a secondary line. Before the first coverage
    message it shows keyframe / fused / surfel counts instead. When tracking
    is limited, the tracking text is the hint.
- **Object identification (after Finish).**
  - For every keyframe it sends, the app keeps a ~640×480 JPEG (quality 0.7)
    in memory: the capturedImage in its native landscape-right orientation.
    It keeps at most 300 and drops the oldest first. They are freed on
    Cancel / New scan.
  - When the web side asks with `classify`, Swift crops each object's box
    from its keyframe and runs `VNClassifyImageRequest` (orientation `.up`)
    on a background queue.
  - It sends the top 5 labels per object (confidence ≥ 0.05) back in one
    `labels([...])` call, and the HUD shows "Identified N objects".
- **Play in AR (after Finish).**
  - The **3D / AR** switch shows the camera instead of the web view. Swift
    calls `arStart()` / `arStop()` when you switch.
  - While in AR, the web side posts the physics bodies every animation frame.
    Swift draws them as RealityKit spheres, boxes and cylinders, under one
    world-origin anchor, with grounding shadows.
    - Materials are `PhysicallyBasedMaterial`, lit by ARKit's environment
      probes: base colour = the body's colour, roughness 0.55, metallic 0.
      Bright neutral greys (all channels > 0.6, spread < 0.08) are drawn as
      steel: metallic 0.8, roughness 0.25.
    - Where scene reconstruction is supported, the real room hides bodies
      that are behind real surfaces. Where person segmentation is supported,
      people and hands hide bodies behind them too.
  - **Tap** throws a ball along the camera ray through the tapped point, with
    a light haptic tap.
  - **Drop robot** places a rover where the ray through the screen centre
    hits the scene.
  - **Drive** (joystick, bottom left, always shown in AR) steers the rover:
    see `arDrive` below.
- **Devices without LiDAR** (and the Simulator) show "Bonk Scan needs a LiDAR
  iPhone or iPad Pro" with an **Open playground** button, which loads the
  default desk scene.

## Build

```sh
./scripts/build-web.sh          # from the repo root: web/pkg (WASM) + web/scenes/desk.bonk
cd apps/ios && xcodegen         # generates BonkScan.xcodeproj (gitignored)
open BonkScan.xcodeproj         # run the BonkScan scheme on a LiDAR iPhone/iPad
```

- **Pre-build check.** A "Check web build" script phase fails the build with
  a clear message if `web/pkg/bonk_web_bg.wasm`, `web/pkg/bonk_web.js` or
  `web/scenes/desk.bonk` is missing.
- **How `web/` gets into the app.** `web/` is a folder reference, so the app
  bundle contains `web/` exactly as it is on disk. Rerun
  `./scripts/build-web.sh` after changing Rust code.
- **Command-line builds:**

  ```sh
  xcodebuild -project apps/ios/BonkScan.xcodeproj -scheme BonkScan -destination 'generic/platform=iOS Simulator' build
  xcodebuild -project apps/ios/BonkScan.xcodeproj -scheme BonkScan -destination 'generic/platform=iOS' build
  ```

- **Project settings:**
  - Swift 6 language mode, iOS 18.0+, iPhone and iPad.
  - Bundle id `science.bonk.scan`.
  - Automatic signing, team `XKA8CGC2AB`.
- **Debug launch argument.** In Debug builds, `-openPlayground` opens the
  playground on the "needs LiDAR" screen without a tap:

  ```sh
  xcrun simctl launch <udid> science.bonk.scan -openPlayground
  ```

- **Web Inspector.** Debug builds set `isInspectable`, so Safari's Develop
  menu can inspect the web view.

## Files

| File | What |
|---|---|
| `project.yml` | XcodeGen spec (Info.plist is generated from it) |
| `BonkScan/BonkScanApp.swift` | App entry, LiDAR check, "needs LiDAR" screen |
| `BonkScan/ScanScreen.swift` | `ScanModel` (session + bridge wiring), AR view, PiP / full-screen web view, quality HUD, play HUD (3D / AR, Drive joystick, Drop robot, New scan) |
| `BonkScan/CoverageOverlay.swift` | Coverage tiles → three merged `LowLevelMesh`es (red / amber / green), built off the main thread |
| `BonkScan/FrameCapture.swift` | `ARSessionDelegate`: keyframe selection, frame packing (vImage), `FrameStore` |
| `BonkScan/Classifier.swift` | Keyframe JPEG store, crop + `VNClassifyImageRequest` |
| `BonkScan/ARPlayback.swift` | Pool of RealityKit `ModelEntity`s with PBR materials, updated from `{type:"ar"}` |
| `BonkScan/WebBridge.swift` | `WKWebView`, `bonk://` scheme handler, JS ↔ Swift messages, share sheet |

## Every scan is recorded

Each scan is saved to `Documents/Captures/` (Files › On My iPhone › Bonk Scan › Captures):

- `scan-<time>.bonkcap`: every keyframe, raw. That is depth (u16 mm), confidence, 2× colour, pose and intrinsics, plus per-frame tracking, depth kind, light estimate and exposure. `CaptureRecorder` writes it natively on the capture queue. It records frames even when the web fusion is busy and has no room for them, and it survives a web-view crash.
- `scan-<time>.semantic`: ARKit's classified mesh at Finish (wall, floor, ceiling, table, seat, window, door, none), as points. Segmentation treats wall, ceiling, window and door as structure, so things leaning on them separate from them. The live twin uses it on Finish, and `bonk fuse` picks it up when it sits next to the capture. The scene is reconstructed with `.meshWithClassification` where the device supports it.
- `scan-<time>.bonk`: the twin as fused live on the phone. The page saves it on Finish through `__save?dir=captures&share=0`.

The newest 8 scans are kept. To pull and measure them on a Mac, run `./scripts/pull-scans.sh`; it copies to `~/bonk-scans` over USB or Wi-Fi, re-fuses each capture with `bonk fuse`, and runs `scripts/analyze-scan.py`. These are scans of someone's home: never commit them.

## Native ↔ web contract

### Each keyframe

Each keyframe is taken from one `ARFrame`. Depth and confidence are at depth
resolution `w×h` (typically 256×192); colour is at twice that, `cw×ch`
(typically 512×384), with the same 4:3 aspect and the same field of view as
capturedImage (and the depth map):

- **Bytes.** Served at `bonk://app/__frame/<id>` (`application/octet-stream`).
  In this order:
  - **depth:** `sceneDepth.depthMap` (or `smoothedSceneDepth` when present),
    Float32 little-endian, row-major, metres, `w*h*4` bytes;
  - **confidence:** `confidenceMap`, UInt8 0–2, row-major, `w*h` bytes. This
    block is present only when `hasConfidence` is true, which matches how
    `web/scan.js` reads it. ARKit always supplies a confidence map with LiDAR
    depth, so in practice it is always there.
  - **rgb:** `capturedImage` (YCbCr 4:2:0 bi-planar, e.g. 1920×1440)
    converted to RGB8 at colour resolution, row-major, `cw*ch*3` bytes.
    - The Y and CbCr planes are scaled separately with vImage (Lanczos), then
      converted using BT.601 at the buffer's full or video range.
    - `cw = 2w`, `ch = 2h`, capped at the camera image size (the factor drops
      to the largest integer that fits).
    - Colour intrinsics are the depth intrinsics × `cw/w` (the same scaling
      the depth intrinsics get from `camera.intrinsics`, see below).
- **Meta.** Swift calls
  `window.bonkNative && window.bonkNative.frame(<id>, <meta>)` with this meta:

  ```json
  {"width":256,"height":192,"colorWidth":512,"colorHeight":384,"intrinsics":[fx,fy,cx,cy],"pose":[16 floats],"timestamp":t,"hasConfidence":true}
  ```

  - **width, height:** depth (and confidence) resolution.
  - **colorWidth, colorHeight:** RGB resolution. Older pages that ignore these
    and read `width*height*3` RGB bytes get the wrong colours.

  - **intrinsics:** `camera.intrinsics` scaled from `camera.imageResolution`
    to depth resolution:
    - `fx' = fx·w/W`
    - `fy' = fy·h/H`
    - `cx' = cx·w/W`
    - `cy' = cy·h/H`
  - **pose:** `camera.transform` (camera-to-world), column-major
    (`columns.0.x, .y, .z, .w, columns.1.x, …`). It is not rotated for
    interface orientation. It uses ARKit's native landscape-right camera
    convention: +X right, +Y up, −Z forward, image rows downward.
- **Queue.** Swift keeps the bytes until JS posts `{type:"frameDone", id}`.
  While 4 frames are pending, new keyframes are dropped.

### Messages from JS to Swift

JS sends messages with `window.webkit.messageHandlers.bonk.postMessage(obj)`:

| Message | What Swift does |
|---|---|
| `{type:"ready"}` | Starts delivering frames. Nothing is sent before this message. |
| `{type:"stats", surfels, frames}` | Shows the counts in the HUD. |
| `{type:"frameDone", id}` | Drops the frame's bytes. |
| `{type:"error", message}` | Shows the message in the HUD. |
| `{type:"finished"}` | Nothing yet. |
| `{type:"classify", items:[{objectId, frameId, bbox:[x0,y0,x1,y1]}]}` | Runs Vision (see below). `bbox` is normalised 0–1 in the keyframe's capturedImage (landscape-right, rows downward). Items whose image is gone are skipped. |
| `{type:"ar", t, instances}` | Updates the AR bodies, only while the AR view is showing (see below). |
| `{type:"coverage", tile, tiles, stats}` | Updates the coverage overlay and the quality HUD. Ignored after Finish (see below). |

#### Coverage

Posted by the web side while scanning, at most 1 Hz:

```js
{type: "coverage", tile: 0.03, tiles: [x,y,z, nx,ny,nz, q, ...],
 stats: {surfels, areaM2, goodPct, detailMm, frames, quality, hint}}
```

- **tile:** side of one square in metres (default 0.03 if missing).
- **tiles:** a plain JS array, 7 numbers per tile: centre and normal in
  ARKit's world frame, and quality `q` in 0–1. Each message replaces the whole
  overlay. Up to ~40k tiles is the design target. Non-finite centres are
  skipped; a zero or non-finite normal becomes +Y. `tiles` may be omitted to
  update only the stats.
- **stats** (any key may be missing; missing numbers count as 0):
  - `surfels`, `frames`: counts;
  - `areaM2`: scanned surface area in m²;
  - `goodPct`: share of surface at good quality, **0–100**;
  - `detailMm`: typical surface detail in millimetres (rounded in the HUD,
    hidden if 0);
  - `quality`: overall 0–1 (drives the ring; clamped);
  - `hint`: short advice shown prominently, e.g. "Move closer for more
    detail", "Slow down", "Sweep over the red areas". Empty = Swift's own
    default hint.

### Calls and requests from the web side

- **Finish.** When you tap Finish, Swift calls `window.bonkNative.finish()`.
- **Labels.** Swift calls `window.bonkNative.labels([{objectId, identifier, confidence, model:"apple-vision"}, …])`,
  with up to 5 entries per object.
- **Layout.** Swift calls `window.bonkNative.setLayout("pip")` after
  `ready` while scanning (the web view is then a small preview card, 4:3,
  about 170–310 pt wide), and `setLayout("full")` on Finish, when it fills
  the screen. The larger/smaller PiP toggle does not call it again; the web
  view's size simply changes.
- **AR.** Swift calls these functions on `window.bonkNative`:
  - `arStart()` when the AR view opens, and `arStop()` when it closes.
  - `arThrow([ox,oy,oz],[dx,dy,dz])` on a tap. The ray comes from
    `ARView.ray(through:)`, in world space.
  - `arRobot("rover",[ox,oy,oz],[dx,dy,dz])` from the Drop robot button.
    If the function is missing, Swift only logs it.
  - `arDrive(forward, turn)` from the Drive joystick: both in −1…1 (up =
    forward, right = turn right), sent at 20 Hz while the stick is held, then
    `arDrive(0, 0)` once on release (and when leaving AR or starting a new
    scan while driving).

  Every call checks first that the function exists.
- **AR instances.** `instances` is a flat array with 16 numbers per body:

  ```
  [px,py,pz,kind, hx,hy,hz,shadowY, qx,qy,qz,qw, r,g,b,a]
  ```

  - Positions are in metres, in ARKit's world frame.
  - `kind`:
    - `0` is a sphere, with radius `hx`.
    - `1` is a box, with half extents `hx`, `hy`, `hz`.
    - `3` is a cylinder along local Y, with radius `hx` and half-height `hy`.
    - Any other value is drawn as a sphere.
  - Meshes and materials are cached by size and colour, so a mesh is rebuilt
    only when an entity's kind, size or colour changes. Pooled entities beyond
    the current count are disabled.
  - Messages are applied at most 60 Hz (`ScanModel.maxARHz`), and the latest
    one wins.
- **Save.** `fetch('bonk://app/__save?name=<file>', {method:'POST', body})`:
  1. Swift writes the body to the app's Documents directory. The file name is
     sanitised, and the default is `scan.bonk`.
  2. It responds `200 {"ok":true}`.
  3. It presents a share sheet for the file.
  - Documents is also visible in the Files app, under On My iPhone → Bonk Scan.
- **MIME types** for bundled files:

  | Extension | MIME type |
  |---|---|
  | `.html` | `text/html` |
  | `.js` | `text/javascript` |
  | `.wasm` | `application/wasm` |
  | `.json` | `application/json` |
  | `.svg` | `image/svg+xml` |
  | `.jpg` | `image/jpeg` |
  | `.bonk` and anything else | `application/octet-stream` |

### Buttons

- **Cancel** (while scanning) starts over. It discards pending frames, reloads
  the page and resets tracking.
- **Coverage** (while scanning) shows or hides the coverage overlay. It is on
  by default.
- **The PiP card** (while scanning) toggles between 40% and 70% width.
- **New scan** (the ↺ button after Finish) does the same. It also leaves AR
  and frees the keyframe JPEGs.
- **3D / AR** (after Finish) switches between the full-screen playground and
  the camera view.
- **Drop robot** (in AR) places a rover at the centre of the screen.
- **Drive** (in AR) is a joystick for the rover.

## What has been verified, and what has not

Verified, in the iOS 27.2 Simulator on iPhone 18 Pro Max:

- The app builds in Swift 6 mode with no warnings.
- It shows the "needs LiDAR" screen.
- **Open playground** loads the playground over `bonk://`:
  - ES modules and `application/wasm` streaming compile work. The sort worker is created but has not been exercised, because rendering needs WebGPU.
  - `bonk_web` initialises.
  - `desk.bonk` is served.
  - An unknown `__frame` id returns 404.
  - A 3 MB `__save` POST is written intact and opens the share sheet.
- The Simulator has `navigator.gpu` but no adapter, so the playground shows
  "No WebGPU adapter found." and draws nothing there.
- A temporary probe build, since removed, checked three things:
  - **AR message rate.** A web page posted `{type:"ar"}` with 500 bodies
    (8,000 numbers) from `requestAnimationFrame`, while an opaque `ARView`
    covered the web view. Swift received 60 messages/s, so rAF is not
    throttled when the web view is covered. Decoding the message and running
    `ARPlayback.apply` took about 1.3 ms per message on the Simulator.
  - **Vision.** The crop → Vision → labels path ran on a bundled JPEG.
    - It produced 5 labels per object and skipped an item whose frame image
      was missing.
    - The labels JSON had the `objectId` / `identifier` / `confidence` /
      `model` keys.
    - The Simulator has no Neural Engine context ("Failed to create espresso
      context"), so `Classifier` forces Vision onto the CPU in Simulator
      builds only.
  - **RealityKit drawing could not be checked.** The Simulator's
    `CAMetalLayer` fails to allocate drawables on this host, so RealityKit
    drew nothing: not the pooled bodies, and not even a reference box. The
    shapes, transforms and colours of AR bodies are unverified.

Verified for the scan-feedback update (Simulator and device builds, no new
warnings):

- `CoverageOverlay.build` was run on 40,000 tiles in a macOS test harness:
  about 27 ms (off the main thread on device). Each quad faces its normal
  (counter-clockwise from the normal side), sits 2 mm above the point and
  has side `tile`.

**Not verified: anything that needs real hardware.** ARKit with scene depth
only runs on a LiDAR device, so none of the following has run yet:

- the AR session;
- keyframe selection;
- depth, confidence and RGB packing (including the vImage YCbCr → RGB colours
  and the frame orientation);
- intrinsics scaling;
- the pose layout as consumed by the fusion;
- frame rate under load;
- memory with WebGPU + WASM + ARKit running together;
- the Finish → physics-twin flow on device;
- keyframe JPEG capture and Vision on real keyframes:
  - whether the boxes line up with the objects;
  - how good the labels are;
  - the time taken on the Neural Engine;
- Play in AR:
  - whether bodies are registered to the real room;
  - quaternion and cylinder orientation;
  - occlusion from the scene-reconstruction mesh;
  - grounding shadows;
  - the tap → `arThrow` ray;
  - Drop robot;
  - frame rate with 500 bodies while ARKit, WebGPU and RealityKit all
    render;
  - PBR materials and environment lighting; people occlusion; the switch to
    person segmentation at Finish (whether it causes a visible hitch);
  - the Drive joystick (needs `arDrive` on the web side).
- The scan-feedback update:
  - 512×384 colour packing (alignment with depth, cost per keyframe);
  - the coverage overlay: tiles on the real surfaces, colours, frame rate
    with ~40k tiles, the main-thread cost of copying into the meshes;
  - the quality HUD with real `stats` and hints;
  - the PiP card: WebGPU rendering and resizing while small, and the
    `setLayout` calls.

  `web/scan.js` defines `arStart`, `arStop`, `arThrow` and `arRobot`. When
  the scan-feedback update was written, it did not yet define `setLayout` or
  `arDrive`, post `coverage`, or read `colorWidth`/`colorHeight`; that half is
  being built separately. Swift's calls are no-ops until it exists.

Check these first on an iPhone Pro:

- the HUD counts go up;
- fused surfels line up with the room;
- colours are not swapped or tinted;
- the twin's gravity points down;
- in AR, a dropped ball rests on the real desk, not above or inside it.

## Install over the air (Wi-Fi, no cable)

```sh
./scripts/ota.sh          # archive → ad-hoc IPA → https://bonk.science/install
```

Then open **https://bonk.science/install** in Safari on the iPhone and tap
**Install**.

- **What it is:** an ad-hoc build. It installs only on devices registered to
  team XKA8CGC2AB; every team development profile currently lists 3.
- **Hosting:** the IPA and the `manifest.plist` (with the `itms-services`
  link) go to `web/install/`, which is gitignored. A post-build step keeps
  them out of the app bundle itself.
- **Versioning:** the build number is the git commit count, so each run
  installs as an update.
- **First run on a new Mac:** `codesign` needs keychain access to the
  Apple Development and Apple Distribution keys. Click **Always Allow** in
  the macOS dialogs, or authorize once:
  `security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k <login password> ~/Library/Keychains/login.keychain-db`.
  Without that, the archive waits on the dialog indefinitely.
- **New device:** register its UDID in the developer account
  (Certificates, IDs & Profiles → Devices), then re-run `ota.sh`; automatic
  signing regenerates the ad-hoc profile.
