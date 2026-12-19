# Bonk Scan (iOS)

A native LiDAR scanner for iPhone Pro and iPad Pro. You walk around a room, it
picks keyframes from ARKit, and the embedded Bonk playground fuses them in
WASM. When you tap **Finish**, the scan becomes a playable physics twin, right
on the phone. Apple Vision then names the objects in it, and you can play
with the twin in 3D or in AR, on top of the real room. Nothing leaves the
device.

- **AR session.** `ARWorldTrackingConfiguration` with `worldAlignment = .gravity`
  and `frameSemantics = [.sceneDepth, .smoothedSceneDepth]`. Smoothed depth is
  used when it is available. Gravity comes from ARKit's gravity-aligned world
  frame. Scene reconstruction (`.mesh`) is turned on where supported, for
  occlusion in AR. The session keeps running after Finish, so the twin stays
  in the same world frame.
- **Keyframes.** A frame becomes a keyframe when all of these hold:
  - tracking is `.normal`;
  - the camera has moved more than 3 cm or turned more than 3°;
  - at least 0.2 s has passed since the last keyframe;
  - fewer than 4 frames are waiting for the web side.
- **Web view.**
  - The playground (`web/`) is bundled and served via the custom scheme
    `bonk://app/` (a `WKURLSchemeHandler`). It is not loaded from `file://`,
    because ES modules and WASM don't work there.
  - The web view runs under the AR view the whole time. It stays in the view
    hierarchy and is never hidden, so it keeps fusing frames while you scan
    and keeps running physics in AR.
  - On Finish, the AR view is removed and the web view is shown full screen
    (the "3D" view).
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
    world-origin anchor, with grounding shadows. Where scene reconstruction
    is supported, the real room hides bodies that are behind real surfaces.
  - **Tap** throws a ball along the camera ray through the tapped point.
  - **Drop robot** places a rover where the ray through the screen centre
    hits the scene.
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
| `BonkScan/ScanScreen.swift` | `ScanModel` (session + bridge wiring), AR view, scan HUD and play HUD (3D / AR, Drop robot, New scan) |
| `BonkScan/FrameCapture.swift` | `ARSessionDelegate`: keyframe selection, frame packing (vImage), `FrameStore` |
| `BonkScan/Classifier.swift` | Keyframe JPEG store, crop + `VNClassifyImageRequest` |
| `BonkScan/ARPlayback.swift` | Pool of RealityKit `ModelEntity`s, updated from `{type:"ar"}` |
| `BonkScan/WebBridge.swift` | `WKWebView`, `bonk://` scheme handler, JS ↔ Swift messages, share sheet |

## Native ↔ web contract

### Each keyframe

Each keyframe is taken from one `ARFrame`, at depth resolution (typically
256×192):

- **Bytes.** Served at `bonk://app/__frame/<id>` (`application/octet-stream`).
  In this order:
  - **depth:** `sceneDepth.depthMap` (or `smoothedSceneDepth` when present),
    Float32 little-endian, row-major, metres, `w*h*4` bytes;
  - **confidence:** `confidenceMap`, UInt8 0–2, row-major, `w*h` bytes. This
    block is present only when `hasConfidence` is true, which matches how
    `web/scan.js` reads it. ARKit always supplies a confidence map with LiDAR
    depth, so in practice it is always there.
  - **rgb:** `capturedImage` (YCbCr 4:2:0 bi-planar, e.g. 1920×1440)
    converted to RGB8 at depth resolution, row-major, `w*h*3` bytes.
    - The Y and CbCr planes are scaled separately with vImage (Lanczos), then
      converted using BT.601 at the buffer's full or video range.
- **Meta.** Swift calls
  `window.bonkNative && window.bonkNative.frame(<id>, <meta>)` with this meta:

  ```json
  {"width":256,"height":192,"intrinsics":[fx,fy,cx,cy],"pose":[16 floats],"timestamp":t,"hasConfidence":true}
  ```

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

### Calls and requests from the web side

- **Finish.** When you tap Finish, Swift calls `window.bonkNative.finish()`.
- **Labels.** Swift calls `window.bonkNative.labels([{objectId, identifier, confidence, model:"apple-vision"}, …])`,
  with up to 5 entries per object.
- **AR.** Swift calls these functions on `window.bonkNative`:
  - `arStart()` when the AR view opens, and `arStop()` when it closes.
  - `arThrow([ox,oy,oz],[dx,dy,dz])` on a tap. The ray comes from
    `ARView.ray(through:)`, in world space.
  - `arRobot("rover",[ox,oy,oz],[dx,dy,dz])` from the Drop robot button.
    If the function is missing, Swift only logs it.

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
- **New scan** (the ↺ button after Finish) does the same. It also leaves AR
  and frees the keyframe JPEGs.
- **3D / AR** (after Finish) switches between the full-screen playground and
  the camera view.
- **Drop robot** (in AR) places a rover at the centre of the screen.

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
    render.

  At the time of writing, `web/scan.js` did not yet define `arStart`,
  `arStop`, `arThrow` or `arRobot`. Swift's calls are no-ops until it does.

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
