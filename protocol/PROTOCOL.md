# Bonk Teleop protocol, version 1

What the phone and the computer say to each other. `vectors.json` pins the byte
layouts; the Python, Swift and Kotlin tests all check against it. Regenerate it
with `make_vectors.py` only when the version changes.

## Pairing

The computer shows a QR code:

    bonkteleop://pair?v=1&h=192.168.1.20:8765&k=<16-byte key, base64url, no padding>

The key is made on first run and kept in `~/.bonk/teleop-key` (mode 0600), so a
phone scans once. `bonk-teleop sim --new-key` unpairs every phone.

## Connecting

The phone makes a WebRTC offer, waits for all its ICE candidates (no trickle) and
sends one plain-HTTP request:

    POST http://<h>/offer
    {"v": 1, "nonce": "<32 hex>", "sdp": "...", "mac": "<hex>"}

    200 {"sdp": "...", "config": "{\"camera\": false, \"name\": \"studio\"}", "mac": "<hex>"}
    400/403 {"error": "text to show the person"}

`mac` is HMAC-SHA256 with the pairing key over these lines joined by `\n`:

- offer: `bonk-teleop/1 offer`, nonce, sdp
- answer: `bonk-teleop/1 answer`, nonce, sdp, config (the exact string)

The SDP holds the DTLS fingerprint, so signing it authenticates the encrypted
connection that follows. The nonce may be used once. A new offer replaces the
current phone.

Neither side uses a STUN or TURN server. Phone and computer must reach each other
directly, on one network or over a VPN.

The offer contains:

- data channel `pose`: unordered, no retransmits, phone → computer
- data channel `ctrl`: reliable, both ways
- one `sendrecv` video line: robot view to the phone, phone camera to the computer

## `pose`: 60 bytes, little-endian, once per tracked frame (60 Hz)

| offset | type | field |
|---|---|---|
| 0 | u8 | version = 1 |
| 1 | u8 | flags: 1 = holding (clutch), 2 = tracking is good |
| 2 | u16 | 0 |
| 4 | u32 | sequence; older packets are dropped |
| 8 | f64 | capture time, seconds on the phone's monotonic clock |
| 16 | 3×f32 | position, metres |
| 28 | 4×f32 | orientation x y z w, device → world |
| 44 | f32 | gripper, 0 open .. 1 closed |
| 48 | 3×f32 | gyro, rad/s, device axes |

World: right-handed, +Y up. Device, held in portrait: +X right, +Y to the top
edge, +Z out of the screen.

Poses are absolute. The computer takes the differences, so a lost packet costs a
few milliseconds and never adds drift.

## `ctrl`: JSON text

| from | message | meaning |
|---|---|---|
| computer | `{"t":"ping","h":s}` | `h` is its clock |
| phone | `{"t":"pong","h":s,"p":s}` | `h` echoed, `p` the phone's clock; the fastest round trips set the clock offset |
| phone | `{"t":"hello","platform","model","app"}` | first message |
| phone | `{"t":"record"}` `save` `discard` `reset` `align` | buttons; `align` makes the way the phone points the robot's forward |
| computer | `{"t":"state","task","can_record","recording","seconds","episodes","active","reason","note","progress"}` | on change, and every second |
| computer | `{"t":"grip","value":0..1}` | the scene was reset: set the gripper to this. Repeated every second until the poses agree; until then the computer ignores their gripper |
| computer | `{"t":"haptic","kind":"contact"\|"success"}` | buzz |

Ignore unknown messages and fields.

The dashboard sends the same button messages, and the [Lab](../docs/LAB.md)'s own (control
mode, robot, keyboard movement), over a WebSocket that only pages on the computer itself can
open. Those are not part of this protocol: they change with the page.

## Camera frames

Sent only if the answer's config says `camera: true`. WebRTC does not deliver
capture times, so the phone draws one into the picture: 480×640 upright, plus a
16 px strip underneath, 30 cells of 16×16 px, white = 1.

    1 0 | 20 bits: capture time in ms, mod 2^20, high bit first | 8 bits: CRC-8 (poly 0x07) of those as 3 bytes

The computer reads the strip, crops it off, and drops frames whose CRC is wrong.
