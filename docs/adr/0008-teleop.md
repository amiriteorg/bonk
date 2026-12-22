# ADR-0008: Bonk Teleop — the phone as a robot controller and data recorder

- Status: accepted
- Date: 2026-12-22

## Context

Training a robot policy needs demonstrations, and recording them usually needs a VR
headset or a leader arm. A phone already tracks its own motion for AR.
We want someone with a phone and a laptop to drive a simulated arm within
minutes and end up with a dataset that trains.

## Decision

The apps are native (`apps/ios-teleop`, `apps/android`) and the computer side is Python
(`python/`), because that is where MuJoCo, ROS 2, Isaac Lab and LeRobot are.

- **The phone sends absolute poses; the computer takes the differences.** Deltas on a
  lossy channel lose motion for good. Absolute poses do not, so the channel can skip
  retransmits and stay fast.
- **Hold to move.** The arm only follows while the pad is held, and every new hold starts
  from the arm's current target. Letting go, silence for 0.15 s, or lost tracking freezes
  it. A jump in tracking re-anchors rather than being followed.
- **WebRTC, with HTTP signalling signed by the key in the QR code.** WebRTC gives
  encryption, an unreliable channel and video in one. Signing the SDP covers the DTLS
  fingerprint, so plain HTTP is enough and no certificate is needed. No STUN server:
  aiortc contacts Google's by default, and we turn that off.
- **Capture time is drawn into camera frames**, because WebRTC does not deliver it. The
  recorder pairs each frame with the arm state from the moment it was captured, not the
  moment it arrived.
- **LeRobotDataset v3.0, written directly** with pyarrow and PyAV. Depending on
  `lerobot` would pull in PyTorch just to record. A test opens the result with the real
  `lerobot`.
- **MuJoCo first.** It runs on any laptop, so people can start without a robot.

## Consequences

- We own a dataset writer and must follow format changes. The compatibility test pins the
  LeRobot version it was checked against.
- Three implementations of the wire format. `protocol/vectors.json` keeps them identical.
- The twin from Bonk Scan is not used yet. Driving an arm in a scan of your own room is
  the obvious next step.
