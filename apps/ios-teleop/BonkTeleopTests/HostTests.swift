import CoreVideo
import Foundation
import Testing
@preconcurrency import WebRTC
import os
import simd

private let hostURI = ProcessInfo.processInfo.environment["BONK_TELEOP_URI"]

/// The app's own connection against a real computer. Skipped unless BONK_TELEOP_URI is set;
/// `ios/test.sh` starts a host and sets it.
@Suite(.enabled(if: hostURI != nil), .serialized) struct HostTests {
    @Test(.timeLimit(.minutes(1))) func driveAndRecord() async throws {
        let seen = Seen()
        let link = try Link(pairing: #require(Pairing(uri: hostURI ?? "")), onEvent: seen.add)
        defer { link.close() }
        let screen = Screen()
        try #require(link.view).add(screen)
        try await link.connect()
        try await wait("connection") { seen.connected != nil }
        let camera = try #require(seen.connected).camera

        let stop = OSAllocatedUnfairLock(initialState: false)
        let held = OSAllocatedUnfairLock(initialState: false)
        let hand = Task.detached { try await move(link, camera: camera, held: held, stop: stop) }
        defer { stop.withLock { $0 = true } }

        try await wait("the simulator's picture") { screen.frames > 10 }
        #expect(screen.width > 300)
        held.withLock { $0 = true }
        try await wait("the arm to follow") { seen.state.active }
        let before = seen.state.episodes
        link.press("record")
        try await wait("recording") { seen.state.recording && seen.state.seconds >= 3 }
        link.press("save")
        try await wait("the saved episode") { seen.state.episodes == before + 1 }
        held.withLock { $0 = false }
        try await wait("the arm to stop") { !seen.state.active }
        stop.withLock { $0 = true }
        try await hand.value
    }

    @Test func wrongKeyIsRefused() async throws {
        let real = try #require(Pairing(uri: hostURI ?? ""))
        let fake = try #require(Pairing(uri: "bonkteleop://pair?v=1&h=\(real.host)&k=AAAAAAAAAAAAAAAAAAAAAA"))
        let link = try Link(pairing: fake) { _ in }
        defer { link.close() }
        await #expect(throws: LinkError.self) { try await link.connect() }
    }
}

/// A hand drawing a slow 6 cm circle, sent like the app sends it.
private func move(
    _ link: Link, camera: Bool, held: OSAllocatedUnfairLock<Bool>, stop: OSAllocatedUnfairLock<Bool>
) async throws {
    var made: CVPixelBuffer?
    CVPixelBufferCreate(
        nil, 1920, 1440, kCVPixelFormatType_32BGRA, [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &made)
    var seq: UInt32 = 0
    let start = PoseSource.now
    while !stop.withLock({ $0 }) {
        let now = PoseSource.now, a = Float(now - start) * 1.5
        link.send(PosePacket(
            seq: seq, time: now, position: [0.06 * cos(a), 1 + 0.06 * sin(a), 0], orientation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1),
            grip: 0, gyro: .zero, clutch: held.withLock { $0 }, tracking: true))
        if camera, let made { link.camera.push(made, time: now) }
        seq += 1
        try await Task.sleep(for: .milliseconds(16))
    }
}

private struct Timeout: Error, CustomStringConvertible { let description: String }

private func wait(_ what: String, until done: () -> Bool) async throws {
    for _ in 0..<750 {
        if done() { return }
        try await Task.sleep(for: .milliseconds(20))
    }
    throw Timeout(description: "no \(what) after 15 s")
}

private final class Seen: Sendable {
    private let lock = OSAllocatedUnfairLock<((host: String, camera: Bool)?, HostState)>(initialState: (nil, HostState()))
    var connected: (host: String, camera: Bool)? { lock.withLock { $0.0 } }
    var state: HostState { lock.withLock { $0.1 } }
    @Sendable func add(_ event: LinkEvent) {
        lock.withLock {
            if case .connected(let host, let camera) = event { $0.0 = (host, camera) }
            if case .state(let state) = event { $0.1 = state }
        }
    }
}

private final class Screen: NSObject, RTCVideoRenderer, Sendable {
    private let lock = OSAllocatedUnfairLock(initialState: (frames: 0, width: 0))
    var frames: Int { lock.withLock { $0.frames } }
    var width: Int { lock.withLock { $0.width } }
    func setSize(_ size: CGSize) {}
    func renderFrame(_ frame: RTCVideoFrame?) {
        guard let width = frame.map({ Int($0.width) }) else { return }
        lock.withLock { $0 = ($0.frames + 1, width) }
    }
}
