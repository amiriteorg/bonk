import CoreVideo
import Testing
import WebRTC
import simd

private final class Here {}

nonisolated(unsafe) private let vectors: [String: Any] = {
    let url = Bundle(for: Here.self).url(forResource: "vectors", withExtension: "json")!
    return try! JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
}()

private func hex(_ s: String) -> Data {
    Data(stride(from: 0, to: s.count, by: 2).map { i in
        UInt8(s.dropFirst(i).prefix(2), radix: 16)!
    })
}

private func floats(_ any: Any?) -> [Float] { (any as! [NSNumber]).map(\.floatValue) }

struct WireTests {
    @Test func posePackets() {
        for v in vectors["pose"] as! [[String: Any]] {
            let (p, q, g) = (floats(v["pos"]), floats(v["quat"]), floats(v["gyro"]))
            let packet = PosePacket(
                seq: (v["seq"] as! NSNumber).uint32Value, time: (v["t"] as! NSNumber).doubleValue,
                position: SIMD3(p[0], p[1], p[2]), orientation: simd_quatf(ix: q[0], iy: q[1], iz: q[2], r: q[3]),
                grip: (v["grip"] as! NSNumber).floatValue, gyro: SIMD3(g[0], g[1], g[2]),
                clutch: v["clutch"] as! Bool, tracking: v["tracking"] as! Bool)
            #expect(packet.encoded() == hex(v["hex"] as! String))
        }
    }

    @Test func pairing() throws {
        let v = vectors["pairing"] as! [String: String]
        let pairing = try #require(Pairing(uri: v["uri"]!))
        #expect(pairing == Pairing(host: v["host"]!, key: hex(v["key_hex"]!)))
        for bad in ["https://bonk.science", "bonkteleop://pair?v=2&h=a:1&k=AAAA", "bonkteleop://pair?v=1&h=a:1&k=AAAA"] {
            #expect(Pairing(uri: bad) == nil)
        }
    }

    @Test func signatures() {
        let v = vectors["sign"] as! [String: String]
        let pairing = Pairing(host: "", key: hex(v["key_hex"]!))
        let (nonce, sdp, config) = (v["nonce"]!, v["sdp"]!, v["config"]!)
        #expect(pairing.sign("offer", nonce: nonce, sdp) == v["offer_mac"])
        #expect(pairing.verify(v["answer_mac"]!, "answer", nonce: nonce, sdp, config))
        #expect(!pairing.verify(v["answer_mac"]!, "answer", nonce: nonce, sdp + " ", config))
        #expect(!pairing.verify("", "answer", nonce: nonce, sdp, config))
    }

    @Test func timecodes() {
        for v in vectors["timecode"] as! [[String: Any]] {
            let bits = Timecode.bits((v["t"] as! NSNumber).doubleValue).map { $0 ? "1" : "0" }.joined()
            #expect(bits == v["bits"] as! String)
        }
    }
}

struct PoseTests {
    /// Phone upright in portrait, screen facing the user, who faces -Z.
    @Test func arkitAxesBecomeDeviceAxes() {
        let camera = simd_float4x4(
            SIMD4(0, -1, 0, 0),  // camera +X points down the phone
            SIMD4(1, 0, 0, 0),  // camera +Y points to the phone's right
            SIMD4(0, 0, 1, 0), SIMD4(1, 2, 3, 1))
        let (p, q) = PoseSource.devicePose(camera: camera)
        #expect(simd_length(q.act(SIMD3(1, 0, 0)) - SIMD3(1, 0, 0)) < 1e-5)
        #expect(simd_length(q.act(SIMD3(0, 1, 0)) - SIMD3(0, 1, 0)) < 1e-5)
        #expect(simd_length(p - (SIMD3(1, 2, 3) + PoseSource.cameraToGrip)) < 1e-5)
    }

    /// Turning the phone about its middle must not move the robot's target.
    @Test func turningAboutTheMiddleStaysPut() {
        let axes = simd_float3x3(SIMD3(0, -1, 0), SIMD3(1, 0, 0), SIMD3(0, 0, 1))
        for angle in stride(from: Float(-1), through: 1, by: 0.25) {
            let turn = simd_float3x3(simd_quatf(angle: angle, axis: simd_normalize(SIMD3(1, 2, 3))))
            let r = turn * axes, at = turn * -PoseSource.cameraToGrip
            let m = simd_float4x4(SIMD4(r.columns.0, 0), SIMD4(r.columns.1, 0), SIMD4(r.columns.2, 0), SIMD4(at, 1))
            #expect(simd_length(PoseSource.devicePose(camera: m).0) < 1e-5)
        }
    }
}

struct GripTests {
    private func grip(_ steps: [[CGPoint]]) -> GripControl {
        steps.reduce(into: GripControl()) { $0.update($1, at: 0) }
    }
    private func p(_ x: CGFloat, _ y: CGFloat) -> CGPoint { CGPoint(x: x, y: y) }

    @Test func slideDownCloses() {
        let g = grip([[p(50, 20)], [p(50, 80)]])
        #expect(g.clutch && abs(g.grip - 0.45) < 1e-6)
        #expect(abs(grip([[p(50, 20)], [p(50, 80)], [], [p(0, 160)]]).grip - 0.45) < 1e-6)  // lifting keeps it
    }

    @Test func pushingPastTheEndNeedsNoUndoing() {
        #expect(abs(grip([[p(0, 0)], [p(0, 500)], [p(0, 440)]]).grip - 0.7) < 1e-6)
    }

    @Test func pinchCloses() {
        #expect(abs(grip([[p(0, 0), p(200, 0)], [p(60, 0), p(140, 0)]]).grip - 0.7) < 1e-6)
    }

    @Test func addingAFingerDoesNotMoveTheGripper() {
        let g = grip([[p(50, 0)], [p(50, 60)], [p(50, 60), p(300, 20)], [p(300, 20)]])
        #expect(g.clutch && abs(g.grip - 0.45) < 1e-6)
    }

    /// On a real phone the gripper opened from 0.89 to 0.63 in 5 s of carrying, and dropped the cube.
    @Test func aCreepingWobblyThumbKeepsItsGrip() {
        var g = grip([[p(50, 100)], [p(50, 300)]])
        for i in 1...600 {
            let t = Double(i) / 60
            g.update([p(50, 300 - 8 * t + 4 * sin(2 * .pi * 2 * t))], at: t)
        }
        #expect(g.grip == 1)
        g.update([p(50, 220 - 80)], at: 10.2)  // a real slide up still opens it
        #expect(g.grip < 0.6)
    }

    @Test func theComputerCanOpenIt() {
        var g = grip([[p(0, 0)], [p(0, 200)]])
        g.set(0)
        g.update([p(0, 202)], at: 0)
        #expect(g.clutch && g.grip == 0)
        g.update([p(0, 266)], at: 0)
        #expect(abs(g.grip - 0.5) < 1e-6)
    }
}

struct CameraTests {
    @Test func frameIsUprightWithAReadableStrip() throws {
        // A landscape sensor image whose left edge is white: that edge is the top in portrait.
        var made: CVPixelBuffer?
        CVPixelBufferCreate(nil, 1920, 1440, kCVPixelFormatType_32BGRA, [kCVPixelBufferIOSurfacePropertiesKey: [:]] as CFDictionary, &made)
        let source = try #require(made)
        CVPixelBufferLockBaseAddress(source, [])
        let bytes = CVPixelBufferGetBaseAddress(source)!, stride = CVPixelBufferGetBytesPerRow(source)
        for y in 0..<1440 {
            memset(bytes + y * stride, 0, 1920 * 4)
            memset(bytes + y * stride, 255, 480 * 4)
        }
        CVPixelBufferUnlockBaseAddress(source, [])

        let stream = CameraStream(delegate: Sink())
        let out = try #require(stream.render(source, time: 98765.4321))
        #expect(CVPixelBufferGetWidth(out) == 480 && CVPixelBufferGetHeight(out) == 656)
        CVPixelBufferLockBaseAddress(out, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(out, .readOnly) }
        let base = CVPixelBufferGetBaseAddress(out)!.assumingMemoryBound(to: UInt8.self)
        let green = { (x: Int, y: Int) in base[y * CVPixelBufferGetBytesPerRow(out) + x * 4 + 1] }
        #expect(green(240, 40) > 240 && green(240, 600) < 15)
        #expect((0..<30).map { green($0 * 16 + 8, 648) > 127 } == Timecode.bits(98765.4321))
    }

    private final class Sink: NSObject, RTCVideoCapturerDelegate {
        func capturer(_ capturer: RTCVideoCapturer, didCapture frame: RTCVideoFrame) {}
    }
}
