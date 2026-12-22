import ARKit
import CoreMotion
import os

/// What the phone is doing right now, written by the touch pad and read at frame rate.
struct Controls: Sendable {
    var clutch = false
    var grip: Float = 0
    #if targetEnvironment(simulator)
        var drag = SIMD3<Float>()  // stands in for moving the phone
    #endif
}

struct TrackingState: Equatable, Sendable {
    var good = false
    var hint = "Starting tracking"
}

/// ARKit's visual-inertial pose at 60 Hz. ARKit already fuses the camera with the IMU; the
/// raw gyro is sent along for the dataset.
final class PoseSource: NSObject, ARSessionDelegate, @unchecked Sendable {
    let controls = OSAllocatedUnfairLock(initialState: Controls())
    /// Called on `queue` for every pose.
    var onPose: (@Sendable (PosePacket) -> Void)?
    /// Called on `queue` with each camera frame.
    var onFrame: (@Sendable (ARFrame) -> Void)?
    var onTracking: (@Sendable (TrackingState) -> Void)?

    /// From the rear camera to the middle of the phone, in device axes. Turning your wrist
    /// swings the camera around your hand; without this the robot would swing too.
    static let cameraToGrip = SIMD3<Float>(-0.02, -0.06, 0)

    private let queue = DispatchQueue(label: "bonk.pose", qos: .userInteractive)
    private let session = ARSession()
    private let motion = CMMotionManager()
    private var seq: UInt32 = 0
    private var tracking = TrackingState()

    static var now: Double { CACurrentMediaTime() }  // the clock ARFrame.timestamp uses

    func start() {
        motion.deviceMotionUpdateInterval = 1 / 100
        motion.startDeviceMotionUpdates()
        #if targetEnvironment(simulator)
            startSimulated()
        #else
            session.delegate = self
            session.delegateQueue = queue
            let config = ARWorldTrackingConfiguration()
            config.worldAlignment = .gravity
            if let format = ARWorldTrackingConfiguration.supportedVideoFormats.first(where: {
                $0.framesPerSecond == 60 && $0.captureDeviceType == .builtInWideAngleCamera
            }) {
                config.videoFormat = format
            }
            session.run(config, options: [.resetTracking])
        #endif
    }

    func stop() {
        session.pause()
        motion.stopDeviceMotionUpdates()
        #if targetEnvironment(simulator)
            timer?.cancel()
            timer = nil
        #endif
    }

    /// ARKit's camera axes are for landscape: +X runs down the phone, +Y to its right.
    static func devicePose(camera m: simd_float4x4) -> (SIMD3<Float>, simd_quatf) {
        let axis = { (c: SIMD4<Float>) in SIMD3(c.x, c.y, c.z) }
        let r = simd_float3x3(axis(m.columns.1), -axis(m.columns.0), axis(m.columns.2))
        return (axis(m.columns.3) + r * cameraToGrip, simd_quatf(r).normalized)
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let state: TrackingState
        switch frame.camera.trackingState {
        case .normal: state = TrackingState(good: true, hint: "")
        case .notAvailable: state = TrackingState(good: false, hint: "Starting tracking")
        case .limited(.excessiveMotion): state = TrackingState(good: false, hint: "Move slower")
        case .limited(.insufficientFeatures): state = TrackingState(good: false, hint: "Point the camera at more detail")
        case .limited: state = TrackingState(good: false, hint: "Finding its place. Move the phone a little")
        }
        report(state)
        let (p, q) = Self.devicePose(camera: frame.camera.transform)
        send(time: frame.timestamp, position: p, orientation: q, tracking: state.good)
        onFrame?(frame)
    }

    func sessionWasInterrupted(_ session: ARSession) {
        report(TrackingState(good: false, hint: "Tracking paused"))
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        let denied = (error as? ARError)?.code == .cameraUnauthorized
        report(TrackingState(good: false, hint: denied ? "Allow camera access in Settings" : "Tracking stopped"))
    }

    private func report(_ state: TrackingState) {
        guard state != tracking else { return }
        tracking = state
        onTracking?(state)
    }

    private func send(time: Double, position: SIMD3<Float>, orientation: simd_quatf, tracking: Bool) {
        seq += 1
        let c = controls.withLock { $0 }
        let g = motion.deviceMotion?.rotationRate
        onPose?(
            PosePacket(
                seq: seq, time: time, position: position, orientation: orientation, grip: c.grip,
                gyro: g.map { SIMD3(Float($0.x), Float($0.y), Float($0.z)) } ?? .zero,
                clutch: c.clutch, tracking: tracking))
    }

    #if targetEnvironment(simulator)
        private var timer: DispatchSourceTimer?

        /// The simulator has no camera: dragging on the picture moves an imaginary phone.
        private func startSimulated() {
            let t = DispatchSource.makeTimerSource(queue: queue)
            t.schedule(deadline: .now(), repeating: 1.0 / 60)
            t.setEventHandler { [weak self] in
                guard let self else { return }
                report(TrackingState(good: true, hint: ""))
                let drag = controls.withLock { $0.drag }
                send(time: Self.now, position: drag, orientation: simd_quatf(ix: 0, iy: 0, iz: 0, r: 1), tracking: true)
            }
            t.resume()
            timer = t
        }
    #endif
}
