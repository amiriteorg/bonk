import Observation
import Security
import UIKit
@preconcurrency import WebRTC

/// Everything the screens show, and the glue between tracking and the connection.
@MainActor @Observable
final class Teleop {
    enum Phase: Equatable { case unpaired, connecting, connected }

    private(set) var phase = Phase.unpaired
    private(set) var host = HostState()
    private(set) var hostName = ""
    private(set) var sendsCamera = false
    private(set) var tracking = TrackingState()
    private(set) var view: RTCVideoTrack?
    private(set) var grip = GripControl()
    var problem: String?

    @ObservationIgnored let poses = PoseSource()
    @ObservationIgnored private var pairing: Pairing?
    @ObservationIgnored private var link: Link?
    @ObservationIgnored private var attempt: Task<Void, Never>?
    @ObservationIgnored private let bump = UIImpactFeedbackGenerator(style: .rigid)
    @ObservationIgnored private let tap = UIImpactFeedbackGenerator(style: .light)
    @ObservationIgnored private let cheer = UINotificationFeedbackGenerator()

    init() {
        poses.onTracking = { [weak self] state in Task { @MainActor in self?.tracking = state } }
        #if DEBUG
        // Launch with `-pair <uri>` to connect without scanning, e.g. in the simulator.
        if let uri = UserDefaults.standard.string(forKey: "pair") {
            open(uri)
            return
        }
        #endif
        if let saved = Vault.load() { pair(saved) }
    }

    func open(_ uri: String) {
        if let pairing = Pairing(uri: uri) {
            pair(pairing)
        } else {
            problem = "That isn't a Bonk Teleop code. Scan the one on your computer."
        }
    }

    func pair(_ new: Pairing) {
        problem = nil
        pairing = new
        connect()
    }

    func unpair() {
        disconnect()
        poses.stop()
        pairing = nil
        Vault.save(nil)
        phase = .unpaired
        UIApplication.shared.isIdleTimerDisabled = false
    }

    func press(_ button: String) {
        tap.impactOccurred()
        link?.press(button)
    }

    func touch(_ points: [CGPoint]) {
        let was = grip.clutch
        grip.update(points, at: PoseSource.now)
        let (clutch, value) = (grip.clutch, Float(grip.grip))
        poses.controls.withLock { ($0.clutch, $0.grip) = (clutch, value) }
        if clutch != was { tap.impactOccurred() }
    }

    /// Letting go of the clutch when the app leaves the screen: touches can end unseen.
    func suspend() { touch([]) }

    private func disconnect() {
        attempt?.cancel()
        poses.onPose = nil
        poses.onFrame = nil
        link?.close()
        (link, view) = (nil, nil)
    }

    private func connect() {
        guard let pairing else { return }
        disconnect()
        phase = .connecting
        UIApplication.shared.isIdleTimerDisabled = true
        attempt = Task { await keepTrying(pairing) }
    }

    /// Until it connects, is cancelled, or the computer says no.
    private func keepTrying(_ pairing: Pairing) async {
        while !Task.isCancelled {
            // Identity, so events from a link that has been replaced are ignored.
            let id = UUID()
            linkID = id
            do {
                let link = try Link(pairing: pairing) { [weak self] event in
                    Task { @MainActor in self?.handle(event, from: id) }
                }
                self.link = link
                try await link.connect()
                Vault.save(pairing)
                return
            } catch let error as LinkError where !error.worthRetrying {
                unpair()
                problem = error.localizedDescription
                return
            } catch {
                if Task.isCancelled { return }
                problem = LinkError.unreachable.localizedDescription
                link?.close()
                link = nil
                try? await Task.sleep(for: .seconds(1.5))
            }
        }
    }

    @ObservationIgnored private var linkID = UUID()

    private func handle(_ event: LinkEvent, from id: UUID) {
        guard id == linkID, let link else { return }
        switch event {
        case .connected(let name, let camera):
            phase = .connected
            hostName = name
            sendsCamera = camera
            problem = nil
            view = link.view
            poses.onPose = { [weak link] packet in link?.send(packet) }
            if camera {
                poses.onFrame = { [weak link] frame in link?.camera.push(frame) }
            }
            poses.start()
        case .lost:
            if phase == .connected || phase == .connecting { connect() }
        case .state(let state): host = state
        case .grip(let value):
            grip.set(value)
            let now = Float(grip.grip)
            poses.controls.withLock { $0.grip = now }
        case .haptic(let kind):
            if kind == "contact" { bump.impactOccurred() }
            if kind == "success" { cheer.notificationOccurred(.success) }
        }
    }
}

/// The last pairing, kept in the keychain because its key can drive the robot.
enum Vault {
    private static var query: [CFString: Any] { [
        kSecClass: kSecClassGenericPassword, kSecAttrService: "science.bonk.teleop", kSecAttrAccount: "pairing",
    ] }

    static func load() -> Pairing? {
        var out: CFTypeRef?
        let q = query.merging([kSecReturnData: true]) { a, _ in a }
        guard SecItemCopyMatching(q as CFDictionary, &out) == errSecSuccess, let data = out as? Data else { return nil }
        return try? JSONDecoder().decode(Pairing.self, from: data)
    }

    static func save(_ pairing: Pairing?) {
        SecItemDelete(query as CFDictionary)
        guard let pairing, let data = try? JSONEncoder().encode(pairing) else { return }
        let item: [CFString: Any] = [
            kSecValueData: data, kSecAttrAccessible: kSecAttrAccessibleWhenUnlockedThisDeviceOnly,
        ]
        SecItemAdd(query.merging(item) { a, _ in a } as CFDictionary, nil)
    }
}
