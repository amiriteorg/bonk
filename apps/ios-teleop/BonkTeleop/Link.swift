import Foundation
@preconcurrency import WebRTC

/// State the computer reports; see PROTOCOL.md.
struct HostState: Decodable, Equatable, Sendable {
    var task = ""
    var can_record = false
    var recording = false
    var seconds = 0
    var episodes = 0
    var active = false
    var reason = ""
    var note = ""
    var progress = 0.0
}

enum LinkEvent: Sendable {
    case connected(host: String, camera: Bool)
    case lost
    case state(HostState)
    case haptic(String)
    case grip(Double)
}

enum LinkError: LocalizedError {
    case refused(String), unreachable, impostor

    var worthRetrying: Bool { if case .unreachable = self { true } else { false } }

    var errorDescription: String? {
        switch self {
        case .refused(let why): why
        case .unreachable: "Can't reach the computer. Check that both are on the same Wi-Fi."
        case .impostor: "That computer doesn't match the code you scanned."
        }
    }
}

/// One WebRTC connection. Make a new one to reconnect.
final class Link: NSObject, @unchecked Sendable {
    private static let factory: RTCPeerConnectionFactory = {
        RTCInitializeSSL()
        return RTCPeerConnectionFactory(
            encoderFactory: RTCDefaultVideoEncoderFactory(), decoderFactory: RTCDefaultVideoDecoderFactory())
    }()

    let camera: CameraStream
    private let pairing: Pairing
    private let onEvent: @Sendable (LinkEvent) -> Void
    private let pc: RTCPeerConnection
    private let source: RTCVideoSource
    private let pose, ctrl: RTCDataChannel
    private let gathered = AsyncStream<Void>.makeStream()
    private var info: (host: String, camera: Bool) = ("", false)
    private(set) var view: RTCVideoTrack?

    init(pairing: Pairing, onEvent: @escaping @Sendable (LinkEvent) -> Void) throws {
        let config = RTCConfiguration()
        config.sdpSemantics = .unifiedPlan
        config.iceServers = []  // local network only: no STUN, nothing leaves it
        let none = RTCMediaConstraints(mandatoryConstraints: nil, optionalConstraints: nil)
        let lossy = RTCDataChannelConfiguration()
        lossy.isOrdered = false
        lossy.maxRetransmits = 0  // a late pose is worthless; the next one replaces it
        guard let pc = Self.factory.peerConnection(with: config, constraints: none, delegate: nil),
            let pose = pc.dataChannel(forLabel: "pose", configuration: lossy),
            let ctrl = pc.dataChannel(forLabel: "ctrl", configuration: RTCDataChannelConfiguration())
        else { throw LinkError.unreachable }
        (self.pairing, self.onEvent, self.pc, self.pose, self.ctrl) = (pairing, onEvent, pc, pose, ctrl)
        source = Self.factory.videoSource()
        camera = CameraStream(delegate: source)
        super.init()
        pc.delegate = self
        ctrl.delegate = self

        let direction = RTCRtpTransceiverInit()
        direction.direction = .sendRecv
        let transceiver = pc.addTransceiver(with: Self.factory.videoTrack(with: source, trackId: "camera"), init: direction)
        view = transceiver?.receiver.track as? RTCVideoTrack
        if let sender = transceiver?.sender {
            let p = sender.parameters
            p.degradationPreference = NSNumber(value: RTCDegradationPreference.maintainResolution.rawValue)
            sender.parameters = p
        }
    }

    func connect() async throws {
        let none = RTCMediaConstraints(mandatoryConstraints: nil, optionalConstraints: nil)
        try await pc.setLocalDescription(pc.offer(for: none))
        // No trickle: one request carries every candidate. On a LAN this takes milliseconds.
        let done = Task { for await _ in gathered.stream { break } }
        let timeout = Task {
            try? await Task.sleep(for: .seconds(2))
            gathered.continuation.finish()
        }
        await done.value
        timeout.cancel()

        guard let sdp = pc.localDescription?.sdp else { throw LinkError.unreachable }
        let nonce = (0..<16).map { _ in String(format: "%02x", UInt8.random(in: 0...255)) }.joined()
        struct Offer: Encodable { let v = Wire.version, nonce, sdp, mac: String }
        struct Answer: Decodable { let sdp, config, mac: String }
        struct Failure: Decodable { let error: String }
        struct Config: Decodable { let camera: Bool, name: String }

        guard let url = URL(string: "http://\(pairing.host)/offer") else { throw LinkError.unreachable }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONEncoder().encode(
            Offer(nonce: nonce, sdp: sdp, mac: pairing.sign("offer", nonce: nonce, sdp)))
        let network = URLSessionConfiguration.ephemeral
        network.timeoutIntervalForRequest = 8
        let data: Data, response: URLResponse
        do {
            (data, response) = try await URLSession(configuration: network).data(for: request)
        } catch let error as URLError where error.code == .cancelled {
            throw CancellationError()
        } catch {
            throw LinkError.unreachable
        }
        guard (response as? HTTPURLResponse)?.statusCode == 200 else {
            throw LinkError.refused(
                (try? JSONDecoder().decode(Failure.self, from: data))?.error ?? "The computer refused the connection.")
        }
        let answer = try JSONDecoder().decode(Answer.self, from: data)
        guard pairing.verify(answer.mac, "answer", nonce: nonce, answer.sdp, answer.config) else { throw LinkError.impostor }
        let config = try JSONDecoder().decode(Config.self, from: Data(answer.config.utf8))
        info = (config.name, config.camera)
        try await pc.setRemoteDescription(RTCSessionDescription(type: .answer, sdp: answer.sdp))
    }

    func send(_ packet: PosePacket) {
        guard pose.readyState == .open, pose.bufferedAmount < 600 else { return }
        pose.sendData(RTCDataBuffer(data: packet.encoded(), isBinary: true))
    }

    func press(_ button: String) { sendControl(["t": button]) }

    func close() {
        pc.delegate = nil
        ctrl.delegate = nil
        pc.close()
    }

    private func sendControl(_ message: [String: Any]) {
        guard ctrl.readyState == .open, let data = try? JSONSerialization.data(withJSONObject: message) else { return }
        ctrl.sendData(RTCDataBuffer(data: data, isBinary: false))
    }
}

extension Link: RTCDataChannelDelegate {
    func dataChannelDidChangeState(_ channel: RTCDataChannel) {
        guard channel.readyState == .open else { return }
        var system = utsname()
        uname(&system)
        let model = withUnsafeBytes(of: &system.machine) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
        let app = Bundle.main.infoDictionary?["CFBundleShortVersionString"] as? String ?? ""
        sendControl(["t": "hello", "platform": "iOS", "model": model, "app": app])
        onEvent(.connected(host: info.host, camera: info.camera))
    }

    func dataChannel(_ channel: RTCDataChannel, didReceiveMessageWith buffer: RTCDataBuffer) {
        struct Kind: Decodable { let t: String, h: Double?, kind: String?, value: Double? }
        guard let m = try? JSONDecoder().decode(Kind.self, from: buffer.data) else { return }
        switch m.t {
        case "ping": sendControl(["t": "pong", "h": m.h ?? 0, "p": PoseSource.now])
        case "haptic": onEvent(.haptic(m.kind ?? ""))
        case "grip": if let value = m.value { onEvent(.grip(value)) }
        case "state":
            if let state = try? JSONDecoder().decode(HostState.self, from: buffer.data) { onEvent(.state(state)) }
        default: break
        }
    }
}

extension Link: RTCPeerConnectionDelegate {
    func peerConnection(_ pc: RTCPeerConnection, didChange state: RTCPeerConnectionState) {
        if state == .failed || state == .disconnected || state == .closed { onEvent(.lost) }
    }
    func peerConnection(_ pc: RTCPeerConnection, didChange state: RTCIceGatheringState) {
        if state == .complete { gathered.continuation.finish() }
    }
    func peerConnection(_ pc: RTCPeerConnection, didChange state: RTCSignalingState) {}
    func peerConnection(_ pc: RTCPeerConnection, didAdd stream: RTCMediaStream) {}
    func peerConnection(_ pc: RTCPeerConnection, didRemove stream: RTCMediaStream) {}
    func peerConnectionShouldNegotiate(_ pc: RTCPeerConnection) {}
    func peerConnection(_ pc: RTCPeerConnection, didChange state: RTCIceConnectionState) {}
    func peerConnection(_ pc: RTCPeerConnection, didGenerate candidate: RTCIceCandidate) {}
    func peerConnection(_ pc: RTCPeerConnection, didRemove candidates: [RTCIceCandidate]) {}
    func peerConnection(_ pc: RTCPeerConnection, didOpen channel: RTCDataChannel) {}
}
