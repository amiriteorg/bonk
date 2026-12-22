import CryptoKit
import Foundation
import simd

/// Wire format, version 1. The spec is protocol/PROTOCOL.md and the tests check
/// this file against protocol/vectors.json, as the Python and Kotlin sides do.
enum Wire {
    static let version = 1
}

/// World is right-handed, gravity aligned, +Y up. Device axes are for the phone in
/// portrait: +X right, +Y to the top edge, +Z out of the screen.
struct PosePacket {
    var seq: UInt32
    var time: Double
    var position: SIMD3<Float>
    var orientation: simd_quatf
    var grip: Float
    var gyro: SIMD3<Float>
    var clutch: Bool
    var tracking: Bool

    func encoded() -> Data {
        var d = Data(capacity: 60)
        d.append(UInt8(Wire.version))
        d.append((clutch ? 1 : 0) | (tracking ? 2 : 0))
        d.append(contentsOf: [0, 0])
        withUnsafeBytes(of: seq.littleEndian) { d.append(contentsOf: $0) }
        withUnsafeBytes(of: time.bitPattern.littleEndian) { d.append(contentsOf: $0) }
        let q = orientation.vector
        for f in [position.x, position.y, position.z, q.x, q.y, q.z, q.w, grip, gyro.x, gyro.y, gyro.z] {
            withUnsafeBytes(of: f.bitPattern.littleEndian) { d.append(contentsOf: $0) }
        }
        return d
    }
}

struct Pairing: Codable, Equatable {
    var host: String  // "address:port"
    var key: Data

    init(host: String, key: Data) {
        self.host = host
        self.key = key
    }

    init?(uri: String) {
        guard let parts = URLComponents(string: uri.trimmingCharacters(in: .whitespacesAndNewlines)),
            parts.scheme == "bonkteleop"
        else { return nil }
        let query = Dictionary((parts.queryItems ?? []).map { ($0.name, $0.value ?? "") }, uniquingKeysWith: { a, _ in a })
        var k = (query["k"] ?? "").replacingOccurrences(of: "-", with: "+").replacingOccurrences(of: "_", with: "/")
        k += String(repeating: "=", count: (4 - k.count % 4) % 4)
        guard query["v"] == "\(Wire.version)", let host = query["h"], !host.isEmpty,
            let key = Data(base64Encoded: k), key.count == 16
        else { return nil }
        self.init(host: host, key: key)
    }

    /// Covers the SDP and so the DTLS fingerprint: only a phone and a computer that share the
    /// QR code can complete a connection, although the exchange itself is plain HTTP.
    func sign(_ kind: String, nonce: String, _ parts: String...) -> String {
        let message = (["bonk-teleop/\(Wire.version) \(kind)", nonce] + parts).joined(separator: "\n")
        return HMAC<SHA256>.authenticationCode(for: Data(message.utf8), using: SymmetricKey(data: key))
            .map { String(format: "%02x", $0) }.joined()
    }

    func verify(_ mac: String, _ kind: String, nonce: String, _ parts: String...) -> Bool {
        let message = (["bonk-teleop/\(Wire.version) \(kind)", nonce] + parts).joined(separator: "\n")
        var bytes = Data()
        var rest = Substring(mac)
        while rest.count >= 2 {
            guard let b = UInt8(rest.prefix(2), radix: 16) else { return false }
            bytes.append(b)
            rest = rest.dropFirst(2)
        }
        return HMAC<SHA256>.isValidAuthenticationCode(
            bytes, authenticating: Data(message.utf8), using: SymmetricKey(data: key))
    }
}

/// Capture time burned into a strip under each camera frame, because WebRTC does not carry it.
enum Timecode {
    static let width = 480, height = 640, strip = 16, cells = 30

    static func bits(_ time: Double) -> [Bool] {
        let ms = UInt32(Int64((time * 1000 + 0.5).rounded(.down)) & 0xFFFFF)
        var crc: UInt8 = 0
        for shift in [16, 8, 0] as [UInt32] {
            crc ^= UInt8(truncatingIfNeeded: ms >> shift)
            for _ in 0..<8 { crc = crc & 0x80 != 0 ? (crc << 1) ^ 0x07 : crc << 1 }
        }
        let word = 0b10 << 28 | ms << 8 | UInt32(crc)
        return (0..<cells).map { word >> UInt32(cells - 1 - $0) & 1 == 1 }
    }
}
