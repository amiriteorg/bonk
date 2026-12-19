import ARKit
import Foundation

/// Records every keyframe of a scan as a raw `.bonkcap` (see crates/bonk-scene/src/capture.rs),
/// so a real scan can be re-fused later with better code: `bonk fuse scan.bonkcap -o scan.bonk`.
///
/// Frames stream to a temporary payload file as they arrive (one raw-DEFLATE chunk each:
/// depth u16 mm | confidence u8 | RGB8); `finish` writes the header and manifest and appends
/// the payload. Recording is independent of the web side's backpressure: a frame the
/// fusion had no room for is still recorded.
///
/// Extra per-frame fields (`tracking`, `depth_kind`, light estimate, exposure) are ignored by
/// the Rust reader and are there for diagnosis.
/// Not thread-safe: only touched on the capture queue.
final class CaptureRecorder {
    struct Extra: Encodable {
        let tracking: String
        let depth_kind: String
        let ambient_lux: Float?
        let color_temperature_k: Float?
        let exposure_s: Double
        let exposure_offset: Float
        let fused: Bool
    }

    private struct Meta: Encodable {
        let width: Int
        let height: Int
        let intrinsics: [String: Float]
        let pose: [Float]
        let timestamp: Double
        let has_confidence: Bool
        let color_width: Int
        let color_height: Int
        let offset: UInt64
        let length: UInt64
        let extra: Extra
    }

    private var payload: FileHandle?
    private var payloadURL: URL?
    private var offset: UInt64 = 0
    private var metas: [Meta] = []
    private(set) var frameCount = 0
    private(set) var bytes: UInt64 = 0

    static var capturesDirectory: URL {
        let docs = (try? FileManager.default.url(for: .documentDirectory, in: .userDomainMask,
                                                 appropriateFor: nil, create: true))
            ?? FileManager.default.temporaryDirectory
        return docs.appendingPathComponent("Captures", isDirectory: true)
    }

    var isRecording: Bool { payload != nil }

    /// Full-resolution photos of the scan, for training its look (see `PhotoRecorder`).
    private let photos = PhotoRecorder()
    /// Photos kept so far.
    var photoCount: Int { photos.count }

    /// Keep `jpeg` as the full-resolution photo of the keyframe appended last.
    func appendPhoto(_ jpeg: Data, width: Int, height: Int) {
        guard isRecording, frameCount > 0 else { return }
        photos.append(jpeg, frame: frameCount - 1, width: width, height: height)
    }

    func start() {
        cancel()
        photos.start()
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("capture-\(UUID().uuidString).payload")
        guard FileManager.default.createFile(atPath: url.path, contents: nil),
              let handle = try? FileHandle(forWritingTo: url) else { return }
        payload = handle
        payloadURL = url
        offset = 0
        metas = []
        frameCount = 0
        bytes = 0
    }

    /// `packed` is FrameCapture's layout: depth f32 (w*h*4) | confidence u8 (w*h, optional) | rgb (cw*ch*3).
    func append(packed: Data, meta m: FrameMeta, extra: Extra) {
        guard let payload else { return }
        let n = m.width * m.height
        let conf = m.hasConfidence ? n : 0
        let rgbBytes = m.colorWidth * m.colorHeight * 3
        guard packed.count == n * 4 + conf + rgbBytes else { return }
        var raw = Data(count: n * 2 + conf + rgbBytes)
        raw.withUnsafeMutableBytes { dst in
            packed.withUnsafeBytes { src in
                let depth = src.bindMemory(to: Float.self)
                let mm = dst.bindMemory(to: UInt16.self)
                for i in 0..<n {
                    let d = depth[i]
                    mm[i] = d.isFinite && d > 0 ? UInt16(min(65535, (d * 1000).rounded())).littleEndian : 0
                }
                guard let s = src.baseAddress, let t = dst.baseAddress else { return }
                (t + n * 2).copyMemory(from: s + n * 4, byteCount: conf + rgbBytes)
            }
        }
        // NSData .zlib is raw DEFLATE (RFC 1951), which is what flate2's DeflateDecoder reads.
        guard let chunk = try? (raw as NSData).compressed(using: .zlib) as Data else { return }
        do {
            try payload.write(contentsOf: chunk)
        } catch {
            cancel()
            return
        }
        let k = m.intrinsics
        metas.append(Meta(
            width: m.width, height: m.height,
            intrinsics: ["fx": k[0], "fy": k[1], "cx": k[2], "cy": k[3]],
            pose: m.pose, timestamp: m.timestamp, has_confidence: m.hasConfidence,
            color_width: m.colorWidth, color_height: m.colorHeight,
            offset: offset, length: UInt64(chunk.count), extra: extra))
        offset += UInt64(chunk.count)
        frameCount += 1
        bytes = offset
    }

    /// "scan-2026-12-19T131602": a file stem shared by a scan's .bonkcap and .bonk.
    static func newScanName() -> String {
        let stamp = ISO8601DateFormatter.string(from: Date(), timeZone: .current,
                                               formatOptions: [.withFullDate, .withTime])
        return "scan-" + stamp.replacingOccurrences(of: ":", with: "")
    }

    /// Writes `Documents/Captures/<name>.bonkcap` and returns its URL (nil if nothing was recorded).
    func finish(device: String, name: String) -> URL? {
        defer { cancel() }
        photos.finish(to: Self.capturesDirectory.appendingPathComponent("\(name).photos"))
        guard let payload, let payloadURL, !metas.isEmpty else { return nil }
        try? payload.close()
        self.payload = nil
        struct Gravity: Encodable {
            struct Source: Encodable { let kind = "imu"; let samples: Int }
            let down_in_source: [Float] = [0, -1, 0]
            let magnitude: Float = 9.80665
            let source: Source
        }
        struct Manifest: Encodable {
            let format = "bonk-capture/1"
            let device: String
            let gravity: Gravity
            let frames: [Meta]
        }
        // ARKit's world frame is gravity-aligned (.gravity), measured by the IMU every frame.
        let m = Manifest(device: device, gravity: Gravity(source: .init(samples: metas.count)), frames: metas)
        guard let json = try? JSONEncoder().encode(m) else { return nil }
        let dir = Self.capturesDirectory
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let url = dir.appendingPathComponent("\(name).bonkcap")
        // Written under a temporary name and moved into place when complete, so
        // the page's full-detail pass never reads a half-written capture.
        let part = dir.appendingPathComponent("\(name).bonkcap.part")
        guard FileManager.default.createFile(atPath: part.path, contents: nil),
              let out = try? FileHandle(forWritingTo: part),
              let input = try? FileHandle(forReadingFrom: payloadURL) else { return nil }
        defer { try? input.close() }
        var header = Data("BONKCAP1".utf8)
        var len = UInt32(json.count).littleEndian
        header.append(Data(bytes: &len, count: 4))
        header.append(json)
        do {
            try out.write(contentsOf: header)
            while let block = try input.read(upToCount: 4 << 20), !block.isEmpty {
                try out.write(contentsOf: block)
            }
            try out.close()
            try? FileManager.default.removeItem(at: url)
            try FileManager.default.moveItem(at: part, to: url)
        } catch {
            try? out.close()
            try? FileManager.default.removeItem(at: part)
            return nil
        }
        return url
    }

    /// Keeps the newest `keep` captures, deleting older ones (~0.3 MB a keyframe: a careful
    /// 5-minute room scan is ~300 MB).
    static func prune(keep: Int = 8) {
        let fm = FileManager.default
        guard let files = try? fm.contentsOfDirectory(at: capturesDirectory, includingPropertiesForKeys: [.creationDateKey])
        else { return }
        let caps = files.filter { $0.pathExtension == "bonkcap" }.sorted {
            let a = (try? $0.resourceValues(forKeys: [.creationDateKey]).creationDate) ?? .distantPast
            let b = (try? $1.resourceValues(forKeys: [.creationDateKey]).creationDate) ?? .distantPast
            return a > b
        }
        for old in caps.dropFirst(keep) {
            try? fm.removeItem(at: old)
            try? fm.removeItem(at: old.deletingPathExtension().appendingPathExtension("photos"))
        }
    }

    /// Drops the recording in progress.
    func cancel() {
        photos.cancel()
        try? payload?.close()
        payload = nil
        if let payloadURL { try? FileManager.default.removeItem(at: payloadURL) }
        payloadURL = nil
        metas = []
    }
}

/// Full-resolution photos taken at some of a scan's keyframes, for training the
/// twin's look on them (Gaussian splats; the `.bonkcap` keeps colour at only
/// 512×384). Written as `<name>.photos` next to the capture, laid out like it:
/// `"BONKPHO1"`, u32 manifest length, JSON manifest
/// `{format, photos: [{frame, width, height, offset, length}]}`, then the JPEGs.
/// `frame` indexes the capture's frames (same pose, same field of view).
/// Not thread-safe: only touched on the capture queue.
final class PhotoRecorder {
    private struct Entry: Encodable {
        let frame: Int
        let width: Int
        let height: Int
        let offset: UInt64
        let length: UInt64
    }

    private var payload: FileHandle?
    private var payloadURL: URL?
    private var entries: [Entry] = []
    private var offset: UInt64 = 0
    var count: Int { entries.count }

    func start() {
        cancel()
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("photos-\(UUID().uuidString).payload")
        guard FileManager.default.createFile(atPath: url.path, contents: nil),
              let handle = try? FileHandle(forWritingTo: url) else { return }
        payload = handle
        payloadURL = url
    }

    func append(_ jpeg: Data, frame: Int, width: Int, height: Int) {
        guard let payload else { return }
        do { try payload.write(contentsOf: jpeg) } catch { cancel(); return }
        entries.append(Entry(frame: frame, width: width, height: height,
                             offset: offset, length: UInt64(jpeg.count)))
        offset += UInt64(jpeg.count)
    }

    /// Writes the photos file (moved into place when complete); nothing if there are none.
    func finish(to url: URL) {
        defer { cancel() }
        guard let payload, let payloadURL, !entries.isEmpty else { return }
        try? payload.close()
        self.payload = nil
        struct Manifest: Encodable {
            let format = "bonk-photos/1"
            let photos: [Entry]
        }
        guard let json = try? JSONEncoder().encode(Manifest(photos: entries)) else { return }
        let part = url.appendingPathExtension("part")
        guard FileManager.default.createFile(atPath: part.path, contents: nil),
              let out = try? FileHandle(forWritingTo: part) else { return }
        guard let input = try? FileHandle(forReadingFrom: payloadURL) else {
            try? out.close()
            try? FileManager.default.removeItem(at: part)
            return
        }
        defer { try? input.close() }
        var header = Data("BONKPHO1".utf8)
        var len = UInt32(json.count).littleEndian
        header.append(Data(bytes: &len, count: 4))
        header.append(json)
        do {
            try out.write(contentsOf: header)
            while let block = try input.read(upToCount: 4 << 20), !block.isEmpty {
                try out.write(contentsOf: block)
            }
            try out.close()
            try? FileManager.default.removeItem(at: url)
            try FileManager.default.moveItem(at: part, to: url)
        } catch {
            try? out.close()
            try? FileManager.default.removeItem(at: part)
        }
    }

    func cancel() {
        try? payload?.close()
        payload = nil
        if let payloadURL { try? FileManager.default.removeItem(at: payloadURL) }
        payloadURL = nil
        entries = []
        offset = 0
    }
}
