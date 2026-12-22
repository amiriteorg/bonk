import ARKit
import CoreImage
import os
@preconcurrency import WebRTC

/// Camera frames for the dataset: 480x640 upright at 30 fps, with the capture time burned
/// into a strip below. Only used when the paired computer asks for it.
final class CameraStream: RTCVideoCapturer, @unchecked Sendable {
    private let context = CIContext(options: [.cacheIntermediates: false])
    private let queue = DispatchQueue(label: "bonk.camera", qos: .userInitiated)
    private let busy = OSAllocatedUnfairLock(initialState: false)
    private var pool: CVPixelBufferPool?
    private var lastSent = 0.0

    /// Called on the pose queue. Drops the frame if the last one is still being encoded, so
    /// ARKit always gets its buffers back.
    func push(_ frame: ARFrame) { push(frame.capturedImage, time: frame.timestamp) }

    func push(_ image: CVPixelBuffer, time: Double) {
        guard time - lastSent > 0.030, !busy.withLock({ let was = $0; $0 = true; return was }) else { return }
        lastSent = time
        nonisolated(unsafe) let buffer = image
        queue.async { [self] in
            defer { busy.withLock { $0 = false } }
            guard let out = render(buffer, time: time) else { return }
            let video = RTCVideoFrame(
                buffer: RTCCVPixelBuffer(pixelBuffer: out), rotation: ._0, timeStampNs: Int64(time * 1e9))
            delegate?.capturer(self, didCapture: video)
        }
    }

    func render(_ source: CVPixelBuffer, time: Double) -> CVPixelBuffer? {
        let (w, h, strip) = (Timecode.width, Timecode.height, Timecode.strip)
        if pool == nil {
            let attributes: [CFString: Any] = [
                kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA,
                kCVPixelBufferWidthKey: w, kCVPixelBufferHeightKey: h + strip,
                kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
            ]
            CVPixelBufferPoolCreate(nil, nil, attributes as CFDictionary, &pool)
        }
        var made: CVPixelBuffer?
        guard let pool, CVPixelBufferPoolCreatePixelBuffer(nil, pool, &made) == kCVReturnSuccess, let out = made else {
            return nil
        }
        let upright = CIImage(cvPixelBuffer: source).oriented(.right)
        let scale = max(CGFloat(w) / upright.extent.width, CGFloat(h) / upright.extent.height)
        let image = upright.transformed(by: CGAffineTransform(scaleX: scale, y: scale))
        let placed = image.transformed(
            by: CGAffineTransform(
                translationX: (CGFloat(w) - image.extent.width) / 2 - image.extent.minX,
                y: CGFloat(strip) + (CGFloat(h) - image.extent.height) / 2 - image.extent.minY))
        context.render(
            placed, to: out, bounds: CGRect(x: 0, y: 0, width: w, height: h + strip),
            colorSpace: CGColorSpace(name: CGColorSpace.sRGB))

        CVPixelBufferLockBaseAddress(out, [])
        defer { CVPixelBufferUnlockBaseAddress(out, []) }
        guard let base = CVPixelBufferGetBaseAddress(out) else { return nil }
        let stride = CVPixelBufferGetBytesPerRow(out), cell = w / Timecode.cells
        for (i, bit) in Timecode.bits(time).enumerated() {
            for row in h..<(h + strip) {
                memset(base + row * stride + i * cell * 4, bit ? 255 : 0, cell * 4)
            }
        }
        return out
    }
}
