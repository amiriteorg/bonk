import CoreGraphics
import CoreVideo
import Foundation
import ImageIO
import Synchronization
import UniformTypeIdentifiers
import Vision

/// JPEG colour copies of sent keyframes (~640 px wide, native landscape-right
/// orientation), kept for object identification after Finish. Thread-safe.
final class KeyframeImages: Sendable {
    static let maxFrames = 300
    static let targetWidth = 640
    static let quality = 0.7

    private struct State {
        var images: [Int: Data] = [:]
        var order: [Int] = []
    }
    private let state = Mutex(State())

    func insert(_ jpeg: Data, for id: Int) {
        state.withLock { s in
            s.images[id] = jpeg
            s.order.append(id)
            while s.order.count > Self.maxFrames {
                s.images.removeValue(forKey: s.order.removeFirst())
            }
        }
    }

    func jpeg(for id: Int) -> Data? { state.withLock { $0.images[id] } }
    func removeAll() { state.withLock { $0 = State() } }

    /// capturedImage -> ~640 px wide JPEG, aspect preserved (1920x1440 -> 640x480).
    static func jpeg(from image: CVPixelBuffer) -> Data? {
        let srcW = CVPixelBufferGetWidth(image), srcH = CVPixelBufferGetHeight(image)
        guard srcW > 0, srcH > 0 else { return nil }
        let w = min(targetWidth, srcW) & ~1
        let h = Int((Double(w) * Double(srcH) / Double(srcW)).rounded()) & ~1
        var argb = Data(count: w * h * 4)
        let ok = argb.withUnsafeMutableBytes { raw in
            raw.baseAddress.map { FrameCapture.downsampleARGB(image, width: w, height: h, into: $0) } ?? false
        }
        guard ok,
              let provider = CGDataProvider(data: argb as CFData),
              let cg = CGImage(width: w, height: h, bitsPerComponent: 8, bitsPerPixel: 32, bytesPerRow: w * 4,
                               space: CGColorSpace(name: CGColorSpace.sRGB)!,
                               bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipFirst.rawValue),
                               provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent)
        else { return nil }
        let out = NSMutableData()
        guard let dest = CGImageDestinationCreateWithData(out, UTType.jpeg.identifier as CFString, 1, nil) else { return nil }
        CGImageDestinationAddImage(dest, cg, [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary)
        return CGImageDestinationFinalize(dest) ? out as Data : nil
    }
}

/// One `classify` item from the web side: bbox is normalised 0–1 in the
/// keyframe's capturedImage, native landscape-right orientation, rows downward.
struct ClassifyItem: Sendable {
    let objectId: Int
    let frameId: Int
    let bbox: [Double]

    init?(_ dict: [String: Any]) {
        guard let objectId = (dict["objectId"] as? NSNumber)?.intValue,
              let frameId = (dict["frameId"] as? NSNumber)?.intValue,
              let bbox = (dict["bbox"] as? [NSNumber])?.map(\.doubleValue), bbox.count == 4
        else { return nil }
        self.objectId = objectId
        self.frameId = frameId
        self.bbox = bbox
    }
}

/// One entry of `window.bonkNative.labels([...])`.
struct ObjectLabel: Encodable, Sendable {
    let objectId: Int
    let identifier: String
    let confidence: Float
    let model: String
}

enum Classifier {
    static let topK = 5
    static let minConfidence: Float = 0.05

    /// Crops each item's box from its keyframe and runs Apple Vision's image classifier.
    /// Blocking; call off the main thread. Items whose frame image is gone are skipped.
    static func classify(_ items: [ClassifyItem], images: KeyframeImages) -> [ObjectLabel] {
        var labels: [ObjectLabel] = []
        for item in items {
            guard let jpeg = images.jpeg(for: item.frameId),
                  let source = CGImageSourceCreateWithData(jpeg as CFData, nil),
                  let image = CGImageSourceCreateImageAtIndex(source, 0, nil),
                  let crop = crop(image, bbox: item.bbox)
            else { continue }
            let request = VNClassifyImageRequest()
            #if targetEnvironment(simulator)
            // The Simulator has no Neural Engine/GPU context for Vision ("Failed to create espresso context").
            if let cpu = try? request.supportedComputeStageDevices[.main]?.first(where: {
                if case .cpu = $0 { return true } else { return false }
            }) {
                request.setComputeDevice(cpu, for: .main)
            }
            #endif
            // Classify in the image's native (landscape-right) orientation, matching the bbox.
            let handler = VNImageRequestHandler(cgImage: crop, orientation: .up)
            guard (try? handler.perform([request])) != nil, let results = request.results else { continue }
            labels += results
                .filter { $0.confidence >= minConfidence }
                .sorted { $0.confidence > $1.confidence }
                .prefix(topK)
                .map { ObjectLabel(objectId: item.objectId, identifier: $0.identifier,
                                   confidence: $0.confidence, model: "apple-vision") }
        }
        return labels
    }

    /// bbox [x0,y0,x1,y1] normalised, top-left origin -> pixel crop (CGImage cropping is top-left too).
    static func crop(_ image: CGImage, bbox: [Double]) -> CGImage? {
        let w = Double(image.width), h = Double(image.height)
        let x0 = max(0, min(bbox[0], bbox[2])) * w, x1 = min(1, max(bbox[0], bbox[2])) * w
        let y0 = max(0, min(bbox[1], bbox[3])) * h, y1 = min(1, max(bbox[1], bbox[3])) * h
        let rect = CGRect(x: x0, y: y0, width: x1 - x0, height: y1 - y0).integral
        guard rect.width >= 8, rect.height >= 8 else { return nil }
        return image.cropping(to: rect)
    }
}
