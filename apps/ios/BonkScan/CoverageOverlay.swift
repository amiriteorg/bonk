import Foundation
import Metal
import RealityKit
import UIKit

/// Coverage tiles, 7 floats per tile ([x, y, z, nx, ny, nz, quality]), as the page POSTs
/// them to `bonk://app/__coverage` (raw little-endian f32). They used to arrive as a JS array in
/// a script message: ~280k NSNumbers a second, a real share of the phone's heat.
struct CoverageTiles: Sendable {
    let floats: [Float]

    init(floats: [Float]) { self.floats = floats }

    /// Raw little-endian f32 bytes.
    init(bytes: Data) {
        let n = bytes.count / 4
        var f = [Float](repeating: 0, count: n)
        _ = f.withUnsafeMutableBytes { bytes.copyBytes(to: $0) }
        floats = f.map { Float(bitPattern: $0.bitPattern.littleEndian) }
    }
}

/// Live "what have I scanned" overlay: one small translucent square per surface tile, coloured by
/// quality (red / amber / green). Good surface is only a faint green tint and every square is
/// drawn smaller than its tile, so the room stays visible and the eye goes to red and amber: the
/// places that still need a pass. (At 0.45 opacity, edge-to-edge, real scans became a wall of
/// overlapping squares that hid the room.) All tiles of one quality bucket share ONE `LowLevelMesh`, so the
/// overlay is three draw calls however many tiles there are (tens of thousands stay smooth).
/// Geometry is built off the main thread; the main actor only copies it into the mesh buffers.
@MainActor
final class CoverageOverlay {
    /// Floats per tile: [x,y,z, nx,ny,nz, q].
    nonisolated static let stride = 7
    /// Tiles float this far above the surface along their normal (metres), so they don't z-fight it.
    nonisolated static let lift: Float = 0.002
    /// Per bucket (poor, fair, good).
    nonisolated static let opacities: [Float] = [0.55, 0.32, 0.14]
    /// Squares cover this share of their tile's side, leaving a gap that shows the room.
    nonisolated static let fill: Float = 0.62
    /// q below these bounds -> red, amber; otherwise green.
    nonisolated static let bucketBounds: (Float, Float) = (0.34, 0.67)
    nonisolated static let colours: [UIColor] = [
        UIColor(red: 1.00, green: 0.23, blue: 0.19, alpha: 1),   // poor
        UIColor(red: 1.00, green: 0.74, blue: 0.18, alpha: 1),   // fair
        UIColor(red: 0.20, green: 0.86, blue: 0.40, alpha: 1),   // good
    ]

    let anchor = AnchorEntity(world: .zero)
    private var buckets: [Bucket] = []
    private var building = false
    private var pending: (tile: Float, tiles: CoverageTiles)?
    /// Bumped by `clear()` so a build that was in flight is dropped.
    private var generation = 0

    @MainActor
    private final class Bucket {
        let entity = ModelEntity()
        let material: UnlitMaterial
        var mesh: LowLevelMesh?
        var tileCapacity = 0
        init(material: UnlitMaterial) { self.material = material }
    }

    /// Packed float3 positions (4 corners per tile) for each bucket, plus bounds.
    struct Geometry: Sendable {
        var positions: [[Float]] = [[], [], []]
        var lower = [SIMD3<Float>](repeating: SIMD3(repeating: .infinity), count: 3)
        var upper = [SIMD3<Float>](repeating: SIMD3(repeating: -.infinity), count: 3)
        func tileCount(_ b: Int) -> Int { positions[b].count / 12 }
    }

    init(in arView: ARView) {
        for (colour, opacity) in zip(Self.colours, Self.opacities) {
            var material = UnlitMaterial(applyPostProcessToneMap: false)
            material.color = .init(tint: colour)
            material.blending = .transparent(opacity: .init(floatLiteral: opacity))
            material.faceCulling = .none
            // Translucent and coplanar-ish: don't let tiles hide each other in the depth buffer.
            material.writesDepth = false
            let bucket = Bucket(material: material)
            bucket.entity.isEnabled = false
            anchor.addChild(bucket.entity)
            buckets.append(bucket)
        }
        arView.scene.addAnchor(anchor)
    }

    var isVisible: Bool {
        get { anchor.isEnabled }
        set { anchor.isEnabled = newValue }
    }

    /// Replaces the overlay with a new set of tiles (latest wins; at most one build in flight).
    func update(tile: Float, tiles: CoverageTiles) {
        if building {
            pending = (tile, tiles)
            return
        }
        building = true
        let generation = self.generation
        Task.detached(priority: .userInitiated) { [weak self] in
            let geometry = Self.build(tile: tile, tiles: tiles)
            await self?.finishBuild(geometry, generation: generation)
        }
    }

    func clear() {
        generation += 1
        pending = nil
        for bucket in buckets {
            bucket.entity.isEnabled = false
            bucket.mesh?.parts.replaceAll([])
        }
    }

    private func finishBuild(_ geometry: Geometry, generation: Int) {
        building = false
        if generation == self.generation {
            for (b, bucket) in buckets.enumerated() {
                upload(geometry, bucket: b, into: bucket)
            }
        }
        if let next = pending {
            pending = nil
            update(tile: next.tile, tiles: next.tiles)
        }
    }

    private func upload(_ geometry: Geometry, bucket b: Int, into bucket: Bucket) {
        let count = geometry.tileCount(b)
        guard count > 0 else {
            bucket.entity.isEnabled = false
            bucket.mesh?.parts.replaceAll([])
            return
        }
        if bucket.mesh == nil || bucket.tileCapacity < count {
            // Grow with headroom so a growing scan doesn't reallocate every message.
            let capacity = max(4096, count + count / 2)
            guard let mesh = Self.makeMesh(tileCapacity: capacity),
                  let resource = try? MeshResource(from: mesh) else { return }
            bucket.mesh = mesh
            bucket.tileCapacity = capacity
            bucket.entity.model = ModelComponent(mesh: resource, materials: [bucket.material])
        }
        guard let mesh = bucket.mesh else { return }
        geometry.positions[b].withUnsafeBytes { src in
            mesh.withUnsafeMutableBytes(bufferIndex: 0) { dst in
                dst.baseAddress?.copyMemory(from: src.baseAddress!, byteCount: min(src.count, dst.count))
            }
        }
        mesh.parts.replaceAll([
            LowLevelMesh.Part(indexOffset: 0, indexCount: count * 6, topology: .triangle, materialIndex: 0,
                              bounds: BoundingBox(min: geometry.lower[b], max: geometry.upper[b])),
        ])
        bucket.entity.isEnabled = true
    }

    /// float3 positions only (the material is unlit), uint32 indices. The index buffer is the same
    /// two-triangles-per-quad pattern for every tile, so it is written once here, for the whole capacity.
    private static func makeMesh(tileCapacity: Int) -> LowLevelMesh? {
        let descriptor = LowLevelMesh.Descriptor(
            vertexCapacity: tileCapacity * 4,
            vertexAttributes: [.init(semantic: .position, format: .float3, offset: 0)],
            vertexLayouts: [.init(bufferIndex: 0, bufferStride: 12)],
            indexCapacity: tileCapacity * 6,
            indexType: .uint32)
        guard let mesh = try? LowLevelMesh(descriptor: descriptor) else { return nil }
        mesh.withUnsafeMutableIndices { raw in
            let indices = raw.bindMemory(to: UInt32.self)
            for t in 0..<tileCapacity {
                let v = UInt32(t * 4), i = t * 6
                indices[i] = v; indices[i + 1] = v + 1; indices[i + 2] = v + 2
                indices[i + 3] = v; indices[i + 4] = v + 2; indices[i + 5] = v + 3
            }
        }
        return mesh
    }

    /// Background: tiles -> one quad per tile (side `tile`, centred on the point, facing the normal,
    /// lifted along it), sorted into the three quality buckets.
    nonisolated static func build(tile: Float, tiles: CoverageTiles) -> Geometry {
        let numbers = tiles.floats
        let count = numbers.count / stride
        let half = (tile.isFinite && tile > 0 ? tile : 0.03) / 2 * fill
        var g = Geometry()
        for b in 0..<3 { g.positions[b].reserveCapacity(count * 12 / 2) }
        func put(_ c: SIMD3<Float>, _ b: Int) {
            g.positions[b].append(c.x); g.positions[b].append(c.y); g.positions[b].append(c.z)
            g.lower[b] = simd_min(g.lower[b], c)
            g.upper[b] = simd_max(g.upper[b], c)
        }
        var v = [Float](repeating: 0, count: stride)
        for t in 0..<count {
            for k in 0..<stride {
                v[k] = numbers[t * stride + k]
            }
            let p = SIMD3(v[0], v[1], v[2])
            var n = SIMD3(v[3], v[4], v[5])
            let q = v[6]
            guard p.x.isFinite, p.y.isFinite, p.z.isFinite else { continue }
            let len = simd_length(n)
            n = len.isFinite && len > 1e-6 ? n / len : SIMD3(0, 1, 0)
            // Tangent frame with t × b = n, so the quad winds counter-clockwise seen from the normal side.
            let helper: SIMD3<Float> = abs(n.y) < 0.9 ? SIMD3(0, 1, 0) : SIMD3(1, 0, 0)
            let tu = simd_normalize(simd_cross(helper, n)) * half
            let tv = simd_cross(n, tu)
            let c = p + n * lift
            let b = q.isFinite ? (q < bucketBounds.0 ? 0 : q < bucketBounds.1 ? 1 : 2) : 0
            put(c - tu - tv, b); put(c + tu - tv, b); put(c + tu + tv, b); put(c - tu + tv, b)
        }
        return g
    }
}
