import ARKit
import Foundation

/// ARKit's scene understanding, sampled for Bonk: on LiDAR devices the reconstructed mesh labels
/// each face wall / floor / ceiling / table / seat / window / door / none. At Finish every
/// classified face becomes one point (face centre, world frame) with its class, so fusion can
/// tell structure (walls, doors, windows, ceiling) from the loose things it should segment.
///
/// File layout (`.semantic`, little-endian): "BONKSEM1", u32 count, then count × (f32 x, y, z, u8 class).
/// Classes are ARMeshClassification raw values: 0 none, 1 wall, 2 floor, 3 ceiling, 4 table,
/// 5 seat, 6 window, 7 door.
enum MeshSemantics {
    static let magic = Data("BONKSEM1".utf8)

    /// Every classified mesh face as (centre, class), from the session's current anchors.
    static func points(from anchors: [ARAnchor]) -> [(SIMD3<Float>, UInt8)] {
        var out: [(SIMD3<Float>, UInt8)] = []
        for case let mesh as ARMeshAnchor in anchors {
            let g = mesh.geometry
            guard let classes = g.classification, classes.count == g.faces.count,
                  g.faces.indexCountPerPrimitive == 3 else { continue }
            let vb = g.vertices.buffer.contents().advanced(by: g.vertices.offset)
            let fb = g.faces.buffer.contents()
            let cb = classes.buffer.contents().advanced(by: classes.offset)
            let bpi = g.faces.bytesPerIndex
            let m = mesh.transform
            func vertex(_ i: Int) -> SIMD3<Float> {
                let p = vb.advanced(by: i * g.vertices.stride).assumingMemoryBound(to: Float.self)
                let w = m * SIMD4(p[0], p[1], p[2], 1)
                return SIMD3(w.x, w.y, w.z)
            }
            func index(_ k: Int) -> Int {
                let p = fb.advanced(by: k * bpi)
                return bpi == 4 ? Int(p.assumingMemoryBound(to: UInt32.self).pointee)
                    : Int(p.assumingMemoryBound(to: UInt16.self).pointee)
            }
            out.reserveCapacity(out.count + g.faces.count)
            for f in 0..<g.faces.count {
                let c = (vertex(index(3 * f)) + vertex(index(3 * f + 1)) + vertex(index(3 * f + 2))) / 3
                let cls = cb.advanced(by: f * classes.stride).assumingMemoryBound(to: UInt8.self).pointee
                out.append((c, cls))
            }
        }
        return out
    }

    static func encode(_ points: [(SIMD3<Float>, UInt8)]) -> Data {
        var d = magic
        var n = UInt32(points.count).littleEndian
        d.append(Data(bytes: &n, count: 4))
        d.reserveCapacity(d.count + points.count * 13)
        for (p, c) in points {
            for v in [p.x, p.y, p.z] {
                var bits = v.bitPattern.littleEndian
                d.append(Data(bytes: &bits, count: 4))
            }
            d.append(c)
        }
        return d
    }
}
