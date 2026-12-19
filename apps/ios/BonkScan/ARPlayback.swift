import RealityKit
import UIKit

/// Draws the web side's physics bodies into the camera view ("Play in AR").
/// The twin lives in ARKit's own gravity-aligned world frame, so each instance's
/// pose is used as-is under a world-origin anchor.
@MainActor
final class ARPlayback {
    /// Floats per instance: [px,py,pz,kind, hx,hy,hz,shadowY, qx,qy,qz,qw, r,g,b,a].
    static let stride = 16

    let anchor = AnchorEntity(world: .zero)
    private var pool: [ModelEntity] = []
    private var shapes: [ShapeKey?] = []
    private var colours: [ColourKey?] = []
    private var meshes: [ShapeKey: MeshResource] = [:]
    private var materials: [ColourKey: PhysicallyBasedMaterial] = [:]

    private struct ShapeKey: Hashable {
        let kind: Int
        let size: SIMD3<Int32>   // half extents in 0.1 mm, so float noise doesn't rebuild meshes
    }
    private struct ColourKey: Hashable { let rgba: SIMD4<UInt8> }

    init(in arView: ARView) {
        arView.scene.addAnchor(anchor)
        anchor.isEnabled = false
    }

    var isActive: Bool {
        get { anchor.isEnabled }
        set { anchor.isEnabled = newValue }
    }

    /// Applies one `{type:"ar", instances}` message. Latest wins; pooled entities beyond
    /// the current count are disabled.
    func apply(_ v: [Float]) {
        let count = v.count / Self.stride
        while pool.count < count {
            let entity = ModelEntity()
            entity.components.set(GroundingShadowComponent(castsShadow: true))
            anchor.addChild(entity)
            pool.append(entity)
            shapes.append(nil)
            colours.append(nil)
        }
        for i in 0..<count {
            let b = i * Self.stride
            let entity = pool[i]
            let half = SIMD3(v[b + 4], v[b + 5], v[b + 6])
            let scaledHalf: SIMD3<Float> = (half * 10_000).rounded(.toNearestOrAwayFromZero)
            let shape = ShapeKey(kind: Int(v[b + 3]), size: SIMD3<Int32>(scaledHalf))
            let rgba = SIMD4<Float>(v[b + 12], v[b + 13], v[b + 14], v[b + 15])
            let rgba255: SIMD4<Float> = (rgba.clamped(lowerBound: .zero, upperBound: .one) * 255)
                .rounded(.toNearestOrAwayFromZero)
            let colour = ColourKey(rgba: SIMD4<UInt8>(rgba255))
            if shapes[i] != shape || colours[i] != colour {
                entity.model = ModelComponent(mesh: mesh(shape, half: half), materials: [material(colour)])
                shapes[i] = shape
                colours[i] = colour
            }
            entity.transform = Transform(
                scale: .one,
                rotation: simd_quatf(ix: v[b + 8], iy: v[b + 9], iz: v[b + 10], r: v[b + 11]),
                translation: SIMD3(v[b], v[b + 1], v[b + 2]))
            entity.isEnabled = true
        }
        for i in count..<pool.count where pool[i].isEnabled {
            pool[i].isEnabled = false
        }
    }

    func clear() { apply([]) }

    private func mesh(_ key: ShapeKey, half: SIMD3<Float>) -> MeshResource {
        if let cached = meshes[key] { return cached }
        let mesh: MeshResource
        switch key.kind {
        case 1: mesh = .generateBox(size: half * 2)
        case 3: mesh = .generateCylinder(height: half.y * 2, radius: half.x)
        default: mesh = .generateSphere(radius: half.x)   // 0 = sphere; unknown kinds fall back to it
        }
        meshes[key] = mesh
        return mesh
    }

    /// Physically based, so ARKit's environment probes (environmentTexturing = .automatic) light and
    /// reflect the room on the bodies. Bright neutral greys are drawn as polished steel.
    private func material(_ key: ColourKey) -> PhysicallyBasedMaterial {
        if let cached = materials[key] { return cached }
        let c = SIMD4<Float>(key.rgba) / 255
        let rgb = SIMD3(c.x, c.y, c.z)
        let steel = rgb.min() > 0.6 && rgb.max() - rgb.min() < 0.08
        var material = PhysicallyBasedMaterial()
        material.baseColor = .init(tint: UIColor(red: CGFloat(c.x), green: CGFloat(c.y), blue: CGFloat(c.z), alpha: 1))
        material.roughness = .init(floatLiteral: steel ? 0.25 : 0.55)
        material.metallic = .init(floatLiteral: steel ? 0.8 : 0)
        if c.w < 0.999 {
            material.blending = .transparent(opacity: .init(floatLiteral: c.w))
        }
        materials[key] = material
        return material
    }
}
