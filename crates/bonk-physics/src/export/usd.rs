//! OpenUSD text (`.usda`) with the UsdPhysics schemas, for Isaac Sim and
//! other USD physics tools. The room is one triangle-mesh collider (static
//! meshes collide as they are); bodies are cubes.
//!
//! USD's own schemas have no cloth: fabric is a rigid body marked
//! `bonk:soft`, for the importer to replace.

use std::collections::BTreeMap;
use std::fmt::Write;

use super::{Block, World, n, notes, v3};

fn tuple(v: [f32; 3]) -> String {
    format!("({})", v3(v).replace(' ', ", "))
}

/// Quaternion turning x onto the unit vector `a`, as `(w, x, y, z)`.
fn x_to(a: [f32; 3]) -> String {
    let q = bonk_scene::math::quat_from_to([1.0, 0.0, 0.0], a);
    format!("({}, {}, {}, {})", q[3], q[0], q[1], q[2])
}

fn cube(o: &mut String, name: &str, b: &Block) {
    let _ = writeln!(
        o,
        r#"            def Cube "{name}" (prepend apiSchemas = ["PhysicsCollisionAPI"])
            {{
                double size = 2
                color3f[] primvars:displayColor = [{}]
                double3 xformOp:translate = {}
                float xformOp:rotateZ = {}
                float3 xformOp:scale = {}
                uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateZ", "xformOp:scale"]
            }}"#,
        tuple(b.rgb),
        tuple(b.center),
        n(b.yaw.to_degrees()),
        tuple(b.half)
    );
}

fn material(o: &mut String, name: &str, friction: f32, restitution: f32) {
    let _ = writeln!(
        o,
        r#"        def Material "{name}" (prepend apiSchemas = ["PhysicsMaterialAPI"])
        {{
            float physics:staticFriction = {0}
            float physics:dynamicFriction = {0}
            float physics:restitution = {1}
        }}"#,
        n(friction),
        n(restitution)
    );
}

/// The room's boxes as one mesh, a colour per face; no faces between boxes.
fn room_mesh(o: &mut String, room: &[Block]) {
    // Corner numbers have bit 0 for +x, bit 1 for +y, bit 2 for +z.
    const FACES: [[usize; 4]; 6] = [
        [0, 4, 6, 2],
        [1, 3, 7, 5],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 2, 3, 1],
        [4, 5, 7, 6],
    ];
    let (mut points, mut index, mut colours) = (String::new(), String::new(), String::new());
    let (mut n_points, mut n_faces) = (0, 0);
    for b in room {
        let mut number = [None; 8];
        for (corners, _) in FACES.iter().zip(b.hidden).filter(|(_, h)| !h) {
            for &c in corners {
                let i = *number[c].get_or_insert_with(|| {
                    let p = [0, 1, 2].map(|a| {
                        let side = if c >> a & 1 == 1 { 1.0 } else { -1.0 };
                        b.center[a] + side * b.half[a]
                    });
                    let _ = write!(points, "{}, ", tuple(p));
                    n_points += 1;
                    n_points - 1
                });
                let _ = write!(index, "{i}, ");
            }
            let _ = write!(colours, "{}, ", tuple(b.rgb));
            n_faces += 1;
        }
    }
    let trim = |s: &str| s.trim_end_matches(", ").to_string();
    let _ = writeln!(
        o,
        r#"    def Mesh "Room" (prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "MaterialBindingAPI"])
    {{
        uniform token physics:approximation = "none"
        uniform token subdivisionScheme = "none"
        rel material:binding:physics = </World/Materials/room>
        int[] faceVertexCounts = [{}]
        int[] faceVertexIndices = [{}]
        point3f[] points = [{}]
        color3f[] primvars:displayColor = [{}] (interpolation = "uniform")
    }}"#,
        trim(&"4, ".repeat(n_faces)),
        trim(&index),
        trim(&points),
        trim(&colours)
    );
}

pub fn write(w: &World) -> String {
    let mut o = String::from(
        "#usda 1.0\n(\n    defaultPrim = \"World\"\n    metersPerUnit = 1\n    kilogramsPerUnit = 1\n    upAxis = \"Z\"\n    doc = \"\"\"",
    );
    o.push_str(&notes(w).join("\n"));
    o.push_str("\"\"\"\n)\n\ndef Xform \"World\"\n{\n");
    let _ = writeln!(
        o,
        r#"    def PhysicsScene "PhysicsScene"
    {{
        vector3f physics:gravityDirection = (0, 0, -1)
        float physics:gravityMagnitude = {}
    }}
    def DistantLight "Light"
    {{
        float inputs:intensity = 1000
        float3 xformOp:rotateXYZ = (30, 20, 0)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}
    def Scope "Materials"
    {{"#,
        n(w.gravity)
    );
    material(
        &mut o,
        "room",
        w.room_material.friction,
        w.room_material.restitution,
    );
    let mats: BTreeMap<&str, (f32, f32)> = w
        .bodies
        .iter()
        .map(|b| (b.material.as_str(), (b.friction, b.restitution)))
        .collect();
    for (name, (f, r)) in &mats {
        material(&mut o, name, *f, *r);
    }
    o.push_str("    }\n");
    room_mesh(&mut o, &w.room);
    o.push_str("    def Scope \"Objects\"\n    {\n");
    for b in &w.bodies {
        let (com, i) = b.inertia();
        let filtered = if b.hang.is_some() {
            ", \"PhysicsFilteredPairsAPI\""
        } else {
            ""
        };
        let _ = writeln!(
            o,
            r#"        def Xform "{}" (prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI", "MaterialBindingAPI"{filtered}])
        {{
            float physics:mass = {}
            point3f physics:centerOfMass = {}
            rel material:binding:physics = </World/Materials/{}>
            custom string bonk:label = "{}"
            custom bool bonk:soft = {}
            custom float bonk:massStd = {}
            custom float bonk:frictionStd = {}
            double3 xformOp:translate = {}
            uniform token[] xformOpOrder = ["xformOp:translate"]"#,
            b.name,
            n(b.mass),
            tuple(com),
            b.material,
            b.label.replace(['"', '\\', '\n'], "_"),
            b.soft,
            n(b.mass_std),
            n(b.friction_std),
            tuple(b.origin)
        );
        // Only a ball's inertia is given: for the rest the importer's own,
        // from the same boxes and mass, is the same.
        if let Some(r) = b.ball {
            let _ = writeln!(
                o,
                r#"            float3 physics:diagonalInertia = ({0:e}, {0:e}, {0:e})
            def Sphere "ball" (prepend apiSchemas = ["PhysicsCollisionAPI"])
            {{
                double radius = {1}
                color3f[] primvars:displayColor = [{2}]
            }}"#,
                i[0],
                n(r),
                tuple(b.blocks.first().map_or([0.6; 3], |b| b.rgb))
            );
        } else {
            for (i, g) in b.blocks.iter().enumerate() {
                let part = if g.part.is_empty() { "part" } else { g.part };
                cube(&mut o, &format!("{part}_{i}"), g);
            }
        }
        if b.hang.is_some() {
            // Not against the room it is set in, nor the other fronts.
            let others: Vec<String> = std::iter::once("</World/Room>".to_string())
                .chain(
                    w.bodies
                        .iter()
                        .filter(|c| c.hang.is_some() && c.name != b.name)
                        .map(|c| format!("</World/Objects/{}>", c.name)),
                )
                .collect();
            let _ = writeln!(
                o,
                "            rel physics:filteredPairs = [{}]",
                others.join(", ")
            );
        }
        o.push_str("        }\n");
    }
    o.push_str("    }\n    def Scope \"Joints\"\n    {\n");
    for b in &w.bodies {
        let Some(h) = &b.hang else { continue };
        let (schema, drive, upper) = if h.slide {
            ("PhysicsPrismaticJoint", "linear", h.limit)
        } else {
            ("PhysicsRevoluteJoint", "angular", h.limit.to_degrees())
        };
        // USD drives take degrees; damping is per degree per second there.
        let damping = if h.slide {
            h.damping
        } else {
            h.damping * std::f32::consts::PI / 180.0
        };
        let _ = writeln!(
            o,
            r#"        def {schema} "{}_joint" (prepend apiSchemas = ["PhysicsDriveAPI:{drive}"])
        {{
            rel physics:body1 = </World/Objects/{}>
            uniform token physics:axis = "X"
            point3f physics:localPos0 = {}
            quatf physics:localRot0 = {}
            point3f physics:localPos1 = (0, 0, 0)
            quatf physics:localRot1 = {}
            float physics:lowerLimit = 0
            float physics:upperLimit = {}
            float drive:{drive}:physics:stiffness = 0
            float drive:{drive}:physics:damping = {damping}
            custom float bonk:jointFriction = {}
        }}"#,
            b.name,
            b.name,
            tuple(b.origin),
            x_to(h.axis),
            x_to(h.axis),
            n(upper),
            n(h.friction)
        );
    }
    o.push_str("    }\n}\n");
    o
}
