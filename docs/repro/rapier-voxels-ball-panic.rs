use rapier3d::prelude::*;
use rapier3d::math::{IVector, Vector, Pose};
fn main() {
    for mode in ["voxels", "compound", "separate", "trimesh-heightfield"] {
        let r = std::panic::catch_unwind(|| {
            let mut w = PhysicsWorld::new();
            match mode {
                "voxels" => { let mut keys = vec![]; for x in -20..20 { for z in -20..20 { keys.push(IVector::new(x, 0, z)); } }
                    w.insert_collider(ColliderBuilder::voxels(Vector::splat(0.02), &keys).build(), None); }
                "compound" => { let mut parts = vec![]; for x in -20..20 { parts.push((Pose::from_translation(Vector::new(x as f32*0.02+0.01, 0.01, 0.0)), SharedShape::cuboid(0.01, 0.01, 0.4))); }
                    w.insert_collider(ColliderBuilder::compound(parts).build(), None); }
                "separate" => { for x in -20..20 { w.insert_collider(ColliderBuilder::cuboid(0.01, 0.01, 0.4).translation(Vector::new(x as f32*0.02+0.01, 0.01, 0.0)).build(), None); } }
                _ => { w.insert_collider(ColliderBuilder::cuboid(0.4, 0.01, 0.4).translation(Vector::new(0.0,0.01,0.0)).build(), None); }
            }
            for i in 0..2 {
                let h = w.insert_body(RigidBodyBuilder::dynamic().translation(Vector::new(0.03 * (i%5) as f32, 0.3 + 0.07*(i/5) as f32, 0.0)).ccd_enabled(true).build());
                w.insert_collider(ColliderBuilder::ball(0.03).contact_skin(0.0).build(), Some(h));
            }
            for _ in 0..400 { w.step(); }
        });
        println!("{mode}: {}", if r.is_ok() { "ok" } else { "PANIC" });
    }
}
