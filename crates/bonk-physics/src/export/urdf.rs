//! URDF: the room is the root link; loose things hang on `floating` joints,
//! doors on `revolute` and drawers on `prismatic` ones.
//!
//! URDF has no word for friction, softness or skipping a collision pair.
//! Friction goes in PyBullet's `<contact>`; fabric is written as a rigid
//! shape; and the room is cut away around each front, so it can move even
//! where parent and child collide. Prefer MJCF or USD where you can.

use std::fmt::Write;

use super::{Block, BodyOut, World, n, notes, v3};

fn shape(o: &mut String, b: &Block) {
    for tag in ["visual", "collision"] {
        let paint = if tag == "visual" {
            format!(
                "<material name=\"c{:02x}{:02x}{:02x}\"><color rgba=\"{} 1\"/></material>",
                (b.rgb[0] * 255.0) as u8,
                (b.rgb[1] * 255.0) as u8,
                (b.rgb[2] * 255.0) as u8,
                v3(b.rgb)
            )
        } else {
            String::new()
        };
        let _ = writeln!(
            o,
            "    <{tag}><origin xyz=\"{}\" rpy=\"0 0 {}\"/><geometry><box size=\"{}\"/></geometry>{paint}</{tag}>",
            v3(b.center),
            n(b.yaw),
            v3(b.half.map(|h| 2.0 * h))
        );
    }
}

fn link(o: &mut String, b: &BodyOut) {
    let (com, i) = b.inertia();
    let _ = writeln!(o, "  <link name=\"{}\">", b.name);
    let _ = writeln!(
        o,
        "    <inertial><origin xyz=\"{}\"/><mass value=\"{}\"/><inertia ixx=\"{:e}\" iyy=\"{:e}\" izz=\"{:e}\" ixy=\"{:e}\" ixz=\"{:e}\" iyz=\"{:e}\"/></inertial>",
        v3(com),
        n(b.mass),
        i[0],
        i[1],
        i[2],
        i[3],
        i[4],
        i[5]
    );
    let _ = writeln!(
        o,
        "    <contact><lateral_friction value=\"{}\"/></contact>",
        n(b.friction)
    );
    if let Some(r) = b.ball {
        let rgb = b.blocks.first().map_or([0.6; 3], |b| b.rgb);
        let _ = writeln!(
            o,
            "    <visual><geometry><sphere radius=\"{0}\"/></geometry><material name=\"{1}\"><color rgba=\"{2} 1\"/></material></visual>\n    <collision><geometry><sphere radius=\"{0}\"/></geometry></collision>",
            n(r),
            b.name,
            v3(rgb)
        );
    } else {
        for g in &b.blocks {
            shape(o, g);
        }
    }
    let _ = writeln!(o, "  </link>");
}

pub fn write(w: &World) -> String {
    let mut o = String::from("<?xml version=\"1.0\"?>\n<!--\n");
    for l in notes(w) {
        let _ = writeln!(o, "  {l}");
    }
    let soft: Vec<&str> = w
        .bodies
        .iter()
        .filter(|b| b.soft)
        .map(|b| b.name.as_str())
        .collect();
    if !soft.is_empty() {
        let _ = writeln!(
            o,
            "  Fabric, written as rigid because URDF has no cloth: {}.",
            soft.join(", ")
        );
    }
    let _ = writeln!(
        o,
        "-->\n<robot name=\"{}\">\n  <link name=\"room\">",
        w.name
    );
    let _ = writeln!(
        o,
        "    <contact><lateral_friction value=\"{}\"/></contact>",
        n(w.room_material.friction)
    );
    for b in &w.room {
        shape(&mut o, b);
    }
    let _ = writeln!(o, "  </link>");
    for b in &w.bodies {
        link(&mut o, b);
        let (kind, detail) = match &b.hang {
            None => ("floating", String::new()),
            Some(h) => (
                if h.slide { "prismatic" } else { "revolute" },
                format!(
                    "<axis xyz=\"{}\"/><limit lower=\"0\" upper=\"{}\" effort=\"100\" velocity=\"2\"/><dynamics damping=\"{}\" friction=\"{}\"/>",
                    v3(h.axis),
                    n(h.limit),
                    n(h.damping),
                    n(h.friction)
                ),
            ),
        };
        let _ = writeln!(
            o,
            "  <joint name=\"{0}_joint\" type=\"{kind}\"><parent link=\"room\"/><child link=\"{0}\"/><origin xyz=\"{1}\"/>{detail}</joint>",
            b.name,
            v3(b.origin)
        );
    }
    o.push_str("</robot>\n");
    o
}
