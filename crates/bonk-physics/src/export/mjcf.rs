//! MuJoCo XML. Loads as it is, or into a robot's model with `<include>`.

use std::fmt::Write;

use super::{Block, World, n, notes, v3};

fn geom(out: &mut String, pad: &str, class: &str, b: &Block, extra: &str) {
    let turn = if b.yaw == 0.0 {
        String::new()
    } else {
        format!(" euler=\"0 0 {}\"", n(b.yaw))
    };
    let _ = writeln!(
        out,
        "{pad}<geom class=\"{class}\" type=\"box\" pos=\"{}\"{turn} size=\"{}\" rgba=\"{} 1\"{extra}/>",
        v3(b.center),
        v3(b.half),
        v3(b.rgb)
    );
}

pub fn write(w: &World) -> String {
    let mut o = String::new();
    let _ = writeln!(o, "<mujoco model=\"{}\">", w.name);
    let _ = writeln!(o, "  <!--");
    for l in notes(w) {
        let _ = writeln!(o, "    {l}");
    }
    o.push_str(
        "    With MuJoCo 4.2 or later, <flag sleep=\"enable\"/> inside <option> makes a\n    settled scene almost free to step.\n  -->\n",
    );
    let _ = writeln!(
        o,
        r#"  <compiler angle="radian" autolimits="true"/>
  <option gravity="0 0 -{}" timestep="0.002" integrator="implicitfast"/>
  <visual><headlight ambient="0.45 0.45 0.45" diffuse="0.5 0.5 0.5"/></visual>
  <default>
    <default class="bonk_room"><geom friction="{}"/></default>
    <default class="bonk_loose"><geom condim="4"/></default>
    <default class="bonk_front"><geom condim="4"/></default>
  </default>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" directional="true"/>
    <body name="room">"#,
        n(w.gravity),
        n(w.room_material.friction)
    );
    for b in &w.room {
        geom(&mut o, "      ", "bonk_room", b, "");
    }
    let _ = writeln!(o, "    </body>");
    for b in &w.bodies {
        if let Some(s) = &b.sheet {
            let mut lo = f32::MAX;
            for p in &s.points {
                lo = lo.min(p[2]);
            }
            let points: Vec<String> = s.points.iter().map(|p| v3(*p)).collect();
            let tris: Vec<String> = s
                .triangles
                .iter()
                .map(|t| format!("{} {} {}", t[0], t[1], t[2]))
                .collect();
            let _ = writeln!(
                o,
                r#"    <!-- {}: cloth, edges held at their scanned length -->
    <flexcomp name="{}" type="direct" dim="2" pos="{}" radius="0.004" mass="{}" rgba="{} 1"
              point="{}"
              element="{}">
      <edge equality="true" damping="0.01"/>
      <contact selfcollide="none" condim="3" friction="{}"/>
    </flexcomp>"#,
                b.label,
                b.name,
                v3(b.origin),
                n(b.mass),
                v3(b.blocks.first().map_or([0.6; 3], |b| b.rgb)),
                points.join(" "),
                tris.join(" "),
                n(b.friction)
            );
            continue;
        }
        let _ = writeln!(o, "    <body name=\"{}\" pos=\"{}\">", b.name, v3(b.origin));
        let class = match &b.hang {
            None => {
                let _ = writeln!(o, "      <freejoint name=\"{}_free\"/>", b.name);
                "bonk_loose"
            }
            Some(h) => {
                let _ = writeln!(
                    o,
                    "      <joint name=\"{}_joint\" type=\"{}\" axis=\"{}\" range=\"0 {}\" damping=\"{}\" frictionloss=\"{}\"/>",
                    b.name,
                    if h.slide { "slide" } else { "hinge" },
                    v3(h.axis),
                    n(h.limit),
                    n(h.damping),
                    n(h.friction)
                );
                "bonk_front"
            }
        };
        let friction = format!(" friction=\"{}\"", n(b.friction));
        if let Some(r) = b.ball {
            // Rolling friction, or a ball on a level floor never stops.
            let _ = writeln!(
                o,
                "      <geom class=\"{class}\" type=\"sphere\" size=\"{}\" mass=\"{}\" rgba=\"{} 1\" condim=\"6\" friction=\"{} 0.005 0.0005\"/>",
                n(r),
                b.mass,
                v3(b.blocks.first().map_or([0.6; 3], |b| b.rgb)),
                n(b.friction)
            );
        } else {
            let total: f32 = b.blocks.iter().map(Block::volume).sum();
            for (i, g) in b.blocks.iter().enumerate() {
                let name = if g.part.is_empty() {
                    String::new()
                } else {
                    format!(" name=\"{}_{}_{i}\"", b.name, g.part)
                };
                let extra = format!("{name} mass=\"{}\"{friction}", b.mass * g.volume() / total);
                geom(&mut o, "      ", class, g, &extra);
            }
        }
        if b.hang.is_some()
            && let Some(h) = b.blocks.iter().find(|b| b.part == "handle")
        {
            let _ = writeln!(
                o,
                "      <site name=\"{}_grasp\" pos=\"{}\" size=\"0.005\"/>",
                b.name,
                v3(h.center)
            );
        }
        let _ = writeln!(o, "    </body>");
    }
    let _ = writeln!(o, "  </worldbody>");
    let fronts: Vec<_> = w.bodies.iter().filter(|b| b.hang.is_some()).collect();
    if !fronts.is_empty() {
        let _ = writeln!(o, "  <contact>");
        for (i, b) in fronts.iter().enumerate() {
            let _ = writeln!(o, "    <exclude body1=\"room\" body2=\"{}\"/>", b.name);
            for c in &fronts[i + 1..] {
                let _ = writeln!(
                    o,
                    "    <exclude body1=\"{}\" body2=\"{}\"/>",
                    b.name, c.name
                );
            }
        }
        let _ = writeln!(o, "  </contact>");
    }
    let _ = writeln!(
        o,
        "  <!-- Per body: mass, its std (kg), friction, its std. For domain randomisation. -->\n  <custom>"
    );
    for b in &w.bodies {
        let _ = writeln!(
            o,
            "    <numeric name=\"{}_prior\" data=\"{} {} {} {}\"/>",
            b.name,
            n(b.mass),
            n(b.mass_std),
            n(b.friction),
            n(b.friction_std)
        );
        let _ = writeln!(
            o,
            "    <text name=\"{}_material\" data=\"{}\"/>",
            b.name, b.material
        );
    }
    let _ = writeln!(o, "  </custom>\n</mujoco>");
    o
}
