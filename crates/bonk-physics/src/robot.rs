//! Robots in the twin: URDF → Rapier multibodies with motors and sensors.
//!
//! Supported URDF: links with `<inertial><mass>`, `<collision>`/`<visual>`
//! (box, cylinder, sphere; `<origin xyz rpy>`; materials by name or inline
//! rgba), joints `revolute | continuous | prismatic | fixed` with
//! `<origin>`, `<axis>`, `<limit lower upper effort velocity>`.
//! Meshes are not loaded (GAPS.md): give links primitive collision shapes.
//!
//! Bonk extensions (other URDF tools ignore unknown tags):
//! - `<bonk_lidar name link xyz rpy rays fov range/>` planar scan in the
//!   sensor's x–y plane, ±fov/2 about +z (rays=1, fov=0: a rangefinder on +x);
//! - `<bonk_camera name link xyz rpy width height fov range/>` depth image
//!   looking along the sensor's +x (image right = −y, up = +z);
//! - `<bonk_imu name link/>` gyro + accelerometer (specific force, body frame);
//! - `<bonk_rotor link xyz dir max_thrust torque_ratio/>` thrust along the
//!   link's +z, reaction torque −dir·ratio·thrust about +z;
//! - `<bonk_friction link collision value/>` per-collider friction;
//! - `<bonk_fixed_base/>` bolt the root link to the world.
//!
//! URDF is z-up; the world is y-up. A robot placed with yaw ψ maps URDF
//! x → world (cos ψ, 0, −sin ψ), URDF z → world +y.

use std::collections::{HashMap, HashSet};

use bonk_scene::math::{
    Quat, Vec3, add, dot, normalize, quat_conj, quat_from_axis_angle, quat_from_to, quat_mul,
    quat_rotate, scale, sub,
};
use rapier3d::math::{Pose, Rotation, Vector};
use rapier3d::prelude::*;
use serde::{Deserialize, Serialize};

use crate::{PhysicsScene, v};

pub const ROVER_URDF: &str = include_str!("../../../robots/rover.urdf");
pub const ARM_URDF: &str = include_str!("../../../robots/arm.urdf");
pub const DRONE_URDF: &str = include_str!("../../../robots/drone.urdf");

/// Built-in robot by name.
pub fn builtin(name: &str) -> Option<&'static str> {
    match name {
        "rover" => Some(ROVER_URDF),
        "arm" => Some(ARM_URDF),
        "drone" => Some(DRONE_URDF),
        _ => None,
    }
}

// ------------------------------------------------------------------ spec

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GeomShape {
    Box([f32; 3]),
    Cylinder { radius: f32, length: f32 },
    Sphere(f32),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Tf {
    pub pos: Vec3,
    pub rot: Quat,
}

impl Tf {
    pub const IDENTITY: Tf = Tf {
        pos: [0.0; 3],
        rot: [0.0, 0.0, 0.0, 1.0],
    };

    pub fn mul(&self, o: &Tf) -> Tf {
        Tf {
            pos: add(self.pos, quat_rotate(self.rot, o.pos)),
            rot: quat_mul(self.rot, o.rot),
        }
    }

    pub fn inverse(&self) -> Tf {
        let r = quat_conj(self.rot);
        Tf {
            pos: scale(quat_rotate(r, self.pos), -1.0),
            rot: r,
        }
    }

    pub fn point(&self, p: Vec3) -> Vec3 {
        add(self.pos, quat_rotate(self.rot, p))
    }

    fn pose(&self) -> Pose {
        let [x, y, z, w] = self.rot;
        Pose::from_parts(v(self.pos), Rotation::from_xyzw(x, y, z, w).normalize())
    }
}

#[derive(Debug, Clone)]
pub struct Geom {
    pub name: Option<String>,
    pub shape: GeomShape,
    pub origin: Tf,
    pub rgba: [f32; 4],
}

#[derive(Debug, Clone)]
pub struct LinkSpec {
    pub name: String,
    pub mass: f32,
    pub collisions: Vec<Geom>,
    pub visuals: Vec<Geom>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JointKind {
    Revolute,
    Continuous,
    Prismatic,
    Fixed,
}

#[derive(Debug, Clone)]
pub struct JointSpec {
    pub name: String,
    pub kind: JointKind,
    pub parent: String,
    pub child: String,
    pub origin: Tf,
    pub axis: Vec3,
    pub limits: Option<[f32; 2]>,
    pub effort: f32,
    pub velocity: f32,
}

#[derive(Debug, Clone)]
pub struct SensorSpec {
    pub name: String,
    pub link: String,
    pub origin: Tf,
    pub kind: SensorKind,
}

#[derive(Debug, Clone, Copy)]
pub enum SensorKind {
    Lidar {
        rays: u32,
        fov: f32,
        range: f32,
    },
    Camera {
        width: u32,
        height: u32,
        fov: f32,
        range: f32,
    },
    Imu,
}

#[derive(Debug, Clone)]
pub struct RotorSpec {
    pub link: String,
    pub pos: Vec3,
    pub dir: f32,
    pub max_thrust: f32,
    pub torque_ratio: f32,
}

#[derive(Debug, Clone)]
pub struct RobotSpec {
    pub name: String,
    pub links: Vec<LinkSpec>,
    pub joints: Vec<JointSpec>,
    pub sensors: Vec<SensorSpec>,
    pub rotors: Vec<RotorSpec>,
    pub friction: Vec<(String, String, f32)>,
    pub fixed_base: bool,
}

fn floats(s: &str) -> Result<Vec<f32>, String> {
    s.split_whitespace()
        .map(|t| t.parse::<f32>().map_err(|_| format!("bad number {t:?}")))
        .collect()
}

fn vec3_attr(n: roxmltree::Node, attr: &str, default: Vec3) -> Result<Vec3, String> {
    match n.attribute(attr) {
        None => Ok(default),
        Some(s) => {
            let f = floats(s)?;
            if f.len() != 3 {
                return Err(format!("{attr}=\"{s}\" needs 3 numbers"));
            }
            Ok([f[0], f[1], f[2]])
        }
    }
}

fn f_attr(n: roxmltree::Node, attr: &str, default: f32) -> Result<f32, String> {
    n.attribute(attr).map_or(Ok(default), |s| {
        s.trim().parse().map_err(|_| format!("bad {attr}={s:?}"))
    })
}

/// URDF rpy (fixed-axis roll, pitch, yaw): R = Rz(y) Ry(p) Rx(r).
pub fn rpy(r: f32, p: f32, y: f32) -> Quat {
    quat_mul(
        quat_from_axis_angle([0.0, 0.0, 1.0], y),
        quat_mul(
            quat_from_axis_angle([0.0, 1.0, 0.0], p),
            quat_from_axis_angle([1.0, 0.0, 0.0], r),
        ),
    )
}

fn origin_of(n: roxmltree::Node) -> Result<Tf, String> {
    let Some(o) = n.children().find(|c| c.has_tag_name("origin")) else {
        return Ok(Tf::IDENTITY);
    };
    tf_attrs(o)
}

fn tf_attrs(o: roxmltree::Node) -> Result<Tf, String> {
    let xyz = vec3_attr(o, "xyz", [0.0; 3])?;
    let r = vec3_attr(o, "rpy", [0.0; 3])?;
    Ok(Tf {
        pos: xyz,
        rot: rpy(r[0], r[1], r[2]),
    })
}

fn geom_of(
    n: roxmltree::Node,
    materials: &HashMap<String, [f32; 4]>,
) -> Result<Option<Geom>, String> {
    let Some(g) = n.children().find(|c| c.has_tag_name("geometry")) else {
        return Ok(None);
    };
    let shape = if let Some(b) = g.children().find(|c| c.has_tag_name("box")) {
        GeomShape::Box(vec3_attr(b, "size", [0.1; 3])?)
    } else if let Some(c) = g.children().find(|c| c.has_tag_name("cylinder")) {
        GeomShape::Cylinder {
            radius: f_attr(c, "radius", 0.05)?,
            length: f_attr(c, "length", 0.1)?,
        }
    } else if let Some(s) = g.children().find(|c| c.has_tag_name("sphere")) {
        GeomShape::Sphere(f_attr(s, "radius", 0.05)?)
    } else if g.children().any(|c| c.has_tag_name("mesh")) {
        return Err(
            "mesh geometry is not supported yet: use box, cylinder or sphere collision shapes"
                .into(),
        );
    } else {
        return Ok(None);
    };
    let mut rgba = [0.7, 0.7, 0.72, 1.0];
    if let Some(m) = n.children().find(|c| c.has_tag_name("material")) {
        if let Some(c) = m.children().find(|c| c.has_tag_name("color")) {
            let f = floats(c.attribute("rgba").unwrap_or("0.7 0.7 0.7 1"))?;
            if f.len() == 4 {
                rgba = [f[0], f[1], f[2], f[3]];
            }
        } else if let Some(c) = m.attribute("name").and_then(|name| materials.get(name)) {
            rgba = *c;
        }
    }
    Ok(Some(Geom {
        name: n.attribute("name").map(String::from),
        shape,
        origin: origin_of(n)?,
        rgba,
    }))
}

pub fn parse_urdf(text: &str) -> Result<RobotSpec, String> {
    let doc = roxmltree::Document::parse(text).map_err(|e| format!("urdf: {e}"))?;
    let root = doc.root_element();
    if !root.has_tag_name("robot") {
        return Err("urdf: root element must be <robot>".into());
    }
    let mut materials = HashMap::new();
    for m in root.children().filter(|c| c.has_tag_name("material")) {
        if let (Some(name), Some(c)) = (
            m.attribute("name"),
            m.children().find(|c| c.has_tag_name("color")),
        ) {
            let f = floats(c.attribute("rgba").unwrap_or(""))?;
            if f.len() == 4 {
                materials.insert(name.to_string(), [f[0], f[1], f[2], f[3]]);
            }
        }
    }
    let mut spec = RobotSpec {
        name: root.attribute("name").unwrap_or("robot").to_string(),
        links: Vec::new(),
        joints: Vec::new(),
        sensors: Vec::new(),
        rotors: Vec::new(),
        friction: Vec::new(),
        fixed_base: false,
    };
    for n in root.children().filter(|c| c.is_element()) {
        let tag = n.tag_name().name();
        let name = || {
            n.attribute("name")
                .map(String::from)
                .ok_or_else(|| format!("<{tag}> needs a name"))
        };
        let link = || {
            n.attribute("link")
                .map(String::from)
                .ok_or_else(|| format!("<{tag}> needs link=\"…\""))
        };
        match tag {
            "link" => {
                let mass = n
                    .children()
                    .find(|c| c.has_tag_name("inertial"))
                    .and_then(|i| i.children().find(|c| c.has_tag_name("mass")))
                    .map(|m| f_attr(m, "value", 0.1))
                    .transpose()?
                    .unwrap_or(0.1)
                    .max(0.001);
                let mut l = LinkSpec {
                    name: name()?,
                    mass,
                    collisions: Vec::new(),
                    visuals: Vec::new(),
                };
                for c in n.children().filter(|c| c.has_tag_name("collision")) {
                    l.collisions.extend(geom_of(c, &materials)?);
                }
                for c in n.children().filter(|c| c.has_tag_name("visual")) {
                    l.visuals.extend(geom_of(c, &materials)?);
                }
                spec.links.push(l);
            }
            "joint" => {
                let kind = match n.attribute("type").unwrap_or("") {
                    "revolute" => JointKind::Revolute,
                    "continuous" => JointKind::Continuous,
                    "prismatic" => JointKind::Prismatic,
                    "fixed" => JointKind::Fixed,
                    t => return Err(format!("joint type {t:?} is not supported")),
                };
                let child_attr = |t: &str| {
                    n.children()
                        .find(|c| c.has_tag_name(t))
                        .and_then(|c| c.attribute("link"))
                        .map(String::from)
                        .ok_or_else(|| format!("joint needs <{t} link=…>"))
                };
                let axis = n
                    .children()
                    .find(|c| c.has_tag_name("axis"))
                    .map(|a| vec3_attr(a, "xyz", [1.0, 0.0, 0.0]))
                    .transpose()?;
                let lim = n.children().find(|c| c.has_tag_name("limit"));
                let limits = match (kind, lim) {
                    (JointKind::Revolute | JointKind::Prismatic, Some(l)) => {
                        Some([f_attr(l, "lower", 0.0)?, f_attr(l, "upper", 0.0)?])
                    }
                    _ => None,
                };
                spec.joints.push(JointSpec {
                    name: name()?,
                    kind,
                    parent: child_attr("parent")?,
                    child: child_attr("child")?,
                    origin: origin_of(n)?,
                    axis: normalize(axis.unwrap_or([1.0, 0.0, 0.0])),
                    limits,
                    effort: lim
                        .map(|l| f_attr(l, "effort", 10.0))
                        .transpose()?
                        .unwrap_or(10.0),
                    velocity: lim
                        .map(|l| f_attr(l, "velocity", 5.0))
                        .transpose()?
                        .unwrap_or(5.0),
                });
            }
            "bonk_lidar" | "bonk_camera" | "bonk_imu" => {
                let kind = match tag {
                    "bonk_lidar" => SensorKind::Lidar {
                        rays: f_attr(n, "rays", 180.0)? as u32,
                        fov: f_attr(n, "fov", std::f32::consts::TAU)?,
                        range: f_attr(n, "range", 6.0)?,
                    },
                    "bonk_camera" => SensorKind::Camera {
                        width: f_attr(n, "width", 32.0)? as u32,
                        height: f_attr(n, "height", 24.0)? as u32,
                        fov: f_attr(n, "fov", 1.2)?,
                        range: f_attr(n, "range", 5.0)?,
                    },
                    _ => SensorKind::Imu,
                };
                spec.sensors.push(SensorSpec {
                    name: name()?,
                    link: link()?,
                    origin: tf_attrs(n)?,
                    kind,
                });
            }
            "bonk_rotor" => spec.rotors.push(RotorSpec {
                link: link()?,
                pos: vec3_attr(n, "xyz", [0.0; 3])?,
                dir: f_attr(n, "dir", 1.0)?.signum(),
                max_thrust: f_attr(n, "max_thrust", 2.0)?,
                torque_ratio: f_attr(n, "torque_ratio", 0.016)?,
            }),
            "bonk_friction" => spec.friction.push((
                link()?,
                n.attribute("collision").unwrap_or("").to_string(),
                f_attr(n, "value", 0.5)?,
            )),
            "bonk_fixed_base" => spec.fixed_base = true,
            _ => {}
        }
    }
    if spec.links.is_empty() {
        return Err("urdf: no links".into());
    }
    let names: HashSet<&str> = spec.links.iter().map(|l| l.name.as_str()).collect();
    for j in &spec.joints {
        for l in [&j.parent, &j.child] {
            if !names.contains(l.as_str()) {
                return Err(format!("joint {} references unknown link {l}", j.name));
            }
        }
    }
    for s in &spec.sensors {
        if !names.contains(s.link.as_str()) {
            return Err(format!("sensor {} is on unknown link {}", s.name, s.link));
        }
    }
    Ok(spec)
}

// ------------------------------------------------------------------ runtime

#[derive(Debug, Clone)]
struct Link {
    name: String,
    body: RigidBodyHandle,
    visuals: Vec<Geom>,
}

#[derive(Debug, Clone)]
struct Joint {
    spec: JointSpec,
    handle: Option<MultibodyJointHandle>,
    parent: RigidBodyHandle,
    child: RigidBodyHandle,
    f1: Tf,
    f2: Tf,
    /// Unwrapped angle for continuous joints.
    last_angle: f32,
    turns: f32,
}

#[derive(Debug, Clone)]
struct Sensor {
    spec: SensorSpec,
    body: RigidBodyHandle,
}

#[derive(Debug, Clone)]
struct Rotor {
    spec: RotorSpec,
    body: RigidBodyHandle,
    thrust: f32,
}

#[derive(Debug, Clone)]
pub struct Robot {
    pub name: String,
    pub kind: String,
    links: Vec<Link>,
    joints: Vec<Joint>,
    sensors: Vec<Sensor>,
    rotors: Vec<Rotor>,
    bodies: HashSet<RigidBodyHandle>,
    root: RigidBodyHandle,
    prev_linvel: Vec3,
    accel_world: Vec3,
    /// Onboard flight controller (rotor robots given a setpoint).
    flight: Option<crate::controllers::DroneHover>,
}

/// One command for one joint.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JointCommand {
    /// Target angle (rad) or position (m), PD-controlled within the effort limit.
    Position(f32),
    /// Target velocity (rad/s or m/s) within the effort limit.
    Velocity(f32),
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RobotAction {
    #[serde(default)]
    pub joints: HashMap<String, JointCommand>,
    /// Per-rotor thrust in newtons (clamped to `max_thrust`).
    #[serde(default)]
    pub rotors: Vec<f32>,
    /// Goals for the onboard flight controller instead of raw thrusts.
    #[serde(default)]
    pub setpoint: Option<Setpoint>,
}

/// Goals for the onboard flight controller, which runs every physics step
/// like a real flight controller's inner loop: your code only says where to
/// go, at whatever rate it likes. Raw `rotors` remain available.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Setpoint {
    /// Hold this world position (m).
    #[serde(default)]
    pub position: Option<Vec3>,
    /// Move at this world velocity (m/s).
    #[serde(default)]
    pub velocity: Option<Vec3>,
}

#[derive(Debug, Clone, Serialize)]
pub struct JointState {
    pub position: f32,
    pub velocity: f32,
    pub kind: JointKind,
    pub limits: Option<[f32; 2]>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BaseState {
    /// World frame (+Y up).
    pub position: Vec3,
    /// World-from-base quaternion `[x, y, z, w]` (base axes are the URDF axes).
    pub orientation: Quat,
    pub linear_velocity: Vec3,
    pub angular_velocity: Vec3,
    /// Heading: angle of the base's URDF +x in the world x–z plane (rad, CCW seen from above).
    pub yaw: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImuState {
    /// Angular velocity in the IMU link frame (rad/s).
    pub gyro: Vec3,
    /// Specific force in the IMU link frame (m/s²); reads +9.81 on z when level and still.
    pub accel: Vec3,
}

#[derive(Debug, Clone, Serialize)]
pub struct CameraImage {
    pub width: u32,
    pub height: u32,
    /// Row-major metres along each pixel ray; `range` where nothing is hit.
    pub depth: Vec<f32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct RobotObs {
    pub name: String,
    pub kind: String,
    pub base: BaseState,
    pub joints: std::collections::BTreeMap<String, JointState>,
    pub imu: std::collections::BTreeMap<String, ImuState>,
    pub lidar: std::collections::BTreeMap<String, Vec<f32>>,
    pub camera: std::collections::BTreeMap<String, CameraImage>,
    pub rotors: Vec<f32>,
}

/// World frame from URDF frame for a robot facing `yaw`.
fn world_from_urdf(yaw: f32) -> Quat {
    quat_mul(
        quat_from_axis_angle([0.0, 1.0, 0.0], yaw),
        quat_from_axis_angle([1.0, 0.0, 0.0], -std::f32::consts::FRAC_PI_2),
    )
}

const ROBOT_GROUP: Group = Group::GROUP_3;

/// Position-motor PD (acceleration-based: rad/s² per rad and per rad/s).
/// Stiff enough that a desk arm sags < 0.03 rad under gravity at full reach.
const POS_STIFFNESS: f32 = 4000.0;
const POS_DAMPING: f32 = 120.0;
/// Velocity-servo gain for continuous joints (N·m per rad/s, force-based).
const WHEEL_GAIN: f32 = 0.5;

fn collider_for(g: &Geom, mass: f32, friction: f32, groups: InteractionGroups) -> Collider {
    let cyl_fix = quat_from_axis_angle([1.0, 0.0, 0.0], std::f32::consts::FRAC_PI_2);
    let (b, local) = match g.shape {
        GeomShape::Box(s) => (
            ColliderBuilder::cuboid(s[0] / 2.0, s[1] / 2.0, s[2] / 2.0),
            g.origin,
        ),
        GeomShape::Sphere(r) => (ColliderBuilder::ball(r), g.origin),
        GeomShape::Cylinder { radius, length } => (
            ColliderBuilder::cylinder(length / 2.0, radius),
            Tf {
                pos: g.origin.pos,
                rot: quat_mul(g.origin.rot, cyl_fix),
            },
        ),
    };
    b.position(local.pose())
        .mass(mass)
        .friction(friction)
        .restitution(0.05)
        .collision_groups(groups)
        .build()
}

impl Tf {
    fn of_body(rb: &RigidBody) -> Tf {
        let t = rb.translation();
        let r = rb.rotation();
        Tf {
            pos: [t.x, t.y, t.z],
            rot: [r.x, r.y, r.z, r.w],
        }
    }
}

impl PhysicsScene {
    /// Add a robot from URDF, standing on the surface under `position`
    /// (only x and z are used; the robot is placed on whatever is below) and
    /// facing `yaw` radians. Returns the robot index.
    pub fn add_robot(
        &mut self,
        urdf: &str,
        kind: &str,
        position: Vec3,
        yaw: f32,
    ) -> Result<usize, String> {
        let spec = parse_urdf(urdf)?;
        let children: HashSet<&str> = spec.joints.iter().map(|j| j.child.as_str()).collect();
        let roots: Vec<&LinkSpec> = spec
            .links
            .iter()
            .filter(|l| !children.contains(l.name.as_str()))
            .collect();
        if roots.len() != 1 {
            return Err(format!(
                "urdf must have exactly one root link, found {}",
                roots.len()
            ));
        }
        let root_name = roots[0].name.clone();
        let base = Tf {
            pos: position,
            rot: world_from_urdf(yaw),
        };
        // Link world poses by walking the tree.
        let mut poses: HashMap<String, Tf> = HashMap::from([(root_name.clone(), base)]);
        let mut frontier = vec![root_name.clone()];
        while let Some(p) = frontier.pop() {
            for j in spec.joints.iter().filter(|j| j.parent == p) {
                let child = poses[&p].mul(&j.origin);
                poses.insert(j.child.clone(), child);
                frontier.push(j.child.clone());
            }
        }
        if poses.len() != spec.links.len() {
            return Err("urdf: links are not all connected to the root".into());
        }
        let group_bit = Group::from_bits_truncate(ROBOT_GROUP.bits() << (self.robots.len() % 24));
        let groups =
            InteractionGroups::new(group_bit, Group::ALL ^ group_bit, InteractionTestMode::And);
        let mut bodies: HashMap<String, RigidBodyHandle> = HashMap::new();
        let mut links = Vec::new();
        for l in &spec.links {
            let tf = poses[&l.name];
            let is_root = l.name == root_name;
            let builder = if is_root && spec.fixed_base {
                RigidBodyBuilder::fixed()
            } else {
                RigidBodyBuilder::dynamic()
            };
            let mut rb = builder
                .pose(tf.pose())
                .linear_damping(0.05)
                .angular_damping(0.1)
                .ccd_enabled(true)
                .can_sleep(false);
            if l.collisions.is_empty() {
                rb = rb.additional_mass_properties(MassProperties::new(
                    Vector::ZERO,
                    l.mass,
                    Vector::splat(0.4 * l.mass * 0.0004),
                ));
            }
            let h = self.world.insert_body(rb.build());
            let per = l.mass / l.collisions.len().max(1) as f32;
            for g in &l.collisions {
                let friction = spec
                    .friction
                    .iter()
                    .find(|(link, coll, _)| {
                        *link == l.name && (coll.is_empty() || Some(coll) == g.name.as_ref())
                    })
                    .map_or(0.9, |f| f.2);
                self.world
                    .insert_collider(collider_for(g, per, friction, groups), Some(h));
            }
            bodies.insert(l.name.clone(), h);
            let visuals = if l.visuals.is_empty() {
                l.collisions.clone()
            } else {
                l.visuals.clone()
            };
            links.push(Link {
                name: l.name.clone(),
                body: h,
                visuals,
            });
        }
        let mut joints = Vec::new();
        for j in &spec.joints {
            let b = quat_from_to([1.0, 0.0, 0.0], j.axis);
            let f1 = Tf {
                pos: j.origin.pos,
                rot: quat_mul(j.origin.rot, b),
            };
            let f2 = Tf {
                pos: [0.0; 3],
                rot: b,
            };
            let locked = match j.kind {
                JointKind::Revolute | JointKind::Continuous => JointAxesMask::LOCKED_REVOLUTE_AXES,
                JointKind::Prismatic => JointAxesMask::LOCKED_PRISMATIC_AXES,
                JointKind::Fixed => JointAxesMask::LOCKED_FIXED_AXES,
            };
            let mut g = GenericJointBuilder::new(locked)
                .local_frame1(f1.pose())
                .local_frame2(f2.pose())
                .contacts_enabled(false)
                .build();
            let axis = if j.kind == JointKind::Prismatic {
                JointAxis::LinX
            } else {
                JointAxis::AngX
            };
            if let Some(lim) = j.limits {
                g.set_limits(axis, lim);
            }
            match j.kind {
                JointKind::Revolute | JointKind::Prismatic => {
                    g.set_motor_position(axis, 0.0, POS_STIFFNESS, POS_DAMPING);
                    g.set_motor_max_force(axis, j.effort);
                }
                JointKind::Continuous => {
                    // Wheels: force-based velocity servo so the effort limit is a
                    // real torque limit (acceleration-based tops out early).
                    g.set_motor_model(axis, MotorModel::ForceBased);
                    g.set_motor_velocity(axis, 0.0, WHEEL_GAIN);
                    g.set_motor_max_force(axis, j.effort);
                }
                JointKind::Fixed => {}
            }
            let parent = bodies[&j.parent];
            let child = bodies[&j.child];
            let handle = self.world.insert_multibody_joint(parent, child, g);
            if handle.is_none() {
                return Err(format!(
                    "joint {} could not be added (kinematic loop?)",
                    j.name
                ));
            }
            joints.push(Joint {
                spec: j.clone(),
                handle,
                parent,
                child,
                f1,
                f2,
                last_angle: 0.0,
                turns: 0.0,
            });
        }
        let sensors = spec
            .sensors
            .iter()
            .map(|s| Sensor {
                spec: s.clone(),
                body: bodies[&s.link],
            })
            .collect();
        let rotors = spec
            .rotors
            .iter()
            .map(|r| {
                bodies
                    .get(&r.link)
                    .map(|&b| Rotor {
                        spec: r.clone(),
                        body: b,
                        thrust: 0.0,
                    })
                    .ok_or(format!("rotor on unknown link {}", r.link))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let root = bodies[&root_name];
        let robot = Robot {
            name: format!("{}-{}", spec.name, self.robots.len() + 1),
            kind: kind.to_string(),
            links,
            joints,
            sensors,
            rotors,
            bodies: bodies.values().copied().collect(),
            root,
            prev_linvel: [0.0; 3],
            accel_world: [0.0; 3],
            flight: None,
        };
        self.robots.push(robot);
        let id = self.robots.len() - 1;
        self.settle_robot(id, position);
        Ok(id)
    }

    /// Lift a freshly placed robot so its lowest collider rests 3 mm above the
    /// surface under `position` (or leave a fixed-base robot where it is).
    fn settle_robot(&mut self, id: usize, position: Vec3) {
        let r = &self.robots[id];
        let mut lowest = f32::MAX;
        for &b in &r.bodies {
            for &c in self.world.bodies[b].colliders() {
                lowest = lowest.min(self.world.colliders[c].compute_aabb().mins.y);
            }
        }
        let ground = self
            .surface_below([position[0], position[1] + 1.0, position[2]], 4.0)
            .unwrap_or(position[1]);
        let dy = ground + 0.003 - lowest;
        for &b in &r.bodies.clone() {
            let rb = &mut self.world.bodies[b];
            let t = rb.translation();
            rb.set_translation(Vector::new(t.x, t.y + dy, t.z), true);
        }
    }

    pub fn robot_count(&self) -> usize {
        self.robots.len()
    }

    pub fn robot(&self, id: usize) -> Option<&Robot> {
        self.robots.get(id)
    }

    pub fn remove_robots(&mut self) {
        for r in std::mem::take(&mut self.robots) {
            for b in r.bodies {
                self.world.remove_body_with_colliders(b, true);
            }
        }
    }

    /// Apply motor targets and rotor thrusts. Unknown joint names are an error.
    pub fn robot_act(&mut self, id: usize, action: &RobotAction) -> Result<(), String> {
        let r = self.robots.get_mut(id).ok_or("no such robot")?;
        for (name, cmd) in &action.joints {
            let j = r
                .joints
                .iter()
                .find(|j| &j.spec.name == name)
                .ok_or_else(|| format!("{} has no joint {name:?}", r.name))?;
            if j.spec.kind == JointKind::Fixed {
                return Err(format!("joint {name} is fixed"));
            }
            let axis = if j.spec.kind == JointKind::Prismatic {
                JointAxis::LinX
            } else {
                JointAxis::AngX
            };
            let Some(h) = j.handle else { continue };
            let Some((mb, link)) = self.world.multibody_joints.get_mut(h) else {
                continue;
            };
            let Some(l) = mb.link_mut(link) else { continue };
            match *cmd {
                JointCommand::Position(t) => {
                    let t = j.spec.limits.map_or(t, |lim| t.clamp(lim[0], lim[1]));
                    l.joint
                        .data
                        .set_motor_position(axis, t, POS_STIFFNESS, POS_DAMPING);
                }
                JointCommand::Velocity(w) => {
                    let w = w.clamp(-j.spec.velocity, j.spec.velocity);
                    l.joint.data.set_motor_velocity(axis, w, WHEEL_GAIN);
                }
            }
        }
        if let Some(sp) = action.setpoint {
            if r.rotors.len() != 4 {
                return Err(format!(
                    "{} has no flight controller (needs 4 rotors)",
                    r.name
                ));
            }
            let here = {
                let t = self.world.bodies[r.root].translation();
                [t.x, t.y, t.z]
            };
            let fresh = r.flight.is_none();
            let f = r
                .flight
                .get_or_insert_with(|| crate::controllers::DroneHover::new(here));
            match (sp.position, sp.velocity) {
                (Some(p), v) => {
                    f.target = p;
                    f.target_velocity = v;
                }
                (None, Some(v)) => {
                    if fresh || f.target_velocity.is_none() {
                        f.target = here;
                    }
                    f.target_velocity = Some(v);
                }
                (None, None) => f.target_velocity = None,
            }
        }
        if !action.rotors.is_empty() {
            r.flight = None;
            if action.rotors.len() != r.rotors.len() {
                return Err(format!(
                    "{} has {} rotors, got {} thrusts",
                    r.name,
                    r.rotors.len(),
                    action.rotors.len()
                ));
            }
            for (rot, &t) in r.rotors.iter_mut().zip(&action.rotors) {
                rot.thrust = if t.is_finite() {
                    t.clamp(0.0, rot.spec.max_thrust)
                } else {
                    0.0
                };
            }
        }
        Ok(())
    }

    /// Called before every physics step: rotor forces.
    pub(crate) fn robots_pre_step(&mut self) {
        // Onboard flight controllers: state straight from the body, no delay.
        for r in &mut self.robots {
            let Some(f) = r.flight.as_mut() else { continue };
            let rb = &self.world.bodies[r.root];
            let tf = Tf::of_body(rb);
            let (l, a) = (rb.linvel(), rb.angvel());
            let mass: f32 = r.bodies.iter().map(|&b| self.world.bodies[b].mass()).sum();
            let pi = rb.mass_properties().local_mprops.principal_inertia();
            f.inertia = 0.5 * (pi.x + pi.y).max(1e-6);
            let t = f.rotors(
                tf.pos,
                tf.rot,
                [l.x, l.y, l.z],
                [a.x, a.y, a.z],
                mass,
                self.dt,
            );
            for (rot, th) in r.rotors.iter_mut().zip(t) {
                rot.thrust = th.clamp(0.0, rot.spec.max_thrust);
            }
        }
        for r in &self.robots {
            for rot in &r.rotors {
                let rb = &mut self.world.bodies[rot.body];
                let tf = Tf::of_body(rb);
                let up = quat_rotate(tf.rot, [0.0, 0.0, 1.0]);
                let at = tf.point(rot.spec.pos);
                rb.add_force_at_point(v(scale(up, rot.thrust)), v(at), true);
                rb.add_torque(
                    v(scale(
                        up,
                        -rot.spec.dir * rot.spec.torque_ratio * rot.thrust,
                    )),
                    true,
                );
            }
        }
    }

    /// Called after every physics step: clear forces, update IMU state, unwrap angles.
    pub(crate) fn robots_post_step(&mut self, dt: f32) {
        for r in &mut self.robots {
            for rot in &r.rotors {
                // Both: `add_force_at_point` also adds torque, and Rapier keeps
                // torques until `reset_torques` (forgetting this put an
                // integrator inside every drone's attitude loop).
                let rb = &mut self.world.bodies[rot.body];
                rb.reset_forces(false);
                rb.reset_torques(false);
            }
            let rb = &self.world.bodies[r.root];
            let l = rb.linvel();
            let lv = [l.x, l.y, l.z];
            r.accel_world = scale(sub(lv, r.prev_linvel), 1.0 / dt);
            r.prev_linvel = lv;
            for j in &mut r.joints {
                if j.spec.kind == JointKind::Continuous {
                    let a = joint_angle(&self.world, j);
                    let d = a - j.last_angle;
                    if d > std::f32::consts::PI {
                        j.turns -= 1.0;
                    } else if d < -std::f32::consts::PI {
                        j.turns += 1.0;
                    }
                    j.last_angle = a;
                }
            }
        }
    }

    fn cast_excluding(
        &self,
        origin: Vec3,
        dir: Vec3,
        range: f32,
        exclude: &HashSet<RigidBodyHandle>,
    ) -> f32 {
        let pred =
            |_: ColliderHandle, c: &Collider| c.parent().is_none_or(|p| !exclude.contains(&p));
        let filter = QueryFilter::default().predicate(&pred);
        let ray = Ray::new(v(origin), v(normalize(dir)));
        let world = self
            .world
            .cast_ray(&ray, range, true, filter)
            .map(|(_, t)| t);
        // The static scene is also checked against the exact voxel field.
        let voxels = self.grid.raycast(origin, dir, range).map(|h| h.t);
        world.into_iter().chain(voxels).fold(range, f32::min)
    }

    /// Pose and velocity of a robot's base (without reading its sensors).
    pub fn robot_base(&self, id: usize) -> Result<BaseState, String> {
        let r = self.robots.get(id).ok_or("no such robot")?;
        let root = &self.world.bodies[r.root];
        let tf = Tf::of_body(root);
        let (l, a) = (root.linvel(), root.angvel());
        let fwd = quat_rotate(tf.rot, [1.0, 0.0, 0.0]);
        Ok(BaseState {
            position: tf.pos,
            orientation: tf.rot,
            linear_velocity: [l.x, l.y, l.z],
            angular_velocity: [a.x, a.y, a.z],
            yaw: libm::atan2f(-fwd[2], fwd[0]),
        })
    }

    pub fn robot_obs(&self, id: usize) -> Result<RobotObs, String> {
        let base = self.robot_base(id)?;
        let r = self.robots.get(id).ok_or("no such robot")?;
        let mut obs = RobotObs {
            name: r.name.clone(),
            kind: r.kind.clone(),
            base,
            joints: Default::default(),
            imu: Default::default(),
            lidar: Default::default(),
            camera: Default::default(),
            rotors: r.rotors.iter().map(|x| x.thrust).collect(),
        };
        for j in &r.joints {
            if j.spec.kind == JointKind::Fixed {
                continue;
            }
            let (pos, vel) = joint_state(&self.world, j);
            obs.joints.insert(
                j.spec.name.clone(),
                JointState {
                    position: pos,
                    velocity: vel,
                    kind: j.spec.kind,
                    limits: j.spec.limits,
                },
            );
        }
        let g = self.world.gravity;
        for s in &r.sensors {
            let body = Tf::of_body(&self.world.bodies[s.body]);
            let sensor = body.mul(&s.spec.origin);
            match s.spec.kind {
                SensorKind::Imu => {
                    let rb = &self.world.bodies[s.body];
                    let w = rb.angvel();
                    let inv = quat_conj(body.rot);
                    let specific = sub(r.accel_world, [g.x, g.y, g.z]);
                    obs.imu.insert(
                        s.spec.name.clone(),
                        ImuState {
                            gyro: quat_rotate(inv, [w.x, w.y, w.z]),
                            accel: quat_rotate(inv, specific),
                        },
                    );
                }
                SensorKind::Lidar { rays, fov, range } => {
                    let n = rays.max(1);
                    let ranges = (0..n)
                        .map(|i| {
                            let ang = if n == 1 {
                                0.0
                            } else if (fov - std::f32::consts::TAU).abs() < 1e-3 {
                                -std::f32::consts::PI + i as f32 / n as f32 * std::f32::consts::TAU
                            } else {
                                -fov / 2.0 + fov * i as f32 / (n - 1) as f32
                            };
                            let d =
                                quat_rotate(sensor.rot, [libm::cosf(ang), libm::sinf(ang), 0.0]);
                            self.cast_excluding(sensor.pos, d, range, &r.bodies)
                        })
                        .collect();
                    obs.lidar.insert(s.spec.name.clone(), ranges);
                }
                SensorKind::Camera {
                    width,
                    height,
                    fov,
                    range,
                } => {
                    let fx = (width as f32 / 2.0) / libm::tanf(fov / 2.0);
                    let mut depth = Vec::with_capacity((width * height) as usize);
                    for vy in 0..height {
                        for ux in 0..width {
                            let x = 1.0;
                            let y = -((ux as f32 + 0.5) - width as f32 / 2.0) / fx;
                            let z = -((vy as f32 + 0.5) - height as f32 / 2.0) / fx;
                            let d = quat_rotate(sensor.rot, normalize([x, y, z]));
                            depth.push(self.cast_excluding(sensor.pos, d, range, &r.bodies));
                        }
                    }
                    obs.camera.insert(
                        s.spec.name.clone(),
                        CameraImage {
                            width,
                            height,
                            depth,
                        },
                    );
                }
            }
        }
        Ok(obs)
    }

    /// Render instances for robot geometry (same 16-float layout as
    /// [`PhysicsScene::write_instances`]; kind 3 = cylinder along local Y).
    pub fn write_robot_instances(&self, out: &mut Vec<f32>) {
        let cyl_fix = quat_from_axis_angle([1.0, 0.0, 0.0], std::f32::consts::FRAC_PI_2);
        for r in &self.robots {
            for l in &r.links {
                let tf = Tf::of_body(&self.world.bodies[l.body]);
                for g in &l.visuals {
                    let w = tf.mul(&g.origin);
                    let (kind, h, q) = match g.shape {
                        GeomShape::Box(s) => (1.0, [s[0] / 2.0, s[1] / 2.0, s[2] / 2.0], w.rot),
                        GeomShape::Sphere(rad) => (0.0, [rad; 3], w.rot),
                        GeomShape::Cylinder { radius, length } => (
                            3.0,
                            [radius, length / 2.0, radius],
                            quat_mul(w.rot, cyl_fix),
                        ),
                    };
                    let shadow = self.surface_below(w.pos, 3.0).unwrap_or(-1e9);
                    out.extend_from_slice(&[
                        w.pos[0], w.pos[1], w.pos[2], kind, h[0], h[1], h[2], shadow,
                    ]);
                    out.extend_from_slice(&q);
                    out.extend_from_slice(&g.rgba);
                }
            }
        }
    }

    /// Lidar hit points of every robot (world frame, xyz each), for display.
    pub fn robot_lidar_points(&self) -> Vec<f32> {
        let mut out = Vec::new();
        for (id, r) in self.robots.iter().enumerate() {
            let Ok(obs) = self.robot_obs(id) else {
                continue;
            };
            for s in &r.sensors {
                let SensorKind::Lidar { rays, fov, range } = s.spec.kind else {
                    continue;
                };
                let sensor = Tf::of_body(&self.world.bodies[s.body]).mul(&s.spec.origin);
                let n = rays.max(1);
                for (i, &d) in obs.lidar[&s.spec.name].iter().enumerate() {
                    if d >= range {
                        continue;
                    }
                    let ang = if n == 1 {
                        0.0
                    } else if (fov - std::f32::consts::TAU).abs() < 1e-3 {
                        -std::f32::consts::PI + i as f32 / n as f32 * std::f32::consts::TAU
                    } else {
                        -fov / 2.0 + fov * i as f32 / (n - 1) as f32
                    };
                    let p = add(
                        sensor.pos,
                        scale(
                            quat_rotate(sensor.rot, [libm::cosf(ang), libm::sinf(ang), 0.0]),
                            d,
                        ),
                    );
                    out.extend_from_slice(&p);
                }
            }
        }
        out
    }

    /// Joint names and kinds of a robot (for UIs).
    pub fn robot_joints(&self, id: usize) -> Vec<(String, JointKind, Option<[f32; 2]>)> {
        self.robots.get(id).map_or_else(Vec::new, |r| {
            r.joints
                .iter()
                .filter(|j| j.spec.kind != JointKind::Fixed)
                .map(|j| (j.spec.name.clone(), j.spec.kind, j.spec.limits))
                .collect()
        })
    }

    /// Link names of a robot.
    pub fn robot_links(&self, id: usize) -> Vec<String> {
        self.robots.get(id).map_or_else(Vec::new, |r| {
            r.links.iter().map(|l| l.name.clone()).collect()
        })
    }

    /// Rotate a robot's root body in place (tests and disturbance experiments).
    pub fn perturb_robot(&mut self, id: usize, rot: Quat) {
        if let Some(r) = self.robots.get(id) {
            let rb = &mut self.world.bodies[r.root];
            let q = rb.rotation();
            let n = quat_mul(rot, [q.x, q.y, q.z, q.w]);
            rb.set_rotation(
                Rotation::from_xyzw(n[0], n[1], n[2], n[3]).normalize(),
                true,
            );
        }
    }

    /// Mean roll/pitch principal inertia of the root body (kg·m²).
    pub fn robot_base_inertia(&self, id: usize) -> f32 {
        self.robots.get(id).map_or(0.0007, |r| {
            let pi = self.world.bodies[r.root]
                .mass_properties()
                .local_mprops
                .principal_inertia();
            0.5 * (pi.x + pi.y)
        })
    }

    pub fn robot_total_mass(&self, id: usize) -> f32 {
        self.robots.get(id).map_or(0.0, |r| {
            r.bodies.iter().map(|&b| self.world.bodies[b].mass()).sum()
        })
    }
}

fn joint_frames(world: &PhysicsWorld, j: &Joint) -> (Tf, Tf) {
    let p = Tf::of_body(&world.bodies[j.parent]);
    let c = Tf::of_body(&world.bodies[j.child]);
    (p.mul(&j.f1), c.mul(&j.f2))
}

fn joint_angle(world: &PhysicsWorld, j: &Joint) -> f32 {
    let (a, b) = joint_frames(world, j);
    let q = quat_mul(quat_conj(a.rot), b.rot);
    let (x, w) = if q[3] < 0.0 {
        (-q[0], -q[3])
    } else {
        (q[0], q[3])
    };
    2.0 * libm::atan2f(x, w)
}

fn joint_state(world: &PhysicsWorld, j: &Joint) -> (f32, f32) {
    let (a, b) = joint_frames(world, j);
    let axis = quat_rotate(a.rot, [1.0, 0.0, 0.0]);
    let pb = &world.bodies[j.parent];
    let cb = &world.bodies[j.child];
    match j.spec.kind {
        JointKind::Prismatic => {
            let d = quat_rotate(quat_conj(a.rot), sub(b.pos, a.pos))[0];
            let (vp, vc) = (pb.linvel(), cb.linvel());
            (d, dot(sub([vc.x, vc.y, vc.z], [vp.x, vp.y, vp.z]), axis))
        }
        _ => {
            let mut ang = joint_angle(world, j);
            if j.spec.kind == JointKind::Continuous {
                ang += j.turns * std::f32::consts::TAU;
            }
            let (wp, wc) = (pb.angvel(), cb.angvel());
            (ang, dot(sub([wc.x, wc.y, wc.z], [wp.x, wp.y, wp.z]), axis))
        }
    }
}
