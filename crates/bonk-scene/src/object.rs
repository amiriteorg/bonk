//! Object segmentation table and physical material records.
//!
//! These are *data*; estimation logic lives in `bonk-material`. Every physical
//! quantity is an [`Estimate`] with an uncertainty, and every object can carry
//! a user override that wins over any estimate (principle 3).

use serde::{Deserialize, Serialize};

use crate::splat::Aabb;

/// A quantity with a 1-σ uncertainty in the same unit.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Estimate {
    pub mean: f32,
    pub std: f32,
}

impl Estimate {
    pub const fn exact(v: f32) -> Self {
        Self { mean: v, std: 0.0 }
    }

    pub const fn new(mean: f32, std: f32) -> Self {
        Self { mean, std }
    }

    /// Relative uncertainty (σ / |μ|).
    pub fn relative(&self) -> f32 {
        if self.mean == 0.0 {
            f32::INFINITY
        } else {
            self.std / self.mean.abs()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum MaterialSource {
    /// Category prior table (`bonk-material::priors`).
    Prior { category: String },
    /// Learned estimate (VoMP or similar), with model id.
    Model { model: String },
    /// The user said so. Always wins.
    UserOverride,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhysicalMaterial {
    pub name: String,
    /// kg/m³ of the solid material.
    pub density: Estimate,
    /// Coulomb friction coefficient against a generic surface.
    pub friction: Estimate,
    /// Coefficient of restitution.
    pub restitution: Estimate,
    /// Young's modulus, Pa (needed for MPM/fracture; optional for rigid bodies).
    pub youngs_modulus: Option<Estimate>,
    pub poisson_ratio: Option<Estimate>,
    pub source: MaterialSource,
}

/// Object id 0 is reserved for "static background / unsegmented".
pub type ObjectId = u16;
pub const BACKGROUND: ObjectId = 0;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneObject {
    pub id: ObjectId,
    pub label: String,
    /// World-frame bounds.
    pub bounds: AabbDto,
    /// Index into the scene's material table.
    pub material: Option<usize>,
    /// Estimated mass (from volume × density, priors, or a model).
    pub mass_kg: Option<Estimate>,
    /// User-stated mass; overrides `mass_kg` everywhere.
    pub mass_override_kg: Option<f32>,
    /// Should this object become a dynamic rigid body when the user "frees" it?
    pub movable: bool,
    /// Where `label` came from.
    #[serde(default)]
    pub label_source: LabelSource,
    /// Voxel keys (in the scene grid) this object occupies. Physics removes
    /// them from the static field and gives the object its own body.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub voxels: Vec<[i32; 3]>,
    /// A door or a drawer front: it moves on this joint instead of freely.
    /// Such parts are not `movable`, so readers that predate joints leave
    /// them in the room.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint: Option<Joint>,
}

/// How a front opens, seen by someone standing before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JointKind {
    /// A drawer: slides straight out.
    Slide,
    /// A door hinged on its left edge.
    HingeLeft,
    /// A door hinged on its right edge.
    HingeRight,
}

impl JointKind {
    /// What a part on this joint is called.
    pub fn label(self) -> &'static str {
        match self {
            JointKind::Slide => "drawer",
            _ => "door",
        }
    }
}

/// A bar handle on a front, in the front's own coordinates (metres from its
/// centre: along, up). LiDAR does not resolve handles: position and size come
/// from the scan's colour, `reach` is assumed.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Handle {
    pub center: [f32; 2],
    pub size: [f32; 2],
    /// How far it stands off the front.
    pub reach: f32,
}

/// A flat upright front (door or drawer) and the joint it moves on. The
/// scanned pose is closed (joint position 0).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Joint {
    pub kind: JointKind,
    /// Centre of the visible face, world frame.
    pub center: [f32; 3],
    /// Unit horizontal normal, out of the furniture.
    pub out: [f32; 3],
    pub width: f32,
    pub height: f32,
    /// Assumed: a scan sees only the face.
    pub thickness: f32,
    /// How far it opens: radians (hinge) or metres (slide). Assumed.
    pub limit: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handle: Option<Handle>,
    /// How far back a drawer's box may reach (measured from the furniture's
    /// top); the box itself was never seen.
    pub depth: f32,
}

impl Joint {
    /// Unit horizontal direction to the right of someone facing the front.
    pub fn along(&self) -> [f32; 3] {
        crate::math::cross([0.0, 1.0, 0.0], self.out)
    }

    /// Joint axis; positive motion (right-hand rule for hinges) opens.
    pub fn axis(&self) -> [f32; 3] {
        match self.kind {
            JointKind::Slide => self.out,
            JointKind::HingeLeft => [0.0, -1.0, 0.0],
            JointKind::HingeRight => [0.0, 1.0, 0.0],
        }
    }

    /// A point on the axis: the hinge edge of the face, or its centre.
    pub fn origin(&self) -> [f32; 3] {
        let side = match self.kind {
            JointKind::Slide => 0.0,
            JointKind::HingeLeft => -0.5,
            JointKind::HingeRight => 0.5,
        };
        crate::math::add(
            self.center,
            crate::math::scale(self.along(), side * self.width),
        )
    }

    /// Change how it opens, with that kind's usual limit.
    pub fn set_kind(&mut self, kind: JointKind) {
        self.kind = kind;
        self.limit = match kind {
            JointKind::Slide => (self.depth - 0.05).clamp(0.1, 0.45),
            _ => std::f32::consts::FRAC_PI_2,
        };
    }
}

/// Provenance of an object's label, weakest first.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum LabelSource {
    /// Shipped with the scene (fixtures, hand-made object tables).
    #[default]
    Given,
    /// Guessed from shape alone by `segment` (fabric / ball / object).
    Geometry,
    /// An image classifier on capture keyframes (e.g. Apple Vision on the phone).
    Model { model: String, confidence: f32 },
    /// The user said so. Always wins.
    User,
}

impl SceneObject {
    /// The mass physics should use: the override if set, else the estimate.
    pub fn effective_mass(&self) -> Option<Estimate> {
        self.mass_override_kg.map(Estimate::exact).or(self.mass_kg)
    }

    /// Whether physics makes this a body of its own: loose, or on a joint.
    pub fn has_body(&self) -> bool {
        (self.movable || self.joint.is_some()) && !self.voxels.is_empty()
    }
}

/// Serializable AABB.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AabbDto {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl From<Aabb> for AabbDto {
    fn from(a: Aabb) -> Self {
        Self {
            min: a.min,
            max: a.max,
        }
    }
}

impl From<AabbDto> for Aabb {
    fn from(a: AabbDto) -> Self {
        Self {
            min: a.min,
            max: a.max,
        }
    }
}

impl AabbDto {
    pub fn contains(&self, p: [f32; 3]) -> bool {
        (0..3).all(|i| p[i] >= self.min[i] && p[i] <= self.max[i])
    }

    pub fn volume(&self) -> f32 {
        (0..3)
            .map(|i| (self.max[i] - self.min[i]).max(0.0))
            .product()
    }
}
