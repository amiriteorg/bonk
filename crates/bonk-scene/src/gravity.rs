//! The gravity frame. Principle 5: gravity is sacred — it is *measured*
//! (IMU) or *stated by the user*, never guessed.
//!
//! Every scene's world frame is: metres, +Y up, gravity along −Y. Importers
//! rotate source data into that frame using a [`GravityFrame`] and record
//! where the vector came from.

use serde::{Deserialize, Serialize};

use crate::math::{Quat, Vec3, cross, dot, length, normalize, quat_from_to, sub};

pub const STANDARD_GRAVITY: f32 = 9.806_65;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum GravitySource {
    /// Averaged accelerometer/ARKit gravity during capture.
    Imu { samples: u32 },
    /// The user named the up axis of the source file (e.g. "+y").
    UserAxis,
    /// The user tapped points on a floor/table plane.
    UserPlane,
    /// Known by construction (generated test fixtures only).
    Synthetic,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GravityFrame {
    /// Unit gravity direction ("down") expressed in the source/capture frame.
    pub down_in_source: Vec3,
    /// Magnitude in m/s².
    pub magnitude: f32,
    pub source: GravitySource,
}

impl GravityFrame {
    pub fn new(down_in_source: Vec3, source: GravitySource) -> Result<Self, String> {
        let l = length(down_in_source);
        if !l.is_finite() || l < 1e-6 {
            return Err("gravity vector must be non-zero and finite".into());
        }
        Ok(Self {
            down_in_source: normalize(down_in_source),
            magnitude: STANDARD_GRAVITY,
            source,
        })
    }

    /// Parse an explicit up-axis such as `+y`, `-z`, `y`.
    pub fn from_up_axis(spec: &str) -> Result<Self, String> {
        let s = spec.trim().to_ascii_lowercase();
        let (sign, axis) = match s.strip_prefix('-') {
            Some(rest) => (-1.0, rest),
            None => (1.0, s.strip_prefix('+').unwrap_or(&s)),
        };
        let i = match axis {
            "x" => 0,
            "y" => 1,
            "z" => 2,
            _ => return Err(format!("up axis must be one of ±x, ±y, ±z (got {spec:?})")),
        };
        let mut down = [0.0; 3];
        down[i] = -sign;
        Self::new(down, GravitySource::UserAxis)
    }

    /// Gravity from three points on a horizontal surface. The normal is
    /// oriented towards `viewer` (the camera the user tapped from), so "up" is
    /// the side the user was looking at the surface from.
    pub fn from_plane(points: [Vec3; 3], viewer: Vec3) -> Result<Self, String> {
        let n = cross(sub(points[1], points[0]), sub(points[2], points[0]));
        if length(n) < 1e-9 {
            return Err("plane points are collinear".into());
        }
        let mut up = normalize(n);
        if dot(up, sub(viewer, points[0])) < 0.0 {
            up = up.map(|v| -v);
        }
        Self::new(up.map(|v| -v), GravitySource::UserPlane)
    }

    /// Rotation taking source coordinates into the world frame (+Y up).
    /// Uses the shortest arc, so yaw is preserved as closely as possible.
    pub fn world_from_source(&self) -> Quat {
        quat_from_to(self.down_in_source, [0.0, -1.0, 0.0])
    }

    /// Gravity acceleration in the world frame.
    pub fn world_gravity(&self) -> Vec3 {
        [0.0, -self.magnitude, 0.0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::quat_rotate;

    #[test]
    fn axis_spec() {
        let g = GravityFrame::from_up_axis("+z").unwrap();
        assert_eq!(g.down_in_source, [0.0, 0.0, -1.0]);
        let up = quat_rotate(g.world_from_source(), [0.0, 0.0, 1.0]);
        assert!((up[1] - 1.0).abs() < 1e-6);
        assert!(GravityFrame::from_up_axis("w").is_err());
    }

    #[test]
    fn plane_orients_towards_viewer() {
        let pts = [[0.0, 1.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0]];
        let above = GravityFrame::from_plane(pts, [0.0, 3.0, 0.0]).unwrap();
        assert!((above.down_in_source[1] + 1.0).abs() < 1e-6);
        let below = GravityFrame::from_plane(pts, [0.0, -3.0, 0.0]).unwrap();
        assert!((below.down_in_source[1] - 1.0).abs() < 1e-6);
    }
}
