//! Tiny, dependency-free vector maths. Quaternions are `[x, y, z, w]`.

pub type Vec3 = [f32; 3];
pub type Quat = [f32; 4];

pub const QUAT_IDENTITY: Quat = [0.0, 0.0, 0.0, 1.0];

pub fn add(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn scale(a: Vec3, s: f32) -> Vec3 {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn length(a: Vec3) -> f32 {
    dot(a, a).sqrt()
}

pub fn normalize(a: Vec3) -> Vec3 {
    let l = length(a);
    if l > 0.0 { scale(a, 1.0 / l) } else { a }
}

pub fn quat_normalize(q: Quat) -> Quat {
    let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if l > 0.0 {
        [q[0] / l, q[1] / l, q[2] / l, q[3] / l]
    } else {
        QUAT_IDENTITY
    }
}

pub fn quat_mul(a: Quat, b: Quat) -> Quat {
    let [ax, ay, az, aw] = a;
    let [bx, by, bz, bw] = b;
    [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ]
}

pub fn quat_conj(q: Quat) -> Quat {
    [-q[0], -q[1], -q[2], q[3]]
}

pub fn quat_rotate(q: Quat, v: Vec3) -> Vec3 {
    let u = [q[0], q[1], q[2]];
    let w = q[3];
    let t = scale(cross(u, v), 2.0);
    add(add(v, scale(t, w)), cross(u, t))
}

pub fn quat_from_axis_angle(axis: Vec3, angle: f32) -> Quat {
    let a = normalize(axis);
    let (s, c) = libm::sincosf(angle * 0.5);
    [a[0] * s, a[1] * s, a[2] * s, c]
}

/// Shortest-arc rotation taking unit vector `from` onto unit vector `to`.
pub fn quat_from_to(from: Vec3, to: Vec3) -> Quat {
    let f = normalize(from);
    let t = normalize(to);
    let d = dot(f, t);
    if d > 1.0 - 1e-7 {
        return QUAT_IDENTITY;
    }
    if d < -1.0 + 1e-7 {
        // 180 degrees: any axis orthogonal to `from`.
        let mut axis = cross([1.0, 0.0, 0.0], f);
        if length(axis) < 1e-4 {
            axis = cross([0.0, 1.0, 0.0], f);
        }
        return quat_from_axis_angle(axis, std::f32::consts::PI);
    }
    let c = cross(f, t);
    quat_normalize([c[0], c[1], c[2], 1.0 + d])
}

/// Row-major 3x3 rotation matrix.
pub fn quat_to_mat3(q: Quat) -> [[f32; 3]; 3] {
    let [x, y, z, w] = q;
    [
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - w * z),
            2.0 * (x * z + w * y),
        ],
        [
            2.0 * (x * y + w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - w * x),
        ],
        [
            2.0 * (x * z - w * y),
            2.0 * (y * z + w * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
    ]
}

/// Rotation whose columns are the orthonormal basis (u, v, n).
pub fn quat_from_basis(u: Vec3, v: Vec3, n: Vec3) -> Quat {
    let m = [[u[0], v[0], n[0]], [u[1], v[1], n[1]], [u[2], v[2], n[2]]];
    let tr = m[0][0] + m[1][1] + m[2][2];
    let q = if tr > 0.0 {
        let s = (tr + 1.0).sqrt() * 2.0;
        [
            (m[2][1] - m[1][2]) / s,
            (m[0][2] - m[2][0]) / s,
            (m[1][0] - m[0][1]) / s,
            0.25 * s,
        ]
    } else if m[0][0] > m[1][1] && m[0][0] > m[2][2] {
        let s = (1.0 + m[0][0] - m[1][1] - m[2][2]).sqrt() * 2.0;
        [
            0.25 * s,
            (m[0][1] + m[1][0]) / s,
            (m[0][2] + m[2][0]) / s,
            (m[2][1] - m[1][2]) / s,
        ]
    } else if m[1][1] > m[2][2] {
        let s = (1.0 + m[1][1] - m[0][0] - m[2][2]).sqrt() * 2.0;
        [
            (m[0][1] + m[1][0]) / s,
            0.25 * s,
            (m[1][2] + m[2][1]) / s,
            (m[0][2] - m[2][0]) / s,
        ]
    } else {
        let s = (1.0 + m[2][2] - m[0][0] - m[1][1]).sqrt() * 2.0;
        [
            (m[0][2] + m[2][0]) / s,
            (m[1][2] + m[2][1]) / s,
            0.25 * s,
            (m[1][0] - m[0][1]) / s,
        ]
    };
    quat_normalize(q)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Vec3, b: Vec3) -> bool {
        (0..3).all(|i| (a[i] - b[i]).abs() < 1e-5)
    }

    #[test]
    fn from_to_maps_vectors() {
        let cases = [
            ([0.0, 0.0, -1.0], [0.0, -1.0, 0.0]),
            ([0.0, -1.0, 0.0], [0.0, -1.0, 0.0]),
            ([0.0, 1.0, 0.0], [0.0, -1.0, 0.0]),
            ([0.3, -0.9, 0.1], [0.0, -1.0, 0.0]),
        ];
        for (f, t) in cases {
            let q = quat_from_to(f, t);
            assert!(
                close(quat_rotate(q, normalize(f)), normalize(t)),
                "{f:?} -> {t:?}"
            );
        }
    }

    #[test]
    fn mat_matches_rotate() {
        let q = quat_normalize([0.1, 0.7, -0.2, 0.6]);
        let m = quat_to_mat3(q);
        let v = [0.3, -1.2, 2.0];
        let mv = [dot(m[0], v), dot(m[1], v), dot(m[2], v)];
        assert!(close(mv, quat_rotate(q, v)));
    }
}
