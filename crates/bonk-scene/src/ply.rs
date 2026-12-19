//! 3DGS `.ply` reader/writer (binary little-endian, the INRIA column layout).
//!
//! Reads the columns every trainer and Scaniverse/Afterfield export emit:
//! `x y z`, `f_dc_0..2`, `f_rest_*`, `opacity` (logit) or `opacity_linear`,
//! `scale_0..2` (log), `rot_0..3` (w, x, y, z). Other columns are skipped.

use crate::splat::{SH_REST_COEFFS, SplatCloud};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ty {
    I8,
    U8,
    I16,
    U16,
    I32,
    U32,
    F32,
    F64,
}

impl Ty {
    fn parse(s: &str) -> Option<Ty> {
        Some(match s {
            "char" | "int8" => Ty::I8,
            "uchar" | "uint8" => Ty::U8,
            "short" | "int16" => Ty::I16,
            "ushort" | "uint16" => Ty::U16,
            "int" | "int32" => Ty::I32,
            "uint" | "uint32" => Ty::U32,
            "float" | "float32" => Ty::F32,
            "double" | "float64" => Ty::F64,
            _ => return None,
        })
    }

    fn size(self) -> usize {
        match self {
            Ty::I8 | Ty::U8 => 1,
            Ty::I16 | Ty::U16 => 2,
            Ty::I32 | Ty::U32 | Ty::F32 => 4,
            Ty::F64 => 8,
        }
    }

    fn read(self, b: &[u8]) -> f32 {
        match self {
            Ty::I8 => b[0] as i8 as f32,
            Ty::U8 => b[0] as f32,
            Ty::I16 => i16::from_le_bytes([b[0], b[1]]) as f32,
            Ty::U16 => u16::from_le_bytes([b[0], b[1]]) as f32,
            Ty::I32 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
            Ty::U32 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
            Ty::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            Ty::F64 => {
                let mut a = [0u8; 8];
                a.copy_from_slice(&b[..8]);
                f64::from_le_bytes(a) as f32
            }
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn logit(p: f32) -> f32 {
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    (p / (1.0 - p)).ln()
}

/// Parse a binary little-endian Gaussian-splat PLY.
pub fn read(bytes: &[u8]) -> Result<SplatCloud, String> {
    let end = find_header_end(bytes).ok_or("ply: no end_header")?;
    let header = std::str::from_utf8(&bytes[..end]).map_err(|_| "ply: header is not utf-8")?;
    let mut lines = header.lines();
    if lines.next().map(str::trim) != Some("ply") {
        return Err("ply: missing magic".into());
    }
    let mut count = None;
    let mut props: Vec<(String, Ty)> = Vec::new();
    let mut in_vertex = false;
    let mut seen_vertex = false;
    for line in lines {
        let t: Vec<&str> = line.split_whitespace().collect();
        match t.as_slice() {
            ["format", fmt, ..] if *fmt != "binary_little_endian" => {
                return Err(format!(
                    "ply: unsupported format {fmt} (need binary_little_endian)"
                ));
            }
            ["element", name, n] => {
                if seen_vertex && !in_vertex {
                    continue;
                }
                in_vertex = *name == "vertex";
                if in_vertex {
                    seen_vertex = true;
                    count = Some(n.parse::<usize>().map_err(|_| "ply: bad vertex count")?);
                } else if !seen_vertex {
                    return Err("ply: elements before 'vertex' are not supported".into());
                }
            }
            ["property", "list", ..] if in_vertex => {
                return Err("ply: list properties unsupported".into());
            }
            ["property", ty, name] if in_vertex => {
                let ty = Ty::parse(ty).ok_or_else(|| format!("ply: unknown type {ty}"))?;
                props.push((name.to_string(), ty));
            }
            _ => {}
        }
    }
    let n = count.ok_or("ply: no vertex element")?;
    let stride: usize = props.iter().map(|p| p.1.size()).sum();
    let data = &bytes[end..];
    if data.len() < n * stride {
        return Err(format!("ply: truncated ({} < {})", data.len(), n * stride));
    }
    let col = |name: &str| -> Option<(usize, Ty)> {
        let mut off = 0;
        for (pname, ty) in &props {
            if pname == name {
                return Some((off, *ty));
            }
            off += ty.size();
        }
        None
    };
    let need = |name: &str| col(name).ok_or_else(|| format!("ply: missing column {name}"));
    let xyz = [need("x")?, need("y")?, need("z")?];
    let dc = [need("f_dc_0")?, need("f_dc_1")?, need("f_dc_2")?];
    let scale = [need("scale_0")?, need("scale_1")?, need("scale_2")?];
    let rot = [
        need("rot_0")?,
        need("rot_1")?,
        need("rot_2")?,
        need("rot_3")?,
    ];
    let (opacity, linear) = match (col("opacity"), col("opacity_linear")) {
        (_, Some(c)) => (c, true),
        (Some(c), None) => (c, false),
        (None, None) => return Err("ply: missing opacity".into()),
    };
    let mut rest_cols = Vec::new();
    while let Some(c) = col(&format!("f_rest_{}", rest_cols.len())) {
        rest_cols.push(c);
    }
    let per_channel = rest_cols.len() / 3;
    let sh_degree = SH_REST_COEFFS
        .iter()
        .position(|&k| k == per_channel)
        .ok_or_else(|| {
            format!(
                "ply: {} f_rest columns is not a valid SH degree",
                rest_cols.len()
            )
        })?;

    let mut cloud = SplatCloud {
        sh_degree: sh_degree as u8,
        ..Default::default()
    };
    let get = |row: &[u8], (off, ty): (usize, Ty)| ty.read(&row[off..]);
    for i in 0..n {
        let row = &data[i * stride..(i + 1) * stride];
        cloud.positions.push(xyz.map(|c| get(row, c)));
        cloud.sh_dc.push(dc.map(|c| get(row, c)));
        cloud.log_scales.push(scale.map(|c| get(row, c)));
        let [w, x, y, z] = rot.map(|c| get(row, c));
        cloud
            .rotations
            .push(crate::math::quat_normalize([x, y, z, w]));
        let o = get(row, opacity);
        cloud.opacities.push(if linear {
            o.clamp(0.0, 1.0)
        } else {
            sigmoid(o)
        });
        // PLY stores f_rest channel-major (all R coeffs, then G, then B);
        // we store coefficient-major with channels interleaved.
        for k in 0..per_channel {
            for ch in 0..3 {
                cloud
                    .sh_rest
                    .push(get(row, rest_cols[ch * per_channel + k]));
            }
        }
    }
    cloud.validate()?;
    Ok(cloud)
}

fn find_header_end(b: &[u8]) -> Option<usize> {
    let pat = b"end_header";
    let i = b
        .windows(pat.len())
        .take(64 * 1024)
        .position(|w| w == pat)?;
    let mut e = i + pat.len();
    if b.get(e) == Some(&b'\r') {
        e += 1;
    }
    if b.get(e) == Some(&b'\n') {
        e += 1;
    }
    Some(e)
}

/// Write the INRIA 3DGS layout (float32 everywhere, logit opacity).
pub fn write(cloud: &SplatCloud) -> Result<Vec<u8>, String> {
    cloud.validate()?;
    let rest = cloud.sh_rest_per_splat();
    let per_channel = rest / 3;
    let mut h = String::from("ply\nformat binary_little_endian 1.0\n");
    h += &format!("element vertex {}\n", cloud.len());
    for name in [
        "x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
    ] {
        h += &format!("property float {name}\n");
    }
    for i in 0..rest {
        h += &format!("property float f_rest_{i}\n");
    }
    for name in [
        "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
    ] {
        h += &format!("property float {name}\n");
    }
    h += "end_header\n";
    let mut out = h.into_bytes();
    let mut put = |v: f32| out.extend_from_slice(&v.to_le_bytes());
    for i in 0..cloud.len() {
        cloud.positions[i].iter().for_each(|&v| put(v));
        (0..3).for_each(|_| put(0.0));
        cloud.sh_dc[i].iter().for_each(|&v| put(v));
        let r = &cloud.sh_rest[i * rest..(i + 1) * rest];
        for ch in 0..3 {
            for k in 0..per_channel {
                put(r[k * 3 + ch]);
            }
        }
        put(logit(cloud.opacities[i]));
        cloud.log_scales[i].iter().for_each(|&v| put(v));
        let [x, y, z, w] = cloud.rotations[i];
        [w, x, y, z].iter().for_each(|&v| put(v));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let mut c = SplatCloud {
            sh_degree: 1,
            ..Default::default()
        };
        for i in 0..10 {
            let f = i as f32;
            c.positions.push([f, -f, 0.5 * f]);
            c.log_scales.push([-3.0, -4.0, -5.0]);
            c.rotations
                .push(crate::math::quat_normalize([0.1 * f, 0.2, 0.3, 1.0]));
            c.opacities.push(0.05 + 0.09 * f);
            c.sh_dc.push([0.1, 0.2, 0.3]);
            c.sh_rest.extend((0..9).map(|k| k as f32 * 0.01 + f));
        }
        let back = read(&write(&c).unwrap()).unwrap();
        assert_eq!(back.len(), 10);
        assert_eq!(back.sh_rest, c.sh_rest);
        assert_eq!(back.positions, c.positions);
        for (a, b) in back.opacities.iter().zip(&c.opacities) {
            assert!((a - b).abs() < 1e-5);
        }
        for (a, b) in back.rotations.iter().zip(&c.rotations) {
            assert!((0..4).all(|k| (a[k] - b[k]).abs() < 1e-6));
        }
    }
}
