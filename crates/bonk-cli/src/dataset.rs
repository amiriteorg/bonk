//! Export a capture as a Gaussian-splat training set in the Nerfstudio layout
//! (`transforms.json`, `images/`, `points.ply`), for trainers such as Brush.
//!
//! Poses are the drift-corrected ones the twin is fused with, and the
//! starting cloud is the fused LiDAR surfels: training starts from geometry
//! that is already metric and right, and only has to learn appearance.

use std::io::Write;
use std::path::Path;

use bonk_scene::capture::{Capture, Frame};
use bonk_scene::fuse::FuseParams;

pub struct Exported {
    pub images: usize,
    pub points: usize,
    pub candidates: usize,
}

pub fn export(
    cap: &Capture,
    dir: &Path,
    cell: f32,
    max_images: usize,
    max_points: usize,
) -> Result<Exported, String> {
    let skip = cap.settled_start();
    let params = FuseParams {
        cell,
        ..Default::default()
    };
    let (map, _, poses) = bonk_scene::refine::fuse_capture_poses(cap, params, skip, cell);
    let candidates: Vec<usize> = (0..cap.frames.len())
        .filter(|&i| poses[i].is_some())
        .collect();
    if candidates.is_empty() {
        return Err("no usable frames".into());
    }
    // Spread the images over the whole scan; in each stretch keep the
    // sharpest frame (motion blur is the commonest flaw in a handheld scan).
    let chunk = candidates.len().div_ceil(max_images.max(1));
    let picked: Vec<usize> = candidates
        .chunks(chunk)
        .filter_map(|c| {
            c.iter()
                .copied()
                .max_by(|&a, &b| sharpness(&cap.frames[a]).total_cmp(&sharpness(&cap.frames[b])))
        })
        .collect();
    let images = dir.join("images");
    std::fs::create_dir_all(&images).map_err(|e| format!("{}: {e}", images.display()))?;
    let mut frames = Vec::with_capacity(picked.len());
    for (k, &i) in picked.iter().enumerate() {
        let f = &cap.frames[i];
        let name = format!("images/{k:05}.png");
        let png = encode_png(&f.rgb, f.color_width, f.color_height)?;
        std::fs::write(dir.join(&name), png).map_err(|e| format!("{name}: {e}"))?;
        // Intrinsics are in depth pixels; the colour image is larger.
        let sx = f.color_width as f32 / f.width as f32;
        let sy = f.color_height as f32 / f.height as f32;
        let pose = poses[i].expect("picked frames have poses");
        // Camera-to-world, OpenGL convention (looks down −Z), as rows.
        let rows: Vec<[f32; 4]> = (0..4)
            .map(|r| [pose[r], pose[4 + r], pose[8 + r], pose[12 + r]])
            .collect();
        frames.push(serde_json::json!({
            "file_path": name,
            "transform_matrix": rows,
            "fl_x": f.intrinsics.fx * sx,
            "fl_y": f.intrinsics.fy * sy,
            "cx": f.intrinsics.cx * sx,
            "cy": f.intrinsics.cy * sy,
            "w": f.color_width,
            "h": f.color_height,
            "timestamp": f.timestamp,
        }));
    }
    // The fused surfels as a plain coloured point cloud.
    let splats = map.to_splats();
    let step = splats.len().div_ceil(max_points.max(1)).max(1);
    let idx: Vec<usize> = (0..splats.len()).step_by(step).collect();
    let mut ply = format!(
        "ply\nformat binary_little_endian 1.0\nelement vertex {}\n\
         property float x\nproperty float y\nproperty float z\n\
         property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n",
        idx.len()
    )
    .into_bytes();
    for &i in &idx {
        for v in splats.positions[i] {
            ply.extend_from_slice(&v.to_le_bytes());
        }
        for c in splats.rgb(i) {
            ply.push((c * 255.0).round() as u8);
        }
    }
    std::fs::write(dir.join("points.ply"), ply).map_err(|e| format!("points.ply: {e}"))?;
    let transforms = serde_json::json!({
        "camera_model": "OPENCV",
        "ply_file_path": "points.ply",
        "frames": frames,
    });
    std::fs::write(
        dir.join("transforms.json"),
        serde_json::to_vec_pretty(&transforms).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("transforms.json: {e}"))?;
    Ok(Exported {
        images: picked.len(),
        points: idx.len(),
        candidates: candidates.len(),
    })
}

/// Variance of the Laplacian of the green channel: low = blurred.
fn sharpness(f: &Frame) -> f32 {
    let (w, h) = (f.color_width as usize, f.color_height as usize);
    if w < 3 || h < 3 {
        return 0.0;
    }
    let g = |x: usize, y: usize| f.rgb[(y * w + x) * 3 + 1] as f32;
    let (mut sum, mut sq, mut n) = (0.0f64, 0.0f64, 0.0f64);
    for y in (1..h - 1).step_by(2) {
        for x in (1..w - 1).step_by(2) {
            let l = 4.0 * g(x, y) - g(x - 1, y) - g(x + 1, y) - g(x, y - 1) - g(x, y + 1);
            sum += l as f64;
            sq += (l * l) as f64;
            n += 1.0;
        }
    }
    let mean = sum / n;
    (sq / n - mean * mean) as f32
}

/// A minimal RGB8 PNG (no filtering; zlib via flate2).
fn encode_png(rgb: &[u8], w: u32, h: u32) -> Result<Vec<u8>, String> {
    let row = w as usize * 3;
    if rgb.len() != row * h as usize {
        return Err("image size mismatch".into());
    }
    let mut raw = Vec::with_capacity((row + 1) * h as usize);
    for r in rgb.chunks(row) {
        raw.push(0);
        raw.extend_from_slice(r);
    }
    let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
    z.write_all(&raw).map_err(|e| e.to_string())?;
    let idat = z.finish().map_err(|e| e.to_string())?;
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut chunk = |kind: &[u8; 4], data: &[u8]| {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let mut crc = crc32fast::Hasher::new();
        crc.update(kind);
        crc.update(data);
        out.extend_from_slice(kind);
        out.extend_from_slice(data);
        out.extend_from_slice(&crc.finalize().to_be_bytes());
    };
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit RGB, no interlace
    chunk(b"IHDR", &ihdr);
    chunk(b"IDAT", &idat);
    chunk(b"IEND", &[]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exports_a_capture_as_a_training_set() {
        let f = bonk_scene::fixture::desk(bonk_scene::fixture::DeskOptions::small());
        let cap = bonk_scene::fixture::scan(&f.splats_source, 12, 1.0);
        let dir = std::env::temp_dir().join(format!("bonk-dataset-{}", std::process::id()));
        let r = export(&cap, &dir, 0.01, 6, 5000).unwrap();
        assert!(
            r.images >= 5 && r.images <= 6 && r.points > 100,
            "{} {}",
            r.images,
            r.points
        );
        let t: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("transforms.json")).unwrap()).unwrap();
        let fr = &t["frames"][0];
        assert_eq!(
            fr["transform_matrix"][3],
            serde_json::json!([0.0, 0.0, 0.0, 1.0])
        );
        let png = std::fs::read(dir.join(fr["file_path"].as_str().unwrap())).unwrap();
        assert!(png.starts_with(b"\x89PNG"));
        std::fs::remove_dir_all(&dir).ok();
    }
}
