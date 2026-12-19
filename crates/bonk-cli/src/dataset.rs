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
    /// The images are the phone's full-resolution photos (`.photos`), not
    /// the capture's 512×384 colour.
    pub full_res: bool,
}

/// One full-resolution photo of a capture frame (from a `.photos` file).
pub struct Photo<'a> {
    pub frame: usize,
    pub width: u32,
    pub height: u32,
    pub jpeg: &'a [u8],
}

/// Read a `.photos` file written by Bonk Scan (see PhotoRecorder in
/// apps/ios/BonkScan/CaptureRecorder.swift).
pub fn read_photos(bytes: &[u8]) -> Result<Vec<Photo<'_>>, String> {
    if bytes.len() < 12 || &bytes[..8] != b"BONKPHO1" {
        return Err("not a .photos file".into());
    }
    let len = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let json = bytes.get(12..12 + len).ok_or("photos manifest truncated")?;
    let m: serde_json::Value =
        serde_json::from_slice(json).map_err(|e| format!("photos manifest: {e}"))?;
    if m["format"] != "bonk-photos/1" {
        return Err(format!("unknown photos format {}", m["format"]));
    }
    let base = 12 + len;
    let num = |v: &serde_json::Value, k: &str| v[k].as_u64().ok_or(format!("photo without {k}"));
    m["photos"]
        .as_array()
        .ok_or("photos manifest without photos")?
        .iter()
        .map(|p| {
            let (o, n) = (num(p, "offset")? as usize, num(p, "length")? as usize);
            Ok(Photo {
                frame: num(p, "frame")? as usize,
                width: num(p, "width")? as u32,
                height: num(p, "height")? as u32,
                jpeg: bytes
                    .get(base + o..base + o + n)
                    .ok_or("photo out of range")?,
            })
        })
        .collect()
}

pub fn export(
    cap: &Capture,
    photos: Option<&[Photo]>,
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
    let images = dir.join("images");
    std::fs::create_dir_all(&images).map_err(|e| format!("{}: {e}", images.display()))?;
    // The phone's full-resolution photos when there are: each was taken at a
    // capture frame, so it has that frame's (drift-corrected) pose.
    let usable: Vec<&Photo> = photos
        .unwrap_or_default()
        .iter()
        .filter(|p| poses.get(p.frame).is_some_and(|q| q.is_some()))
        .collect();
    let mut frames = Vec::new();
    let full_res = !usable.is_empty();
    if full_res {
        let step = usable.len().div_ceil(max_images.max(1)).max(1);
        for (k, p) in usable.iter().step_by(step).enumerate() {
            let f = &cap.frames[p.frame];
            let name = format!("images/{k:05}.jpg");
            std::fs::write(dir.join(&name), p.jpeg).map_err(|e| format!("{name}: {e}"))?;
            frames.push(frame_json(
                f,
                poses[p.frame].unwrap(),
                &name,
                p.width,
                p.height,
            ));
        }
    }
    // Spread the images over the whole scan; in each stretch keep the
    // sharpest frame (motion blur is the commonest flaw in a handheld scan).
    let chunk = candidates.len().div_ceil(max_images.max(1));
    let picked: Vec<usize> = if full_res {
        Vec::new()
    } else {
        candidates.clone()
    };
    let picked: Vec<usize> = picked
        .chunks(chunk)
        .filter_map(|c| {
            c.iter()
                .copied()
                .max_by(|&a, &b| sharpness(&cap.frames[a]).total_cmp(&sharpness(&cap.frames[b])))
        })
        .collect();
    for &i in &picked {
        let f = &cap.frames[i];
        let name = format!("images/{:05}.png", frames.len());
        let png = encode_png(&f.rgb, f.color_width, f.color_height)?;
        std::fs::write(dir.join(&name), png).map_err(|e| format!("{name}: {e}"))?;
        let pose = poses[i].expect("picked frames have poses");
        frames.push(frame_json(f, pose, &name, f.color_width, f.color_height));
    }
    let n_images = frames.len();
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
        images: n_images,
        points: idx.len(),
        candidates: candidates.len(),
        full_res,
    })
}

/// A Nerfstudio frame: an image of `w`×`h` pixels taken at capture frame `f`
/// (same field of view as its depth map), seen from `pose`.
fn frame_json(f: &Frame, pose: [f32; 16], name: &str, w: u32, h: u32) -> serde_json::Value {
    // Intrinsics are in depth pixels; the image is larger.
    let sx = w as f32 / f.width as f32;
    let sy = h as f32 / f.height as f32;
    // Camera-to-world, OpenGL convention (looks down −Z), as rows.
    let rows: Vec<[f32; 4]> = (0..4)
        .map(|r| [pose[r], pose[4 + r], pose[8 + r], pose[12 + r]])
        .collect();
    serde_json::json!({
        "file_path": name,
        "transform_matrix": rows,
        "fl_x": f.intrinsics.fx * sx,
        "fl_y": f.intrinsics.fy * sy,
        "cx": f.intrinsics.cx * sx,
        "cy": f.intrinsics.cy * sy,
        "w": w,
        "h": h,
        "timestamp": f.timestamp,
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
        let r = export(&cap, None, &dir, 0.01, 6, 5000).unwrap();
        assert!(!r.full_res);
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

    #[test]
    fn full_resolution_photos_are_used_when_the_phone_kept_them() {
        let f = bonk_scene::fixture::desk(bonk_scene::fixture::DeskOptions::small());
        let cap = bonk_scene::fixture::scan(&f.splats_source, 12, 1.0);
        // A .photos file as Bonk Scan writes it: two (stand-in) JPEGs.
        let (a, b) = (
            b"\xff\xd8first\xff\xd9".to_vec(),
            b"\xff\xd8second\xff\xd9".to_vec(),
        );
        let json = serde_json::json!({"format": "bonk-photos/1", "photos": [
            {"frame": 2, "width": 1920, "height": 1440, "offset": 0, "length": a.len()},
            {"frame": 7, "width": 1920, "height": 1440, "offset": a.len(), "length": b.len()},
        ]})
        .to_string();
        let mut bytes = b"BONKPHO1".to_vec();
        bytes.extend_from_slice(&(json.len() as u32).to_le_bytes());
        bytes.extend_from_slice(json.as_bytes());
        bytes.extend_from_slice(&a);
        bytes.extend_from_slice(&b);
        let photos = read_photos(&bytes).unwrap();
        let dir = std::env::temp_dir().join(format!("bonk-photos-{}", std::process::id()));
        let r = export(&cap, Some(&photos), &dir, 0.01, 400, 5000).unwrap();
        assert!(r.full_res && r.images == 2, "{} images", r.images);
        assert_eq!(std::fs::read(dir.join("images/00001.jpg")).unwrap(), b);
        let t: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("transforms.json")).unwrap()).unwrap();
        let fr = &t["frames"][0];
        assert_eq!(fr["w"], 1920);
        let k = cap.frames[2].intrinsics.fx * 1920.0 / cap.frames[2].width as f32;
        assert!((fr["fl_x"].as_f64().unwrap() as f32 - k).abs() < 1e-3);
        std::fs::remove_dir_all(&dir).ok();
    }
}
