//! Raw RGB-D captures: what a scanner records before fusion.
//!
//! One [`Frame`] = a metric depth map, colour at the same resolution, the
//! camera intrinsics in that resolution's pixels, and the camera-to-world
//! pose in the device's **gravity-aligned** world frame (ARKit with
//! `worldAlignment = .gravity`, WebXR `local-floor`): +Y up, metres. Camera
//! convention is OpenGL/ARKit: the camera looks down −Z, +Y is up in the
//! image, and image rows grow downwards.
//!
//! A `.bonkcap` file stores a whole capture so it can be re-fused later on a
//! bigger machine (`bonk fuse`). Layout mirrors the `.bonk` bundle:
//! `"BONKCAP1"`, u32 manifest length, JSON manifest, then one deflate chunk
//! per frame (depth as u16 millimetres, confidence u8, RGB u8).

use std::io::{Read, Write};

use serde::{Deserialize, Serialize};

use crate::gravity::{GravityFrame, GravitySource};
use crate::math::Vec3;

pub const MAGIC: &[u8; 8] = b"BONKCAP1";

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Intrinsics {
    pub fx: f32,
    pub fy: f32,
    pub cx: f32,
    pub cy: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub intrinsics: Intrinsics,
    /// Camera-to-world, column-major 4×4 (as `simd_float4x4` / WebXR `matrix`).
    pub pose: [f32; 16],
    /// Metric depth along the optical axis, row-major; 0 or non-finite = invalid.
    pub depth: Vec<f32>,
    /// Per-pixel confidence 0 (low) … 2 (high), ARKit convention. Optional.
    pub confidence: Option<Vec<u8>>,
    /// RGB8, row-major, at `color_width × color_height` (same field of view
    /// as the depth map; phones send 2× the depth resolution).
    pub rgb: Vec<u8>,
    pub color_width: u32,
    pub color_height: u32,
    pub timestamp: f64,
    /// Camera exposure offset (EV) from the device's auto-exposure target:
    /// −2 = this frame came out 2 stops darker than metered. 0 = unknown.
    pub exposure_offset: f32,
    /// False for frames recorded while tracking was limited (diagnostics
    /// only: their poses are not trusted, so fusion skips them).
    pub tracking_ok: bool,
}

impl Frame {
    pub fn validate(&self) -> Result<(), String> {
        let n = self.width as usize * self.height as usize;
        if n == 0 {
            return Err("empty frame".into());
        }
        if self.depth.len() != n {
            return Err(format!(
                "depth has {} values, expected {n}",
                self.depth.len()
            ));
        }
        let cn = self.color_width as usize * self.color_height as usize;
        if cn == 0 || self.rgb.len() != cn * 3 {
            return Err(format!(
                "rgb has {} bytes, expected {}×{}×3",
                self.rgb.len(),
                self.color_width,
                self.color_height
            ));
        }
        if self.confidence.as_ref().is_some_and(|c| c.len() != n) {
            return Err("confidence size mismatch".into());
        }
        if self.pose.iter().any(|v| !v.is_finite()) {
            return Err("pose is not finite".into());
        }
        Ok(())
    }

    /// Camera position in the world frame.
    pub fn eye(&self) -> Vec3 {
        [self.pose[12], self.pose[13], self.pose[14]]
    }

    /// Transform a camera-frame point to the world frame.
    pub fn to_world(&self, p: Vec3) -> Vec3 {
        let m = &self.pose;
        [
            m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
            m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
            m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
        ]
    }

    /// Camera-frame point for pixel centre (u, v) at depth `d`.
    pub fn unproject(&self, u: f32, v: f32, d: f32) -> Vec3 {
        let k = &self.intrinsics;
        [
            (u + 0.5 - k.cx) / k.fx * d,
            -(v + 0.5 - k.cy) / k.fy * d,
            -d,
        ]
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameMeta {
    pub width: u32,
    pub height: u32,
    pub intrinsics: Intrinsics,
    pub pose: Vec<f32>,
    pub timestamp: f64,
    pub has_confidence: bool,
    /// Colour resolution (0 in older captures = same as depth).
    #[serde(default)]
    pub color_width: u32,
    #[serde(default)]
    pub color_height: u32,
    pub offset: u64,
    pub length: u64,
    /// Per-frame diagnostics written by Bonk Scan (unknown fields ignored).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra: Option<FrameExtra>,
}

impl FrameMeta {
    fn tracking_ok(&self) -> bool {
        self.extra
            .as_ref()
            .and_then(|e| e.tracking.as_deref())
            .is_none_or(|t| t == "normal")
    }

    /// Planning facts, without decoding the frame.
    pub fn info(&self) -> crate::refine::FrameInfo {
        crate::refine::FrameInfo {
            timestamp: self.timestamp,
            eye: [
                self.pose.get(12).copied().unwrap_or(0.0),
                self.pose.get(13).copied().unwrap_or(0.0),
                self.pose.get(14).copied().unwrap_or(0.0),
            ],
            tracking_ok: self.tracking_ok(),
        }
    }

    /// Decode this frame from its compressed chunk (`length` bytes at `offset`).
    pub fn decode(&self, data: &[u8]) -> Result<Frame, String> {
        let mut raw = Vec::new();
        flate2::read::DeflateDecoder::new(data)
            .read_to_end(&mut raw)
            .map_err(|e| e.to_string())?;
        let n = self.width as usize * self.height as usize;
        let (cw, ch) = if self.color_width == 0 {
            (self.width, self.height)
        } else {
            (self.color_width, self.color_height)
        };
        let cn = cw as usize * ch as usize;
        let need = n * 2 + if self.has_confidence { n } else { 0 } + cn * 3;
        if raw.len() != need || self.pose.len() != 16 {
            return Err("malformed".into());
        }
        let depth = raw[..n * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c) as f32 / 1000.0)
            .collect();
        let mut o = n * 2;
        let confidence = self.has_confidence.then(|| {
            o += n;
            raw[o - n..o].to_vec()
        });
        let mut pose = [0.0; 16];
        pose.copy_from_slice(&self.pose);
        raw.drain(..o);
        Ok(Frame {
            width: self.width,
            height: self.height,
            intrinsics: self.intrinsics,
            pose,
            depth,
            confidence,
            rgb: raw,
            color_width: cw,
            color_height: ch,
            timestamp: self.timestamp,
            exposure_offset: self
                .extra
                .as_ref()
                .and_then(|e| e.exposure_offset)
                .filter(|v| v.is_finite())
                .unwrap_or(0.0),
            tracking_ok: self.tracking_ok(),
        })
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FrameExtra {
    /// "normal", or why tracking was limited ("limited:excessiveMotion", …).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tracking: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exposure_offset: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CaptureManifest {
    pub format: String,
    /// Free-form device description ("iPhone17,1 LiDAR", "WebXR depth-sensing").
    pub device: String,
    /// Gravity in the capture's world frame (normally straight down −Y).
    pub gravity: GravityFrame,
    pub frames: Vec<FrameMeta>,
}

impl CaptureManifest {
    /// Bytes before the manifest: magic + its length.
    pub const PREFIX: usize = 12;

    /// Manifest length from a capture's first `PREFIX` bytes.
    pub fn len_from_prefix(prefix: &[u8]) -> Result<usize, String> {
        if prefix.len() < Self::PREFIX || &prefix[..8] != MAGIC {
            return Err("not a .bonkcap capture".into());
        }
        Ok(u32::from_le_bytes([prefix[8], prefix[9], prefix[10], prefix[11]]) as usize)
    }

    /// The manifest, from a capture's head (at least the prefix and the
    /// manifest), and where the frame payload starts: frame offsets count
    /// from there.
    pub fn read(head: &[u8]) -> Result<(Self, usize), String> {
        let len = Self::len_from_prefix(head)?;
        let json = head
            .get(Self::PREFIX..Self::PREFIX + len)
            .ok_or("manifest truncated")?;
        let m: CaptureManifest =
            serde_json::from_slice(json).map_err(|e| format!("capture manifest: {e}"))?;
        if m.format != "bonk-capture/1" {
            return Err(format!("unknown capture format {:?}", m.format));
        }
        Ok((m, Self::PREFIX + len))
    }
}

#[derive(Debug, Clone)]
pub struct Capture {
    pub device: String,
    pub gravity: GravityFrame,
    pub frames: Vec<Frame>,
}

impl Capture {
    /// A capture whose world frame is gravity-aligned by the tracking system
    /// (ARKit `.gravity`, WebXR): gravity is −Y, measured by the device IMU.
    pub fn gravity_aligned(device: &str, imu_samples: u32) -> Self {
        Self {
            device: device.into(),
            gravity: GravityFrame::new(
                [0.0, -1.0, 0.0],
                GravitySource::Imu {
                    samples: imu_samples,
                },
            )
            .expect("unit vector"),
            frames: Vec::new(),
        }
    }

    /// Index of the first frame to trust. A capture whose tracker snapped
    /// (≥ 0.5 m faster than anyone walks) within its first fifth started on
    /// poses that were sliding: on a real scan, 16 frames slid 1.35 m while
    /// tracking said "normal", then snapped back, smearing a fan of streaks
    /// across the room. Everything before such a snap is dropped.
    pub fn settled_start(&self) -> usize {
        let infos: Vec<_> = self
            .frames
            .iter()
            .map(crate::refine::FrameInfo::from)
            .collect();
        crate::refine::settled_start(&infos)
    }

    pub fn write(&self) -> Result<Vec<u8>, String> {
        let mut payload = Vec::new();
        let mut metas = Vec::with_capacity(self.frames.len());
        for f in &self.frames {
            f.validate()?;
            let mut enc =
                flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::fast());
            let io = |e: std::io::Error| e.to_string();
            for &d in &f.depth {
                let mm = if d.is_finite() && d > 0.0 {
                    (d * 1000.0).round().min(65535.0) as u16
                } else {
                    0
                };
                enc.write_all(&mm.to_le_bytes()).map_err(io)?;
            }
            if let Some(c) = &f.confidence {
                enc.write_all(c).map_err(io)?;
            }
            enc.write_all(&f.rgb).map_err(io)?;
            let bytes = enc.finish().map_err(io)?;
            metas.push(FrameMeta {
                width: f.width,
                height: f.height,
                intrinsics: f.intrinsics,
                pose: f.pose.to_vec(),
                timestamp: f.timestamp,
                has_confidence: f.confidence.is_some(),
                color_width: f.color_width,
                color_height: f.color_height,
                offset: payload.len() as u64,
                length: bytes.len() as u64,
                extra: (f.exposure_offset != 0.0 || !f.tracking_ok).then(|| FrameExtra {
                    tracking: Some(if f.tracking_ok { "normal" } else { "limited" }.into()),
                    exposure_offset: (f.exposure_offset != 0.0).then_some(f.exposure_offset),
                }),
            });
            payload.extend_from_slice(&bytes);
        }
        let manifest = CaptureManifest {
            format: "bonk-capture/1".into(),
            device: self.device.clone(),
            gravity: self.gravity,
            frames: metas,
        };
        let json = serde_json::to_vec(&manifest).map_err(|e| e.to_string())?;
        let mut out = Vec::with_capacity(12 + json.len() + payload.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(json.len() as u32).to_le_bytes());
        out.extend_from_slice(&json);
        out.extend_from_slice(&payload);
        Ok(out)
    }

    pub fn read(bytes: &[u8]) -> Result<Self, String> {
        let (m, base) = CaptureManifest::read(bytes)?;
        let frames = m
            .frames
            .iter()
            .enumerate()
            .map(|(i, fm)| {
                let start = base + fm.offset as usize;
                let data = bytes
                    .get(start..start + fm.length as usize)
                    .ok_or(format!("frame {i} out of range"))?;
                fm.decode(data).map_err(|e| format!("frame {i}: {e}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Capture {
            device: m.device,
            gravity: m.gravity,
            frames,
        })
    }
}
