//! Niantic SPZ reader/writer (versions 2, 3 and 4).
//!
//! - v2/v3: one gzip stream holding a 16-byte header followed by attribute blocks.
//! - v4: a 32-byte plaintext header, a table of contents (16 bytes per stream:
//!   `u64 compressed, u64 uncompressed`) and one zstd stream per attribute.
//!
//! Values are decoded *raw* (no coordinate-system conversion), matching both the
//! SPZ spec default and PlayCanvas `splat-transform`. Gravity is applied later,
//! explicitly, by [`crate::gravity`] — never inferred from the file.

use std::io::{Read, Write};

use crate::splat::{SH_REST_COEFFS, SplatCloud};

const MAGIC: u32 = 0x5053_474e; // "NGSP" little-endian
const COLOR_SCALE: f32 = 0.15;
const FLAG_ANTIALIASED: u8 = 0x1;

#[derive(Debug)]
pub enum SpzError {
    Io(std::io::Error),
    Format(String),
}

impl std::fmt::Display for SpzError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SpzError::Io(e) => write!(f, "spz i/o: {e}"),
            SpzError::Format(m) => write!(f, "spz format: {m}"),
        }
    }
}

impl std::error::Error for SpzError {}

impl From<std::io::Error> for SpzError {
    fn from(e: std::io::Error) -> Self {
        SpzError::Io(e)
    }
}

fn fmt_err<T>(msg: impl Into<String>) -> Result<T, SpzError> {
    Err(SpzError::Format(msg.into()))
}

/// Summary of an SPZ header, cheap to read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpzHeader {
    pub version: u32,
    pub num_points: u32,
    pub sh_degree: u8,
    pub fractional_bits: u8,
    pub flags: u8,
}

fn u32_at(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

fn u64_at(b: &[u8], o: usize) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[o..o + 8]);
    u64::from_le_bytes(a)
}

fn parse_header(b: &[u8]) -> Result<SpzHeader, SpzError> {
    if b.len() < 16 {
        return fmt_err("file too small");
    }
    if u32_at(b, 0) != MAGIC {
        return fmt_err("bad magic (not NGSP)");
    }
    let h = SpzHeader {
        version: u32_at(b, 4),
        num_points: u32_at(b, 8),
        sh_degree: b[12],
        fractional_bits: b[13],
        flags: b[14],
    };
    if !(2..=4).contains(&h.version) {
        return fmt_err(format!("unsupported version {}", h.version));
    }
    if h.sh_degree as usize >= SH_REST_COEFFS.len() {
        return fmt_err(format!("unsupported SH degree {}", h.sh_degree));
    }
    if h.fractional_bits > 23 {
        return fmt_err(format!("implausible fractional bits {}", h.fractional_bits));
    }
    Ok(h)
}

fn is_gzip(b: &[u8]) -> bool {
    b.len() >= 2 && b[0] == 0x1f && b[1] == 0x8b
}

/// Read just the header (decompresses only as much as needed for v2/v3).
pub fn read_header(bytes: &[u8]) -> Result<SpzHeader, SpzError> {
    if is_gzip(bytes) {
        let mut d = flate2::read::GzDecoder::new(bytes);
        let mut head = [0u8; 16];
        d.read_exact(&mut head)?;
        parse_header(&head)
    } else {
        parse_header(bytes)
    }
}

struct Streams {
    positions: Vec<u8>,
    alphas: Vec<u8>,
    colors: Vec<u8>,
    scales: Vec<u8>,
    rotations: Vec<u8>,
    sh: Vec<u8>,
}

fn expected_sizes(h: &SpzHeader) -> [usize; 6] {
    let n = h.num_points as usize;
    let rot = if h.version == 2 { 3 } else { 4 };
    let sh = SH_REST_COEFFS[h.sh_degree as usize] * 3;
    [n * 9, n, n * 3, n * 3, n * rot, n * sh]
}

fn split_streams(h: &SpzHeader, bytes: &[u8]) -> Result<Streams, SpzError> {
    let sizes = expected_sizes(h);
    if h.version >= 4 {
        if bytes.len() < 32 {
            return fmt_err("v4 header truncated");
        }
        let num_streams = bytes[15] as usize;
        let toc = u32_at(bytes, 16) as usize;
        let expected_streams = if h.sh_degree == 0 { 5 } else { 6 };
        if num_streams != expected_streams {
            return fmt_err(format!(
                "v4: {num_streams} streams, expected {expected_streams}"
            ));
        }
        if toc < 32 || toc + num_streams * 16 > bytes.len() {
            return fmt_err("v4: table of contents out of range");
        }
        let mut offset = toc + num_streams * 16;
        let mut out: Vec<Vec<u8>> = Vec::with_capacity(6);
        for (i, &want) in sizes.iter().enumerate().take(num_streams) {
            let compressed = u64_at(bytes, toc + i * 16) as usize;
            let uncompressed = u64_at(bytes, toc + i * 16 + 8) as usize;
            if uncompressed != want {
                return fmt_err(format!(
                    "v4: stream {i} is {uncompressed} bytes, expected {want}"
                ));
            }
            let end = offset
                .checked_add(compressed)
                .filter(|&e| e <= bytes.len())
                .ok_or_else(|| SpzError::Format(format!("v4: stream {i} out of range")))?;
            let mut src = &bytes[offset..end];
            let mut dec = ruzstd::decoding::StreamingDecoder::new(&mut src)
                .map_err(|e| SpzError::Format(format!("v4: zstd stream {i}: {e}")))?;
            let mut buf = Vec::with_capacity(want);
            dec.read_to_end(&mut buf)?;
            if buf.len() != want {
                return fmt_err(format!(
                    "v4: stream {i} decompressed to {} bytes",
                    buf.len()
                ));
            }
            out.push(buf);
            offset = end;
        }
        if out.len() == 5 {
            out.push(Vec::new());
        }
        let sh = out.pop().unwrap_or_default();
        let rotations = out.pop().unwrap_or_default();
        let scales = out.pop().unwrap_or_default();
        let colors = out.pop().unwrap_or_default();
        let alphas = out.pop().unwrap_or_default();
        let positions = out.pop().unwrap_or_default();
        Ok(Streams {
            positions,
            alphas,
            colors,
            scales,
            rotations,
            sh,
        })
    } else {
        let total: usize = sizes.iter().sum();
        if bytes.len() < 16 + total {
            return fmt_err(format!(
                "payload truncated: {} < {}",
                bytes.len(),
                16 + total
            ));
        }
        let mut o = 16;
        let mut take = |n: usize| {
            let v = bytes[o..o + n].to_vec();
            o += n;
            v
        };
        Ok(Streams {
            positions: take(sizes[0]),
            alphas: take(sizes[1]),
            colors: take(sizes[2]),
            scales: take(sizes[3]),
            rotations: take(sizes[4]),
            sh: take(sizes[5]),
        })
    }
}

/// Decode an SPZ file (any supported version) into a [`SplatCloud`].
pub fn read(bytes: &[u8]) -> Result<SplatCloud, SpzError> {
    let owned;
    let raw: &[u8] = if is_gzip(bytes) {
        let mut d = flate2::read::GzDecoder::new(bytes);
        let mut v = Vec::new();
        d.read_to_end(&mut v)?;
        owned = v;
        &owned
    } else {
        bytes
    };
    let h = parse_header(raw)?;
    if h.version < 4 && !is_gzip(bytes) {
        return fmt_err("v2/v3 file is not gzip-compressed");
    }
    let s = split_streams(&h, raw)?;
    let n = h.num_points as usize;
    let pos_scale = 1.0 / (1u32 << h.fractional_bits) as f32;
    let rest = SH_REST_COEFFS[h.sh_degree as usize] * 3;

    let mut cloud = SplatCloud {
        sh_degree: h.sh_degree,
        antialiased: h.flags & FLAG_ANTIALIASED != 0,
        ..Default::default()
    };
    cloud.positions.reserve(n);
    for i in 0..n {
        let mut p = [0.0f32; 3];
        for (c, pc) in p.iter_mut().enumerate() {
            let o = i * 9 + c * 3;
            let b = &s.positions[o..o + 3];
            let mut v = (b[0] as i32) | ((b[1] as i32) << 8) | ((b[2] as i32) << 16);
            if v & 0x80_0000 != 0 {
                v |= !0xff_ffff;
            }
            *pc = v as f32 * pos_scale;
        }
        cloud.positions.push(p);
        cloud.opacities.push(s.alphas[i] as f32 / 255.0);
        let c = &s.colors[i * 3..i * 3 + 3];
        cloud
            .sh_dc
            .push([0, 1, 2].map(|k| (c[k] as f32 / 255.0 - 0.5) / COLOR_SCALE));
        let sc = &s.scales[i * 3..i * 3 + 3];
        cloud
            .log_scales
            .push([0, 1, 2].map(|k| sc[k] as f32 / 16.0 - 10.0));
        cloud.rotations.push(if h.version == 2 {
            decode_rot_v2(&s.rotations[i * 3..i * 3 + 3])
        } else {
            decode_rot_v3(u32_at(&s.rotations, i * 4))
        });
    }
    cloud.sh_rest = s.sh[..n * rest]
        .iter()
        .map(|&b| (b as f32 - 128.0) / 128.0)
        .collect();
    cloud.validate().map_err(SpzError::Format)?;
    Ok(cloud)
}

fn decode_rot_v2(b: &[u8]) -> [f32; 4] {
    let x = b[0] as f32 / 127.5 - 1.0;
    let y = b[1] as f32 / 127.5 - 1.0;
    let z = b[2] as f32 / 127.5 - 1.0;
    let w = (1.0 - (x * x + y * y + z * z)).max(0.0).sqrt();
    [x, y, z, w]
}

fn decode_rot_v3(mut packed: u32) -> [f32; 4] {
    const MASK: u32 = (1 << 9) - 1;
    let largest = (packed >> 30) as usize;
    let mut q = [0.0f32; 4];
    let mut sum = 0.0;
    for j in (0..4).rev() {
        if j != largest {
            let mag = packed & MASK;
            let neg = (packed >> 9) & 1;
            packed >>= 10;
            let mut v = std::f32::consts::FRAC_1_SQRT_2 * mag as f32 / MASK as f32;
            if neg == 1 {
                v = -v;
            }
            q[j] = v;
            sum += v * v;
        }
    }
    // Keep the decoded "largest" component strictly largest so that
    // re-encoding picks the same index (makes write∘read idempotent).
    let max_small = (0..4)
        .filter(|&j| j != largest)
        .map(|j| q[j].abs())
        .fold(0.0f32, f32::max);
    q[largest] = (1.0 - sum)
        .max(0.0)
        .sqrt()
        .max(max_small * (1.0 + 1e-6) + f32::MIN_POSITIVE);
    q
}

fn encode_rot_v3(q: [f32; 4]) -> u32 {
    // Only renormalise when clearly off-unit: decoded quaternions must
    // re-encode to the same bits (see `quantize`).
    let n2 = q.iter().map(|v| v * v).sum::<f32>();
    let q = if (n2 - 1.0).abs() > 1e-3 {
        crate::math::quat_normalize(q)
    } else {
        q
    };
    let mut largest = 0;
    for i in 1..4 {
        if q[i].abs() > q[largest].abs() {
            largest = i;
        }
    }
    let sign = if q[largest] < 0.0 { -1.0 } else { 1.0 };
    let mut packed = largest as u32;
    for (j, &qj) in q.iter().enumerate() {
        if j != largest {
            let v = qj * sign;
            let mag = ((v.abs() / std::f32::consts::FRAC_1_SQRT_2) * 511.0)
                .round()
                .clamp(0.0, 511.0) as u32;
            let neg = (v < 0.0) as u32;
            packed = (packed << 10) | (neg << 9) | mag;
        }
    }
    packed
}

/// Options for [`write`].
#[derive(Debug, Clone, Copy)]
pub struct WriteOptions {
    /// 3 (gzip, the widely supported default) or 4 (per-stream zstd).
    pub version: u32,
    /// Fixed-point fractional bits for positions (12 = 0.24 mm steps, ±2 km range).
    pub fractional_bits: u8,
}

impl Default for WriteOptions {
    fn default() -> Self {
        Self {
            version: 3,
            fractional_bits: 12,
        }
    }
}

fn q8(v: f32) -> u8 {
    v.round().clamp(0.0, 255.0) as u8
}

fn encode_streams(cloud: &SplatCloud, opts: &WriteOptions) -> Result<[Vec<u8>; 6], SpzError> {
    cloud.validate().map_err(SpzError::Format)?;
    let n = cloud.len();
    let fixed = (1u32 << opts.fractional_bits) as f32;
    let limit = (1i32 << 23) - 1;
    let mut positions = Vec::with_capacity(n * 9);
    for p in &cloud.positions {
        for &c in p {
            let v = (c * fixed).round();
            if !v.is_finite() || v.abs() > limit as f32 {
                return fmt_err(format!("position {c} out of 24-bit range"));
            }
            let v = v as i32;
            positions.extend_from_slice(&v.to_le_bytes()[..3]);
        }
    }
    let alphas = cloud.opacities.iter().map(|&a| q8(a * 255.0)).collect();
    let colors = cloud
        .sh_dc
        .iter()
        .flat_map(|c| c.map(|v| q8((v * COLOR_SCALE + 0.5) * 255.0)))
        .collect();
    let scales = cloud
        .log_scales
        .iter()
        .flat_map(|s| s.map(|v| q8((v + 10.0) * 16.0)))
        .collect();
    let rotations = cloud
        .rotations
        .iter()
        .flat_map(|&q| encode_rot_v3(q).to_le_bytes())
        .collect();
    let sh = cloud
        .sh_rest
        .iter()
        .map(|&v| q8(v * 128.0 + 128.0))
        .collect();
    Ok([positions, alphas, colors, scales, rotations, sh])
}

/// Snap a cloud to SPZ precision so that `write` → `read` is the identity on
/// the result (iterates because smallest-three rotation packing can flip the
/// "largest" component on near-ties; converges in ≤ 2 rounds in practice).
pub fn quantize(cloud: &SplatCloud, opts: WriteOptions) -> Result<SplatCloud, SpzError> {
    let mut cur = read(&write(cloud, opts)?)?;
    for _ in 0..8 {
        let next = read(&write(&cur, opts)?)?;
        if next == cur {
            return Ok(cur);
        }
        cur = next;
    }
    fmt_err("quantisation did not reach a fixed point")
}

/// Encode a [`SplatCloud`] as SPZ.
pub fn write(cloud: &SplatCloud, opts: WriteOptions) -> Result<Vec<u8>, SpzError> {
    let streams = encode_streams(cloud, &opts)?;
    let mut header = Vec::with_capacity(32);
    header.extend_from_slice(&MAGIC.to_le_bytes());
    header.extend_from_slice(&opts.version.to_le_bytes());
    header.extend_from_slice(&(cloud.len() as u32).to_le_bytes());
    header.push(cloud.sh_degree);
    header.push(opts.fractional_bits);
    header.push(if cloud.antialiased {
        FLAG_ANTIALIASED
    } else {
        0
    });
    match opts.version {
        3 => {
            header.push(0);
            let mut gz = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
            gz.write_all(&header)?;
            for s in &streams {
                gz.write_all(s)?;
            }
            Ok(gz.finish()?)
        }
        4 => {
            let used = if cloud.sh_degree == 0 { 5 } else { 6 };
            header.push(used as u8);
            header.extend_from_slice(&32u32.to_le_bytes());
            header.resize(32, 0);
            let compressed: Vec<Vec<u8>> = streams[..used]
                .iter()
                .map(|s| {
                    ruzstd::encoding::compress_to_vec(
                        s.as_slice(),
                        ruzstd::encoding::CompressionLevel::Fastest,
                    )
                })
                .collect();
            let mut out = header;
            for (c, s) in compressed.iter().zip(&streams) {
                out.extend_from_slice(&(c.len() as u64).to_le_bytes());
                out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            }
            for c in &compressed {
                out.extend_from_slice(c);
            }
            Ok(out)
        }
        v => fmt_err(format!("cannot write SPZ version {v} (supported: 3, 4)")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::quat_normalize;

    fn sample(n: usize, sh_degree: u8) -> SplatCloud {
        let mut c = SplatCloud {
            sh_degree,
            ..Default::default()
        };
        let mut seed = 12345u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        for _ in 0..n {
            c.positions
                .push([rnd() * 4.0 - 2.0, rnd() * 2.0, rnd() * 4.0 - 2.0]);
            c.log_scales
                .push([rnd() * -6.0 - 2.0, rnd() * -6.0 - 2.0, rnd() * -6.0 - 2.0]);
            c.rotations.push(quat_normalize([
                rnd() - 0.5,
                rnd() - 0.5,
                rnd() - 0.5,
                rnd() - 0.5,
            ]));
            c.opacities.push(rnd());
            c.sh_dc
                .push([rnd() * 3.0 - 1.5, rnd() * 3.0 - 1.5, rnd() * 3.0 - 1.5]);
            for _ in 0..c.sh_rest_per_splat() {
                c.sh_rest.push(rnd() * 1.6 - 0.8);
            }
        }
        c
    }

    fn quat_close(a: [f32; 4], b: [f32; 4], tol: f32) -> bool {
        let d = (a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]).abs();
        d > 1.0 - tol
    }

    fn assert_roundtrip(version: u32, sh: u8) {
        let src = sample(500, sh);
        let opts = WriteOptions {
            version,
            ..Default::default()
        };
        let bytes = write(&src, opts).unwrap();
        let header = read_header(&bytes).unwrap();
        assert_eq!(header.version, version);
        assert_eq!(header.num_points, 500);
        let got = read(&bytes).unwrap();
        assert_eq!(got.len(), src.len());
        assert_eq!(got.sh_degree, sh);
        for i in 0..src.len() {
            for k in 0..3 {
                assert!((got.positions[i][k] - src.positions[i][k]).abs() <= 0.5 / 4096.0 + 1e-6);
                assert!((got.log_scales[i][k] - src.log_scales[i][k]).abs() <= 1.0 / 32.0 + 1e-5);
                assert!(
                    (got.sh_dc[i][k] - src.sh_dc[i][k]).abs() <= 0.5 / 255.0 / COLOR_SCALE + 1e-4
                );
            }
            assert!((got.opacities[i] - src.opacities[i]).abs() <= 0.5 / 255.0 + 1e-6);
            assert!(
                quat_close(got.rotations[i], src.rotations[i], 2e-5),
                "rotation {i}"
            );
        }
        for (a, b) in got.sh_rest.iter().zip(&src.sh_rest) {
            assert!((a - b).abs() <= 0.5 / 128.0 + 1e-6);
        }
        // After `quantize`, encode/decode is the identity (digests are stable).
        let q = quantize(&src, opts).unwrap();
        assert_eq!(read(&write(&q, opts).unwrap()).unwrap(), q);
    }

    #[test]
    fn roundtrip_v3() {
        assert_roundtrip(3, 0);
        assert_roundtrip(3, 2);
    }

    #[test]
    fn roundtrip_v4() {
        assert_roundtrip(4, 0);
        assert_roundtrip(4, 3);
    }

    #[test]
    fn rejects_garbage() {
        assert!(read(b"not an spz file at all").is_err());
        assert!(read(&[0u8; 40]).is_err());
    }
}
