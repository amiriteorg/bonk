//! The statistics of a run. Everything here is in textbooks; the tests check
//! it against published values.

/// `u` in 0..1 for one draw: a pure function of the experiment's seed, what
/// is drawn and the trial. So a new value leaves the others' draws alone,
/// and all conditions meet the same luck, which makes them comparable.
pub fn uniform(seed: u64, name: &str, trial: u32) -> f64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in seed
        .to_le_bytes()
        .iter()
        .chain(name.as_bytes())
        .chain(&[0xff])
        .chain(&trial.to_le_bytes())
    {
        h = (h ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    // SplitMix64's finaliser: FNV alone leaves neighbours alike.
    h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    ((h >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

/// Standard normal quantile (Acklam; relative error below 1.2e-9).
pub fn normal_quantile(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969683028665376e1,
        2.209460984245205e2,
        -2.759285104469687e2,
        1.38357751867269e2,
        -3.066479806614716e1,
        2.506628277459239,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e1,
        1.615858368580409e2,
        -1.556989798598866e2,
        6.680131188771972e1,
        -1.328068155288572e1,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-3,
        -3.223964580411365e-1,
        -2.400758277161838,
        -2.549732539343734,
        4.374664141464968,
        2.938163982698783,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-3,
        3.224671290700398e-1,
        2.445134137142996,
        3.754408661907416,
    ];
    let poly = |c: &[f64], x: f64| c.iter().fold(0.0, |a, k| a * x + k);
    if p < 0.02425 {
        let q = (-2.0 * libm::log(p)).sqrt();
        poly(&C, q) / (poly(&D, q) * q + 1.0)
    } else if p > 1.0 - 0.02425 {
        -normal_quantile(1.0 - p)
    } else {
        let q = p - 0.5;
        let r = q * q;
        poly(&A, r) * q / (poly(&B, r) * r + 1.0)
    }
}

/// Student's t, two-sided 95 % (Cornish–Fisher; within 1 % from 4 degrees of
/// freedom).
pub fn t95(freedom: f64) -> f64 {
    if freedom < 4.0 {
        return [12.706, 12.706, 4.303, 3.182][freedom.max(0.0) as usize];
    }
    let z = 1.959_963_985f64;
    z + (z.powi(3) + z) / (4.0 * freedom)
        + (5.0 * z.powi(5) + 16.0 * z.powi(3) + 3.0 * z) / (96.0 * freedom.powi(2))
        + (3.0 * z.powi(7) + 19.0 * z.powi(5) + 17.0 * z.powi(3) - 15.0 * z)
            / (384.0 * freedom.powi(3))
}

/// Mean and sample standard deviation.
pub fn mean_sd(v: &[f64]) -> (f64, f64) {
    let n = v.len() as f64;
    let mean = v.iter().sum::<f64>() / n;
    let ss: f64 = v.iter().map(|x| (x - mean) * (x - mean)).sum();
    (
        mean,
        if v.len() > 1 {
            (ss / (n - 1.0)).sqrt()
        } else {
            0.0
        },
    )
}

/// 95 % interval of a chance after `yes` of `n` (Wilson): never outside 0..1,
/// and honest at 0 of 20.
pub fn wilson(yes: f64, n: f64) -> [f64; 2] {
    let z2 = 1.959_963_985f64.powi(2);
    let p = yes / n;
    let mid = p + z2 / (2.0 * n);
    let half = (z2 * (p * (1.0 - p) / n + z2 / (4.0 * n * n))).sqrt();
    [(mid - half), (mid + half)].map(|v| (v / (1.0 + z2 / n)).clamp(0.0, 1.0))
}

/// Quantile of sorted values, linear between them.
pub fn quantile(sorted: &[f64], p: f64) -> f64 {
    let at = p * (sorted.len() - 1) as f64;
    let (i, f) = (at as usize, at.fract());
    sorted[i] + f * (sorted[(i + 1).min(sorted.len() - 1)] - sorted[i])
}

/// Ranks from 0, equal values sharing their mean rank.
pub fn ranks(v: &[f64]) -> Vec<f64> {
    let mut order: Vec<usize> = (0..v.len()).collect();
    order.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    let mut out = vec![0.0; v.len()];
    let mut i = 0;
    while i < order.len() {
        let mut j = i;
        while j + 1 < order.len() && v[order[j + 1]] == v[order[i]] {
            j += 1;
        }
        for &k in &order[i..=j] {
            out[k] = 0.5 * (i + j) as f64;
        }
        i = j + 1;
    }
    out
}

/// Pearson correlation; 0 if either does not vary.
pub fn correlation(a: &[f64], b: &[f64]) -> f64 {
    let ((ma, _), (mb, _)) = (mean_sd(a), mean_sd(b));
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (x, y) in a.iter().zip(b) {
        ab += (x - ma) * (y - mb);
        aa += (x - ma) * (x - ma);
        bb += (y - mb) * (y - mb);
    }
    if aa <= 0.0 || bb <= 0.0 {
        0.0
    } else {
        ab / (aa * bb).sqrt()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn near(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() < tol, "{a} is not {b}");
    }

    #[test]
    fn against_published_tables() {
        for (p, z) in [
            (0.5, 0.0),
            (0.975, 1.959964),
            (0.999, 3.090232),
            (0.01, -2.326348),
        ] {
            near(normal_quantile(p), z, 1e-5);
        }
        for (f, t) in [
            (1.0, 12.706),
            (4.0, 2.776),
            (9.0, 2.262),
            (30.0, 2.042),
            (99.0, 1.984),
        ] {
            near(t95(f), t, 0.01 * t);
        }
        // Newcombe 1998, table I, method 3: 81 of 263, 0 of 20.
        let [a, b] = wilson(81.0, 263.0);
        near(a, 0.2553, 1e-4);
        near(b, 0.3662, 1e-4);
        let [a, b] = wilson(0.0, 20.0);
        near(a, 0.0, 1e-12);
        near(b, 0.1611, 1e-4);
    }

    #[test]
    fn draws_are_even_independent_and_repeatable() {
        let draw = |name: &str| -> Vec<f64> { (0..20_000).map(|t| uniform(7, name, t)).collect() };
        let (a, b) = (draw("mass"), draw("speed"));
        let (m, s) = mean_sd(&a);
        near(m, 0.5, 0.01);
        near(s, (1.0f64 / 12.0).sqrt(), 0.005);
        near(correlation(&a, &b), 0.0, 0.03);
        near(correlation(&a[1..], &a[..a.len() - 1]), 0.0, 0.03);
        assert_eq!(a, draw("mass"));
        assert_ne!(uniform(7, "mass", 0), uniform(8, "mass", 0));
    }

    #[test]
    fn ranks_share_ties() {
        assert_eq!(ranks(&[3.0, 1.0, 3.0, 2.0]), [2.5, 0.0, 2.5, 1.0]);
        near(quantile(&[1.0, 2.0, 3.0, 4.0], 0.5), 2.5, 1e-12);
    }
}
