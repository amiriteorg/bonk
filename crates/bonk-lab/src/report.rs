//! From trials to an answer.

use std::collections::{BTreeMap, BTreeSet};

use serde::Serialize;

use crate::stats::{correlation, mean_sd, normal_quantile, quantile, ranks, t95, wilson};
use crate::trial::{Lab, Trial};

/// Fewer trials than this say nothing about what an answer hangs on.
const ENOUGH: usize = 20;

/// The answer, with everything needed to ask again. `web/lab.js` draws it.
#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub format: &'static str,
    pub bonk: &'static str,
    pub title: String,
    pub scene: String,
    /// SHA-256 of the scene's splats, which its voxels are stamped with.
    pub scene_sha256: String,
    pub experiment_sha256: String,
    pub seed: u64,
    pub seconds: f64,
    /// Trials of each condition.
    pub trials: u32,
    /// By measure, those that have one: m, m/s, s or °.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub units: BTreeMap<String, &'static str>,
    pub conditions: Vec<Condition>,
    /// By measure: the unknowns it hangs on, strongest first.
    pub hangs_on: BTreeMap<String, Vec<Link>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub learned: Option<Learned>,
    /// By measure: what half the time step changes.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub half_step: BTreeMap<String, Change>,
    /// Things that are pushed, but cannot move: the scan has them stuck in
    /// what is around them.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub hemmed_in: Vec<String>,
    /// Trials in which a thing fell out of the scan, where nothing is known.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub left_the_scan: BTreeMap<String, usize>,
    pub experiment: crate::Experiment,
}

#[derive(Debug, Clone, Serialize)]
pub struct Condition {
    pub values: BTreeMap<String, f64>,
    pub measured: BTreeMap<String, Answer>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Answer {
    Chance {
        chance: f64,
        /// 95 % interval.
        low: f64,
        high: f64,
        trials: usize,
    },
    Amount {
        mean: f64,
        /// 95 % interval of the mean.
        low: f64,
        high: f64,
        sd: f64,
        /// Nine in ten trials lie between `p5` and `p95`.
        p5: f64,
        median: f64,
        p95: f64,
        trials: usize,
        /// Trials in which it never happened; not in the numbers above.
        never: usize,
        /// Trials in each of equal steps from `p0` to `p100`.
        p0: f64,
        p100: f64,
        counts: Vec<usize>,
    },
    /// It happened in no trial.
    Never { trials: usize },
}

/// How strongly a measure follows an unknown.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Link {
    pub unknown: String,
    /// Spearman's rank correlation, −1 to 1.
    pub correlation: f64,
}

/// What the real measurements say about what was not known.
#[derive(Debug, Clone, Serialize)]
pub struct Learned {
    /// Trials that fit what was seen, as if so many equally good ones.
    pub fitting: f64,
    pub unknowns: BTreeMap<String, Sharper>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Sharper {
    pub before: [f64; 2],
    /// Mean and standard deviation.
    pub after: [f64; 2],
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Change {
    pub change: f64,
    pub low: f64,
    pub high: f64,
    pub trials: usize,
    /// Not chance, and more than a twentieth of the trials' own spread.
    pub matters: bool,
}

impl Lab {
    /// Sum up `trials`. `halved`: some of the same trials at half the step.
    pub fn report(&self, trials: &[Trial], halved: &[Trial]) -> Report {
        let names = self.measures();
        let conditions = self
            .conditions()
            .iter()
            .enumerate()
            .map(|(c, values)| {
                let of: Vec<&Trial> = trials.iter().filter(|t| t.condition == c).collect();
                Condition {
                    values: self.tried().iter().cloned().zip(values.clone()).collect(),
                    measured: names
                        .iter()
                        .enumerate()
                        .map(|(m, (name, e))| {
                            let v: Vec<f64> = of.iter().map(|t| t.measured[m]).collect();
                            (name.clone(), answer(&v, e.is_yes_no()))
                        })
                        .collect(),
                }
            })
            .collect();
        let spec = serde_json::to_vec(&self.spec).unwrap_or_default();
        Report {
            format: "bonk-lab/1",
            bonk: env!("CARGO_PKG_VERSION"),
            title: self.spec.title.clone(),
            scene: self.spec.scene.clone(),
            scene_sha256: self.scene_sha256.clone(),
            experiment_sha256: bonk_scene::sha256_hex(&spec),
            seed: self.spec.seed,
            seconds: self.spec.seconds,
            trials: self.spec.trials,
            units: names
                .iter()
                .filter(|(_, e)| !e.unit().is_empty())
                .map(|(n, e)| (n.clone(), e.unit()))
                .collect(),
            conditions,
            hangs_on: self.hangs_on(trials),
            learned: self.learned(trials),
            half_step: self.half_step(trials, halved),
            hemmed_in: self.hemmed_in(trials),
            left_the_scan: trials
                .iter()
                .flat_map(|t| &t.left)
                .fold(BTreeMap::new(), |mut m, n| {
                    *m.entry(n.clone()).or_default() += 1;
                    m
                }),
            experiment: self.spec.clone(),
        }
    }

    fn hangs_on(&self, trials: &[Trial]) -> BTreeMap<String, Vec<Link>> {
        let mut out = BTreeMap::new();
        for (m, (name, _)) in self.measures().iter().enumerate() {
            let valid: Vec<&Trial> = trials
                .iter()
                .filter(|t| t.measured[m].is_finite())
                .collect();
            if valid.len() < ENOUGH || self.drawn().is_empty() {
                continue;
            }
            // Ranks within each condition: what was tried on purpose is not
            // what this asks about.
            let ranked = |of: &dyn Fn(&Trial) -> f64| -> Vec<f64> {
                let mut r = vec![0.0; valid.len()];
                for c in 0..self.conditions().len() {
                    let at: Vec<usize> = (0..valid.len())
                        .filter(|&i| valid[i].condition == c)
                        .collect();
                    let v: Vec<f64> = at.iter().map(|&i| of(valid[i])).collect();
                    let mid = 0.5 * (v.len() as f64 - 1.0);
                    for (&i, x) in at.iter().zip(ranks(&v)) {
                        r[i] = x - mid;
                    }
                }
                r
            };
            let y = ranked(&|t| t.measured[m]);
            // Chance alone would pass this for one unknown in twenty
            // experiments, however many unknowns there are. Trial 7 of every
            // condition draws the same, so it counts once.
            let draws: BTreeSet<u32> = valid.iter().map(|t| t.trial).collect();
            let bar = normal_quantile(1.0 - 0.025 / self.drawn().len() as f64)
                / (draws.len() as f64 - 1.0).max(1.0).sqrt();
            let mut links: Vec<Link> = self
                .drawn()
                .iter()
                .enumerate()
                .map(|(u, n)| Link {
                    unknown: n.clone(),
                    correlation: correlation(&ranked(&|t| t.drawn[u]), &y),
                })
                .filter(|l| l.correlation.abs() > bar)
                .collect();
            links.sort_by(|a, b| b.correlation.abs().total_cmp(&a.correlation.abs()));
            out.insert(name.clone(), links);
        }
        out
    }

    /// Bayes with the trials as the prior: each counts as much as what was
    /// seen would be likely in it.
    fn learned(&self, trials: &[Trial]) -> Option<Learned> {
        if self.spec.seen.is_empty() {
            return None;
        }
        let log: Vec<f64> = trials
            .iter()
            .map(|t| {
                let miss = self
                    .measures()
                    .iter()
                    .zip(&t.measured)
                    .filter_map(|((n, _), v)| {
                        let s = self.spec.seen.get(n)?;
                        let v = if v.is_finite() { *v } else { f64::INFINITY };
                        Some(((v - s.value) / s.sd.max(1e-9)).powi(2))
                    });
                -0.5 * miss.sum::<f64>()
            })
            .collect();
        let best = log.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = log
            .iter()
            .map(|l| {
                if best.is_finite() {
                    libm::exp(l - best)
                } else {
                    0.0
                }
            })
            .collect();
        let total: f64 = w.iter().sum();
        let fitting = if total > 0.0 {
            total * total / w.iter().map(|w| w * w).sum::<f64>()
        } else {
            0.0
        };
        let unknowns = self
            .drawn()
            .iter()
            .enumerate()
            .filter(|_| fitting > 0.0)
            .map(|(u, n)| {
                let v: Vec<f64> = trials.iter().map(|t| t.drawn[u]).collect();
                let (m0, s0) = mean_sd(&v);
                let m = v.iter().zip(&w).map(|(v, w)| v * w).sum::<f64>() / total;
                let s = v
                    .iter()
                    .zip(&w)
                    .map(|(v, w)| w * (v - m).powi(2))
                    .sum::<f64>()
                    / total;
                (
                    n.clone(),
                    Sharper {
                        before: [m0, s0],
                        after: [m, s.sqrt()],
                    },
                )
            })
            .collect();
        Some(Learned { fitting, unknowns })
    }

    fn half_step(&self, trials: &[Trial], halved: &[Trial]) -> BTreeMap<String, Change> {
        let mut out = BTreeMap::new();
        for (m, (name, _)) in self.measures().iter().enumerate() {
            // The conditions of one trial number share their draws: one
            // difference for each number.
            let mut by_draw: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
            let mut usual = Vec::new();
            for h in halved {
                let t = trials
                    .iter()
                    .find(|t| (t.condition, t.trial) == (h.condition, h.trial));
                let Some(t) = t else { continue };
                let d = h.measured[m] - t.measured[m];
                if d.is_finite() {
                    by_draw.entry(h.trial).or_default().push(d);
                    usual.push(t.measured[m]);
                }
            }
            if by_draw.len() < 2 {
                continue;
            }
            let d: Vec<f64> = by_draw.values().map(|v| mean_sd(v).0).collect();
            let spread = mean_sd(&usual).1;
            let (change, sd) = mean_sd(&d);
            let half = t95(d.len() as f64 - 1.0) * sd / (d.len() as f64).sqrt();
            out.insert(
                name.clone(),
                Change {
                    change,
                    low: change - half,
                    high: change + half,
                    trials: usual.len(),
                    matters: change.abs() > half && change.abs() > 0.05 * spread,
                },
            );
        }
        out
    }

    /// Every trial, one row each.
    pub fn csv(&self, trials: &[Trial]) -> String {
        let quote = |s: &str| {
            if s.contains([',', '"', '\n']) {
                format!("\"{}\"", s.replace('"', "\"\""))
            } else {
                s.to_owned()
            }
        };
        let mut out = String::from("condition,trial");
        for n in self
            .tried()
            .iter()
            .chain(self.drawn())
            .chain(self.measures().iter().map(|(n, _)| n))
        {
            out += ",";
            out += &quote(n);
        }
        out += "\n";
        for t in trials {
            out += &format!("{},{}", t.condition, t.trial);
            for v in self.conditions()[t.condition]
                .iter()
                .chain(&t.drawn)
                .chain(&t.measured)
            {
                out += ",";
                if v.is_finite() {
                    out += &v.to_string();
                }
            }
            out += "\n";
        }
        out
    }
}

fn answer(v: &[f64], yes_no: bool) -> Answer {
    let mut happened: Vec<f64> = v.iter().copied().filter(|v| v.is_finite()).collect();
    let n = happened.len();
    if yes_no && n > 0 {
        let yes = happened.iter().filter(|v| **v != 0.0).count() as f64;
        let [low, high] = wilson(yes, n as f64);
        return Answer::Chance {
            chance: yes / n as f64,
            low,
            high,
            trials: n,
        };
    }
    if n == 0 {
        return Answer::Never { trials: v.len() };
    }
    happened.sort_by(f64::total_cmp);
    let (mean, sd) = mean_sd(&happened);
    let half = if n > 1 {
        t95(n as f64 - 1.0) * sd / (n as f64).sqrt()
    } else {
        f64::INFINITY
    };
    let (p0, p100) = (happened[0], happened[n - 1]);
    let bins = ((n as f64).sqrt().ceil() as usize).clamp(1, 24);
    let mut counts = vec![0; bins];
    for v in &happened {
        let at = if p100 > p0 {
            (v - p0) / (p100 - p0) * bins as f64
        } else {
            0.0
        };
        counts[(at as usize).min(bins - 1)] += 1;
    }
    Answer::Amount {
        mean,
        low: mean - half,
        high: mean + half,
        sd,
        p5: quantile(&happened, 0.05),
        median: quantile(&happened, 0.5),
        p95: quantile(&happened, 0.95),
        trials: n,
        never: v.len() - n,
        p0,
        p100,
        counts,
    }
}
