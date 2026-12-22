//! `bonk lab`: experiments in a scanned room (see `docs/LAB.md`).

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use bonk_lab::{Experiment, Lab, Trial, verify};
use clap::Subcommand;

type Result<T> = std::result::Result<T, String>;

/// Trials of each condition that are run again at half the time step.
const HALVED: u32 = 40;

#[derive(Subcommand)]
pub enum What {
    /// Run an experiment file and write report.html, report.json and trials.csv.
    Run {
        /// The experiment (JSON), or - for stdin.
        experiment: PathBuf,
        /// Folder for the results. Without it, a summary is printed.
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Print the report as JSON.
        #[arg(long)]
        json: bool,
        /// Threads (default: all cores). The numbers do not depend on it.
        #[arg(short, long)]
        jobs: Option<usize>,
        /// Skip the check at half the time step.
        #[arg(long)]
        no_half_step: bool,
    },
    /// Follow everything that moves in one trial (CSV).
    Trace {
        experiment: PathBuf,
        #[arg(long, default_value_t = 0)]
        condition: usize,
        #[arg(long, default_value_t = 0)]
        trial: usize,
        /// Rows a second; steps_per_second at most.
        #[arg(long, default_value_t = 30)]
        per_second: u32,
        #[arg(short, long)]
        out: PathBuf,
    },
    /// List what an experiment can name in a scene.
    Things {
        /// room, kitchen, desk or a .bonk file.
        scene: String,
    },
    /// Hold the physics against textbook answers.
    Verify {
        #[arg(long)]
        json: bool,
    },
}

/// Read an experiment; files it names are next to it.
fn load(path: &Path) -> Result<Lab> {
    let (text, dir) = if path == Path::new("-") {
        let text = std::io::read_to_string(std::io::stdin()).map_err(|e| e.to_string())?;
        (text, PathBuf::from("."))
    } else {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        (text, path.parent().unwrap_or(Path::new(".")).to_owned())
    };
    let spec: Experiment =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let beside = |name: &str| dir.join(name);
    let scene = if spec.scene.ends_with(".bonk") {
        crate::sim::load_scene(&beside(&spec.scene).to_string_lossy(), true)?
    } else {
        crate::sim::load_scene(&spec.scene, true)?
    };
    Lab::new(spec, &scene, &|name| {
        std::fs::read_to_string(beside(name)).map_err(|e| format!("{name}: {e}"))
    })
}

/// Run `which` trials on `jobs` threads, in order of number.
fn run(lab: &Lab, which: &[usize], jobs: usize, dt: f32) -> Result<Vec<Trial>> {
    let (next, stop) = (AtomicUsize::new(0), AtomicBool::new(false));
    let mut done: Vec<(usize, Trial)> = std::thread::scope(|s| {
        let work = || -> Result<Vec<(usize, Trial)>> {
            let mut mine = Vec::new();
            while !stop.load(Ordering::Relaxed) {
                let Some(&k) = which.get(next.fetch_add(1, Ordering::Relaxed)) else {
                    break;
                };
                let t = lab.run_step(k, dt).inspect_err(|_| {
                    stop.store(true, Ordering::Relaxed);
                });
                mine.push((k, t.map_err(|e| format!("trial {k}: {e}"))?));
            }
            Ok(mine)
        };
        let threads: Vec<_> = (0..jobs.max(1)).map(|_| s.spawn(work)).collect();
        let mut all = Vec::new();
        for t in threads {
            all.extend(t.join().map_err(|_| "a trial crashed".to_owned())??);
        }
        Ok::<_, String>(all)
    })?;
    done.sort_by_key(|(k, _)| *k);
    Ok(done.into_iter().map(|(_, t)| t).collect())
}

/// One file that opens anywhere: the page's own drawing code and the data.
fn page(report: &bonk_lab::Report) -> Result<String> {
    let json = serde_json::to_string(report).map_err(|e| e.to_string())?;
    let title = report.title.replace('&', "&amp;").replace('<', "&lt;");
    let script = include_str!("../../../web/lab.js").replace("export function", "function");
    Ok(format!(
        "<!doctype html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">\n\
         <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>{title}</title>\n\
         <style>:root {{ color-scheme: light dark; }} body {{ margin: 0; background: light-dark(#ffffff, #191919); }}\n\
         main {{ max-width: 720px; margin: 0 auto; padding: 32px 20px 64px; }}</style></head>\n\
         <body><main id=\"report\"></main>\n<script type=\"module\">\n{script}\n\
         drawReport({}, document.getElementById('report'));\n</script></body></html>\n",
        json.replace("</", "<\\/")
    ))
}

fn number(v: f64) -> String {
    if v == 0.0 || (0.001..1e6).contains(&v.abs()) {
        let digits = (2 - v.abs().max(1e-9).log10().floor() as i32).clamp(0, 5) as usize;
        format!("{v:.digits$}")
    } else {
        format!("{v:.2e}")
    }
}

fn summary(r: &bonk_lab::Report) {
    use bonk_lab::report::Answer;
    if !r.title.is_empty() {
        println!("{}", r.title);
    }
    for c in &r.conditions {
        let values: Vec<String> = c
            .values
            .iter()
            .map(|(n, v)| format!("{n} {}", number(*v)))
            .collect();
        println!(
            "{}",
            if values.is_empty() {
                "all trials".into()
            } else {
                values.join(", ")
            }
        );
        for (n, a) in &c.measured {
            let text = match a {
                Answer::Chance {
                    chance,
                    low,
                    high,
                    trials,
                } => format!(
                    "{:.0} %  ({:.0}–{:.0} %, {trials} trials)",
                    chance * 100.0,
                    low * 100.0,
                    high * 100.0
                ),
                Answer::Amount {
                    mean,
                    low,
                    high,
                    p5,
                    p95,
                    never,
                    ..
                } => format!(
                    "{}{}{}{}",
                    number(*mean),
                    r.units.get(n).map_or(String::new(), |u| format!(" {u}")),
                    if low.is_finite() {
                        let [low, high, p5, p95] = [low, high, p5, p95].map(|v| number(*v));
                        format!("  ({low}–{high}); nine in ten: {p5} to {p95}")
                    } else {
                        "  (one trial)".into()
                    },
                    if *never > 0 {
                        format!("; never in {never}")
                    } else {
                        String::new()
                    }
                ),
                Answer::Never { trials } => format!("never in {trials} trials"),
            };
            println!("  {n:<16} {text}");
        }
    }
    for (n, links) in &r.hangs_on {
        let top: Vec<String> = links
            .iter()
            .take(3)
            .map(|l| format!("{} ({:+.2})", l.unknown, l.correlation))
            .collect();
        if !top.is_empty() {
            println!("{n} hangs on: {}", top.join(", "));
        }
    }
    if let Some(l) = &r.learned {
        println!("as good as {:.0} trials fit what was seen", l.fitting);
        if l.fitting < 10.0 {
            println!("  too few to learn from: run more, or widen the values");
        }
        for (n, s) in l
            .unknowns
            .iter()
            .filter(|(_, s)| l.fitting >= 10.0 && s.after[1] < 0.6 * s.before[1])
        {
            let [a, b, c, d] = [s.before[0], s.before[1], s.after[0], s.after[1]].map(number);
            println!("  {n}: {a} ± {b} → {c} ± {d}");
        }
    }
    for n in &r.hemmed_in {
        println!(
            "{n} is pushed, but it is stuck in what the scan has around it: do not trust its numbers"
        );
    }
    for (n, times) in &r.left_the_scan {
        println!("{n} fell out of the scanned room in {times} trials: how it went on is not known");
    }
    for (n, c) in r.half_step.iter().filter(|(_, c)| c.matters) {
        println!(
            "the time step matters for {n}: half of it changes it by {}",
            number(c.change)
        );
    }
}

pub fn command(what: What) -> Result<bool> {
    match what {
        What::Run {
            experiment,
            out,
            json,
            jobs,
            no_half_step,
        } => {
            let lab = load(&experiment)?;
            let jobs = jobs
                .or_else(|| std::thread::available_parallelism().ok().map(Into::into))
                .unwrap_or(1);
            let all: Vec<usize> = (0..lab.count()).collect();
            let started = std::time::Instant::now();
            let trials = run(&lab, &all, jobs, lab.step())?;
            let per = lab.spec.trials;
            let some: Vec<usize> = if no_half_step {
                vec![]
            } else {
                all.iter()
                    .copied()
                    .filter(|k| (*k as u32) % per < HALVED)
                    .collect()
            };
            let halved = run(&lab, &some, jobs, 0.5 * lab.step())?;
            let report = lab.report(&trials, &halved);
            eprintln!(
                "{} trials in {:.1} s on {jobs} threads",
                trials.len() + halved.len(),
                started.elapsed().as_secs_f64()
            );
            let text = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
            if let Some(out) = &out {
                std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
                crate::write(&out.join("report.json"), text.as_bytes())?;
                crate::write(&out.join("trials.csv"), lab.csv(&trials).as_bytes())?;
                crate::write(&out.join("report.html"), page(&report)?.as_bytes())?;
                eprintln!("wrote {}", out.join("report.html").display());
            }
            if json {
                println!("{text}");
            } else {
                summary(&report);
            }
        }
        What::Trace {
            experiment,
            condition,
            trial,
            per_second,
            out,
        } => {
            let lab = load(&experiment)?;
            let k = condition * lab.spec.trials as usize + trial;
            if condition >= lab.conditions().len() || trial >= lab.spec.trials as usize {
                return Err("there is no such trial".into());
            }
            let (t, trace) = lab.trace(k, per_second)?;
            let mut csv = String::from("seconds,thing,x,y,z,tilt_deg,speed,qx,qy,qz,qw\n");
            for r in &trace.rows {
                let ([x, y, z], [qx, qy, qz, qw]) = (r.at, r.turned);
                csv += &format!(
                    "{:.4},{},{x:.4},{y:.4},{z:.4},{:.2},{:.4},{qx:.5},{qy:.5},{qz:.5},{qw:.5}\n",
                    r.seconds, r.thing, r.tilt, r.speed
                );
            }
            crate::write(&out, csv.as_bytes())?;
            for ((n, _), v) in lab.measures().iter().zip(&t.measured) {
                println!(
                    "{n} {}",
                    if v.is_finite() {
                        number(*v)
                    } else {
                        "never".into()
                    }
                );
            }
        }
        What::Things { scene } => {
            let s = crate::sim::load_scene(&scene, true)?;
            let plan = bonk_physics::objects::ScenePlan::new(&s)?;
            for o in &s.objects {
                let how = if plan.fronts.iter().any(|f| f.id == o.id) {
                    "opens"
                } else if let Some(l) = plan.loose.iter().find(|l| l.id == o.id) {
                    if plan.is_hemmed_in(l) {
                        "hemmed in by the room"
                    } else {
                        "loose"
                    }
                } else {
                    "part of the room"
                };
                let c = [0, 1, 2].map(|a| 0.5 * (o.bounds.min[a] + o.bounds.max[a]));
                let kg = o.effective_mass().map_or(String::new(), |m| {
                    format!(", {:.2} ± {:.2} kg", m.mean, m.std)
                });
                println!(
                    "{:<16} {how} at [{:.2}, {:.2}, {:.2}]{kg}",
                    format!("{}#{}", o.label, o.id),
                    c[0],
                    c[1],
                    c[2]
                );
            }
        }
        What::Verify { json } => {
            let checks = verify::all();
            let good = checks.iter().all(verify::Check::passed);
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&checks).map_err(|e| e.to_string())?
                );
            } else {
                let mut rate = 0;
                for c in &checks {
                    if c.steps_per_second != rate {
                        rate = c.steps_per_second;
                        println!("{rate} steps a second");
                    }
                    println!(
                        "{} {:<34} {:<24} {:>8.4} {:<6} expected {:>8.4}, off by {:.4} (limit {})",
                        if c.passed() { "ok  " } else { "FAIL" },
                        c.name,
                        c.law,
                        c.got,
                        c.unit,
                        c.expected,
                        c.error().abs(),
                        c.limit
                    );
                }
            }
            return Ok(good);
        }
    }
    Ok(true)
}
