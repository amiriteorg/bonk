//! One trial: draw the unknowns, act, measure.

use std::collections::{BTreeMap, HashMap};

use bonk_material::priors;
use bonk_physics::objects::{LooseBody, ScenePlan};
use bonk_physics::robot::{JointCommand, RobotAction, Setpoint, builtin};
use bonk_physics::{BodySpec, PhysicsScene, SimMaterial};
use bonk_scene::math::{
    QUAT_IDENTITY, Quat, Vec3, length, quat_from_axis_angle, quat_rotate, scale, sub,
};
use bonk_scene::{Estimate, Scene, VoxelGrid};
use serde::{Deserialize, Serialize};

use crate::expr::{Arg, Expr, Over, World, parse};
use crate::spec::{Act, Drawn, Experiment, Num, Size, Unknowns, Value};
use crate::stats::{normal_quantile, uniform};

/// More than this is a mistake in the file, not an experiment.
const MAX_TRIALS: usize = 1_000_000;
const MAX_SECONDS: f64 = 600.0;

/// An experiment, checked and ready to run.
pub struct Lab {
    pub spec: Experiment,
    /// The scene with only the splats the physics needs.
    scene: Scene,
    plan: ScenePlan,
    /// Each condition's tried values, in the order of `tried`.
    conditions: Vec<Vec<f64>>,
    tried: Vec<String>,
    /// Names of what each trial draws.
    drawn: Vec<String>,
    numbers: HashMap<String, Expr>,
    measures: Vec<(String, Expr)>,
    urdfs: BTreeMap<String, String>,
    /// Named things that are part of the room: where they are.
    fixed: HashMap<u16, Vec3>,
    pub(crate) scene_sha256: String,
}

/// JSON has no "not a number": it is `null` there.
mod or_null {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(v: &[f64], s: S) -> Result<S::Ok, S::Error> {
        let v: Vec<Option<f64>> = v.iter().map(|v| v.is_finite().then_some(*v)).collect();
        v.serialize(s)
    }

    pub fn deserialize<'d, D: Deserializer<'d>>(d: D) -> Result<Vec<f64>, D::Error> {
        let v = Vec::<Option<f64>>::deserialize(d)?;
        Ok(v.into_iter().map(|v| v.unwrap_or(f64::NAN)).collect())
    }
}

/// What came of one trial.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Trial {
    pub condition: usize,
    pub trial: u32,
    /// In the order of [`Lab::drawn`].
    #[serde(with = "or_null")]
    pub drawn: Vec<f64>,
    /// In the order of [`Lab::measures`]; not a number: it never happened.
    #[serde(with = "or_null")]
    pub measured: Vec<f64>,
    /// What fell out of the scan (past its edge, or through a gap).
    pub left: Vec<String>,
    /// What was pushed and hardly moved: less than a tenth of the way it
    /// would slide on the roughest floor.
    pub stuck: Vec<String>,
}

/// Where everything went in one trial.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Trace {
    pub rows: Vec<Row>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Row {
    pub seconds: f64,
    pub thing: String,
    pub at: Vec3,
    /// Degrees from upright.
    pub tilt: f64,
    /// m/s
    pub speed: f64,
    /// How it is turned (x, y, z, w). A scanned thing starts unturned; cloth
    /// stays so.
    pub turned: Quat,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Thing {
    Object(u16),
    Body(usize),
    Robot(usize),
    /// Part of the room.
    Fixed(Vec3),
}

impl Lab {
    /// Check `spec` against `scene`. `file` reads a `.urdf` it names.
    pub fn new(
        spec: Experiment,
        scene: &Scene,
        file: &dyn Fn(&str) -> Result<String, String>,
    ) -> Result<Lab, String> {
        if !(spec.seconds > 0.0 && spec.seconds <= MAX_SECONDS) {
            return Err(format!("seconds must be between 0 and {MAX_SECONDS}"));
        }
        // Coarser, and contacts explode.
        if !(120..=10_000).contains(&spec.steps_per_second) {
            return Err("steps_per_second must be between 120 and 10000".into());
        }
        if spec.measure.is_empty() {
            return Err("nothing to measure".into());
        }
        let mut conditions = vec![Vec::new()];
        let (mut tried, mut drawn) = (Vec::new(), Vec::new());
        for (name, value) in &spec.values {
            if !matches!(parse(name), Ok(Expr::Name(n)) if n == *name && !n.contains('#')) {
                return Err(format!("{name:?} cannot be a value's name"));
            }
            let numbers: Vec<f64> = match value {
                Value::Fixed(v) => vec![*v],
                Value::Tried(v) => v.clone(),
                Value::Drawn(Drawn::Between { from, to }) if from <= to => vec![*from, *to],
                Value::Drawn(Drawn::Around { mean, sd }) if *sd >= 0.0 => vec![*mean, *sd],
                Value::Drawn(d) => return Err(format!("{name}: {d:?} is the wrong way round")),
            };
            if numbers.is_empty() || numbers.iter().any(|v| !v.is_finite()) {
                return Err(format!("{name} has nothing to try"));
            }
            match value {
                Value::Tried(v) => {
                    tried.push(name.clone());
                    conditions = conditions
                        .iter()
                        .flat_map(|c| v.iter().map(move |x| [c.as_slice(), &[*x]].concat()))
                        .collect();
                }
                Value::Drawn(_) => drawn.push(name.clone()),
                Value::Fixed(_) => {}
            }
        }
        let trials = conditions.len().saturating_mul(spec.trials as usize);
        if trials == 0 || trials > MAX_TRIALS {
            return Err(format!(
                "{trials} trials: between 1 and {MAX_TRIALS}, please"
            ));
        }

        let scene_sha256 = scene
            .voxels
            .as_ref()
            .map_or(String::new(), |v| v.derived_from.clone());
        let scene = lean(scene);
        let plan = ScenePlan::new(&scene)?;
        if spec.unknowns == Unknowns::Drawn {
            for (q, given) in [
                ("friction", &spec.room.friction),
                ("bounce", &spec.room.bounce),
            ] {
                if given.is_none() {
                    drawn.push(format!("{q} of the room"));
                }
            }
            for o in &plan.loose {
                let name = full_name(&o.label, o.id);
                drawn.extend(["mass", "friction", "bounce"].map(|q| format!("{q} of {name}")));
            }
            for f in &plan.fronts {
                drawn.push(format!("mass of {}", full_name(&f.label, f.id)));
            }
            for (i, t) in spec
                .acts
                .iter()
                .filter_map(|a| a.throw.as_ref())
                .enumerate()
            {
                let name = thrown_name(&spec, i);
                for (q, given) in [
                    ("density", &t.mass),
                    ("friction", &t.friction),
                    ("bounce", &t.bounce),
                ] {
                    if given.is_none() {
                        drawn.push(format!("{q} of {name}"));
                    }
                }
            }
        }
        let loose: Vec<u16> = plan
            .loose
            .iter()
            .map(|o| o.id)
            .chain(plan.fronts.iter().map(|f| f.id))
            .collect();
        let fixed = scene
            .objects
            .iter()
            .filter(|o| !loose.contains(&o.id))
            .map(|o| {
                let mid = |a: usize| 0.5 * (o.bounds.min[a] + o.bounds.max[a]);
                (o.id, [mid(0), mid(1), mid(2)])
            })
            .collect();
        let measures = spec
            .measure
            .iter()
            .map(|(n, e)| {
                Ok((
                    n.clone(),
                    parse(e).map_err(|e| format!("measure {n}: {e}"))?,
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        for n in spec.seen.keys() {
            if !spec.measure.contains_key(n) {
                return Err(format!("seen {n:?}, but that is not measured"));
            }
        }
        if !spec.seen.is_empty() && conditions.len() > 1 {
            return Err(
                "what was seen belongs to one condition: draw values, don't list them".into(),
            );
        }
        let mut lab = Lab {
            scene,
            plan,
            conditions,
            tried,
            drawn,
            numbers: HashMap::new(),
            measures,
            urdfs: BTreeMap::new(),
            fixed,
            scene_sha256,
            spec,
        };
        lab.compile(file)?;
        // Everything a trial can trip over, it trips over in the first.
        lab.run(0)?;
        Ok(lab)
    }

    fn compile(&mut self, file: &dyn Fn(&str) -> Result<String, String>) -> Result<(), String> {
        for r in self.spec.robots.values() {
            let urdf = match builtin(&r.kind) {
                Some(u) => u.to_owned(),
                None if r.kind.ends_with(".urdf") => file(&r.kind)?,
                None => {
                    return Err(format!(
                        "no robot {:?}: rover, arm, drone or a .urdf file",
                        r.kind
                    ));
                }
            };
            self.urdfs.insert(r.kind.clone(), urdf);
        }
        let mut texts: Vec<String> = Vec::new();
        let mut add = |n: &Num| {
            if let Num::From(t) = n {
                texts.push(t.clone());
            }
        };
        let room = &self.spec.room;
        room.friction.iter().chain(&room.bounce).for_each(&mut add);
        for r in self.spec.robots.values() {
            r.at.iter().chain(&r.yaw).for_each(&mut add);
        }
        for a in &self.spec.acts {
            a.at.iter().for_each(&mut add);
            if let Some(t) = &a.throw {
                match &t.size {
                    Size::Across(n) => add(n),
                    Size::Edges(n) => n.iter().for_each(&mut add),
                }
                t.from
                    .iter()
                    .chain(t.velocity.iter().flatten())
                    .chain(t.turn.iter().flatten())
                    .chain(t.spin.iter().flatten())
                    .chain(&t.mass)
                    .chain(&t.friction)
                    .chain(&t.bounce)
                    .for_each(&mut add);
            }
            if let Some(p) = &a.push {
                p.velocity.iter().for_each(&mut add);
            }
            if let Some(o) = &a.open {
                o.amount.iter().for_each(&mut add);
            }
            if let Some(d) = &a.drive {
                d.speed
                    .values()
                    .chain(d.position.values())
                    .chain(d.fly_to.iter().flatten())
                    .for_each(&mut add);
            }
        }
        self.numbers = texts
            .into_iter()
            .map(|t| parse(&t).map(|e| (t, e)))
            .collect::<Result<_, String>>()?;
        Ok(())
    }

    /// The time step, seconds.
    pub fn step(&self) -> f32 {
        1.0 / self.spec.steps_per_second as f32
    }

    /// The things pushed that cannot move, by the names the experiment uses:
    /// by the look of the scan, or as they moved in none of the `trials`.
    pub(crate) fn hemmed_in(&self, trials: &[Trial]) -> Vec<String> {
        let never = |n: &String| !trials.is_empty() && trials.iter().all(|t| t.stuck.contains(n));
        let mut out: Vec<String> = self
            .spec
            .acts
            .iter()
            .filter_map(|a| Some(&a.push.as_ref()?.thing))
            .filter(|n| {
                never(n)
                    || self.plan.loose.iter().any(|o| {
                        (**n == o.label || **n == full_name(&o.label, o.id))
                            && self.plan.is_hemmed_in(o)
                    })
            })
            .cloned()
            .collect();
        out.dedup();
        out
    }

    /// Trials in all conditions together.
    pub fn count(&self) -> usize {
        self.conditions.len() * self.spec.trials as usize
    }

    pub fn conditions(&self) -> &[Vec<f64>] {
        &self.conditions
    }

    /// Names of the values each condition has its own of.
    pub fn tried(&self) -> &[String] {
        &self.tried
    }

    /// Names of what each trial draws: the experiment's own values, then
    /// what the scan does not know.
    pub fn drawn(&self) -> &[String] {
        &self.drawn
    }

    pub fn measures(&self) -> &[(String, Expr)] {
        &self.measures
    }

    /// Trial `k` of [`Lab::count`]; the same `k`, the same result.
    pub fn run(&self, k: usize) -> Result<Trial, String> {
        self.run_at(k, self.step(), None)
    }

    /// [`Lab::run`] with another time step than usual.
    pub fn run_step(&self, k: usize, dt: f32) -> Result<Trial, String> {
        self.run_at(k, dt, None)
    }

    /// [`Lab::run`], following everything that moves, about `per_second`
    /// times a second (a whole number of steps apart).
    pub fn trace(&self, k: usize, per_second: u32) -> Result<(Trial, Trace), String> {
        let every = f64::from(self.spec.steps_per_second) / f64::from(per_second.max(1));
        let mut trace = Trace::default();
        let every = (every.round() as usize).max(1);
        let t = self.run_at(k, self.step(), Some((&mut trace, every)))?;
        Ok((t, trace))
    }

    fn run_at(
        &self,
        k: usize,
        dt: f32,
        mut trace: Option<(&mut Trace, usize)>,
    ) -> Result<Trial, String> {
        let per = self.spec.trials as usize;
        let (condition, trial) = (k / per, (k % per) as u32);
        let mut values: HashMap<&str, f64> = HashMap::new();
        for (n, v) in self.tried.iter().zip(&self.conditions[condition]) {
            values.insert(n, *v);
        }
        let mut drawn = BTreeMap::new();
        let mut draw = |name: &str, f: &dyn Fn(f64) -> f64| {
            let v = f(uniform(self.spec.seed, name, trial));
            drawn.insert(name.to_owned(), v);
            v
        };
        for (n, v) in &self.spec.values {
            let v = match v {
                Value::Fixed(v) => *v,
                Value::Tried(_) => continue,
                Value::Drawn(Drawn::Between { from, to }) => draw(n, &|u| from + u * (to - from)),
                Value::Drawn(Drawn::Around { mean, sd }) => {
                    draw(n, &|u| mean + sd * normal_quantile(u))
                }
            };
            values.insert(n, v);
        }

        // What the scan does not know.
        let guess = self.spec.unknowns == Unknowns::BestGuess;
        let mut unknown = |name: String, e: Estimate, most: f64| -> f32 {
            if guess || e.std <= 0.0 {
                return e.mean;
            }
            draw(&name, &|u| positive(e, u).min(most)) as f32
        };
        let mut plan = self.plan.clone();
        let wood = priors::material("wood").unwrap_or_else(priors::unknown);
        let mut room = |q: &str, given: &Option<Num>, e: Estimate, most: f64| match given {
            None => Ok(unknown(format!("{q} of the room"), e, most)),
            Some(Num::Is(v)) => Ok(*v as f32),
            Some(Num::From(t)) => self.numbers[t]
                .eval(&Numbers(&values))
                .map(|v| v as f32)
                .map_err(|e| format!("{q} of the room: {t:?}: {e}")),
        };
        let given = &self.spec.room;
        let surface = SimMaterial {
            friction: room("friction", &given.friction, wood.friction, 2.0)?,
            restitution: room("bounce", &given.bounce, wood.restitution, 1.0)?,
            density: wood.density.mean,
        };
        let mass_of = |id: u16, label: &str, mean: f32| {
            let o = self.scene.objects.iter().find(|o| o.id == id);
            o.and_then(|o| o.effective_mass())
                .unwrap_or_else(|| Estimate::new(mean, priors::category(label).mass.std))
        };
        for LooseBody {
            id,
            label,
            mass,
            material,
            ..
        } in &mut plan.loose
        {
            let name = full_name(label, *id);
            *mass = unknown(format!("mass of {name}"), mass_of(*id, label, *mass), 1e4).max(0.001);
            material.friction.mean = unknown(format!("friction of {name}"), material.friction, 2.0);
            material.restitution.mean =
                unknown(format!("bounce of {name}"), material.restitution, 1.0);
        }
        for f in &mut plan.fronts {
            let name = full_name(&f.label, f.id);
            f.mass = unknown(
                format!("mass of {name}"),
                mass_of(f.id, &f.label, f.mass),
                1e4,
            )
            .max(0.01);
        }
        let mut thrown = Vec::new();
        for (i, t) in self
            .spec
            .acts
            .iter()
            .filter_map(|a| a.throw.as_ref())
            .enumerate()
        {
            let m = priors::material(&t.material)
                .ok_or_else(|| format!("no material {:?}", t.material))?;
            let name = thrown_name(&self.spec, i);
            let mut free = |q: &str, given: &Option<Num>, e: Estimate, most: f64| match given {
                Some(_) => e.mean,
                None => unknown(format!("{q} of {name}"), e, most),
            };
            thrown.push(SimMaterial {
                density: free("density", &t.mass, m.density, 3e4),
                friction: free("friction", &t.friction, m.friction, 2.0),
                restitution: free("bounce", &t.bounce, m.restitution, 1.0),
            });
        }

        let (mut physics, _) = PhysicsScene::from_plan(&self.scene, plan, surface)?;
        physics.set_step(dt);
        physics.play_no_tricks();
        physics.start_at_rest();
        let mut run = Run {
            lab: self,
            values,
            things: HashMap::new(),
            start: HashMap::new(),
            time: 0.0,
            overs: Vec::new(),
            pushed: Vec::new(),
            physics,
        };
        for (name, r) in &self.spec.robots {
            let [x, z] = [run.num(&r.at[0])?, run.num(&r.at[1])?];
            let yaw = r.yaw.as_ref().map_or(Ok(0.0), |y| run.num(y))?;
            let top = self
                .scene
                .voxels
                .as_ref()
                .map_or(3.0, |v| v.grid.bounds().max[1])
                + 0.5;
            let id = run.physics.add_robot(
                &self.urdfs[&r.kind],
                &r.kind,
                [x as f32, top, z as f32],
                yaw.to_radians() as f32,
            )?;
            run.name(name, Thing::Robot(id))?;
        }

        let mut todo: Vec<(f64, usize)> = Vec::new();
        for (i, a) in self.spec.acts.iter().enumerate() {
            todo.push((a.at.as_ref().map_or(Ok(0.0), |t| run.num(t))?, i));
        }
        todo.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut todo = todo.into_iter().peekable();
        let steps = (self.spec.seconds / f64::from(dt)).round().max(1.0) as usize;
        let mut state: Vec<Vec<f64>> = vec![Vec::new(); self.measures.len()];
        for step in 0..=steps {
            run.time = step as f64 * f64::from(dt);
            while let Some((_, i)) = todo.next_if(|(at, _)| *at <= run.time + 1e-9) {
                run.act(&self.spec.acts[i], i, &thrown)?;
            }
            for ((_, e), state) in self.measures.iter().zip(&mut state) {
                run.follow(e, state)?;
            }
            if let Some((t, every)) = &mut trace
                && step % *every == 0
            {
                run.write(t);
            }
            if step < steps {
                run.physics.step();
            }
        }
        let mut measured = Vec::with_capacity(self.measures.len());
        for ((name, e), state) in self.measures.iter().zip(state) {
            run.overs = state;
            measured.push(e.eval(&run).map_err(|e| format!("measure {name}: {e}"))?);
        }
        let left = run
            .everything()
            .into_iter()
            .filter(|(_, t)| run.state(*t).is_ok_and(|(p, ..)| run.physics.is_lost(p[1])))
            .map(|(n, _)| n)
            .collect();
        let stuck = run
            .pushed
            .iter()
            .filter(|(n, slides)| {
                let moved = run.call("moved", &[Arg::Thing(n.clone())]);
                *slides > 0.02 && moved.is_ok_and(|m| m < 0.1 * slides)
            })
            .map(|(n, _)| n.clone())
            .collect();
        Ok(Trial {
            left,
            stuck,
            condition,
            trial,
            drawn: self
                .drawn
                .iter()
                .map(|n| drawn.get(n).copied().unwrap_or(f64::NAN))
                .collect(),
            measured,
        })
    }
}

/// `label#id`, as experiments name it.
fn full_name(label: &str, id: u16) -> String {
    format!("{label}#{id}")
}

/// The name of the `i`-th thing thrown.
fn thrown_name(spec: &Experiment, i: usize) -> String {
    let throws: Vec<_> = spec.acts.iter().filter_map(|a| a.throw.as_ref()).collect();
    throws[i]
        .name
        .clone()
        .unwrap_or_else(|| throws[i].shape.clone())
}

/// A draw of something that cannot be negative: log-normal, with the
/// estimate's own mean and spread.
fn positive(e: Estimate, u: f64) -> f64 {
    let (m, s) = (f64::from(e.mean), f64::from(e.std));
    if m <= 0.0 {
        return m;
    }
    let v = libm::log(1.0 + (s / m).powi(2));
    libm::exp(libm::log(m) - 0.5 * v + v.sqrt() * normal_quantile(u))
}

/// The scene with one splat per object: the physics is the voxels', and a
/// real scan's two million splats would be walked in every trial.
fn lean(scene: &Scene) -> Scene {
    let mut seen = std::collections::HashSet::new();
    let ids = scene.object_ids.clone().unwrap_or_default();
    let keep: Vec<bool> = ids.iter().map(|id| *id != 0 && seen.insert(*id)).collect();
    Scene {
        splats: scene.splats.retain(|i| keep.get(i) == Some(&true)),
        object_ids: Some(
            ids.into_iter()
                .zip(&keep)
                .filter(|(_, k)| **k)
                .map(|(id, _)| id)
                .collect(),
        ),
        gravity: scene.gravity,
        voxels: scene.voxels.clone(),
        objects: scene.objects.clone(),
        materials: scene.materials.clone(),
    }
}

/// A trial under way.
struct Run<'a> {
    lab: &'a Lab,
    values: HashMap<&'a str, f64>,
    things: HashMap<String, Thing>,
    /// Where each was when it came in.
    start: HashMap<String, Vec3>,
    time: f64,
    /// What most, least and first have come to, while a measure is read.
    overs: Vec<f64>,
    /// What was pushed, and how far it would slide on a very rough floor.
    pushed: Vec<(String, f64)>,
    physics: PhysicsScene,
}

impl<'a> Run<'a> {
    fn num(&self, n: &Num) -> Result<f64, String> {
        let v = match n {
            Num::Is(v) => *v,
            Num::From(t) => self.lab.numbers[t]
                .eval(self)
                .map_err(|e| format!("{t:?}: {e}"))?,
        };
        if v.is_finite() {
            Ok(v)
        } else {
            Err(format!("{n:?} is not a number here"))
        }
    }

    fn vec(&self, v: &[Num; 3]) -> Result<Vec3, String> {
        Ok([
            self.num(&v[0])? as f32,
            self.num(&v[1])? as f32,
            self.num(&v[2])? as f32,
        ])
    }

    fn name(&mut self, name: &str, t: Thing) -> Result<(), String> {
        if self.things.insert(name.to_owned(), t).is_some() {
            return Err(format!("two things are called {name:?}: give them a name"));
        }
        let at = self.state(t)?.0;
        self.start.insert(name.to_owned(), at);
        Ok(())
    }

    fn thing(&self, name: &str) -> Result<Thing, String> {
        if let Some(t) = self.things.get(name) {
            return Ok(*t);
        }
        let objects = &self.lab.scene.objects;
        let (label, id) = name
            .split_once('#')
            .map_or((name, None), |(l, i)| (l, i.parse::<u16>().ok()));
        let found: Vec<_> = objects
            .iter()
            .filter(|o| (label.is_empty() || o.label == label) && id.is_none_or(|i| o.id == i))
            .collect();
        match found[..] {
            [o] => Ok(match self.lab.fixed.get(&o.id) {
                Some(p) => Thing::Fixed(*p),
                None => Thing::Object(o.id),
            }),
            [] => {
                let mut all: Vec<String> = self
                    .things
                    .keys()
                    .cloned()
                    .chain(objects.iter().map(|o| full_name(&o.label, o.id)))
                    .collect();
                all.sort();
                let more = all.len().saturating_sub(12);
                all.truncate(12);
                let more = if more > 0 {
                    format!(" and {more} more")
                } else {
                    String::new()
                };
                Err(format!(
                    "nothing is called {name:?} (yet). There is {}{more}",
                    all.join(", ")
                ))
            }
            _ => Err(format!(
                "which {name}? {}",
                found
                    .iter()
                    .map(|o| full_name(&o.label, o.id))
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
        }
    }

    /// Position, degrees from upright, velocity.
    fn state(&self, t: Thing) -> Result<(Vec3, f64, Vec3), String> {
        let tilt = |up: Vec3| libm::acos(f64::from(up[1].clamp(-1.0, 1.0))).to_degrees();
        const UP: Vec3 = [0.0, 1.0, 0.0];
        Ok(match t {
            Thing::Fixed(p) => (p, 0.0, [0.0; 3]),
            Thing::Body(i) => {
                let (p, q) = self.physics.body_pose(i);
                (p, tilt(quat_rotate(q, UP)), self.physics.body_linvel(i))
            }
            Thing::Object(id) => {
                let bones = self.physics.object_bones(id);
                let n = bones.len().max(1) as f32;
                let (mut p, mut v) = ([0.0; 3], [0.0; 3]);
                for &b in &bones {
                    p = bonk_scene::math::add(p, self.physics.bone_position(b));
                    v = bonk_scene::math::add(v, self.physics.bone_motion(b).1);
                }
                let turned = match bones[..] {
                    [b] => tilt(quat_rotate(self.physics.bone_motion(b).0, UP)),
                    _ => 0.0,
                };
                (scale(p, 1.0 / n), turned, scale(v, 1.0 / n))
            }
            Thing::Robot(i) => {
                let b = self.physics.robot_base(i)?;
                // URDF: z is up.
                (
                    b.position,
                    tilt(quat_rotate(b.orientation, [0.0, 0.0, 1.0])),
                    b.linear_velocity,
                )
            }
        })
    }

    fn turned(&self, t: Thing) -> Quat {
        match t {
            Thing::Fixed(_) => QUAT_IDENTITY,
            Thing::Body(i) => self.physics.body_pose(i).1,
            Thing::Object(id) => match self.physics.object_bones(id)[..] {
                [b] => self.physics.bone_motion(b).0,
                _ => QUAT_IDENTITY,
            },
            Thing::Robot(i) => {
                (self.physics.robot_base(i)).map_or(QUAT_IDENTITY, |b| b.orientation)
            }
        }
    }

    fn act(&mut self, a: &'a Act, index: usize, thrown: &[SimMaterial]) -> Result<(), String> {
        let given = [
            a.throw.is_some(),
            a.push.is_some(),
            a.open.is_some(),
            a.drive.is_some(),
        ];
        if given.iter().filter(|g| **g).count() != 1 {
            return Err(format!(
                "step {} must throw, push, open or drive",
                index + 1
            ));
        }
        if let Some(t) = &a.throw {
            let nth = self.lab.spec.acts[..index]
                .iter()
                .filter(|a| a.throw.is_some())
                .count();
            let mut m = thrown[nth];
            if let Some(f) = &t.friction {
                m.friction = self.num(f)? as f32;
            }
            if let Some(b) = &t.bounce {
                m.restitution = self.num(b)? as f32;
            }
            let from = self.vec(&t.from)?;
            let edges = match &t.size {
                Size::Across(n) => [self.num(n)? as f32; 3],
                Size::Edges(e) => self.vec(e)?,
            };
            if edges.iter().any(|e| *e < 0.002 || *e > 10.0) {
                return Err(format!("{edges:?} m is no size for a {}", t.shape));
            }
            let half = scale(edges, 0.5);
            let mut body = match (t.shape.as_str(), &t.size) {
                ("ball", Size::Across(_)) => BodySpec::ball(from, half[0], m),
                ("box", _) => BodySpec::cuboid(from, half, m),
                _ => return Err(format!("{:?}: throw a ball (one size) or a box", t.shape)),
            };
            if let Some(v) = &t.velocity {
                body.linvel = self.vec(v)?;
            }
            if let Some(t) = &t.turn {
                let t = self.vec(t)?;
                body.rotation = quat_from_axis_angle(t, length(t).to_radians());
            }
            if let Some(s) = &t.spin {
                body.angvel = self.vec(s)?;
            }
            if let Some(kg) = &t.mass {
                let kg = self.num(kg)?;
                if kg <= 0.0 {
                    return Err(format!("{kg} kg is no mass"));
                }
                body.mass_kg = Some(kg as f32);
            }
            let id = self.physics.spawn(&body);
            self.name(&thrown_name(&self.lab.spec, nth), Thing::Body(id))?;
        }
        if let Some(p) = &a.push {
            let v = self.vec(&p.velocity)?;
            match self.thing(&p.thing)? {
                Thing::Object(id) => {
                    self.physics.kick_object(id, v);
                    let slides = (v[0] * v[0] + v[2] * v[2]) / (2.0 * 9.81);
                    // Too late to tell in the last moment.
                    if self.time + 0.3 < self.lab.spec.seconds {
                        self.pushed.push((p.thing.clone(), f64::from(slides)));
                    }
                }
                _ => return Err(format!("{} cannot be pushed", p.thing)),
            }
        }
        if let Some(o) = &a.open {
            let amount = o.amount.as_ref().map_or(Ok(1.0), |n| self.num(n))?;
            match self.thing(&o.thing)? {
                Thing::Object(id) => self.physics.set_open(id, amount as f32)?,
                _ => return Err(format!("{} does not open", o.thing)),
            }
        }
        if let Some(d) = &a.drive {
            let Thing::Robot(id) = self.thing(&d.robot)? else {
                return Err(format!("{} is not a robot", d.robot));
            };
            let mut action: RobotAction = d.action.clone().unwrap_or_default();
            for (j, v) in &d.speed {
                let v = JointCommand::Velocity(self.num(v)? as f32);
                action.joints.insert(j.clone(), v);
            }
            for (j, v) in &d.position {
                let v = JointCommand::Position(self.num(v)? as f32);
                action.joints.insert(j.clone(), v);
            }
            if let Some(p) = &d.fly_to {
                action.setpoint = Some(Setpoint {
                    position: Some(self.vec(p)?),
                    velocity: None,
                });
            }
            self.physics.robot_act(id, &action)?;
        }
        Ok(())
    }

    /// Keep `most`, `least` and `first` in `e` up to date. A thing that is
    /// not there yet has no most or least.
    fn follow(&self, e: &Expr, state: &mut Vec<f64>) -> Result<(), String> {
        let mut result = Ok(());
        e.walk(&mut |e| {
            let Expr::Over(over, inner, i) = e else {
                return;
            };
            if state.len() <= *i {
                state.resize(i + 1, f64::NAN);
            }
            match inner.eval(self) {
                Ok(v) => {
                    let s = &mut state[*i];
                    match over {
                        Over::Most => *s = s.max(v),
                        Over::Least => *s = s.min(v),
                        Over::First if v != 0.0 && s.is_nan() => *s = self.time,
                        Over::First => {}
                    }
                }
                Err(_) if self.time < self.lab.spec.seconds * 0.999 => {}
                Err(e) => result = Err(e),
            }
        });
        result
    }

    /// Everything that can move, by name.
    fn everything(&self) -> Vec<(String, Thing)> {
        let loose = self.lab.plan.loose.iter();
        let mut all: Vec<_> = loose
            .map(|o| (full_name(&o.label, o.id), Thing::Object(o.id)))
            .chain(self.things.iter().map(|(n, t)| (n.clone(), *t)))
            .collect();
        all.sort_by(|a, b| a.0.cmp(&b.0));
        all
    }

    fn write(&self, t: &mut Trace) {
        t.rows
            .extend(self.everything().into_iter().filter_map(|(n, thing)| {
                let (p, tilt, v) = self.state(thing).ok()?;
                Some(Row {
                    seconds: self.time,
                    thing: n,
                    at: p,
                    tilt,
                    speed: f64::from(length(v)),
                    turned: self.turned(thing),
                })
            }));
    }

    fn start(&self, name: &str, t: Thing) -> Vec3 {
        if let Some(p) = self.start.get(name) {
            return *p;
        }
        match t {
            // Where it was scanned.
            Thing::Object(id) => {
                let bones = self.physics.object_bones(id);
                let sum = bones.iter().fold([0.0; 3], |a, &b| {
                    bonk_scene::math::add(a, self.physics.bone_rest(b))
                });
                scale(sum, 1.0 / bones.len().max(1) as f32)
            }
            Thing::Fixed(p) => p,
            _ => [0.0; 3],
        }
    }
}

/// What is known before there is a room.
struct Numbers<'a>(&'a HashMap<&'a str, f64>);

impl World for Numbers<'_> {
    fn value(&self, name: &str) -> Option<f64> {
        self.0.get(name).copied()
    }

    fn over(&self, _: usize) -> Result<f64, String> {
        Err("most, least and first belong in a measure".into())
    }

    fn call(&self, f: &str, _: &[Arg]) -> Result<f64, String> {
        Err(format!("{f} needs the room to be there"))
    }
}

impl World for Run<'_> {
    fn value(&self, name: &str) -> Option<f64> {
        match name {
            "time" => Some(self.time),
            _ => self.values.get(name).copied(),
        }
    }

    fn over(&self, index: usize) -> Result<f64, String> {
        self.overs
            .get(index)
            .copied()
            .ok_or_else(|| "most, least and first belong in a measure".into())
    }

    fn call(&self, f: &str, args: &[Arg]) -> Result<f64, String> {
        let grid: &VoxelGrid = self.physics.grid();
        match (f, args) {
            ("height_at", [Arg::Num(x), Arg::Num(z)]) => {
                let top = grid.bounds().max[1] + 0.1;
                self.physics
                    .surface_below([*x as f32, top, *z as f32], 100.0)
                    .map(f64::from)
                    .ok_or_else(|| format!("nothing was scanned at ({x}, {z})"))
            }
            ("distance", [Arg::Thing(a), Arg::Thing(b)]) => {
                let (a, b) = (self.state(self.thing(a)?)?.0, self.state(self.thing(b)?)?.0);
                Ok(f64::from(length(sub(a, b))))
            }
            (_, [Arg::Thing(name)]) => {
                let t = self.thing(name)?;
                let (p, tilt, v) = self.state(t)?;
                Ok(match f {
                    "x" => f64::from(p[0]),
                    "y" => f64::from(p[1]),
                    "z" => f64::from(p[2]),
                    "tilt" => tilt,
                    "speed" => f64::from(length(v)),
                    "moved" => f64::from(length(sub(p, self.start(name, t)))),
                    "drop" => f64::from(self.start(name, t)[1] - p[1]),
                    "open" => match t {
                        Thing::Object(id) => self.physics.openness(id).map(f64::from),
                        _ => None,
                    }
                    .ok_or_else(|| format!("{name} does not open"))?,
                    "nearest" => match t {
                        Thing::Robot(i) => {
                            let o = self.physics.robot_obs(i)?;
                            let rays = o.lidar.values().flatten().copied();
                            let least = rays.fold(f32::INFINITY, f32::min);
                            (least.is_finite()).then_some(f64::from(least))
                        }
                        _ => None,
                    }
                    .ok_or_else(|| format!("{name} has no lidar"))?,
                    _ => return Err(format!("no measure is called {f}")),
                })
            }
            ("x" | "y" | "z" | "tilt" | "speed" | "moved" | "drop" | "open" | "nearest", _) => {
                Err(format!("{f} takes one thing"))
            }
            ("height_at", _) => Err("height_at takes x and z".into()),
            ("distance", _) => Err("distance takes two things".into()),
            _ => Err(format!("no measure is called {f}")),
        }
    }
}
