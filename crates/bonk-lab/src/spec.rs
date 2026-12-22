//! What an experiment file says. See `docs/LAB.md`.

use std::collections::BTreeMap;

use bonk_physics::robot::RobotAction;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Experiment {
    /// The question, in words.
    #[serde(default)]
    pub title: String,
    /// `room`, `kitchen`, `desk`, or a `.bonk` file next to this one.
    pub scene: String,
    /// Simulated time of each trial.
    pub seconds: f64,
    /// Trials of each condition.
    #[serde(default = "hundred")]
    pub trials: u32,
    #[serde(default)]
    pub seed: u64,
    /// The game takes 120 steps a second, which is too coarse for numbers:
    /// the slide of a mug hit at 5 m/s came out at half of what it settles
    /// at from 480 on.
    #[serde(default = "steps")]
    pub steps_per_second: u32,
    #[serde(default)]
    pub values: BTreeMap<String, Value>,
    #[serde(default)]
    pub unknowns: Unknowns,
    /// The room's own surfaces, where they were measured.
    #[serde(default)]
    pub room: Surface,
    #[serde(default)]
    pub robots: BTreeMap<String, Robot>,
    #[serde(default, rename = "do")]
    pub acts: Vec<Act>,
    pub measure: BTreeMap<String, String>,
    /// What was measured in the real room, by measure.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub seen: BTreeMap<String, Seen>,
}

fn hundred() -> u32 {
    100
}

pub(crate) fn steps() -> u32 {
    480
}

/// Whether what the scan does not know (mass, friction, bounce) is drawn
/// anew in each trial, or held at its best guess.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Unknowns {
    #[default]
    Drawn,
    BestGuess,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Value {
    Fixed(f64),
    /// Each in turn: one condition each.
    Tried(Vec<f64>),
    /// Drawn anew in each trial.
    Drawn(Drawn),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Drawn {
    Between { from: f64, to: f64 },
    Around { mean: f64, sd: f64 },
}

/// A number, or an expression.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Num {
    Is(f64),
    From(String),
}

/// Instead of wood's. Numbers here can use `values`, nothing else.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Surface {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub friction: Option<Num>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounce: Option<Num>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Robot {
    /// `rover`, `arm`, `drone`, or a `.urdf` file next to the experiment.
    pub kind: String,
    /// x and z; it stands on whatever is there.
    pub at: [Num; 2],
    /// Degrees, anticlockwise from above.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yaw: Option<Num>,
}

/// Something done to the room: exactly one of the options, `at` a time.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Act {
    /// Seconds from the start.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<Num>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub throw: Option<Throw>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub push: Option<Push>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open: Option<Open>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub drive: Option<Drive>,
}

/// A new thing, let go with a velocity (none: it is dropped).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Throw {
    /// `ball` or `box`.
    pub shape: String,
    /// What measures call it; its shape if left out.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Metres: a ball's diameter, or a box's edges x, y, z.
    pub size: Size,
    pub material: String,
    pub from: [Num; 3],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub velocity: Option<[Num; 3]>,
    /// How it is turned: degrees about the room's axes, as one rotation
    /// (its axis times its angle). `[0, 90, 0]` is a robot's yaw of 90.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub turn: Option<[Num; 3]>,
    /// rad/s about the room's axes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spin: Option<[Num; 3]>,
    /// Kilograms, instead of the material's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mass: Option<Num>,
    /// Instead of the material's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub friction: Option<Num>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bounce: Option<Num>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Size {
    Across(Num),
    Edges([Num; 3]),
}

/// Give a thing in the room a sudden velocity.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Push {
    pub thing: String,
    pub velocity: [Num; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Open {
    pub thing: String,
    /// 1 open (the default), 0 closed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub amount: Option<Num>,
}

/// New orders for a robot, which it keeps until the next.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Drive {
    pub robot: String,
    /// Joint speeds: rad/s, or m/s for sliding ones.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub speed: BTreeMap<String, Num>,
    /// Joint positions: rad, or m.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub position: BTreeMap<String, Num>,
    /// Where a drone should fly to.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fly_to: Option<[Num; 3]>,
    /// Anything else, as `bonk sim` takes it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub action: Option<RobotAction>,
}

/// A measurement in the real world.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Seen {
    pub value: f64,
    /// How far off it may be.
    pub sd: f64,
}
