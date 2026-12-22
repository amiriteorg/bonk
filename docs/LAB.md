# Bonk Lab

Ask your room a question, and get a chance or a range for an answer.

A scan does not tell what a mug weighs or how slippery the desk is. One
simulation therefore shows only what happens if every guess is right. The
Lab runs the same experiment many times, each time drawing what the scan
leaves open (mass, friction, bounce) from its uncertainty. It then tells
you:

- how likely something is, or how far, how fast, how long, with its range;
- which unknown the answer hangs on most, so you know what to measure;
- what a measurement in the real room says about the unknowns;
- whether the time step changed the answer.

The reasons behind it are in [ADR-0011](adr/0011-lab.md), what it cannot do
in [GAPS](GAPS.md#lab--built).

## Three ways in

**In the browser:** press **Lab**, pick a thing and a question (knock it,
drop something on it, or your own experiment), then **Run**. Results can be
saved as JSON and CSV. Nothing leaves the page.

**On the command line:**

```sh
bonk lab things room.bonk                              # what an experiment can name
bonk lab run experiments/mug-off-the-desk.json -o out  # report.html, report.json, trials.csv
bonk lab trace experiments/mug-off-the-desk.json --condition 3 --trial 12 -o t.csv
bonk lab verify                                        # the physics against textbook answers
```

**From Python:**

```python
from bonk_sim import experiment
report = experiment({
    "scene": "room", "seconds": 2, "values": {"speed": [1, 2, 3]},
    "do": [{"push": {"thing": "object#7", "velocity": [0, 0, "speed"]}}],
    "measure": {"falls": "most(drop('object#7')) > 0.3"},
})
print([c["measured"]["falls"]["chance"] for c in report["conditions"]])
```

All three run the same Rust code. The same experiment gives the same numbers
in each (`scripts/check-lab-web.mjs` compares browser and command line).

## The file

```json
{
  "title": "How hard can you knock the mug before it falls off the desk?",
  "scene": "room",
  "seconds": 2,
  "trials": 200,
  "values": {
    "speed": [0.5, 1, 1.5, 2, 2.5, 3],
    "sideways": { "mean": 0, "sd": 0.1 }
  },
  "do": [
    { "at": 0.1, "push": { "thing": "object#7", "velocity": ["sideways * speed", 0, "speed"] } }
  ],
  "measure": { "falls": "most(drop('object#7')) > 0.3", "slides": "moved('object#7')" }
}
```

| Field | What |
|---|---|
| `scene` | `room`, `kitchen`, `desk`, or a `.bonk` file next to this one |
| `seconds` | simulated time of each trial |
| `trials` | trials of each condition (100) |
| `values` | your own numbers, see below |
| `do` | what happens, in any order; each has an optional `at` in seconds |
| `robots` | `{"name": {"kind": "rover", "at": [x, z], "yaw": 90}}`; also `arm`, `drone` or a `.urdf` file next to this one |
| `measure` | the questions: a name and an expression each |
| `room` | how slippery and springy the room's own surfaces are, if you measured it: `{"friction": 0.3, "bounce": 0.2}`; wood's if left out |
| `seen` | what you measured in the real room: `{"slides": {"value": 0.4, "sd": 0.02}}` |
| `unknowns` | `drawn` (default), or `best_guess` to hold mass, friction and bounce still |
| `seed` | another number gives other draws (0) |
| `steps_per_second` | 480 |

Unknown fields are refused, so a typo is an error.

**Values** are a number, a list (each is tried in turn, as one condition), or
drawn anew in each trial: `{"from": -10, "to": 10}` or `{"mean": 0, "sd": 0.1}`.
Two lists give every combination.

**What can happen** (`do`):

| | |
|---|---|
| `push` | `thing`, `velocity` [x, y, z]: a sudden velocity, m/s |
| `throw` | a new `ball` or `box`: `shape`, `size` (m), `material`, `from`, and optionally `velocity`, `turn`, `spin`, `name`, `mass`, `friction`, `bounce` |
| `open` | `thing`, `amount`: a door or drawer, 1 open, 0 closed |
| `drive` | `robot`, and `speed` or `position` by joint, or `fly_to` for a drone |

`turn` is degrees about the room's x, y and z as one rotation (axis times
angle), so `[0, 90, 0]` is a quarter turn anticlockwise from above. `spin` is
in rad/s about the same axes. Where two things touch, the engine takes the
mean of their friction and of their bounce: to use a measured pair, give both
the measured number.

Metres, kilograms, seconds; +Y is up. Any number can be an expression in
quotes.

## Expressions

`+ - * /`, `< > <= >=`, `and or not`, `abs sqrt`, and `sin cos` in degrees. A
yes-or-no measure gives a chance; anything else an amount.

| | |
|---|---|
| `x(a)` `y(a)` `z(a)` | where it is, m |
| `moved(a)` `drop(a)` | how far from its start; how far below it, m |
| `speed(a)` `tilt(a)` | m/s; degrees from upright |
| `distance(a, b)` | between two things, m |
| `open(a)` | a door or drawer, 0 to 1 |
| `nearest(robot)` | the shortest lidar ray, m |
| `height_at(x, z)` | the room's surface there, m |
| `time` | seconds since the start |
| `most(…)` `least(…)` | the largest and smallest it ever was |
| `first(…)` | when it first held, s |

Without `most`, `least` or `first`, a measure is taken at the end. Things are
named as `bonk lab things` lists them; names with `#` or a space go in quotes.

## Reading the report

- **A chance** comes with its 95 % interval. 0 of 200 is "0–2 %", not never.
- **An amount** gives its mean with a 95 % interval, and the range nine in
  ten trials fell in. The first shrinks with more trials, the second does not:
  it is how much the answer really varies.
- **Hangs on** lists the unknowns the answer follows, by rank correlation
  (−1 to 1). One that is not listed was not strong enough to tell from chance.
- **Learned** needs `seen`. Trials count as much as they agree with what you
  measured. "As good as 24 trials" is how many are left to go by; with fewer
  than about 20, run more trials.
- **Time step:** some trials are run again at half the step. If that changes
  an answer noticeably, the report says so: raise `steps_per_second`.
- **Stuck:** a thing was pushed but moved in no trial, as the scan has it
  wedged into what is around it. Its answer means nothing.
- **Left the scan:** a thing fell where nothing was scanned. How it went on is
  not known.

## Getting the same numbers again

A trial depends only on the experiment, the scene and its own number, not on
threads, order or machine. The report carries SHA-256 sums of the scene and
the experiment, the seed and the Bonk version. Conditions share their draws,
so a difference between two of them is not luck of the draw.

Two versions of Bonk may differ: the physics gets better.

## Is the physics right?

`bonk lab verify` holds it against 17 textbook answers, at the game's 120
steps a second and at the Lab's 480: falling, throwing, bouncing, sliding,
rolling, collisions, static friction and a stack of ten. It exits with 1 if
one is off by more than its limit. It also runs in the tests. Results are in
[BENCH](BENCH.md#physics-against-textbook-answers).

This shows that the simulation solves its equations.

## Is it right about real things?

`scripts/check-real.py` holds it against 570 real throws of a 10 cm acrylic
cube onto a wooden table, filmed by the
[DAIR Lab](https://github.com/DAIRLab/contact-nets). Every fifth throw was
there to learn from, the other 456 to be judged by. All numbers are in
[BENCH](BENCH.md#physics-against-real-throws). In short:

- **One run, with friction and bounce measured beforehand:** on average 1.4 cm
  off along the way. Drake, MuJoCo and Bullet were 1.4 to 2.5 cm off on these
  throws. The turning is further off than Drake's and Bullet's: 21° against
  17°.
- **Do not trust a range that rests on guessed friction.** Told only "plastic
  on wood", the Lab said nine in ten throws would end in a range that held
  two in ten. This cube has slippery corners, and nothing told the Lab.
- **Measure first.** After learning friction and bounce from other throws, the
  range along the throw held all of them (it was wider than needed) and the
  range across it seven in ten (narrower than it should be).
- **"99 % sure" was 95 %.** That is how often the face it was that sure of
  came up. The ranges hold what is not known about things, not what the
  simulation itself gets wrong.

One cube on one table: nothing here is about soft things, mugs, or how well a
scan catches a shape.
