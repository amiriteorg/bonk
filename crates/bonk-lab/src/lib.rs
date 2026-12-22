//! # bonk-lab
//!
//! Repeatable experiments in a scanned room.
//!
//! A scan never tells what a mug weighs or how slippery the floor is, so one
//! simulation answers nothing: it shows what happens *if* every guess is
//! right. An [`Experiment`] is run many times instead, each time drawing what
//! is not known from its uncertainty. The answer is then a chance or a range,
//! and it says which unknown it hangs on most.
//!
//! - [`Lab`] runs trials. Trial `k` depends only on the experiment, the scene
//!   and `k`, so it can be run again, alone, on another thread or day.
//! - [`Report`] sums them up ([`report`]).
//! - [`verify`] holds the physics against textbook answers.
//!
//! `docs/LAB.md` is the manual, ADR-0011 the reasons.

pub mod expr;
pub mod report;
pub mod spec;
pub mod stats;
mod trial;
pub mod verify;

pub use report::Report;
pub use spec::Experiment;
pub use trial::{Lab, Trace, Trial};

#[cfg(test)]
mod tests;
