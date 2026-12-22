//! Bonk Lab in the browser: one of these in each worker (`web/lab-worker.js`).

use bonk_lab::{Experiment, Lab, Trial};
use bonk_scene::bundle;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct LabRun {
    lab: Lab,
}

fn err(e: impl std::fmt::Display) -> JsError {
    JsError::new(&e.to_string())
}

#[wasm_bindgen]
impl LabRun {
    /// The scene as a `.bonk` bundle, and an experiment (docs/LAB.md) in it;
    /// the scene the experiment names is not looked at.
    #[wasm_bindgen(constructor)]
    pub fn new(bundle: &[u8], experiment: &str) -> Result<LabRun, JsError> {
        let spec: Experiment = serde_json::from_str(experiment).map_err(err)?;
        let scene = bundle::read(bundle).map_err(err)?;
        let lab = Lab::new(spec, &scene, &|name| {
            Err(format!(
                "{name}: here only rover, arm and drone; `bonk lab run` reads robots from files"
            ))
        })
        .map_err(err)?;
        Ok(LabRun { lab })
    }

    /// Trials in all.
    pub fn count(&self) -> usize {
        self.lab.count()
    }

    /// Trials of each condition: trial `k` is number `k % per` of its own.
    pub fn per(&self) -> u32 {
        self.lab.spec.trials
    }

    /// Trial `k` as JSON; `half`: at half the time step.
    pub fn run(&self, k: usize, half: bool) -> Result<String, JsError> {
        let dt = self.lab.step() * if half { 0.5 } else { 1.0 };
        let trial = self.lab.run_step(k, dt).map_err(err)?;
        serde_json::to_string(&trial).map_err(err)
    }

    /// The report (JSON) on `trials` and those `halved`, JSON lists of trials.
    pub fn report(&self, trials: &str, halved: &str) -> Result<String, JsError> {
        let trials: Vec<Trial> = serde_json::from_str(trials).map_err(err)?;
        let halved: Vec<Trial> = serde_json::from_str(halved).map_err(err)?;
        serde_json::to_string(&self.lab.report(&trials, &halved)).map_err(err)
    }

    pub fn csv(&self, trials: &str) -> Result<String, JsError> {
        let trials: Vec<Trial> = serde_json::from_str(trials).map_err(err)?;
        Ok(self.lab.csv(&trials))
    }
}
