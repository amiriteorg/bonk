// Runs trials of one Bonk Lab experiment; lab-panel.js starts several.

import init, { LabRun } from './pkg/bonk_web.js';

const ready = init();
let run;

onmessage = async ({ data }) => {
  try {
    if (data.experiment !== undefined) {
      await ready;
      run = new LabRun(data.scene, data.experiment);
      postMessage({ ready: true, count: run.count(), per: run.per() });
    } else if (data.report) {
      postMessage({ report: run.report(data.trials, data.halved), csv: run.csv(data.trials) });
    } else {
      postMessage({ k: data.k, half: data.half, trial: run.run(data.k, data.half) });
    }
  } catch (e) {
    postMessage({ error: e.message ?? String(e) });
  }
};
