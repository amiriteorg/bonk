// The Lab panel: ask a question about the scene, run it many times in
// workers, draw the answer (lab.js). The file format is in docs/LAB.md.

import { drawReport } from './lab.js';

const $ = (id) => document.getElementById(id);
/** Trials of each condition that are run again at half the time step. */
const HALVED = 10;

const QUESTIONS = {
  knock: {
    title: (t) => `How hard can you knock the ${t} before it falls?`,
    values: { speed: [0.5, 1, 1.5, 2, 3], way: { from: 0, to: 360 } },
    act: (t) => ({ at: 0.1, push: { thing: t, velocity: ['speed * cos(way)', 0, 'speed * sin(way)'] } }),
  },
  drop: {
    title: (t) => `What does a ball dropped on the ${t} do to it?`,
    values: { height: [0.2, 0.5, 1, 1.5], aside: { mean: 0, sd: 0.02 }, along: { mean: 0, sd: 0.02 } },
    act: (t) => ({
      throw: {
        shape: 'ball', size: 0.07, material: 'rubber',
        from: [`x('${t}') + aside`, `y('${t}') + height`, `z('${t}') + along`],
      },
    }),
  },
};

function experiment(kind, thing, trials, scene) {
  const q = QUESTIONS[kind];
  return {
    title: q.title(thing.replace(/#\d+$/, '')),
    scene,
    seconds: 2,
    trials,
    values: q.values,
    do: [q.act(thing)],
    measure: {
      falls: `most(drop('${thing}')) > 0.2`,
      'tips over': `most(tilt('${thing}')) > 45`,
      slides: `moved('${thing}')`,
    },
  };
}

/** One experiment under way. */
class Run {
  constructor(scene, text, progress) {
    this.progress = progress;
    this.trials = [];
    this.halved = [];
    // Each worker holds the scene: not one for every core.
    const workers = Math.max(1, Math.min(6, (navigator.hardwareConcurrency || 2) - 1));
    this.workers = Array.from({ length: workers }, () => new Worker(new URL('./lab-worker.js', import.meta.url), { type: 'module' }));
    this.done = new Promise((resolve, reject) => {
      for (const w of this.workers) {
        w.onmessage = ({ data }) => (data.error ? reject(new Error(data.error)) : this.next(w, data, resolve));
        w.onerror = (e) => reject(new Error(e.message || 'a worker failed'));
        w.postMessage({ scene, experiment: text });
      }
      this.stop = () => reject(new Error('stopped'));
    });
    this.done.catch(() => {}).finally(() => this.workers.forEach((w) => w.terminate()));
  }

  next(w, data, resolve) {
    if (data.report) return resolve({ report: JSON.parse(data.report), csv: data.csv });
    if (data.ready && !this.todo) {
      this.todo = [];
      for (let k = 0; k < data.count; k++) this.todo.push({ k, half: false });
      for (let k = 0; k < data.count; k++) if (k % data.per < HALVED) this.todo.push({ k, half: true });
      this.total = this.todo.length;
      this.started = performance.now();
    }
    if (data.trial) (data.half ? this.halved : this.trials).push([data.k, data.trial]);
    const have = this.trials.length + this.halved.length;
    if (have) this.progress(have, this.total, ((performance.now() - this.started) / have) * (this.total - have) / 1000);
    const task = this.todo.shift();
    if (task) return w.postMessage(task);
    if (have === this.total && !this.asked) {
      this.asked = true;
      // In order: sums of the same numbers in another order differ.
      const list = (t) => `[${t.sort((a, b) => a[0] - b[0]).map((x) => x[1]).join(',')}]`;
      w.postMessage({ report: true, trials: list(this.trials), halved: list(this.halved) });
    }
  }
}

async function save(text, type, name) {
  if (window.webkit?.messageHandlers?.bonk) {
    // Inside Bonk Scan a download link does nothing: hand it to the app (Files + share sheet).
    return (await import('./scan.js')).saveNative(text, name);
  }
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type }));
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

/** `scene()`: what is loaded, `{ name, things(), bytes(), show(point) }`. */
export function labPanel(scene) {
  let run = null;
  let last = null;
  let things = [];

  function write() {
    const own = $('labAsk').value === 'own';
    $('labThing').hidden = own;
    $('labTrials').hidden = own;
    $('labText').hidden = !own;
    if (own || !$('labThing').value) return;
    const spec = experiment($('labAsk').value, $('labThing').value, Number($('labTrials').value), scene().name);
    $('labText').value = JSON.stringify(spec, null, 2);
  }

  function status(text, warn = false) {
    $('labStatus').textContent = text;
    $('labStatus').classList.toggle('warn', warn);
  }

  function open() {
    $('labPanel').hidden = false;
    try {
      things = scene().things();
    } catch (e) {
      things = [];
      return status(e.message ?? String(e), true);
    }
    $('labThing').replaceChildren(...things.map((t) => {
      const size = t.size.map((m) => Math.round(m * 100)).join('×');
      const o = new Option(`${t.name}, ${size} cm${t.stuck ? ' (stuck in the scan)' : ''}`, t.name);
      o.disabled = t.stuck;
      return o;
    }));
    const first = things.find((t) => !t.stuck);
    if (first) $('labThing').value = first.name;
    $('labRun').disabled = !first && $('labAsk').value !== 'own';
    status(first ? '' : 'Nothing in this scene is loose. You can still write your own experiment, with a robot or a thrown ball.');
    write();
  }

  async function go() {
    if (run) return run.stop();
    write();
    $('labRun').textContent = 'Stop';
    $('labSaves').hidden = true;
    $('labReport').replaceChildren();
    status('Starting…');
    try {
      const text = $('labText').value;
      run = new Run(scene().bytes(), text, (have, total, left) =>
        status(`${have} of ${total} trials${have > 5 && left > 2 ? `, about ${left > 90 ? `${Math.round(left / 60)} min` : `${Math.round(left)} s`} left` : ''}`));
      last = { text, ...(await run.done) };
      drawReport(last.report, $('labReport'), 'dark');
      $('labSaves').hidden = false;
      status('');
    } catch (e) {
      status(e.message === 'stopped' ? 'Stopped.' : e.message, e.message !== 'stopped');
    }
    run = null;
    $('labRun').textContent = 'Run';
  }

  $('lab').onclick = open;
  $('labClose').onclick = () => {
    run?.stop();
    $('labPanel').hidden = true;
  };
  $('labAsk').onchange = () => {
    $('labRun').disabled = $('labAsk').value !== 'own' && !things.some((t) => !t.stuck);
    write();
  };
  $('labThing').onchange = () => {
    write();
    scene().show(things.find((t) => t.name === $('labThing').value).at);
  };
  $('labTrials').onchange = write;
  $('labRun').onclick = go;
  const failed = (e) => status(e.message ?? String(e), true);
  $('labSaveJson').onclick = () => save(last.text, 'application/json', 'experiment.json').catch(failed);
  $('labSaveCsv').onclick = () => save(last.csv, 'text/csv', 'trials.csv').catch(failed);
  /** The scene changed: what was asked was about the old one. */
  return {
    refresh: () => {
      run?.stop();
      if (!$('labPanel').hidden) open();
    },
  };
}
