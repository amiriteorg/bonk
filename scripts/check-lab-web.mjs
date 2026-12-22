// Does the browser's Lab give exactly the numbers `bonk lab run` gives?
//   scripts/build-web.sh && node scripts/check-lab-web.mjs [bonk]
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const bonk = process.argv[2] ?? join(root, 'target/release/bonk');
const pkg = resolve(root, process.env.WEB ?? 'web', 'pkg');
const out = mkdtempSync(join(tmpdir(), 'bonk-lab-'));
// The web build is an ES module; Node wants that in the name.
writeFileSync(join(out, 'bonk_web.mjs'), readFileSync(join(pkg, 'bonk_web.js')));
const web = await import(join(out, 'bonk_web.mjs'));
await web.default({ module_or_path: readFileSync(join(pkg, 'bonk_web_bg.wasm')) });

const scene = resolve(root, process.env.SCENE ?? 'web/scenes/room.bonk');
let bad = 0;
for (const [name, trials] of [['mug-off-the-desk', 10], ['how-slippery', 40], ['rover-over-a-sock', 4]]) {
  const e = { ...JSON.parse(readFileSync(join(root, `experiments/${name}.json`))), scene, trials };
  const file = join(out, `${name}.json`);
  writeFileSync(file, JSON.stringify(e));
  execFileSync(bonk, ['lab', 'run', file, '--no-half-step', '-o', join(out, name)], { stdio: 'pipe' });
  const run = new web.LabRun(readFileSync(scene), JSON.stringify(e));
  const all = Array.from({ length: run.count() }, (_, k) => run.run(k, false));
  const same = run.csv(`[${all.join(',')}]`) === readFileSync(join(out, name, 'trials.csv'), 'utf8');
  bad += !same;
  console.log(`${same ? 'same' : 'DIFFERENT'}  ${name}: ${all.length} trials`);
}
process.exit(bad ? 1 : 0);
