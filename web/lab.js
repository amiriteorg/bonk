// Draws a Bonk Lab report (crates/bonk-lab, `Report`) into an element. The
// page and the file `bonk lab run` writes both use it. No dependencies.

const CSS = `
.lab { color-scheme: light; --surface: #ffffff; --ink: #191919; --soft: #666666; --grid: #e6e6e6;
  --s1: #257de0; --s2: #f47230; --s3: #00b894; --s4: #f2a600; --neg: #ec4647; --track: #cce3fd;
  color: var(--ink); background: var(--surface); font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
@media (prefers-color-scheme: dark) { .lab:not(.light) { color-scheme: dark; --surface: #191919; --ink: #efefef; --soft: #9c9c9c;
  --grid: #333333; --s1: #338ced; --s2: #e76624; --s3: #00a888; --s4: #d28e05; --neg: #eb6263; --track: #0e3d7e; } }
.lab.dark { color-scheme: dark; --surface: transparent; --ink: #efefef; --soft: #a4a7b1; --grid: #35373f;
  --s1: #338ced; --s2: #e76624; --s3: #00a888; --s4: #d28e05; --neg: #eb6263; --track: #0e3d7e; }
.lab h1 { font-size: 24px; line-height: 1.25; margin: 0 0 4px; }
.lab h2 { font-size: 17px; margin: 36px 0 2px; }
.lab h3 { font-size: 14px; margin: 18px 0 4px; font-weight: 600; }
.lab p { margin: 0 0 8px; max-width: 68ch; }
.lab .soft { color: var(--soft); }
.lab .answer { font-size: 32px; font-weight: 600; line-height: 1.2; }
.lab svg { display: block; width: 100%; height: auto; overflow: visible; }
.lab svg text { font: 12px system-ui, -apple-system, "Segoe UI", sans-serif; fill: var(--soft); }
.lab svg text.name { fill: var(--ink); }
.lab .key { display: flex; flex-wrap: wrap; gap: 4px 16px; font-size: 13px; color: var(--soft); margin: 4px 0; }
.lab .key i { display: inline-block; width: 16px; height: 2px; vertical-align: middle; margin-right: 6px; }
.lab .plot { position: relative; max-width: 680px; }
.lab .tip { position: absolute; pointer-events: none; background: var(--surface); border: 1px solid var(--grid); border-radius: 6px;
  padding: 6px 9px; font-size: 13px; line-height: 1.4; white-space: pre; transform: translate(-50%, -100%); z-index: 2; }
.lab.dark .tip { background: #1d1f27; }
.lab .scroll { overflow-x: auto; }
.lab table { border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; margin: 6px 0; }
.lab th, .lab td { text-align: right; padding: 4px 14px 4px 0; border-bottom: 1px solid var(--grid); white-space: nowrap; }
.lab th { font-weight: 500; color: var(--soft); }
.lab th:first-child, .lab td:first-child { text-align: left; }
.lab summary { cursor: pointer; margin: 12px 0 4px; }
.lab code, .lab pre { font: 12px/1.5 ui-monospace, SFMono-Regular, Menlo, monospace; overflow-wrap: anywhere; }
.lab pre { white-space: pre-wrap; margin: 4px 0; }
.lab :focus-visible { outline: 2px solid var(--s1); outline-offset: 2px; }
`;

const NS = 'http://www.w3.org/2000/svg';
const COLORS = ['var(--s1)', 'var(--s2)', 'var(--s3)', 'var(--s4)'];

function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) k === 'class' ? (e.className = v) : e.setAttribute(k, v);
  e.append(...kids);
  return e;
}
function svg(tag, props = {}, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(props)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
}

/** Three digits that matter, no needless zeros. */
export function num(v) {
  if (v === null || v === undefined || !Number.isFinite(v)) return '–';
  if (v === 0) return '0';
  const a = Math.abs(v);
  if (a < 1e-4 || a >= 1e6) return v.toExponential(1).replace('-', '−');
  return String(Number(v.toPrecision(3))).replace('-', '−');
}
const percent = (v) => `${v > 0 && v < 0.01 ? '<1' : v < 1 && v > 0.99 ? '>99' : Math.round(v * 100)} %`;
const unit = (report, name) => (report.units?.[name] ? `\u00a0${report.units[name]}`.replace('\u00a0°', '°') : '');
const show = (a, v, u = '') => (a.kind === 'chance' ? percent(v) : num(v) + u);
const middle = (a) => (a.kind === 'chance' ? a.chance : a.mean);

/** Round axis marks covering [lo, hi]. */
function ticks(lo, hi, want = 5) {
  if (!(hi > lo)) [lo, hi] = [lo - (Math.abs(lo) || 1) * 0.5, hi + (Math.abs(hi) || 1) * 0.5];
  const raw = (hi - lo) / want;
  const p = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].find((s) => s * p >= raw * 0.999) * p;
  const out = [];
  for (let v = Math.floor(lo / step + 1e-9) * step; v < hi + step * 0.999; v += step) out.push(Number(v.toPrecision(12)));
  return out;
}

function plot(width, height, label) {
  const box = el('div', { class: 'plot' });
  const s = svg('svg', { viewBox: `0 0 ${width} ${height}`, role: 'img', 'aria-label': label });
  const tip = el('div', { class: 'tip', hidden: '' });
  box.append(s, tip);
  /** `mark` shows `text` above (x, y) on hover and on keyboard focus. */
  const hover = (mark, x, y, text) => {
    const on = () => {
      tip.textContent = text;
      tip.style.left = `${(Math.min(Math.max(x, 90), width - 90) / width) * 100}%`;
      tip.style.top = `calc(${(y / height) * 100}% - 10px)`;
      tip.hidden = false;
    };
    const off = () => (tip.hidden = true);
    mark.setAttribute('tabindex', '0');
    mark.setAttribute('aria-label', text.replaceAll('\n', ', '));
    for (const [e, f] of [['pointerenter', on], ['focus', on], ['pointerleave', off], ['blur', off]]) mark.addEventListener(e, f);
  };
  return { box, s, hover };
}

/** The answer against what was tried: dots with their 95 % intervals. */
function trend(report, name, xName, seriesName) {
  const [W, H, L, R, T, B] = [680, 280, 52, 90, 14, 44];
  const at = report.conditions.map((c) => ({ x: c.values[xName], s: seriesName ? c.values[seriesName] : null, a: c.measured[name] }))
    .filter((p) => p.a.kind !== 'never');
  if (!at.length) return null;
  const series = [...new Set(at.map((p) => p.s))];
  const u = unit(report, name);
  const chance = at.some((p) => p.a.kind === 'chance');
  const finite = (v, or) => (Number.isFinite(v) && v !== null ? v : or);
  const lows = at.map((p) => finite(p.a.low, middle(p.a)));
  const highs = at.map((p) => finite(p.a.high, middle(p.a)));
  const ys = chance ? [0, 0.25, 0.5, 0.75, 1] : ticks(Math.min(0, ...lows), Math.max(...highs, 0));
  const xs = ticks(Math.min(...at.map((p) => p.x)), Math.max(...at.map((p) => p.x)), 6);
  const X = (v) => L + ((v - xs[0]) / (xs.at(-1) - xs[0])) * (W - L - R);
  const Y = (v) => H - B - ((v - ys[0]) / (ys.at(-1) - ys[0])) * (H - T - B);
  const { box, s, hover } = plot(W, H, `${name} against ${xName}`);
  for (const y of ys) {
    s.append(svg('line', { x1: L, x2: W - R, y1: Y(y), y2: Y(y), stroke: 'var(--grid)' }));
    s.append(svg('text', { x: L - 8, y: Y(y) + 4, 'text-anchor': 'end' }, chance ? `${y * 100} %` : num(y) + (y === ys.at(-1) ? u : '')));
  }
  for (const x of xs) s.append(svg('text', { x: X(x), y: H - B + 18, 'text-anchor': 'middle' }, num(x)));
  s.append(svg('text', { x: (L + W - R) / 2, y: H - 6, 'text-anchor': 'middle', class: 'name' }, xName));
  const marks = [];
  series.forEach((v, i) => {
    const color = COLORS[i];
    const line = at.filter((p) => p.s === v).sort((a, b) => a.x - b.x);
    s.append(svg('path', { d: line.map((p, k) => `${k ? 'L' : 'M'}${X(p.x)} ${Y(middle(p.a))}`).join(''), fill: 'none', stroke: color,
      'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round' }));
    for (const p of line) {
      const [x, y] = [X(p.x), Y(middle(p.a))];
      if (Number.isFinite(p.a.low)) s.append(svg('line', { x1: x, x2: x, y1: Y(p.a.low), y2: Y(p.a.high), stroke: color, 'stroke-width': 2, opacity: 0.45 }));
      const g = svg('g');
      g.append(svg('circle', { cx: x, cy: y, r: 13, fill: 'transparent' }), svg('circle', { cx: x, cy: y, r: 5, fill: color, stroke: 'var(--surface)', 'stroke-width': 2 }));
      hover(g, x, y, `${show(p.a, middle(p.a), u)}  (${show(p.a, p.a.low)} to ${show(p.a, p.a.high)})\n${xName} ${num(p.x)}${seriesName ? `\n${seriesName} ${num(v)}` : ''}`);
      marks.push(g);
    }
    const end = line.at(-1);
    if (series.length === 1) s.append(svg('text', { x: X(end.x) + 12, y: Y(middle(end.a)) + 4, class: 'name' }, show(end.a, middle(end.a), u)));
  });
  s.append(...marks);
  if (series.length > 1) {
    const key = el('div', { class: 'key' });
    series.forEach((v, i) => key.append(el('span', {}, el('i', { style: `background:${COLORS[i]}` }), `${seriesName} ${num(v)}`)));
    return el('div', {}, key, box);
  }
  return box;
}

/** How the trials of one condition spread. */
function spread(a, name, u) {
  if (a.kind !== 'amount' || a.counts.length < 3 || !(a.p100 > a.p0)) return null;
  const [W, H, L, R, T, B] = [680, 190, 52, 16, 18, 40];
  const xs = ticks(a.p0, a.p100, 6);
  const top = Math.max(...a.counts);
  const X = (v) => L + ((v - xs[0]) / (xs.at(-1) - xs[0])) * (W - L - R);
  const Y = (n) => H - B - (n / top) * (H - T - B);
  const { box, s, hover } = plot(W, H, `How ${name} spreads over ${a.trials} trials`);
  s.append(svg('line', { x1: L, x2: W - R, y1: H - B, y2: H - B, stroke: 'var(--grid)' }));
  for (const x of xs) s.append(svg('text', { x: X(x), y: H - B + 18, 'text-anchor': 'middle' }, num(x)));
  const step = (a.p100 - a.p0) / a.counts.length;
  a.counts.forEach((n, i) => {
    if (!n) return;
    const [from, to] = [a.p0 + i * step, a.p0 + (i + 1) * step];
    const [x0, x1, y] = [X(from) + 1, X(to) - 1, Y(n)];
    const [w, h] = [Math.min(Math.max(x1 - x0, 1), 24), H - B - y];
    const [x, r] = [(x0 + x1 - w) / 2, Math.min(4, w / 2, h)];
    const g = svg('g');
    g.append(svg('rect', { x: x0, y: T, width: Math.max(x1 - x0, 1), height: H - B - T, fill: 'transparent' }),
      svg('path', { d: `M${x} ${H - B}v${-(h - r)}q0 ${-r} ${r} ${-r}h${w - 2 * r}q${r} 0 ${r} ${r}v${h - r}z`, fill: 'var(--s1)' }));
    hover(g, (x0 + x1) / 2, y, `${n} of ${a.trials} trials\n${num(from)} to ${num(to)}${u}`);
    s.append(g);
  });
  const m = X(a.median);
  s.append(svg('line', { x1: m, x2: m, y1: T - 4, y2: H - B, stroke: 'var(--soft)', 'stroke-width': 1.5, 'stroke-dasharray': '6 4' }));
  s.append(svg('text', { x: m + (m > W - 130 ? -6 : 6), y: T + 4, class: 'name', 'text-anchor': m > W - 130 ? 'end' : 'start' }, `median ${num(a.median)}${u}`));
  return box;
}

/** Which unknowns an answer follows, and which way. */
function links(list) {
  const rows = list.slice(0, 6);
  const [W, L, R, row] = [680, 220, 60, 26];
  const H = rows.length * row + 8;
  const mid = L + (W - L - R) / 2;
  const { box, s, hover } = plot(W, H, 'What it hangs on');
  s.append(svg('line', { x1: mid, x2: mid, y1: 0, y2: H, stroke: 'var(--grid)' }));
  rows.forEach((l, i) => {
    const y = 4 + i * row;
    const len = Math.max(Math.abs(l.correlation) * (mid - L), 4);
    const up = l.correlation > 0;
    const r = Math.min(4, len);
    const d = up
      ? `M${mid} ${y + 4}h${len - r}q${r} 0 ${r} ${r}v${14 - 2 * r}q0 ${r} ${-r} ${r}h${r - len}z`
      : `M${mid} ${y + 4}h${r - len}q${-r} 0 ${-r} ${r}v${14 - 2 * r}q0 ${r} ${r} ${r}h${len - r}z`;
    const g = svg('g');
    g.append(svg('rect', { x: 0, y, width: W, height: row, fill: 'transparent' }), svg('path', { d, fill: up ? 'var(--s1)' : 'var(--neg)' }),
      svg('text', { x: L - 12, y: y + 15, 'text-anchor': 'end', class: 'name' }, l.unknown),
      svg('text', { x: up ? mid + len + 8 : mid - len - 8, y: y + 15, 'text-anchor': up ? 'start' : 'end' }, l.correlation.toFixed(2).replace('-', '−')));
    hover(g, mid, y + 4, `${l.correlation.toFixed(2).replace('-', '−')}  rank correlation\n${l.unknown}: more of it, ${up ? 'more' : 'less'}`);
    s.append(g);
  });
  return box;
}

function table(head, rows) {
  const t = el('table', {}, el('thead', {}, el('tr', {}, ...head.map((h) => el('th', { scope: 'col' }, h)))),
    el('tbody', {}, ...rows.map((r) => el('tr', {}, ...r.map((c) => el('td', {}, c))))));
  return el('div', { class: 'scroll' }, t);
}

function words(a, u) {
  if (a.kind === 'never') return ['Never', `It happened in none of ${a.trials} trials.`];
  if (a.kind === 'chance') return [percent(a.chance), `Of ${a.trials} trials. The chance itself lies between ${percent(a.low)} and ${percent(a.high)} (95 % sure).`];
  const never = a.never ? ` It never happened in ${a.never} other trials.` : '';
  return [num(a.mean) + u, a.trials > 1
    ? `On average (95 % sure: ${num(a.low)} to ${num(a.high)}${u}). Nine in ten trials fall between ${num(a.p5)} and ${num(a.p95)}${u}.${never}`
    : `In the one trial.${never}`];
}

/** Draw `report` into `into`, in place of what is there. `theme`: 'dark', 'light' or by system. */
export function drawReport(report, into, theme = '') {
  const root = el('div', { class: `lab ${theme}` });
  const add = (...e) => root.append(...e.filter(Boolean));
  const tried = Object.keys(report.conditions[0]?.values ?? {});
  const total = report.conditions.length * report.trials;
  add(el('style', {}, CSS), el('h1', {}, report.title || 'Experiment'));
  add(el('p', { class: 'soft' }, `${total} trials of ${num(report.seconds)} s in ${report.scene}${tried.length ? `, trying ${tried.join(' and ')}` : ''}. `
    + (report.experiment.unknowns === 'best_guess' ? 'Masses, friction and bounce are held at their best guess.'
      : 'Each trial draws masses, friction and bounce anew from what the scan leaves open. The ranges do not hold what the simulation itself gets wrong: against real throws they were too narrow, most of all where friction was only guessed.')));

  if (report.hemmed_in?.length) {
    add(el('p', {}, el('b', {}, 'Do not trust this one. '), `${report.hemmed_in.join(' and ')} is pushed, but in this scan it is stuck in what is around it, so it cannot move.`));
  }

  for (const [name, expression] of Object.entries(report.experiment.measure)) {
    add(el('h2', {}, name), el('p', { class: 'soft' }, el('code', {}, expression)));
    const of = report.conditions.map((c) => c.measured[name]);
    if (of.length === 1) {
      const [big, small] = words(of[0], unit(report, name));
      add(el('div', { class: 'answer' }, big), el('p', {}, small), spread(of[0], name, unit(report, name)));
    } else {
      // The value with most steps goes along the bottom.
      const steps = (n) => new Set(report.conditions.map((c) => c.values[n])).size;
      const [x, series, ...more] = [...tried].sort((a, b) => steps(b) - steps(a));
      const drawable = !more.length && (!series || steps(series) <= COLORS.length);
      add(drawable && trend(report, name, x, series), !drawable && el('p', {}, 'Too many values at once to draw: see the table.'));
    }
    const on = report.hangs_on[name];
    if (on?.length) {
      add(el('h3', {}, 'What it hangs on'),
        el('p', { class: 'soft' }, 'The unknowns this follows most. Measure the first to narrow it down. Bars to the right: the more of it, the more of this. To the left: the less.'), links(on));
    } else if (on) {
      add(el('p', { class: 'soft' }, 'No single unknown decides this, as far as these trials can tell.'));
    }
    const half = report.half_step?.[name];
    if (half) {
      const by = of[0].kind === 'chance' ? `${num(100 * half.change)} percentage points` : num(half.change) + unit(report, name);
      add(el('p', { class: 'soft' }, half.matters
        ? `Half the time step changes this by ${by} on average (${half.trials} trials): allow for that much error, or raise steps_per_second.`
        : `Checked at half the time step (${half.trials} trials): no difference that matters.`));
    }
  }

  if (report.learned) {
    add(el('h2', {}, 'What your measurement says'));
    const seen = Object.entries(report.experiment.seen).map(([n, s]) => `${n} ${num(s.value)} ± ${num(s.sd)}`).join(', ');
    if (report.learned.fitting < 10) {
      add(el('p', {}, `Seen: ${seen}. Too few trials come close to that (${num(report.learned.fitting)}). Run more, or widen the values: if none ever fits, the simulation is missing something.`));
    } else {
      const rows = Object.entries(report.learned.unknowns)
        .filter(([, u]) => u.after[1] < 0.6 * u.before[1])
        .sort(([, a], [, b]) => a.after[1] / (a.before[1] || 1) - b.after[1] / (b.before[1] || 1)).slice(0, 8)
        .map(([n, u]) => [n, `${num(u.before[0])} ± ${num(u.before[1])}`, `${num(u.after[0])} ± ${num(u.after[1])}`]);
      add(el('p', {}, `Seen: ${seen}. As good as ${Math.round(report.learned.fitting)} trials fit it, and in those:`),
        rows.length ? table(['', 'Before', 'After'], rows) : el('p', {}, 'Nothing is known much better than before.'));
    }
  }

  const left = Object.entries(report.left_the_scan ?? {});
  if (left.length) {
    add(el('h2', {}, 'Out of the scan'), el('p', {}, `${left.map(([n, k]) => `${n} in ${k}`).join(', ')} of ${total} trials: `
      + 'it fell past the edge of what was scanned, or through a gap in it. It counts as lying where it left.'));
  }

  const all = el('details', {}, el('summary', {}, 'All numbers'));
  for (const name of Object.keys(report.experiment.measure)) {
    all.append(el('h3', {}, name + (report.units?.[name] ? ` (${report.units[name]})` : '')), table([...tried, 'answer', '95 % from', 'to', 'spread (sd)', 'trials', 'never'],
      report.conditions.map((c) => {
        const a = c.measured[name];
        const v = tried.map((t) => num(c.values[t]));
        return a.kind === 'never' ? [...v, '–', '–', '–', '–', '0', String(a.trials)]
          : [...v, show(a, middle(a)), show(a, a.low), show(a, a.high), a.kind === 'amount' ? num(a.sd) : '–', String(a.trials), String(a.never ?? 0)];
      })));
  }
  add(all, el('details', {}, el('summary', {}, 'Ask again: the same file, scene and Bonk give the same numbers'),
    el('pre', {}, `Bonk ${report.bonk}, seed ${report.seed}\nscene ${report.scene_sha256}\nexperiment ${report.experiment_sha256}`),
    el('pre', {}, JSON.stringify(report.experiment, null, 2))));
  into.replaceChildren(root);
}
