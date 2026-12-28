/* =====================================================================
   Speech BCI Decoder Dashboard (DAI 503)
   Reads model/ (exported by section 11 of the notebook):
     model.onnx, trials.json, lexicon.json, site_data.json, trials/*.bin, figures/*.png
   ===================================================================== */
(async function () {
  'use strict';
  const BASE = 'model/', N_FEAT = 512, SIL = 40;
  const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const $ = (s) => document.querySelector(s);
  const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
  const pct = (v, d = 1) => (v == null || Number.isNaN(v) ? '—' : (v * 100).toFixed(d) + '%');
  const fmt = (v, d = 3) => (v == null || Number.isNaN(v) ? '—' : Number(v).toFixed(d));

  /* ---------------- tooltip ---------------- */
  const tip = $('#tip');
  function showTip(html, ev) {
    tip.innerHTML = html; tip.style.opacity = 1;
    const pad = 14, r = tip.getBoundingClientRect();
    let x = ev.clientX + pad, y = ev.clientY + pad;
    if (x + r.width > innerWidth - 8) x = ev.clientX - r.width - pad;
    if (y + r.height > innerHeight - 8) y = ev.clientY - r.height - pad;
    tip.style.left = x + 'px'; tip.style.top = y + 'px';
  }
  const hideTip = () => { tip.style.opacity = 0; };
  const tipRow = (label, value, color) =>
    `<div class="t-r"><span>${color ? `<i style="background:${color}"></i>` : ''}${label}</span><b>${value}</b></div>`;

  /* ---------------- SVG helpers ---------------- */
  const SVGNS = 'http://www.w3.org/2000/svg';
  function el(tag, attrs = {}, parent) {
    const e = document.createElementNS(SVGNS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }
  function text(parent, x, y, str, attrs = {}) {
    const t = el('text', Object.assign({ x, y, fill: css('--ink2'), 'font-size': 11 }, attrs), parent);
    t.textContent = str; return t;
  }
  const hbar = (x, y, w, h, r = 4) => { r = Math.min(r, w, h / 2);
    return `M${x},${y} h${w - r} a${r},${r} 0 0 1 ${r},${r} v${h - 2 * r} a${r},${r} 0 0 1 ${-r},${r} h${-(w - r)} z`; };
  const vbar = (x, y, w, h, r = 4) => { r = Math.min(r, h, w / 2);
    return `M${x},${y + h} v${-(h - r)} a${r},${r} 0 0 1 ${r},${-r} h${w - 2 * r} a${r},${r} 0 0 1 ${r},${r} v${h - r} z`; };
  function mix(a, b, t) {
    const pa = a.replace('#', '').match(/.{2}/g).map((h) => parseInt(h, 16));
    const pb = b.replace('#', '').match(/.{2}/g).map((h) => parseInt(h, 16));
    return '#' + pa.map((v, i) => Math.round(v + (pb[i] - v) * t).toString(16).padStart(2, '0')).join('');
  }
  function lum(hex) {
    const m = hex.replace('#', '').match(/.{2}/g).map((h) => parseInt(h, 16) / 255).map((c) => (c <= 0.03928 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4));
    return 0.2126 * m[0] + 0.7152 * m[1] + 0.0722 * m[2];
  }
  const niceMax = (v, step) => Math.max(step, Math.ceil(v / step) * step);

  /* ---------------- load data ---------------- */
  let META, LEX, SITE;
  try {
    [META, LEX, SITE] = await Promise.all(['trials.json', 'lexicon.json', 'site_data.json'].map((f) =>
      fetch(BASE + f).then((r) => { if (!r.ok) throw new Error(f + ' ' + r.status); return r.json(); })));
  } catch (err) {
    $('#source').textContent = location.protocol === 'file:'
      ? 'This page cannot load the model when opened as a file. Close it and double-click “Open dashboard (Windows).bat” (or the Mac .command file) in this folder instead.'
      : 'Could not load model/ files: ' + err.message;
    return;
  }
  let LM = null;
  try { const r = await fetch(BASE + 'lm.json'); if (r.ok) LM = await r.json(); } catch (e) { LM = null; }
  const PH = META.phonemes;
  const DS = SITE.dataset;
  const RESULTS = SITE.results;
  const MODEL_NAMES = [...new Set([...Object.keys(SITE.histories || {}), ...RESULTS.map((r) => r.Model)])];
  const SERIES_VARS = ['--s1', '--s2', '--s3', '--s4', '--s5', '--s6'];
  const modelColor = (name) => css(SERIES_VARS[MODEL_NAMES.indexOf(name) % SERIES_VARS.length]);
  const BEST = RESULTS.find((r) => r.Model === SITE.selected_model) || RESULTS[0];
  const WKEY = RESULTS.some((r) => r['WER (bigram LM)'] != null) ? 'WER (bigram LM)' : 'WER (lexicon)';
  const CTCKEY = RESULTS.some((r) => r['Test CTC loss'] != null) ? 'Test CTC loss' : 'Val CTC loss';
  const SPLIT = RESULTS.some((r) => r['Dev PER'] != null) ? 'test set' : 'validation set';
  const SESSIONS = META.sessions;

  $('#source').textContent = `Brain-to-Text ’25 · ${(DS.train_trials + DS.val_trials).toLocaleString()} sentences · ` +
    `${DS.sessions} sessions · ${DS.first} to ${DS.last} · deployed model: ${SITE.selected_model}`;
  if (SITE.synthetic) $('#demo-note').hidden = false;
  else if (SITE.quick_run) {
    const n = $('#demo-note'); n.hidden = false;
    const steps = Math.max(0, ...Object.values(SITE.histories || {}).map((h) => h.step[h.step.length - 1] || 0));
    n.innerHTML = `<b>Pipeline test results:</b> these models were trained with <code>QUICK_RUN = True</code> (${steps.toLocaleString()} steps on a subset of the data), ` +
      'so error rates are much higher than a full run would give. Re-run the notebook with <code>QUICK_RUN = False</code> for your report numbers.';
  }
  if (SITE.model_kind === 'gru') {
    $('#encoder-name').textContent = 'Encode (GRU)';
    $('#encoder-desc').textContent = 'A stacked GRU reads the windows in order and scores 41 symbols every 80 ms.';
  } else {
    $('#encoder-name').textContent = 'Encode (Transformer)';
    $('#encoder-desc').textContent = 'Self-attention lets each window look at the whole trial; it scores 41 symbols every 80 ms.';
  }
  $('#buildInfo').textContent = `Deployed: ${SITE.selected_model} · ONNX parity in notebook: ${(SITE.onnx_parity ?? 0).toExponential(1)}` +
    (SITE.quick_run ? ' · exported from a QUICK_RUN test' : '');

  /* ---------------- tabs + theme ---------------- */
  const TABS = ['overview', 'decoder', 'data', 'models', 'drift', 'about'];
  const tabBtns = TABS.map((id) => document.getElementById('tab-' + id));
  let current = null;
  function showTab(id, focus = false) {
    if (!TABS.includes(id)) id = 'overview';
    tabBtns.forEach((b, i) => { const on = TABS[i] === id; b.setAttribute('aria-selected', on); b.tabIndex = on ? 0 : -1; if (on && focus) b.focus(); });
    TABS.forEach((t) => { document.getElementById(t).hidden = t !== id; });
    current = id;
    if (history.replaceState) history.replaceState(null, '', '#' + id);
    render(id);
    if (!reduce) gsap.fromTo('#' + id + ' > *', { opacity: 0, y: 8 }, { opacity: 1, y: 0, duration: 0.35, stagger: 0.04, ease: 'power2.out', clearProps: 'all' });
  }
  tabBtns.forEach((b, i) => {
    b.addEventListener('click', () => showTab(TABS[i]));
    b.addEventListener('keydown', (e) => {
      if (!['ArrowRight', 'ArrowLeft'].includes(e.key)) return;
      const n = (i + (e.key === 'ArrowRight' ? 1 : TABS.length - 1)) % TABS.length;
      showTab(TABS[n], true);
    });
  });
  document.addEventListener('click', (e) => { const g = e.target.closest('[data-goto]'); if (g) showTab(g.dataset.goto); });
  $('#themeBtn').addEventListener('click', () => {
    const root = document.documentElement;
    const dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    root.dataset.theme = dark ? 'light' : 'dark';
    render(current);
  });
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => render(current));
  let rt; addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(() => render(current), 150); });

  function render(id) {
    ({ overview: renderOverview, decoder: renderDecoderStatic, data: renderData, models: renderModels, drift: renderDrift }[id] || (() => {}))();
  }

  /* =====================================================================
     OVERVIEW
     ===================================================================== */
  function kpi(label, value, unit, note) {
    return `<div class="card kpi"><div class="k-label">${label}</div>
      <div class="k-value">${value}${unit ? `<small>${unit}</small>` : ''}</div><div class="k-note">${note}</div></div>`;
  }
  function renderOverview() {
    const models = RESULTS.filter((r) => r[WKEY] != null);
    const ownModels = models.filter((r) => !/official/i.test(r.Model));
    const worst = ownModels.reduce((a, b) => (b.PER > a.PER ? b : a), ownModels[0]);
    $('#kpis').innerHTML =
      kpi('Phoneme error rate · deployed model', (BEST.PER * 100).toFixed(1), '%', `<b>${BEST.Model}</b> on the held-out ${SPLIT} · accuracy ≈ ${(100 - BEST.PER * 100).toFixed(0)}%`) +
      kpi(WKEY === 'WER (bigram LM)' ? 'Word error rate · bigram LM' : 'Word error rate · lexicon', (BEST[WKEY] * 100).toFixed(1), '%', `${pct(SITE.oov_rate)} of test words never appear in training`) +
      kpi('Recorded sentences', (DS.train_trials + DS.val_trials).toLocaleString(), '', `<b>${DS.train_trials.toLocaleString()}</b> train · <b>${DS.val_trials.toLocaleString()}</b> validation`) +
      kpi('Hours of attempted speech', DS.hours, 'h', `${DS.sessions} sessions · ${DS.first} → ${DS.last}`);
    drawBrain();
    drawOverviewBars(models);
    const gain = worst && worst !== BEST ? (1 - BEST.PER / worst.PER) : 0;
    $('#ovInsight').innerHTML = gain > 0
      ? `<b>${BEST.Model}</b> makes <b>${(gain * 100).toFixed(0)}% fewer phoneme errors</b> than ${worst.Model}. Word errors are higher than phoneme errors because one wrong sound can change the whole word.`
      : `<b>${BEST.Model}</b> is the deployed model.`;
    drawWave();
  }

  function drawBrain() {
    const host = $('#brain'); host.innerHTML = '';
    const svg = el('svg', { viewBox: '0 0 460 300', role: 'img', 'aria-label': 'Schematic of the left hemisphere with four electrode arrays on the precentral gyrus' }, host);
    el('ellipse', { cx: 340, cy: 236, rx: 46, ry: 26, class: 'outline' }, svg);                     // cerebellum
    el('path', { d: 'M300,228 C306,252 306,270 300,292 L322,292 C324,268 322,250 318,232 Z', class: 'outline' }, svg); // brainstem
    el('path', { class: 'outline', d: 'M70,160 C58,100 108,46 182,38 C258,30 340,48 378,100 C400,132 398,176 370,198 C356,210 348,226 326,232 C298,242 274,234 256,244 C234,256 196,262 166,250 C138,240 124,220 106,210 C82,198 72,186 70,160 Z' }, svg);
    // gyri hints
    [['M110,110 C140,96 160,110 150,140'], ['M300,80 C320,100 340,96 350,130'], ['M280,150 C300,170 330,160 350,175'],
     ['M118,190 C150,200 170,196 190,206'], ['M250,60 C262,90 250,110 262,140']].forEach(([d]) => el('path', { d, class: 'sulcus', opacity: 0.6 }, svg));
    el('path', { d: 'M126,184 C172,170 222,166 268,180 C240,176 208,180 186,190', class: 'sulcus' }, svg);           // lateral fissure
    el('path', { d: 'M228,40 C220,80 238,104 222,136 C212,156 222,166 214,174', class: 'sulcus key' }, svg);          // central sulcus
    el('path', { d: 'M190,44 C182,82 198,108 186,140 C178,156 184,168 178,178', class: 'sulcus' }, svg);              // precentral sulcus
    text(svg, 232, 30, 'central sulcus', { class: 'lbl' });
    text(svg, 40, 154, 'front', { class: 'lbl' });
    text(svg, 395, 154, 'back', { class: 'lbl' });
    text(svg, 160, 226, 'lateral fissure', { class: 'lbl' });
    const arrays = [
      { name: 'dorsal 6v', x: 196, y: 104, idx: 3, note: 'Dorsal ventral-premotor cortex' },
      { name: '55b', x: 166, y: 124, idx: 2, note: 'Area 55b, middle frontal premotor' },
      { name: 'area 4', x: 214, y: 140, idx: 1, note: 'Primary motor cortex' },
      { name: 'ventral 6v', x: 192, y: 160, idx: 0, note: 'Ventral premotor cortex' },
    ];
    arrays.forEach((a) => {
      const g = el('g', { class: 'arr', tabindex: 0, role: 'button', 'aria-label': `${a.name}: features ${a.idx * 64} to ${a.idx * 64 + 63}` }, svg);
      el('circle', { cx: a.x, cy: a.y, r: 16, class: 'halo' }, g);
      el('rect', { x: a.x - 7, y: a.y - 7, width: 14, height: 14, rx: 2 }, g);
      text(g, a.x + 240 - a.x, a.y + 4, a.name, {});
      el('line', { x1: a.x + 10, y1: a.y, x2: 236, y2: a.y, stroke: css('--axis'), 'stroke-width': 1 }, g);
      const tipHtml = `<div class="t-h">${a.name}</div>` + tipRow('Region', a.note) +
        tipRow('Threshold crossings', `features ${a.idx * 64}–${a.idx * 64 + 63}`) + tipRow('Spike-band power', `features ${256 + a.idx * 64}–${256 + a.idx * 64 + 63}`);
      g.addEventListener('mousemove', (ev) => showTip(tipHtml, ev));
      g.addEventListener('mouseleave', hideTip);
      g.addEventListener('focus', () => { const r = g.getBoundingClientRect(); showTip(tipHtml, { clientX: r.right, clientY: r.top }); });
      g.addEventListener('blur', hideTip);
      if (!reduce) gsap.fromTo(g.querySelector('.halo'), { attr: { r: 10 }, opacity: 0.35 }, { attr: { r: 22 }, opacity: 0, duration: 1.8, repeat: -1, ease: 'sine.out', delay: a.idx * 0.35 });
    });
  }

  function drawOverviewBars(models) {
    const host = $('#ovChart'); host.innerHTML = '';
    const lg = $('#ovLegend');
    lg.innerHTML = `<span><i style="background:${css('--s1')}"></i>Phoneme error rate</span><span><i style="background:${css('--s2')}"></i>Word error rate (${WKEY === 'WER (bigram LM)' ? 'bigram LM' : 'lexicon'})</span>`;
    const bh = 12, gap = 3, gGap = 18, groupH = bh * 2 + gap;
    const m = { l: 230, r: 48, t: 4, b: 24 }, W = host.clientWidth;
    const H = m.t + models.length * groupH + (models.length - 1) * gGap + m.b, iw = W - m.l - m.r;
    const svg = el('svg', { width: W, height: H }, host);
    const xMax = niceMax(Math.max(...models.flatMap((r) => [r.PER, r[WKEY]])), 0.2);
    const x = (v) => m.l + (v / xMax) * iw;
    for (let v = 0; v <= xMax + 1e-9; v += 0.2) {
      el('line', { x1: x(v), x2: x(v), y1: m.t, y2: H - m.b, stroke: v === 0 ? css('--axis') : css('--grid') }, svg);
      text(svg, x(v), H - 6, pct(v, 0), { 'text-anchor': 'middle' });
    }
    models.forEach((r, gi) => {
      const gy = m.t + gi * (groupH + gGap);
      text(svg, 0, gy + groupH / 2 + 4, r.Model, { fill: css('--ink'), 'font-size': 12, 'font-weight': r.Model === BEST.Model ? 700 : 500 });
      [['PER', '--s1', 'Phoneme error rate'], [WKEY, '--s2', 'Word error rate']].forEach(([k, c, lab], j) => {
        const y = gy + j * (bh + gap), v = r[k];
        const p = el('path', { d: hbar(x(0), y, Math.max(1, x(v) - x(0)), bh), fill: css(c) }, svg);
        text(svg, x(v) + 6, y + bh - 2, pct(v), { fill: css('--ink'), 'font-size': 11, 'font-weight': 600 });
        const hit = el('rect', { x: m.l, y: y - 1, width: iw, height: bh + 2, fill: 'transparent' }, svg);
        hit.addEventListener('mousemove', (ev) => { p.setAttribute('opacity', 0.8); showTip(`<div class="t-h">${r.Model}</div>` + tipRow(lab, pct(v, 2), css(c)), ev); });
        hit.addEventListener('mouseleave', () => { p.setAttribute('opacity', 1); hideTip(); });
      });
    });
  }

  let waveData = null;
  async function drawWave() {
    const host = $('#wave');
    if (!waveData) {
      const m = META.trials[0], x = await loadTrial(m);
      waveData = new Float32Array(m.T);
      for (let t = 0; t < m.T; t++) { let s = 0; for (let f = 0; f < 256; f++) s += x[t * N_FEAT + f]; waveData[t] = s / 256; }
    }
    host.innerHTML = '';
    const W = host.clientWidth || 600, H = 150, svg = el('svg', { viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: 'none' }, host);
    let lo = Infinity, hi = -Infinity; waveData.forEach((v) => { lo = Math.min(lo, v); hi = Math.max(hi, v); });
    const sm = waveData.map((_, i) => { let s = 0, n = 0; for (let k = -3; k <= 3; k++) { const v = waveData[i + k]; if (v !== undefined) { s += v; n++; } } return s / n; });
    const d = Array.from(sm).map((v, i) => `${i ? 'L' : 'M'}${(i / (sm.length - 1)) * W},${H - 18 - ((v - lo) / (hi - lo || 1)) * (H - 40)}`).join('');
    const grad = el('linearGradient', { id: 'wg', x1: 0, x2: 1 }, el('defs', {}, svg));
    el('stop', { offset: '0%', 'stop-color': css('--neural') }, grad);
    el('stop', { offset: '100%', 'stop-color': css('--decode') }, grad);
    const path = el('path', { d, fill: 'none', stroke: 'url(#wg)', 'stroke-width': 2.2, 'stroke-linejoin': 'round' }, svg);
    if (!reduce) { const L = path.getTotalLength(); gsap.fromTo(path, { strokeDasharray: L, strokeDashoffset: L }, { strokeDashoffset: 0, duration: 2.2, ease: 'power2.out' }); }
  }

  /* =====================================================================
     DECODER (engine)
     ===================================================================== */
  const F16 = (() => { const t = new Float32Array(65536);
    for (let h = 0; h < 65536; h++) { const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
      t[h] = e === 0 ? s * 2 ** -14 * (f / 1024) : e === 31 ? (f ? NaN : s * Infinity) : s * 2 ** (e - 15) * (1 + f / 1024); }
    return t; })();
  const trialCache = new Map();
  async function loadTrial(m) {
    if (trialCache.has(m.file)) return trialCache.get(m.file);
    const u16 = new Uint16Array(await fetch(BASE + m.file).then((r) => r.arrayBuffer()));
    const x = new Float32Array(u16.length); for (let i = 0; i < u16.length; i++) x[i] = F16[u16[i]];
    trialCache.set(m.file, x); return x;
  }
  function lev(a, b) {
    const n = a.length, m = b.length; if (!n) return m; if (!m) return n;
    let prev = Array.from({ length: m + 1 }, (_, j) => j), cur = new Array(m + 1);
    for (let i = 1; i <= n; i++) { cur[0] = i;
      for (let j = 1; j <= m; j++) cur[j] = Math.min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
      [prev, cur] = [cur, prev]; }
    return prev[m];
  }
  function alignOk(pred, truth) {
    const n = pred.length, m = truth.length, D = [];
    for (let i = 0; i <= n; i++) { D[i] = new Array(m + 1); D[i][0] = i; }
    for (let j = 0; j <= m; j++) D[0][j] = j;
    for (let i = 1; i <= n; i++) for (let j = 1; j <= m; j++)
      D[i][j] = Math.min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (pred[i - 1] === truth[j - 1] ? 0 : 1));
    const ok = new Array(n).fill(false); let i = n, j = m;
    while (i > 0 && j > 0) {
      if (pred[i - 1] === truth[j - 1] && D[i][j] === D[i - 1][j - 1]) { ok[i - 1] = true; i--; j--; }
      else if (D[i][j] === D[i - 1][j - 1] + 1) { i--; j--; } else if (D[i][j] === D[i - 1][j] + 1) i--; else j--;
    }
    return ok;
  }
  const LEX_STR = LEX.map((e) => e[0]);
  function phonemesToWords(pred) {           // mirrors phonemes_to_words() in the notebook
    const words = []; let chunk = [];
    const flush = () => {
      if (!chunk.length) return;
      const s = chunk.map((p) => String.fromCharCode(65 + p)).join('');
      let best = Infinity; const d = LEX_STR.map((k) => { const v = lev(s, k); if (v < best) best = v; return v; });
      const cand = []; for (let i = 0; i < d.length && cand.length < 5; i++) if (d[i] === best) cand.push(i);
      let pick = cand[0]; for (const c of cand) if (LEX[c][2] > LEX[pick][2]) pick = c;
      words.push(LEX[pick][1]); chunk = [];
    };
    for (const p of pred) { if (p === SIL) flush(); else chunk.push(p); }
    flush(); return words;
  }
  // Lexicon + bigram LM with Viterbi - mirrors phonemes_to_words_lm() in the notebook.
  const LEX_WORD = LEX.map((e) => e[1]);
  function logP(w, prev) {
    const pu = ((LM.uni[w] || 0) + 1) / (LM.N + LM.V);
    return Math.log(((LM.bi[prev + ' ' + w] || 0) + LM.beta * pu) / ((LM.ctx[prev] || 0) + LM.beta));
  }
  function candidates(chunk) {
    const s = chunk.map((p) => String.fromCharCode(65 + p)).join('');
    const d = LEX_STR.map((k, i) => [lev(s, k), i]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).slice(0, LM.k);
    const dmin = d[0][0], seen = new Set(), out = [];
    for (const [dist, i] of d) { const w = LEX_WORD[i]; if (dist <= dmin + 1 && !seen.has(w)) { seen.add(w); out.push([w, dist]); } }
    return out;
  }
  function phonemesToWordsLM(pred) {
    const chunks = []; let cur = [];
    for (const p of pred) { if (p === SIL) { if (cur.length) chunks.push(cur); cur = []; } else cur.push(p); }
    if (cur.length) chunks.push(cur);
    if (!chunks.length) return [];
    const cands = chunks.map(candidates), a = LM.alpha;
    let score = cands[0].map(([w, d]) => -a * d + logP(w, '<s>'));
    const back = [];
    for (let i = 1; i < cands.length; i++) {
      const nw = [], bp = [];
      for (const [w, d] of cands[i]) {
        let bs = -Infinity, bj = 0;
        cands[i - 1].forEach(([pw], j) => { const v = score[j] + logP(w, pw); if (v > bs) { bs = v; bj = j; } });
        nw.push(bs - a * d); bp.push(bj);
      }
      score = nw; back.push(bp);
    }
    let j = 0; for (let t = 1; t < score.length; t++) if (score[t] > score[j]) j = t;
    const path = [j]; for (let i = back.length - 1; i >= 0; i--) { j = back[i][j]; path.push(j); }
    path.reverse();
    return path.map((jj, i) => cands[i][jj][0]);
  }
  const decodeWords = (pred) => (LM ? phonemesToWordsLM(pred) : phonemesToWords(pred));

  function greedy(logp, F, C) {
    const out = [], frames = []; let prev = -1;
    for (let t = 0; t < F; t++) { let best = 0, bv = -Infinity;
      for (let c = 0; c < C; c++) { const v = logp[t * C + c]; if (v > bv) { bv = v; best = c; } }
      if (best !== prev && best !== 0) { out.push(best); frames.push(t); } prev = best; }
    return { out, frames };
  }
  function ramp(stops) { const lut = new Uint8ClampedArray(768);
    for (let i = 0; i < 256; i++) { const t = i / 255; let k = 0; while (k < stops.length - 2 && t > stops[k + 1][0]) k++;
      const [t0, c0] = stops[k], [t1, c1] = stops[k + 1], u = Math.min(1, Math.max(0, (t - t0) / (t1 - t0)));
      for (let ch = 0; ch < 3; ch++) lut[i * 3 + ch] = c0[ch] + (c1[ch] - c0[ch]) * u; }
    return lut; }
  const AMBER = ramp([[0, [10, 12, 29]], [0.45, [88, 54, 22]], [0.8, [242, 179, 61]], [1, [252, 242, 214]]]);
  const TEAL = ramp([[0, [10, 12, 29]], [0.35, [20, 70, 78]], [0.8, [94, 211, 194]], [1, [236, 255, 250]]]);
  function zStats(x) { let s = 0, s2 = 0, n = 0; for (let i = 0; i < x.length; i += 7) { s += x[i]; s2 += x[i] * x[i]; n++; }
    const mu = s / n; return { mu, sd: Math.sqrt(s2 / n - mu * mu) || 1 }; }
  function neuralImage(x, T) {
    const { mu, sd } = zStats(x), c = document.createElement('canvas'); c.width = T; c.height = N_FEAT;
    const ctx = c.getContext('2d'), img = ctx.createImageData(T, N_FEAT);
    for (let t = 0; t < T; t++) for (let f = 0; f < N_FEAT; f++) {
      const v = Math.max(0, Math.min(255, (((x[t * N_FEAT + f] - mu) / sd + 0.5) / 3.5) * 255)) | 0, o = (f * T + t) * 4;
      img.data[o] = AMBER[v * 3]; img.data[o + 1] = AMBER[v * 3 + 1]; img.data[o + 2] = AMBER[v * 3 + 2]; img.data[o + 3] = 255; }
    ctx.putImageData(img, 0, 0); return c;
  }
  function probImage(logp, F, C) {
    const c = document.createElement('canvas'); c.width = F; c.height = C - 1; c.crisp = true;
    const ctx = c.getContext('2d'), img = ctx.createImageData(F, C - 1);
    for (let t = 0; t < F; t++) for (let k = 1; k < C; k++) {
      const v = Math.min(255, Math.exp(logp[t * C + k]) ** 0.6 * 255) | 0, o = ((k - 1) * F + t) * 4;
      img.data[o] = TEAL[v * 3]; img.data[o + 1] = TEAL[v * 3 + 1]; img.data[o + 2] = TEAL[v * 3 + 2]; img.data[o + 3] = 255; }
    ctx.putImageData(img, 0, 0); return c;
  }
  function fitCanvas(cv) { const r = cv.getBoundingClientRect(), dpr = Math.min(2, devicePixelRatio || 1);
    cv.width = Math.max(1, Math.round(r.width * dpr)); cv.height = Math.max(1, Math.round(r.height * dpr)); return cv.getContext('2d'); }
  function drawSrc(cv, src, upTo = 1) {
    const ctx = fitCanvas(cv); ctx.fillStyle = '#0a0c1d'; ctx.fillRect(0, 0, cv.width, cv.height);
    if (!src || upTo <= 0) return;
    ctx.imageSmoothingEnabled = !src.crisp;
    const sw = Math.max(1, Math.round(src.width * upTo));
    ctx.drawImage(src, 0, 0, sw, src.height, 0, 0, cv.width * (sw / src.width), cv.height);
  }

  /* electrode arrays: 4 x (8 x 8) threshold-crossing grids */
  const ARRAY_NAMES = ['ventral 6v', 'area 4', '55b', 'dorsal 6v'];
  $('#arrays').innerHTML = ARRAY_NAMES.map((n, i) => `<figure><canvas id="arr${i}" width="160" height="160"></canvas><figcaption>${n}</figcaption></figure>`).join('');
  function drawArrays(x, T, bin, stats) {
    for (let a = 0; a < 4; a++) {
      const cv = document.getElementById('arr' + a), ctx = cv.getContext('2d'), s = cv.width / 8;
      ctx.fillStyle = '#0a0c1d'; ctx.fillRect(0, 0, cv.width, cv.height);
      for (let e = 0; e < 64; e++) {
        const f = a * 64 + e; let v = 0, n = 0;
        if (x) for (let k = -2; k <= 2; k++) { const t = bin + k; if (t >= 0 && t < T) { v += x[t * N_FEAT + f]; n++; } }
        const z = x ? (v / n - stats.mu) / stats.sd : -1;
        const q = Math.max(0, Math.min(255, ((z + 0.5) / 3.5) * 255)) | 0;
        ctx.fillStyle = `rgb(${AMBER[q * 3]},${AMBER[q * 3 + 1]},${AMBER[q * 3 + 2]})`;
        const cx = (e % 8) * s + s / 2, cy = Math.floor(e / 8) * s + s / 2;
        ctx.beginPath(); ctx.arc(cx, cy, s * (0.22 + 0.2 * (q / 255)), 0, Math.PI * 2); ctx.fill();
      }
    }
  }

  /* =====================================================================
     DECODER (UI)
     ===================================================================== */
  ort.env.wasm.wasmPaths = new URL('vendor/', location.href).href;
  ort.env.wasm.numThreads = 1;
  let session = null, sessIdx = 0, trialIdx = 0, busy = false, X = null, NEURAL = null, STATS = null;
  const decodedLog = new Map();                   // trial index -> result
  const trialsBySession = SESSIONS.map((_, s) => META.trials.map((t, i) => [t, i]).filter(([t]) => t.day === s));
  const dateOf = (s) => META.trials.find((t) => t.day === s)?.date || SESSIONS[s];

  function buildDecoderControls() {
    const ss = $('#sessSeg'); ss.innerHTML = '';
    SESSIONS.forEach((_, s) => {
      if (!trialsBySession[s].length) return;
      const b = document.createElement('button'); b.textContent = dateOf(s); b.setAttribute('aria-pressed', s === sessIdx);
      b.onclick = () => { if (busy) return; sessIdx = s; trialIdx = trialsBySession[s][0][1]; buildDecoderControls(); selectTrial(); };
      ss.appendChild(b);
    });
    const ts = $('#trialSeg'); ts.innerHTML = '';
    trialsBySession[sessIdx].forEach(([t, i], k) => {
      const b = document.createElement('button');
      const done = decodedLog.get(i);
      b.innerHTML = `#${k + 1} · ${t.sentence.split(' ').length}w${done ? `<span class="done">✓</span>` : ''}`;
      b.title = `${(t.T * 0.02).toFixed(1)} s recording`;
      b.setAttribute('aria-pressed', i === trialIdx);
      b.onclick = () => { if (busy) return; trialIdx = i; buildDecoderControls(); selectTrial(); };
      ts.appendChild(b);
    });
  }
  async function selectTrial() {
    const m = META.trials[trialIdx];
    $('#dTitle').textContent = `Session ${m.date} · ${(m.T * 0.02).toFixed(1)} s · ${m.T} bins`;
    $('#tokens').innerHTML = ''; $('#decoded').textContent = '—'; $('#truth').textContent = 'Hidden until decoded';
    setMetrics(); $('#parity').textContent = ''; $('#parity').className = 'parity';
    X = await loadTrial(m); STATS = zStats(X); NEURAL = neuralImage(X, m.T);
    renderDecoderStatic();
    if (session) { $('#decodeBtn').disabled = false; $('#dStatus').textContent = 'Ready. Select Decode to run the model on this recording.'; }
  }
  function renderDecoderStatic() {
    if (!NEURAL) return;
    drawSrc($('#cvNeural'), NEURAL, 1);
    const r = decodedLog.get(trialIdx);
    drawSrc($('#cvProbs'), r ? r.pSrc : null, 1);
    drawArrays(X, META.trials[trialIdx].T, Math.floor(META.trials[trialIdx].T / 2), STATS);
  }
  function setMetrics(r) {
    const v = r ? [pct(r.per), pct(r.wer), r.nPh, r.ms.toFixed(0) + ' ms'] : ['—', '—', '—', '—'];
    $('#dMetrics').querySelectorAll('dd').forEach((dd, i) => { dd.textContent = v[i]; });
  }
  async function runModel(i) {
    const m = META.trials[i], x = await loadTrial(m);
    const t0 = performance.now();
    const out = await session.run({ x: new ort.Tensor('float32', x, [1, m.T, N_FEAT]),
      day: new ort.Tensor('int64', BigInt64Array.of(BigInt(m.day)), [1]) });
    const ms = performance.now() - t0;
    const [, F, C] = out.logp.dims, logp = out.logp.data;
    const { out: pred, frames } = greedy(logp, F, C);
    const words = decodeWords(pred), truth = m.sentence.split(' ');
    const r = { pred, frames, words, F, C, ms, pSrc: probImage(logp, F, C),
      per: lev(pred, m.phonemes) / m.phonemes.length, wer: lev(words, truth) / truth.length,
      nPh: pred.filter((p) => p !== SIL).length,
      same: pred.join(',') === m.py_pred.join(',') && words.join(' ') === m.py_words.join(' ') };
    decodedLog.set(i, r);
    return r;
  }
  function showResult(r) {
    const m = META.trials[trialIdx], truth = m.sentence.split(' '), ok = alignOk(r.words, truth);
    $('#decoded').innerHTML = r.words.length ? r.words.map((w, k) => `<span class="w${ok[k] ? '' : ' bad'}">${w}</span>`).join(' ') : '<span class="w bad">(nothing decoded)</span>';
    $('#truth').textContent = m.sentence;
    setMetrics(r);
    $('#parity').className = 'parity ' + (r.same ? 'ok' : 'bad');
    $('#parity').textContent = r.same ? 'Identical to the PyTorch output saved by the notebook for this sentence.'
      : 'Differs from the notebook’s PyTorch output; re-export the model and trials together.';
    renderLog(); buildDecoderControls();
  }
  $('#decodeBtn').addEventListener('click', async () => {
    if (busy || !session) return;
    busy = true; $('#decodeBtn').disabled = $('#decodeAllBtn').disabled = true;
    const m = META.trials[trialIdx];
    $('#dStatus').textContent = 'Running the model in your browser…';
    const r = await runModel(trialIdx);
    $('#dStatus').textContent = `Decoded ${r.F} output frames in ${r.ms.toFixed(0)} ms · replaying at speaking speed`;
    const tokens = $('#tokens'); tokens.innerHTML = '';
    const heads = document.querySelectorAll('#decoder .playhead');
    const dur = reduce ? 0 : Math.min(9, Math.max(1.5, m.T * 0.02));
    const st = { p: 0 }; let shown = 0;
    gsap.set(heads, { opacity: reduce ? 0 : 1 });
    const step = () => {
      drawSrc($('#cvProbs'), r.pSrc, st.p);
      heads.forEach((h) => { h.style.left = `calc(${(st.p * 100).toFixed(2)}% - 1px)`; });
      drawArrays(X, m.T, Math.min(m.T - 1, Math.floor(st.p * m.T)), STATS);
      while (shown < r.pred.length && r.frames[shown] / r.F <= st.p) {
        const s = document.createElement('span');
        s.className = 'tok' + (r.pred[shown] === SIL ? ' sil' : ''); s.textContent = PH[r.pred[shown]].trim();
        tokens.appendChild(s); if (!reduce) gsap.from(s, { opacity: 0, y: 5, duration: 0.25 });
        shown++;
      }
    };
    await new Promise((res) => gsap.to(st, { p: 1, duration: dur, ease: 'none', onUpdate: step, onComplete: () => { step(); res(); } }));
    gsap.to(heads, { opacity: 0, duration: 0.4 });
    showResult(r);
    if (!reduce) gsap.from('#decoded .w', { opacity: 0, y: 8, stagger: 0.05, duration: 0.35 });
    busy = false; $('#decodeBtn').disabled = $('#decodeAllBtn').disabled = false;
  });
  $('#decodeAllBtn').addEventListener('click', async () => {
    if (busy || !session) return;
    busy = true; $('#decodeBtn').disabled = $('#decodeAllBtn').disabled = true;
    for (let i = 0; i < META.trials.length; i++) {
      $('#dStatus').textContent = `Decoding sentence ${i + 1} of ${META.trials.length}…`;
      if (!decodedLog.has(i)) await runModel(i);
    }
    const all = [...decodedLog.values()];
    $('#dStatus').textContent = `Decoded all ${all.length} sentences · ${all.filter((r) => r.same).length} identical to the notebook`;
    renderLog(); buildDecoderControls();
    const r = decodedLog.get(trialIdx); if (r) { renderDecoderStatic(); showResult(r); $('#tokens').innerHTML = r.pred.map((p) => `<span class="tok${p === SIL ? ' sil' : ''}">${PH[p].trim()}</span>`).join(''); }
    busy = false; $('#decodeBtn').disabled = $('#decodeAllBtn').disabled = false;
  });
  function renderLog() {
    const rows = [...decodedLog.entries()].sort((a, b) => a[0] - b[0]);
    const tbl = $('#logTbl');
    let h = '<thead><tr><th>Session</th><th>Target sentence</th><th>Decoded</th><th>Phoneme error</th><th>Word error</th><th>Matches notebook</th></tr></thead><tbody>';
    if (!rows.length) h += '<tr class="empty-row"><td colspan="6">Nothing decoded yet.</td></tr>';
    rows.forEach(([i, r]) => { const m = META.trials[i];
      h += `<tr class="clickable" data-i="${i}"><td>${m.date}</td><td class="wrap-cell">${m.sentence}</td><td class="wrap-cell">${r.words.join(' ')}</td>` +
        `<td>${pct(r.per)}</td><td>${pct(r.wer)}</td><td>${r.same ? '✓' : '⚠'}</td></tr>`; });
    tbl.innerHTML = h + '</tbody>';
    if (rows.length) {
      const per = rows.reduce((s, [i, r]) => s + r.per * META.trials[i].phonemes.length, 0) / rows.reduce((s, [i]) => s + META.trials[i].phonemes.length, 0);
      $('#logSub').textContent = `${rows.length} of ${META.trials.length} sentences · pooled phoneme error ${pct(per)} · click a row to open it`;
    }
    tbl.querySelectorAll('tr.clickable').forEach((tr) => tr.addEventListener('click', () => {
      if (busy) return; trialIdx = +tr.dataset.i; sessIdx = META.trials[trialIdx].day;
      buildDecoderControls(); selectTrial().then(() => { const r = decodedLog.get(trialIdx); if (r) { showResult(r);
        $('#tokens').innerHTML = r.pred.map((p) => `<span class="tok${p === SIL ? ' sil' : ''}">${PH[p].trim()}</span>`).join(''); } });
    }));
  }

  /* =====================================================================
     DATA
     ===================================================================== */
  function renderData() {
    const freq = Object.entries(SITE.phoneme_freq || {});
    const total = freq.reduce((s, [, v]) => s + v, 0);
    $('#dataKpis').innerHTML =
      kpi('Training sentences', (DS.model_train || DS.train_trials).toLocaleString(), '', DS.dev != null
        ? `<b>${DS.dev.toLocaleString()}</b> dev · <b>${DS.test.toLocaleString()}</b> test (official validation split)`
        : `<b>${DS.val_trials.toLocaleString()}</b> held out for validation`) +
      kpi('Recording sessions', DS.sessions, '', `${DS.first} → ${DS.last}`) +
      kpi('Speech recorded', DS.hours, 'h', '512 features every 20 ms') +
      kpi('Most common symbol', freq.length ? (freq[0][0] === '|' ? 'word gap' : freq[0][0]) : '—', '',
        freq.length ? `<b>${pct(freq[0][1] / total)}</b> of tokens · rarest: <b>${freq[freq.length - 1][0]}</b> (${pct(freq[freq.length - 1][1] / total, 2)})` : '');
    // phoneme frequency bars
    const host = $('#phonChart'); host.innerHTML = '';
    if (!freq.length) return;
    const W = host.clientWidth, H = 260, m = { l: 44, r: 8, t: 10, b: 34 }, iw = W - m.l - m.r, ih = H - m.t - m.b;
    const svg = el('svg', { width: W, height: H }, host);
    const top = Math.max(...freq.map(([, v]) => v / total)), ystep = top > 0.12 ? 0.05 : 0.02;
    const yMax = niceMax(top * 1.02, ystep);
    const bw = iw / freq.length, y = (v) => m.t + ih - (v / yMax) * ih;
    for (let v = 0; v <= yMax + 1e-9; v += ystep) {
      el('line', { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: v === 0 ? css('--axis') : css('--grid') }, svg);
      text(svg, m.l - 6, y(v) + 4, pct(v, 0), { 'text-anchor': 'end' });
    }
    freq.forEach(([p, v], i) => {
      const s = v / total, x0 = m.l + i * bw + 1.5, w = Math.max(1, bw - 3);
      const isSil = p === '|';
      const bar = el('path', { d: vbar(x0, y(s), w, m.t + ih - y(s), 3), fill: isSil ? css('--ink2') : css('--s1') }, svg);
      text(svg, x0 + w / 2, H - 18, isSil ? '|' : p, { 'text-anchor': 'middle', 'font-size': 9.5, 'font-family': 'Plex Mono, monospace' });
      const hit = el('rect', { x: m.l + i * bw, y: m.t, width: bw, height: ih, fill: 'transparent' }, svg);
      hit.addEventListener('mousemove', (ev) => { bar.setAttribute('opacity', 0.75);
        showTip(`<div class="t-h">${isSil ? '| (word boundary)' : p}</div>` + tipRow('Share of tokens', pct(s, 2), isSil ? css('--ink2') : css('--s1')) + tipRow('Count', v.toLocaleString()), ev); });
      hit.addEventListener('mouseleave', () => { bar.setAttribute('opacity', 1); hideTip(); });
    });
    text(svg, m.l, H - 2, 'ARPAbet phoneme, most to least frequent', { 'font-size': 10.5 });
    buildGallery('#galleryData', 'data');
  }
  function buildGallery(sel, group) {
    const host = $(sel); if (host.dataset.built) return;
    const figs = (SITE.figures || []).filter((f) => f.group === group);
    host.innerHTML = figs.map((f) => `<figure class="card shot" tabindex="0" data-src="${BASE + f.file}" data-cap="${f.caption}">
      <img src="${BASE + f.file}" alt="${f.caption}" loading="lazy"><figcaption>${f.caption}<span>From the notebook · click to enlarge</span></figcaption></figure>`).join('') ||
      '<p class="fine">No figures were exported. Re-run section 11 of the notebook.</p>';
    host.dataset.built = 1;
    host.querySelectorAll('.shot').forEach((f) => { const open = () => openLightbox(f.dataset.src, f.dataset.cap);
      f.addEventListener('click', open); f.addEventListener('keydown', (e) => { if (e.key === 'Enter') open(); }); });
  }
  const lb = $('#lightbox');
  function openLightbox(src, cap) { lb.querySelector('img').src = src; lb.querySelector('figcaption').textContent = cap; lb.hidden = false; lb.querySelector('button').focus(); }
  lb.addEventListener('click', (e) => { if (e.target === lb || e.target.closest('button')) lb.hidden = true; });
  addEventListener('keydown', (e) => { if (e.key === 'Escape') lb.hidden = true; });

  /* =====================================================================
     MODELS
     ===================================================================== */
  let metric = 'PER';
  const METRICS = Object.fromEntries([['PER', 'Phoneme error (test)'], ['Dev PER', 'Phoneme error (dev)'], ['WER (bigram LM)', 'Word error · bigram LM'],
    ['WER (lexicon)', 'Word error · lexicon'], ['Test CTC loss', 'Test CTC loss'], ['Val CTC loss', 'Validation CTC loss']].filter(([k]) => RESULTS.some((r) => r[k] != null)));
  function renderModels() {
    const ms = $('#metricSeg'); ms.innerHTML = '';
    Object.entries(METRICS).forEach(([k, lab]) => { const b = document.createElement('button'); b.textContent = lab; b.setAttribute('aria-pressed', k === metric);
      b.onclick = () => { metric = k; renderModels(); }; ms.appendChild(b); });
    $('#cmpTitle').textContent = `${METRICS[metric]} by model`;
    // bars
    const rows = RESULTS.filter((r) => r[metric] != null).slice().sort((a, b) => a[metric] - b[metric]);
    const host = $('#cmpChart'); host.innerHTML = '';
    const bh = 20, gap = 12, m = { l: 230, r: 56, t: 4, b: 24 }, W = host.clientWidth;
    const H = m.t + rows.length * (bh + gap) - gap + m.b, iw = W - m.l - m.r;
    const svg = el('svg', { width: W, height: H }, host);
    const isRate = !/CTC/.test(metric), step = isRate ? 0.2 : niceMax(Math.max(...rows.map((r) => r[metric])) / 4, 0.5);
    const xMax = niceMax(Math.max(...rows.map((r) => r[metric])) * (isRate ? 1 : 1.02), step), x = (v) => m.l + (v / xMax) * iw;
    for (let v = 0; v <= xMax + 1e-9; v += step) {
      el('line', { x1: x(v), x2: x(v), y1: m.t, y2: H - m.b, stroke: v === 0 ? css('--axis') : css('--grid') }, svg);
      text(svg, x(v), H - 6, isRate ? pct(v, 0) : v.toFixed(1), { 'text-anchor': 'middle' });
    }
    rows.forEach((r, i) => {
      const y = m.t + i * (bh + gap), v = r[metric], c = modelColor(r.Model);
      text(svg, 0, y + bh / 2 + 4, r.Model, { fill: css('--ink'), 'font-size': 12, 'font-weight': r.Model === BEST.Model ? 700 : 500 });
      const p = el('path', { d: hbar(x(0), y, Math.max(1, x(v) - x(0)), bh), fill: c }, svg);
      text(svg, x(v) + 6, y + bh / 2 + 4, isRate ? pct(v) : v.toFixed(3), { fill: css('--ink'), 'font-weight': 600 });
      const hit = el('rect', { x: 0, y, width: W, height: bh, fill: 'transparent' }, svg);
      hit.addEventListener('mousemove', (ev) => { p.setAttribute('opacity', 0.8);
        showTip(`<div class="t-h">${r.Model}</div>` + Object.keys(METRICS).filter((k) => r[k] != null).map((k) =>
          tipRow(METRICS[k], /CTC/.test(k) ? r[k].toFixed(3) : pct(r[k], 2), k === metric ? c : null)).join('') +
          (r['Params (M)'] != null ? tipRow('Parameters', r['Params (M)'].toFixed(2) + ' M') : ''), ev); });
      hit.addEventListener('mouseleave', () => { p.setAttribute('opacity', 1); hideTip(); });
    });
    drawCurves();
    // table
    const cols = [...Object.keys(METRICS), 'Params (M)'];
    const bestOf = Object.fromEntries(Object.keys(METRICS).map((c) => [c, Math.min(...RESULTS.filter((r) => r[c] != null).map((r) => r[c]))]));
    $('#resTbl').innerHTML = `<thead><tr><th>Model</th>${Object.values(METRICS).map((l) => `<th>${l}</th>`).join('')}<th>Parameters</th></tr></thead><tbody>` +
      RESULTS.map((r) => `<tr><td><span class="swatch" style="background:${modelColor(r.Model)}"></span>${r.Model}${r.Model === BEST.Model ? ' · deployed' : ''}</td>` +
        cols.map((c) => { const v = r[c]; if (v == null) return '<td>–</td>';
          const s = c === 'Params (M)' ? v.toFixed(2) + ' M' : /CTC/.test(c) ? v.toFixed(3) : pct(v, 2);
          return `<td class="${bestOf[c] === v ? 'best' : ''}">${s}</td>`; }).join('') + '</tr>').join('') + '</tbody>';
    buildGallery('#galleryModels', 'models');
  }
  function drawCurves() {
    const H_ = SITE.histories || {}, names = Object.keys(H_);
    const host = $('#curveChart'); host.innerHTML = '';
    $('#curveLegend').innerHTML = names.map((n) => `<span><i style="background:${modelColor(n)}"></i>${n}</span>`).join('');
    if (!names.length) return;
    const W = host.clientWidth, H = 260, m = { l: 44, r: 12, t: 10, b: 30 }, iw = W - m.l - m.r, ih = H - m.t - m.b;
    const svg = el('svg', { width: W, height: H }, host);
    const steps = [...new Set(names.flatMap((n) => H_[n].step))].sort((a, b) => a - b);
    const xMax = steps[steps.length - 1] || 1, yMax = niceMax(Math.max(...names.flatMap((n) => H_[n].val_per)), 0.2);
    const x = (s) => m.l + (s / xMax) * iw, y = (v) => m.t + ih - (v / yMax) * ih;
    for (let v = 0; v <= yMax + 1e-9; v += 0.2) {
      el('line', { x1: m.l, x2: W - m.r, y1: y(v), y2: y(v), stroke: v === 0 ? css('--axis') : css('--grid') }, svg);
      text(svg, m.l - 6, y(v) + 4, pct(v, 0), { 'text-anchor': 'end' });
    }
    [0, 0.5, 1].forEach((f) => text(svg, x(xMax * f), H - 8, Math.round(xMax * f).toLocaleString(), { 'text-anchor': f === 0 ? 'start' : f === 1 ? 'end' : 'middle' }));
    text(svg, m.l + iw / 2, H - 8, 'training step', { 'text-anchor': 'middle', dy: 0, opacity: 0 });
    names.forEach((n) => {
      const h = H_[n], c = modelColor(n);
      el('path', { d: h.step.map((s, k) => `${k ? 'L' : 'M'}${x(s)},${y(h.val_per[k])}`).join(''), fill: 'none', stroke: c, 'stroke-width': 2, 'stroke-linejoin': 'round' }, svg);
      h.step.forEach((s, k) => el('circle', { cx: x(s), cy: y(h.val_per[k]), r: 3.5, fill: c, stroke: css('--surface'), 'stroke-width': 1.5 }, svg));
    });
    const cross = el('line', { y1: m.t, y2: m.t + ih, stroke: css('--axis'), opacity: 0 }, svg);
    const hit = el('rect', { x: m.l, y: m.t, width: iw, height: ih, fill: 'transparent' }, svg);
    hit.addEventListener('mousemove', (ev) => {
      const r = svg.getBoundingClientRect(), s = ((ev.clientX - r.left - m.l) / iw) * xMax;
      const near = steps.reduce((a, b) => (Math.abs(b - s) < Math.abs(a - s) ? b : a));
      cross.setAttribute('x1', x(near)); cross.setAttribute('x2', x(near)); cross.setAttribute('opacity', 1);
      showTip(`<div class="t-h">Step ${near.toLocaleString()}</div>` + names.map((n) => { const k = H_[n].step.indexOf(near);
        return k < 0 ? '' : tipRow(n, pct(H_[n].val_per[k]), modelColor(n)); }).join(''), ev);
    });
    hit.addEventListener('mouseleave', () => { cross.setAttribute('opacity', 0); hideTip(); });
  }

  /* =====================================================================
     DRIFT
     ===================================================================== */
  function renderDrift() {
    const P = SITE.per_by_session || {}, names = Object.keys(P);
    const dates = [...new Set(names.flatMap((n) => Object.keys(P[n])))].sort();
    // heatmap
    const host = $('#heatChart'); host.innerHTML = '';
    const m = { l: 230, r: 4, t: 26, b: 4 }, W = host.clientWidth, ch = 40;
    const cw = (W - m.l - m.r) / Math.max(1, dates.length), H = m.t + names.length * ch + m.b;
    const svg = el('svg', { width: W, height: H }, host);
    const vals = names.flatMap((n) => dates.map((d) => P[n][d]).filter((v) => v != null));
    const lo = Math.min(...vals), hi = Math.max(...vals);
    const showEvery = Math.ceil(dates.length / Math.max(1, Math.floor((W - m.l) / 70)));
    dates.forEach((d, j) => { if (j % showEvery === 0) text(svg, m.l + j * cw + cw / 2, 14, d.slice(2), { 'text-anchor': 'middle' }); });
    names.forEach((n, i) => {
      const y = m.t + i * ch;
      text(svg, 0, y + ch / 2 + 4, n, { fill: css('--ink'), 'font-size': 12, 'font-weight': 500 });
      dates.forEach((d, j) => {
        const v = P[n][d]; if (v == null) return;
        const t = hi > lo ? (v - lo) / (hi - lo) : 0.5, fill = mix(css('--heat-lo'), css('--heat-hi'), t ** 0.9);
        const x0 = m.l + j * cw;
        el('rect', { x: x0 + 1, y: y + 1, width: Math.max(1, cw - 2), height: ch - 2, rx: 4, fill }, svg);
        if (cw > 44) text(svg, x0 + cw / 2, y + ch / 2 + 4, pct(v, 0), { 'text-anchor': 'middle', 'font-weight': 600, fill: lum(fill) > 0.32 ? '#171a2b' : '#ffffff' });
        const hit = el('rect', { x: x0, y, width: cw, height: ch, fill: 'transparent' }, svg);
        hit.addEventListener('mousemove', (ev) => showTip(`<div class="t-h">${n} · ${d}</div>` + tipRow('Phoneme error rate', pct(v, 2), fill), ev));
        hit.addEventListener('mouseleave', hideTip);
      });
    });
    // insight: first vs last third for the deployed model
    const s = P[SITE.selected_model] || P[names[0]] || {}, ds = Object.keys(s).sort();
    if (ds.length >= 3) {
      const k = Math.max(1, Math.floor(ds.length / 3));
      const avg = (a) => a.reduce((x, d) => x + s[d], 0) / a.length;
      const early = avg(ds.slice(0, k)), late = avg(ds.slice(-k));
      $('#driftInsight').innerHTML = `<b>${SITE.selected_model}:</b> average phoneme error is <b>${pct(early)}</b> on the earliest sessions and <b>${pct(late)}</b> on the latest. ` +
        (late > early ? 'Later sessions are harder, consistent with signal drift and growing sentence variety.' : 'Performance holds up across the recording period, which suggests the day layers absorb most of the drift.');
    }
    // line chart
    $('#driftLegend').innerHTML = names.map((n) => `<span><i style="background:${modelColor(n)}"></i>${n}</span>`).join('');
    const h2 = $('#driftChart'); h2.innerHTML = '';
    const W2 = h2.clientWidth, H2 = 260, mm = { l: 44, r: 12, t: 10, b: 30 }, iw = W2 - mm.l - mm.r, ih = H2 - mm.t - mm.b;
    const s2 = el('svg', { width: W2, height: H2 }, h2);
    const t0 = new Date(dates[0]).getTime(), t1 = new Date(dates[dates.length - 1]).getTime() || t0 + 1;
    const xd = (d) => mm.l + ((new Date(d).getTime() - t0) / Math.max(1, t1 - t0)) * iw;
    const yMax = niceMax(hi * 1.05, 0.2), y = (v) => mm.t + ih - (v / yMax) * ih;
    for (let v = 0; v <= yMax + 1e-9; v += 0.2) {
      el('line', { x1: mm.l, x2: W2 - mm.r, y1: y(v), y2: y(v), stroke: v === 0 ? css('--axis') : css('--grid') }, s2);
      text(s2, mm.l - 6, y(v) + 4, pct(v, 0), { 'text-anchor': 'end' });
    }
    [dates[0], dates[dates.length - 1]].forEach((d, i) => text(s2, xd(d), H2 - 8, d, { 'text-anchor': i ? 'end' : 'start' }));
    names.forEach((n) => {
      const c = modelColor(n), pts = dates.filter((d) => P[n][d] != null);
      el('path', { d: pts.map((d, k) => `${k ? 'L' : 'M'}${xd(d)},${y(P[n][d])}`).join(''), fill: 'none', stroke: c, 'stroke-width': 2, 'stroke-linejoin': 'round' }, s2);
      pts.forEach((d) => { const dot = el('circle', { cx: xd(d), cy: y(P[n][d]), r: 4, fill: c, stroke: css('--surface'), 'stroke-width': 1.5 }, s2);
        dot.addEventListener('mousemove', (ev) => showTip(`<div class="t-h">${d}</div>` + tipRow(n, pct(P[n][d], 2), c), ev));
        dot.addEventListener('mouseleave', hideTip); });
    });
  }

  /* =====================================================================
     START
     ===================================================================== */
  showTab(location.hash.slice(1) || 'overview');
  sessIdx = META.trials[0].day; trialIdx = 0;
  buildDecoderControls(); selectTrial(); renderLog();
  try {
    session = await ort.InferenceSession.create(BASE + 'model.onnx', { executionProviders: ['wasm'] });
    $('#decodeBtn').disabled = $('#decodeAllBtn').disabled = false;
    $('#dStatus').textContent = 'Model loaded. Select Decode to run it on this recording.';
  } catch (err) {
    $('#dStatus').textContent = 'Could not start ONNX Runtime: ' + err.message;
  }
})();
