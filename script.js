/* =========================================================================
   COMPARACIÓN DE VARIANZAS · CONSULTORA ELECTORAL (JOAQUÍN · 2026-12-24)
   Censo N = 100 000 (50 000 A · 50 000 B) · Puntuaciones 0 a 10 · Distribución F
   ========================================================================= */

const GROUP_SIZE = 50000;

const state = {
  popA: new Float32Array(GROUP_SIZE),
  popB: new Float32Array(GROUP_SIZE),
  meanAReal: 0,
  meanBReal: 0,
  varAReal: 0,
  varBReal: 0,
  sdAReal: 0,
  sdBReal: 0,
  rhoReal: 1,       // sigma_A^2 / sigma_B^2
  diffVarReal: 0,   // sigma_A^2 - sigma_B^2
  rhoUnlocked: false,
  scenario: 'polarized',

  confLevel: 0.95,
  tailType: 'two',  // 'two' | 'right' | 'left'
  n1: 11,
  n2: 11,
  logScale: false,

  currentSample: null,
  experiments: [],
  selectedExpId: null,

  // Vista 2 (Distribución F)
  fAlpha: 0.05,
  fTail: 'two',
  fD1: 10,
  fD2: 10,
  showSampleOnF: true,

  seedCounter: 1,
  batchTimer: null
};

/* =========================================================
   UTILIDADES MATEMÁTICAS: GAMMA, BETA INCOMPLETA Y DISTRIBUCIÓN F
   ========================================================= */

function mulberry32(a) {
  return function () {
    let t = (a += 0x6D2B79F5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randNormal(rng) {
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function logGamma(z) {
  const g = 7;
  const p = [
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7
  ];
  if (z < 0.5) {
    return Math.log(Math.PI / Math.sin(Math.PI * z)) - logGamma(1 - z);
  }
  z -= 1;
  let x = p[0];
  for (let i = 1; i < g + 2; i++) x += p[i] / (z + i);
  const t = z + g + 0.5;
  return 0.5 * Math.log(2 * Math.PI) + (z + 0.5) * Math.log(t) - t + Math.log(x);
}

function betacf(a, b, x) {
  const MAXIT = 200;
  const EPS = 3e-12;
  const FPMIN = 1e-30;
  const qab = a + b;
  const qap = a + 1;
  const qam = a - 1;
  let c = 1;
  let d = 1 - (qab * x) / qap;
  if (Math.abs(d) < FPMIN) d = FPMIN;
  d = 1 / d;
  let h = d;
  for (let m = 1; m <= MAXIT; m++) {
    const m2 = 2 * m;
    let aa = (m * (b - m) * x) / ((qam + m2) * (a + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    h *= d * c;
    aa = (-(a + m) * (qab + m) * x) / ((a + m2) * (qap + m2));
    d = 1 + aa * d;
    if (Math.abs(d) < FPMIN) d = FPMIN;
    c = 1 + aa / c;
    if (Math.abs(c) < FPMIN) c = FPMIN;
    d = 1 / d;
    const del = d * c;
    h *= del;
    if (Math.abs(del - 1) < EPS) break;
  }
  return h;
}

function regIncBeta(x, a, b) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const bt = Math.exp(
    logGamma(a + b) - logGamma(a) - logGamma(b) + a * Math.log(x) + b * Math.log(1 - x)
  );
  if (x < (a + 1) / (a + b + 2)) {
    return (bt * betacf(a, b, x)) / a;
  }
  return 1 - (bt * betacf(b, a, 1 - x)) / b;
}

function fPDF(x, d1, d2) {
  if (x <= 0) return 0;
  const a = d1 / 2;
  const b = d2 / 2;
  const logB = logGamma(a) + logGamma(b) - logGamma(a + b);
  const logVal =
    a * Math.log(d1) +
    b * Math.log(d2) +
    (a - 1) * Math.log(x) -
    (a + b) * Math.log(d1 * x + d2) -
    logB;
  return Math.exp(logVal);
}

function fCDF(x, d1, d2) {
  if (x <= 0) return 0;
  const z = (d1 * x) / (d1 * x + d2);
  return regIncBeta(z, d1 / 2, d2 / 2);
}

function fInv(p, d1, d2) {
  if (p <= 0) return 0;
  if (p >= 1) return Infinity;
  let lo = 0;
  let hi = 1;
  while (fCDF(hi, d1, d2) < p && hi < 1e7) hi *= 2;
  for (let i = 0; i < 80; i++) {
    const mid = 0.5 * (lo + hi);
    if (fCDF(mid, d1, d2) < p) lo = mid;
    else hi = mid;
  }
  return 0.5 * (lo + hi);
}

function fmt(num, dec = 2) {
  if (!Number.isFinite(num)) return num > 0 ? '+∞' : '0';
  return Number(num).toFixed(dec).replace('.', ',');
}

function fmtPval(p) {
  if (p < 0.0001) return '< 0,0001';
  return fmt(p, 4);
}

function fmtInt(num) {
  return Math.round(num).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ' ');
}

function renderTexInto(el, tex, displayMode = false) {
  if (!el) return;
  if (window.katex) {
    window.katex.render(tex, el, { throwOnError: false, displayMode });
  } else {
    el.textContent = tex;
  }
}

function renderAllMath() {
  if (window.renderMathInElement) {
    window.renderMathInElement(document.body, {
      delimiters: [
        { left: '\\(', right: '\\)', display: false },
        { left: '\\[', right: '\\]', display: true }
      ],
      throwOnError: false
    });
  }
}

/* =========================================================
   GENERACIÓN DEL CENSO (50 000 A + 50 000 B EN ESCALA 0–10)
   ========================================================= */

function generatePopulation(isInitial = false) {
  let rng, muA, sdA, muB, sdB;
  if (isInitial) {
    rng = mulberry32(20261224);
    muA = 6.5; sdA = 1.75; // sigma_A^2 ~ 3.0
    muB = 7.2; sdB = 1.12; // sigma_B^2 ~ 1.25 -> rho ~ 2.4
  } else {
    state.seedCounter++;
    rng = mulberry32(Date.now() + state.seedCounter * 9973);
    if (state.scenario === 'equal') {
      muA = 6.4 + rng() * 0.6;
      muB = 6.8 + rng() * 0.6;
      const sdCommon = 1.25 + rng() * 0.35;
      sdA = sdCommon;
      sdB = sdCommon;
    } else if (state.scenario === 'polarized') {
      muA = 6.2 + rng() * 0.6;
      muB = 7.0 + rng() * 0.5;
      sdA = 1.65 + rng() * 0.30;
      sdB = 1.00 + rng() * 0.25;
    } else {
      muA = 5.5 + rng() * 1.8;
      muB = 5.5 + rng() * 1.8;
      sdA = 0.90 + rng() * 1.15;
      sdB = 0.90 + rng() * 1.15;
    }
  }

  let sumA = 0, sumB = 0;
  for (let i = 0; i < GROUP_SIZE; i++) {
    const a = Math.max(0, Math.min(10, muA + sdA * randNormal(rng)));
    const b = Math.max(0, Math.min(10, muB + sdB * randNormal(rng)));
    state.popA[i] = a;
    state.popB[i] = b;
    sumA += a;
    sumB += b;
  }

  const mA = sumA / GROUP_SIZE;
  const mB = sumB / GROUP_SIZE;
  let ssA = 0, ssB = 0;
  for (let i = 0; i < GROUP_SIZE; i++) {
    const da = state.popA[i] - mA;
    const db = state.popB[i] - mB;
    ssA += da * da;
    ssB += db * db;
  }

  state.meanAReal = mA;
  state.meanBReal = mB;
  state.varAReal = ssA / GROUP_SIZE;
  state.varBReal = ssB / GROUP_SIZE;
  state.sdAReal = Math.sqrt(state.varAReal);
  state.sdBReal = Math.sqrt(state.varBReal);
  state.rhoReal = state.varAReal / state.varBReal;
  state.diffVarReal = state.varAReal - state.varBReal;

  state.rhoUnlocked = false;
  state.currentSample = null;
  state.experiments = [];
  state.selectedExpId = null;
}

/* =========================================================
   MUESTREO Y CÁLCULO DE ESTADÍSTICO F E INTERVALO DE CONFIANZA
   ========================================================= */

function sampleScores(popArr, n, prefix) {
  const chosen = new Set();
  while (chosen.size < n) chosen.add(Math.floor(Math.random() * GROUP_SIZE));
  return Array.from(chosen).map((idx) => ({
    id: `${prefix}-${String(idx + 1).padStart(5, '0')}`,
    score: Math.round(popArr[idx] * 100) / 100
  }));
}

function sampleMeanAndVar(items) {
  const n = items.length;
  let sum = 0;
  for (let i = 0; i < n; i++) sum += items[i].score;
  const mean = sum / n;
  let ss = 0;
  for (let i = 0; i < n; i++) {
    const d = items[i].score - mean;
    ss += d * d;
  }
  const variance = ss / (n - 1);
  return { n, mean, variance, sd: Math.sqrt(variance) };
}

function computeVarianceStats(votersA, votersB, confLevel, tailType = 'two') {
  const a = sampleMeanAndVar(votersA);
  const b = sampleMeanAndVar(votersB);
  const d1 = a.n - 1;
  const d2 = b.n - 1;
  const alpha = 1 - confLevel;
  const fObs = a.variance / b.variance;
  const varDiff = a.variance - b.variance;

  let fCritLow = 0;
  let fCritHigh = Infinity;
  let ciLow = 0;
  let ciHigh = Infinity;
  let pValue = 1;
  let rejectH0 = false;

  if (tailType === 'two') {
    fCritLow = fInv(alpha / 2, d1, d2);
    fCritHigh = fInv(1 - alpha / 2, d1, d2);
    const fUpperDen = fInv(1 - alpha / 2, d1, d2);
    const fUpperNum = fInv(1 - alpha / 2, d2, d1);
    ciLow = fObs / fUpperDen;
    ciHigh = fObs * fUpperNum;
    const cdf = fCDF(fObs, d1, d2);
    pValue = Math.min(1, 2 * Math.min(cdf, 1 - cdf));
    rejectH0 = fObs < fCritLow || fObs > fCritHigh;
  } else if (tailType === 'right') {
    fCritHigh = fInv(1 - alpha, d1, d2);
    ciLow = fObs / fCritHigh;
    ciHigh = Infinity;
    pValue = 1 - fCDF(fObs, d1, d2);
    rejectH0 = fObs > fCritHigh;
  } else {
    fCritLow = fInv(alpha, d1, d2);
    const fUpperNum = fInv(1 - alpha, d2, d1);
    ciLow = 0;
    ciHigh = fObs * fUpperNum;
    pValue = fCDF(fObs, d1, d2);
    rejectH0 = fObs < fCritLow;
  }

  return {
    n1: a.n, n2: b.n, d1, d2,
    mean1: a.mean, mean2: b.mean,
    var1: a.variance, var2: b.variance,
    sd1: a.sd, sd2: b.sd,
    fObs, varDiff,
    confLevel, alpha, tailType,
    fCritLow, fCritHigh,
    ciLow, ciHigh,
    pValue, rejectH0
  };
}

function drawTwoSamples() {
  const votersA = sampleScores(state.popA, state.n1, 'A');
  const votersB = sampleScores(state.popB, state.n2, 'B');
  const calc = computeVarianceStats(votersA, votersB, state.confLevel, state.tailType);
  return {
    expNumber: null,
    verified: false,
    hit: null,
    votersA,
    votersB,
    ...calc
  };
}

function verifySampleObj(sample) {
  state.rhoUnlocked = true;
  sample.verified = true;
  sample.hit = state.rhoReal >= sample.ciLow && state.rhoReal <= sample.ciHigh ? 1 : 0;
  sample.expNumber = state.experiments.length + 1;
  state.experiments.push(sample);
  state.selectedExpId = sample.expNumber;
}

function recalculateAll() {
  if (state.currentSample && !state.currentSample.verified) {
    Object.assign(
      state.currentSample,
      computeVarianceStats(state.currentSample.votersA, state.currentSample.votersB, state.confLevel, state.tailType)
    );
  }
  state.experiments.forEach((exp) => {
    Object.assign(exp, computeVarianceStats(exp.votersA, exp.votersB, state.confLevel, state.tailType));
    exp.hit = state.rhoReal >= exp.ciLow && state.rhoReal <= exp.ciHigh ? 1 : 0;
  });
  if (state.selectedExpId !== null) {
    const found = state.experiments.find((e) => e.expNumber === state.selectedExpId);
    if (found) state.currentSample = found;
  }
}

/* =========================================================
   ACTUALIZACIÓN DE TODAS LAS VISTAS
   ========================================================= */

function updateAllViews() {
  updateScoreboard();
  updateControlsState();
  renderCurrentIntervalSVG();
  updateSampleStatsStrip();
  renderSampleSpreadSVG();
  renderDualVotersGrid();
  renderHistorySVG();
  renderFDistSVGs();
  renderThreeCasesSVG();
  renderClassCalcView();
  renderPopulationSVG();
}

function updateScoreboard() {
  const total = state.experiments.length;
  const hits = state.experiments.reduce((acc, e) => acc + e.hit, 0);
  const misses = total - hits;
  const rejects = state.experiments.reduce((acc, e) => acc + (e.rejectH0 ? 1 : 0), 0);

  const confPct = Math.round(state.confLevel * 100);
  document.getElementById('kpi-target-label').textContent = `Confianza: ${confPct} %`;
  document.getElementById('kpi-target-tick').style.left = `${confPct}%`;
  document.getElementById('kpi-ratio').textContent = `${hits} / ${total}`;
  document.getElementById('kpi-misses').textContent = `Fuera (0): ${misses}`;
  document.getElementById('history-reject-summary').textContent =
    `Rechazos de H₀: ${rejects} / ${total}${total ? ` (${fmt((rejects / total) * 100, 1)} %)` : ''}`;

  const hitsDetailEl = document.getElementById('kpi-hits-detail');
  const pctEl = document.getElementById('kpi-pct');
  const barFill = document.getElementById('kpi-bar-fill');

  if (total === 0) {
    hitsDetailEl.textContent = 'Sin muestras';
    pctEl.textContent = '— %';
    barFill.style.width = '0%';
  } else {
    const pct = (hits / total) * 100;
    hitsDetailEl.textContent = `${hits} en 1 · ${misses} en 0`;
    pctEl.textContent = `${fmt(pct, 1)} %`;
    barFill.style.width = `${Math.min(100, pct)}%`;
  }

  const card = document.getElementById('rho-status-card');
  const rhoEl = document.getElementById('kpi-rho');
  const rhoSub = document.getElementById('kpi-rho-sub');
  const popBadge = document.getElementById('pop-rho-badge');

  if (!state.rhoUnlocked) {
    card.classList.remove('unlocked');
    rhoEl.textContent = '🔒 Oculto';
    rhoSub.textContent = state.currentSample ? 'Pulsa «2. Verificar»' : 'Extrae una muestra primero';
    popBadge.textContent = 'ρ real: 🔒 Oculto';
  } else {
    card.classList.add('unlocked');
    rhoEl.textContent = fmt(state.rhoReal, 2);
    rhoSub.textContent = `σA²=${fmt(state.varAReal, 2)} · σB²=${fmt(state.varBReal, 2)} (Δ=${fmt(state.diffVarReal, 2)})`;
    popBadge.textContent = `ρ real = ${fmt(state.rhoReal, 2)} (σA²=${fmt(state.varAReal, 2)}, σB²=${fmt(state.varBReal, 2)})`;
  }
}

function updateControlsState() {
  const drawBtn = document.getElementById('btn-draw');
  const verifyBtn = document.getElementById('btn-verify');
  const scaleBtn = document.getElementById('btn-scale-mode');

  drawBtn.textContent = `🗳️ 1. Muestrear (${state.n1} y ${state.n2})`;
  const canVerify = Boolean(state.currentSample && !state.currentSample.verified);
  verifyBtn.disabled = !canVerify;
  verifyBtn.classList.toggle('pulse', canVerify);
  scaleBtn.textContent = state.logScale ? '📏 Escala log' : '📏 Escala lineal';
}

/* =========================================================
   SVG HELPER
   ========================================================= */

function svgEl(tag, attrs = {}, text = null) {
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  if (text !== null) el.textContent = text;
  return el;
}

/* =========================================================
   SVG 1: INTERVALO DE CONFIANZA ACTUAL PARA σA² / σB²
   ========================================================= */

function renderCurrentIntervalSVG() {
  const svg = document.getElementById('svg-current-ci');
  svg.innerHTML = '';

  const W = 860, H = 220;
  const padL = 56, padR = 44, axisY = 165, barY = 98;
  const s = state.currentSample;

  let minV = 0;
  let maxV = 6;
  if (s) {
    const hiRef = Number.isFinite(s.ciHigh) ? s.ciHigh : Math.max(s.fObs * 1.9, 4.5);
    const rhoRef = state.rhoUnlocked ? state.rhoReal : 1;
    maxV = Math.max(4, Math.ceil(Math.max(hiRef, s.fObs, rhoRef, 1.5) * 1.15));
    maxV = Math.min(maxV, 25);
  }
  if (state.logScale) {
    minV = 0.1;
    maxV = Math.max(maxV, 8);
  }

  const toX = (val) => {
    if (state.logScale) {
      const clamped = Math.max(minV, Math.min(maxV, val));
      const t = (Math.log(clamped) - Math.log(minV)) / (Math.log(maxV) - Math.log(minV));
      return padL + t * (W - padL - padR);
    }
    const clamped = Math.max(minV, Math.min(maxV, val));
    return padL + ((clamped - minV) / (maxV - minV)) * (W - padL - padR);
  };

  // Eje horizontal
  svg.appendChild(svgEl('line', { x1: padL, y1: axisY, x2: W - padR, y2: axisY, stroke: '#94A3B8', 'stroke-width': 1.5 }));

  const ticks = state.logScale
    ? [0.1, 0.25, 0.5, 1, 2, 4, 8, 16].filter((v) => v <= maxV * 1.01)
    : (() => {
        const step = maxV <= 6 ? 0.5 : maxV <= 12 ? 1 : 2;
        const arr = [];
        for (let v = 0; v <= maxV + 1e-6; v += step) arr.push(Math.round(v * 10) / 10);
        return arr;
      })();

  ticks.forEach((v) => {
    const x = toX(v);
    svg.appendChild(svgEl('line', { x1: x, y1: axisY - 4, x2: x, y2: axisY + 5, stroke: '#94A3B8', 'stroke-width': 1.2 }));
    svg.appendChild(svgEl('text', {
      x, y: axisY + 21, 'text-anchor': 'middle', fill: '#64748B', 'font-size': 11.5, 'font-weight': v === 1 ? 800 : 600
    }, fmt(v, v < 1 ? 2 : v % 1 === 0 ? 0 : 1)));
  });

  svg.appendChild(svgEl('text', {
    x: W / 2, y: H - 8, 'text-anchor': 'middle', fill: '#475569', 'font-size': 12, 'font-weight': 700
  }, 'Cociente de varianzas  σA² / σB²   (valor 1 = igual variabilidad)'));

  // Línea vertical de referencia en 1 (igualdad de varianzas)
  const x1 = toX(1);
  svg.appendChild(svgEl('line', {
    x1: x1, y1: 24, x2: x1, y2: axisY, stroke: '#64748B', 'stroke-width': 1.6, 'stroke-dasharray': '5 4'
  }));
  svg.appendChild(svgEl('rect', { x: x1 - 48, y: 8, width: 96, height: 20, rx: 10, fill: '#F1F5F9', stroke: '#CBD5E1' }));
  svg.appendChild(svgEl('text', {
    x: x1, y: 21.5, 'text-anchor': 'middle', fill: '#334155', 'font-size': 11, 'font-weight': 800
  }, '1 (σA² = σB²)'));

  // Línea real de ρ si está desbloqueada
  if (state.rhoUnlocked) {
    const xRho = toX(state.rhoReal);
    svg.appendChild(svgEl('line', {
      x1: xRho, y1: 32, x2: xRho, y2: axisY, stroke: '#0D9488', 'stroke-width': 2.5
    }));
    svg.appendChild(svgEl('rect', { x: xRho - 48, y: 31, width: 96, height: 20, rx: 10, fill: '#E6F7F5', stroke: '#0D9488' }));
    svg.appendChild(svgEl('text', {
      x: xRho, y: 44.5, 'text-anchor': 'middle', fill: '#0F766E', 'font-size': 11, 'font-weight': 800
    }, `ρ real = ${fmt(state.rhoReal, 2)}`));
  }

  if (!s) {
    svg.appendChild(svgEl('text', {
      x: W / 2, y: barY + 4, 'text-anchor': 'middle', fill: '#94A3B8', 'font-size': 14.5, 'font-weight': 700
    }, 'Pulsa «1. Muestrear» para calcular F_obs y el intervalo de confianza'));
    return;
  }

  const color = !s.verified ? '#1E40AF' : s.hit === 1 ? '#059669' : '#DC2626';
  const fillBg = !s.verified ? 'rgba(30,64,175,0.12)' : s.hit === 1 ? 'rgba(5,150,105,0.14)' : 'rgba(220,38,38,0.14)';

  const xL = toX(s.ciLow);
  const xU = Number.isFinite(s.ciHigh) ? toX(Math.min(s.ciHigh, maxV)) : W - padR;
  const xObs = toX(s.fObs);

  // Banda del IC
  svg.appendChild(svgEl('rect', {
    x: xL, y: barY - 14, width: Math.max(4, xU - xL), height: 28, rx: 8, fill: fillBg
  }));
  svg.appendChild(svgEl('line', {
    x1: xL, y1: barY, x2: xU, y2: barY, stroke: color, 'stroke-width': 4.5, 'stroke-linecap': 'round'
  }));

  // Extremos
  if (s.ciLow > 0) {
    svg.appendChild(svgEl('line', { x1: xL, y1: barY - 11, x2: xL, y2: barY + 11, stroke: color, 'stroke-width': 3 }));
    svg.appendChild(svgEl('text', {
      x: xL, y: barY + 28, 'text-anchor': 'middle', fill: color, 'font-size': 11.5, 'font-weight': 800
    }, fmt(s.ciLow, 2)));
  } else {
    svg.appendChild(svgEl('text', {
      x: xL + 4, y: barY + 28, 'text-anchor': 'start', fill: color, 'font-size': 11.5, 'font-weight': 800
    }, '0'));
  }

  if (Number.isFinite(s.ciHigh) && s.ciHigh <= maxV) {
    svg.appendChild(svgEl('line', { x1: xU, y1: barY - 11, x2: xU, y2: barY + 11, stroke: color, 'stroke-width': 3 }));
    svg.appendChild(svgEl('text', {
      x: xU, y: barY + 28, 'text-anchor': 'middle', fill: color, 'font-size': 11.5, 'font-weight': 800
    }, fmt(s.ciHigh, 2)));
  } else {
    svg.appendChild(svgEl('polygon', {
      points: `${xU},${barY} ${xU - 10},${barY - 6} ${xU - 10},${barY + 6}`, fill: color
    }));
    svg.appendChild(svgEl('text', {
      x: xU - 4, y: barY + 28, 'text-anchor': 'end', fill: color, 'font-size': 11.5, 'font-weight': 800
    }, Number.isFinite(s.ciHigh) ? `${fmt(s.ciHigh, 2)} →` : '+∞'));
  }

  // Punto F_obs
  svg.appendChild(svgEl('circle', { cx: xObs, cy: barY, r: 7, fill: '#6D28D9', stroke: '#FFFFFF', 'stroke-width': 2.2 }));
  svg.appendChild(svgEl('text', {
    x: xObs, y: barY - 21, 'text-anchor': 'middle', fill: '#6D28D9', 'font-size': 12, 'font-weight': 800
  }, `F_obs = ${fmt(s.fObs, 2)}`));
}

/* =========================================================
   ESTADÍSTICOS, CONCLUSIONES Y FÓRMULAS KATEX
   ========================================================= */

function updateSampleStatsStrip() {
  const s = state.currentSample;
  const titleEl = document.getElementById('current-sample-title');
  const statusEl = document.getElementById('current-sample-status');
  const testBadge = document.getElementById('test-badge');
  const verdictBadge = document.getElementById('verdict-badge');
  const cBox = document.getElementById('conclusion-box');
  const cText = document.getElementById('conclusion-text');

  // Actualizar fórmula teórica según cola
  const fLabel = document.getElementById('formula-interval-label');
  const fMath = document.getElementById('formula-interval-math');
  if (state.tailType === 'two') {
    fLabel.textContent = '3. Intervalo de confianza (Bilateral)';
    renderTexInto(fMath, '\\left[\\frac{s_A^2/s_B^2}{F_{1-\\alpha/2;\\,\\nu_1,\\nu_2}},\\;\\frac{s_A^2}{s_B^2}\\cdot F_{1-\\alpha/2;\\,\\nu_2,\\nu_1}\\right]', true);
  } else if (state.tailType === 'right') {
    fLabel.textContent = '3. Límite inferior unilateral (Cola derecha)';
    renderTexInto(fMath, '\\left[\\frac{s_A^2/s_B^2}{F_{1-\\alpha;\\,\\nu_1,\\nu_2}},\\;+\\infty\\right)', true);
  } else {
    fLabel.textContent = '3. Límite superior unilateral (Cola izquierda)';
    renderTexInto(fMath, '\\left(0,\\;\\frac{s_A^2}{s_B^2}\\cdot F_{1-\\alpha;\\,\\nu_2,\\nu_1}\\right]', true);
  }

  if (!s) {
    titleEl.textContent = 'Ficha de la Muestra Comparativa de Varianzas';
    statusEl.textContent = 'Extrae dos muestras aleatorias independientes para estimar el cociente de varianzas y contrastar H₀.';
    testBadge.classList.add('hidden');
    verdictBadge.classList.add('hidden');
    cBox.className = 'conclusion-box';
    cText.innerHTML = 'Aún no se ha extraído ninguna muestra. Pulsa <strong>«1. Muestrear»</strong> para seleccionar votantes de A y B y medir la diferencia entre sus varianzas.';
    ['st-v1', 'st-v2', 'st-fobs', 'st-vdiff', 'st-pval', 'st-ci'].forEach((id) => {
      document.getElementById(id).textContent = '—';
    });
    document.getElementById('formula-substituted-text').textContent = 'Extrae una muestra para ver la sustitución numérica exacta.';
    return;
  }

  titleEl.textContent = s.expNumber
    ? `Muestra #${s.expNumber} (nA = ${s.n1}, nB = ${s.n2})`
    : `Muestra en curso (nA = ${s.n1}, nB = ${s.n2}) — Pendiente de verificar`;
  statusEl.textContent = `Medias muestrales: x̄A = ${fmt(s.mean1, 2)}, x̄B = ${fmt(s.mean2, 2)} · Nivel α = ${fmt(s.alpha * 100, 0)} %.`;

  document.getElementById('st-v1').textContent = `${fmt(s.var1, 2)} (s=${fmt(s.sd1, 2)})`;
  document.getElementById('st-v2').textContent = `${fmt(s.var2, 2)} (s=${fmt(s.sd2, 2)})`;
  document.getElementById('st-fobs').textContent = fmt(s.fObs, 3);
  document.getElementById('st-vdiff').textContent = `${s.varDiff >= 0 ? '+' : ''}${fmt(s.varDiff, 2)}`;
  document.getElementById('st-pval').textContent = `p=${fmtPval(s.pValue)} (${s.d1},${s.d2})`;
  const ciStr = s.tailType === 'two'
    ? `[${fmt(s.ciLow, 2)}, ${fmt(s.ciHigh, 2)}]`
    : s.tailType === 'right'
      ? `[${fmt(s.ciLow, 2)}, +∞)`
      : `(0, ${fmt(s.ciHigh, 2)}]`;
  document.getElementById('st-ci').textContent = ciStr;

  testBadge.classList.remove('hidden');
  if (s.rejectH0) {
    testBadge.className = 'tie-pill tie-rej';
    testBadge.textContent = `Rechaza H₀ (p = ${fmtPval(s.pValue)})`;
  } else {
    testBadge.className = 'tie-pill tie-yes';
    testBadge.textContent = `No rechaza H₀ (p = ${fmtPval(s.pValue)})`;
  }

  verdictBadge.classList.remove('hidden');
  if (!s.verified) {
    verdictBadge.className = 'verdict-badge verdict-pending';
    verdictBadge.textContent = '🔒 Pendiente de verificar';
    cBox.className = 'conclusion-box';
  } else if (s.hit === 1) {
    verdictBadge.className = 'verdict-badge verdict-hit';
    verdictBadge.textContent = '✓ 1 · Acierto (ρ dentro)';
    cBox.className = 'conclusion-box is-hit';
  } else {
    verdictBadge.className = 'verdict-badge verdict-miss';
    verdictBadge.textContent = '✕ 0 · Fuera (ρ fuera)';
    cBox.className = 'conclusion-box is-miss';
  }

  const decisionMsg = s.rejectH0
    ? `Con α = ${fmt(s.alpha * 100, 0)} % <strong>rechazamos H₀</strong> (p = ${fmtPval(s.pValue)}): hay evidencia de distinta variabilidad entre A y B (el 1 queda fuera del IC ${ciStr}).`
    : `Con α = ${fmt(s.alpha * 100, 0)} % <strong>no rechazamos H₀</strong> (p = ${fmtPval(s.pValue)}): el IC ${ciStr} contiene al 1, por lo que la diferencia muestral (${fmt(s.var1, 2)} vs ${fmt(s.var2, 2)}) es compatible con varianzas iguales.`;

  const verifyMsg = s.verified
    ? ` Al revelar el censo, el cociente real es <strong>ρ = ${fmt(state.rhoReal, 2)}</strong> (${s.hit === 1 ? 'dentro del IC ✓' : 'fuera del IC ✕'}).`
    : ' Pulsa <strong>«2. Verificar ρ real»</strong> para comparar contra el censo completo.';

  cText.innerHTML = decisionMsg + verifyMsg;

  // Sustitución KaTeX
  const subEl = document.getElementById('formula-substituted-text');
  let tex = `F_{\\text{obs}} = \\frac{${fmt(s.var1, 3)}}{${fmt(s.var2, 3)}} = ${fmt(s.fObs, 3)}\\;\\;(\\nu_1=${s.d1},\\,\\nu_2=${s.d2})\\quad\\Rightarrow\\quad `;
  if (s.tailType === 'two') {
    tex += `IC_{${Math.round(s.confLevel * 100)}\\%} = \\left[${fmt(s.ciLow, 3)},\\;${fmt(s.ciHigh, 3)}\\right],\\quad p = ${fmtPval(s.pValue)}`;
  } else if (s.tailType === 'right') {
    tex += `F_{\\text{crit}} = ${fmt(s.fCritHigh, 4)},\\quad IC = \\left[${fmt(s.ciLow, 3)},\\;+\\infty\\right),\\quad p = ${fmtPval(s.pValue)}`;
  } else {
    tex += `F_{\\text{crit}} = ${fmt(s.fCritLow, 4)},\\quad IC = \\left(0,\\;${fmt(s.ciHigh, 3)}\\right],\\quad p = ${fmtPval(s.pValue)}`;
  }
  renderTexInto(subEl, tex, false);
}

/* =========================================================
   MINI GRÁFICO DE DISPERSIÓN DE LAS DOS MUESTRAS (0 a 10)
   ========================================================= */

function renderSampleSpreadSVG() {
  const svg = document.getElementById('svg-sample-spread');
  svg.innerHTML = '';
  const W = 520, H = 118, padL = 56, padR = 24;
  const toX = (v) => padL + (Math.max(0, Math.min(10, v)) / 10) * (W - padL - padR);

  // Eje 0..10
  svg.appendChild(svgEl('line', { x1: padL, y1: 92, x2: W - padR, y2: 92, stroke: '#CBD5E1', 'stroke-width': 1.2 }));
  for (let t = 0; t <= 10; t += 2) {
    const x = toX(t);
    svg.appendChild(svgEl('line', { x1: x, y1: 89, x2: x, y2: 95, stroke: '#94A3B8', 'stroke-width': 1 }));
    svg.appendChild(svgEl('text', { x, y: 108, 'text-anchor': 'middle', fill: '#64748B', 'font-size': 10.5, 'font-weight': 600 }, `${t}`));
  }

  svg.appendChild(svgEl('text', { x: 10, y: 34, fill: '#1E3A8A', 'font-size': 11, 'font-weight': 800 }, 'Cand. A'));
  svg.appendChild(svgEl('text', { x: 10, y: 70, fill: '#0F766E', 'font-size': 11, 'font-weight': 800 }, 'Cand. B'));

  const s = state.currentSample;
  if (!s) {
    svg.appendChild(svgEl('text', { x: W / 2, y: 54, 'text-anchor': 'middle', fill: '#94A3B8', 'font-size': 12, 'font-weight': 600 }, 'Aquí verás la dispersión de las puntuaciones de A y B'));
    return;
  }

  // Rango ±1s y puntos para A
  const drawStrip = (items, mean, sd, y, color, fillLight) => {
    const xLo = toX(mean - sd);
    const xHi = toX(mean + sd);
    svg.appendChild(svgEl('rect', { x: xLo, y: y - 10, width: Math.max(2, xHi - xLo), height: 20, rx: 5, fill: fillLight }));
    svg.appendChild(svgEl('line', { x1: toX(mean), y1: y - 12, x2: toX(mean), y2: y + 12, stroke: color, 'stroke-width': 2 }));
    const maxPts = Math.min(items.length, 60);
    for (let i = 0; i < maxPts; i++) {
      const jitter = ((i % 5) - 2) * 2.2;
      svg.appendChild(svgEl('circle', { cx: toX(items[i].score), cy: y + jitter, r: 3.1, fill: color, opacity: 0.78 }));
    }
  };

  drawStrip(s.votersA, s.mean1, s.sd1, 30, '#1E40AF', 'rgba(30,64,175,0.13)');
  drawStrip(s.votersB, s.mean2, s.sd2, 66, '#0D9488', 'rgba(13,148,136,0.14)');
}

/* =========================================================
   TABLA / CHIPS DE LAS DOS MUESTRAS INDEPENDIENTES
   ========================================================= */

function renderDualVotersGrid() {
  const wrap = document.getElementById('dual-voters-wrap');
  const tally = document.getElementById('voters-tally-pill');
  const s = state.currentSample;

  if (!s) {
    wrap.innerHTML = '<div class="empty-state">Sin votantes muestreados aún</div>';
    tally.textContent = 'Dispersión A vs B';
    return;
  }

  tally.textContent = `sA² = ${fmt(s.var1, 2)} · sB² = ${fmt(s.var2, 2)}`;

  const buildCol = (cls, label, items, mean, variance, sd) => {
    const cap = 48;
    const shown = items.slice(0, cap);
    const chips = shown.map((it) => `
      <div class="voter-chip">
        <span class="voter-id">${it.id}</span>
        <span class="voter-ans">${fmt(it.score, 2)}</span>
      </div>
    `).join('');
    const extra = items.length > cap
      ? `<div class="voters-overflow-note">… y ${items.length - cap} votantes más</div>`
      : '';
    return `
      <div class="cand-col ${cls}">
        <div class="cand-head">
          <span>${label} (n=${items.length})</span>
          <span>x̄=${fmt(mean, 2)} · s=${fmt(sd, 2)} · s²=${fmt(variance, 2)}</span>
        </div>
        <div class="voters-mini-grid">${chips}${extra}</div>
      </div>
    `;
  };

  wrap.innerHTML =
    buildCol('cand-col-1', 'Candidato A', s.votersA, s.mean1, s.var1, s.sd1) +
    buildCol('cand-col-2', 'Candidato B', s.votersB, s.mean2, s.var2, s.sd2);
}

/* =========================================================
   HISTORIAL DE MUESTRAS (CLICABLE)
   ========================================================= */

function renderHistorySVG() {
  const svg = document.getElementById('svg-history');
  svg.innerHTML = '';

  const exps = state.experiments;
  const W = 500, padL = 44, padR = 20, topPad = 24, rowH = 22;

  if (exps.length === 0) {
    svg.setAttribute('viewBox', `0 0 ${W} 190`);
    svg.appendChild(svgEl('text', {
      x: W / 2, y: 96, 'text-anchor': 'middle', fill: '#94A3B8', 'font-size': 13, 'font-weight': 600
    }, 'Las muestras verificadas aparecerán aquí (1 = acierto, 0 = fuera)'));
    return;
  }

  const H = Math.max(190, topPad + exps.length * rowH + 26);
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);

  let maxV = Math.max(4, state.rhoReal * 1.8);
  exps.forEach((e) => {
    const hi = Number.isFinite(e.ciHigh) ? Math.min(e.ciHigh, 15) : e.fObs * 1.6;
    if (hi > maxV) maxV = hi;
  });
  maxV = Math.min(Math.ceil(maxV * 1.05), 16);

  const toX = (v) => padL + (Math.max(0, Math.min(maxV, v)) / maxV) * (W - padL - padR);

  // Líneas de referencia: 1 y ρ real
  const x1 = toX(1);
  svg.appendChild(svgEl('line', { x1: x1, y1: 16, x2: x1, y2: H - 16, stroke: '#94A3B8', 'stroke-width': 1.2, 'stroke-dasharray': '4 3' }));
  svg.appendChild(svgEl('text', { x: x1, y: 12, 'text-anchor': 'middle', fill: '#64748B', 'font-size': 10, 'font-weight': 700 }, '1'));

  if (state.rhoUnlocked) {
    const xR = toX(state.rhoReal);
    svg.appendChild(svgEl('line', { x1: xR, y1: 16, x2: xR, y2: H - 16, stroke: '#0D9488', 'stroke-width': 2 }));
    svg.appendChild(svgEl('text', { x: xR, y: 12, 'text-anchor': 'middle', fill: '#0F766E', 'font-size': 10, 'font-weight': 800 }, `ρ=${fmt(state.rhoReal, 2)}`));
  }

  const ordered = [...exps].reverse();
  ordered.forEach((e, idx) => {
    const y = topPad + idx * rowH + rowH / 2;
    const isSel = e.expNumber === state.selectedExpId;
    const g = svgEl('g', { class: 'hist-row-clickable' });
    g.addEventListener('click', () => {
      state.selectedExpId = e.expNumber;
      state.currentSample = e;
      updateAllViews();
    });

    g.appendChild(svgEl('rect', {
      class: 'row-bg', x: 2, y: y - rowH / 2 + 1, width: W - 4, height: rowH - 2, rx: 5,
      fill: isSel ? '#E8F0FE' : 'transparent'
    }));

    const col = e.hit === 1 ? '#059669' : '#DC2626';
    g.appendChild(svgEl('text', { x: 8, y: y + 4, fill: '#475569', 'font-size': 10.5, 'font-weight': 700 }, `#${e.expNumber}`));

    const xL = toX(e.ciLow);
    const xU = Number.isFinite(e.ciHigh) ? toX(Math.min(e.ciHigh, maxV)) : W - padR;
    const xObs = toX(e.fObs);

    g.appendChild(svgEl('line', { x1: xL, y1: y, x2: xU, y2: y, stroke: col, 'stroke-width': isSel ? 3.2 : 2.1, 'stroke-linecap': 'round' }));
    g.appendChild(svgEl('circle', { cx: xObs, cy: y, r: isSel ? 4.2 : 3.2, fill: '#6D28D9' }));

    g.appendChild(svgEl('text', { x: W - 8, y: y + 4, 'text-anchor': 'end', fill: col, 'font-size': 10.5, 'font-weight': 800 }, `${e.hit}`));
    svg.appendChild(g);
  });
}

/* =========================================================
   VISTA 2: CURVA F DE FISHER + AMPLIACIÓN DE COLA CRÍTICA
   ========================================================= */

function drawFCurveIntoSVG(svg, d1, d2, alpha, tail, fObs, isZoom = false) {
  svg.innerHTML = '';
  const W = 860, H = isZoom ? 195 : 300;
  const padL = 48, padR = 30, padT = 26, padB = 38;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const fCritLow = tail === 'two' ? fInv(alpha / 2, d1, d2) : tail === 'left' ? fInv(alpha, d1, d2) : 0;
  const fCritHigh = tail === 'two' ? fInv(1 - alpha / 2, d1, d2) : tail === 'right' ? fInv(1 - alpha, d1, d2) : Infinity;

  let xMin = 0;
  let xMax = Math.max(5, Math.ceil((Number.isFinite(fCritHigh) ? fCritHigh * 1.55 : 5)));
  if (fObs !== null && Number.isFinite(fObs)) {
    xMax = Math.max(xMax, Math.min(18, Math.ceil(fObs * 1.25)));
  }

  if (isZoom) {
    if (tail === 'left') {
      xMin = 0;
      xMax = Math.max(1.2, fCritLow * 2.2, fObs !== null ? fObs * 1.5 : 1.2);
    } else {
      xMin = Math.max(0, (Number.isFinite(fCritHigh) ? fCritHigh : 2.5) * 0.72);
      xMax = Math.max(
        (Number.isFinite(fCritHigh) ? fCritHigh : 3) * 1.9,
        fObs !== null ? Math.min(20, fObs * 1.35) : 6
      );
    }
  }

  const steps = 260;
  const xs = [];
  const ys = [];
  let maxY = 0;
  for (let i = 0; i <= steps; i++) {
    const x = xMin + (i / steps) * (xMax - xMin);
    const y = fPDF(Math.max(1e-4, x), d1, d2);
    xs.push(x);
    ys.push(y);
    if (y > maxY) maxY = y;
  }
  if (maxY <= 0) maxY = 1;

  const toX = (x) => padL + ((x - xMin) / (xMax - xMin)) * plotW;
  const toY = (y) => padT + plotH - (y / (maxY * 1.12)) * plotH;
  const baseY = padT + plotH;

  // Título en esquina
  svg.appendChild(svgEl('text', { x: padL, y: 17, fill: '#334155', 'font-size': 12, 'font-weight': 800 },
    isZoom
      ? (tail === 'left' ? 'Ampliación de la cola izquierda' : 'Ampliación de la cola derecha (valor crítico vs F_obs)')
      : `Distribución F(ν₁ = ${d1}, ν₂ = ${d2})`
  ));

  const makeAreaPath = (a, b) => {
    const lo = Math.max(xMin, a);
    const hi = Math.min(xMax, b);
    if (hi <= lo) return '';
    const nPts = 90;
    let d = `M ${toX(lo)} ${baseY}`;
    for (let i = 0; i <= nPts; i++) {
      const xv = lo + (i / nPts) * (hi - lo);
      d += ` L ${toX(xv)} ${toY(fPDF(Math.max(1e-4, xv), d1, d2))}`;
    }
    d += ` L ${toX(hi)} ${baseY} Z`;
    return d;
  };

  // Zona no rechazo (azul claro)
  const nrPath = makeAreaPath(fCritLow, fCritHigh);
  if (nrPath) svg.appendChild(svgEl('path', { d: nrPath, fill: 'rgba(59,130,246,0.22)' }));

  // Zonas rechazo (rojo)
  if (tail === 'two' || tail === 'left') {
    const pL = makeAreaPath(0, fCritLow);
    if (pL) svg.appendChild(svgEl('path', { d: pL, fill: 'rgba(220,38,38,0.42)' }));
  }
  if (tail === 'two' || tail === 'right') {
    const pR = makeAreaPath(fCritHigh, xMax);
    if (pR) svg.appendChild(svgEl('path', { d: pR, fill: 'rgba(220,38,38,0.42)' }));
  }

  // Área del valor-p en violeta si hay F_obs
  if (fObs !== null && Number.isFinite(fObs)) {
    if (tail === 'right' || (tail === 'two' && fObs >= 1)) {
      const pP = makeAreaPath(fObs, xMax);
      if (pP) svg.appendChild(svgEl('path', { d: pP, fill: 'rgba(109,40,217,0.45)' }));
    } else if (tail === 'left' || (tail === 'two' && fObs < 1)) {
      const pP = makeAreaPath(0, fObs);
      if (pP) svg.appendChild(svgEl('path', { d: pP, fill: 'rgba(109,40,217,0.45)' }));
    }
  }

  // Curva principal
  let lineD = `M ${toX(xs[0])} ${toY(ys[0])}`;
  for (let i = 1; i < xs.length; i++) lineD += ` L ${toX(xs[i])} ${toY(ys[i])}`;
  svg.appendChild(svgEl('path', { d: lineD, fill: 'none', stroke: '#1E293B', 'stroke-width': 2.2 }));

  // Eje X
  svg.appendChild(svgEl('line', { x1: padL, y1: baseY, x2: W - padR, y2: baseY, stroke: '#475569', 'stroke-width': 1.4 }));
  const nTicks = 6;
  for (let i = 0; i <= nTicks; i++) {
    const xv = xMin + (i / nTicks) * (xMax - xMin);
    const px = toX(xv);
    svg.appendChild(svgEl('line', { x1: px, y1: baseY, x2: px, y2: baseY + 5, stroke: '#64748B' }));
    svg.appendChild(svgEl('text', { x: px, y: baseY + 19, 'text-anchor': 'middle', fill: '#475569', 'font-size': 11, 'font-weight': 600 }, fmt(xv, 2)));
  }

  // Líneas críticas
  if ((tail === 'two' || tail === 'left') && fCritLow >= xMin && fCritLow <= xMax) {
    const xc = toX(fCritLow);
    svg.appendChild(svgEl('line', { x1: xc, y1: padT, x2: xc, y2: baseY, stroke: '#DC2626', 'stroke-width': 2, 'stroke-dasharray': '6 4' }));
    svg.appendChild(svgEl('text', { x: xc + 5, y: padT + 14, fill: '#B91C1C', 'font-size': 11, 'font-weight': 800 }, `F_crit = ${fmt(fCritLow, 3)}`));
  }
  if ((tail === 'two' || tail === 'right') && fCritHigh >= xMin && fCritHigh <= xMax) {
    const xc = toX(fCritHigh);
    svg.appendChild(svgEl('line', { x1: xc, y1: padT, x2: xc, y2: baseY, stroke: '#DC2626', 'stroke-width': 2, 'stroke-dasharray': '6 4' }));
    svg.appendChild(svgEl('text', { x: xc + 5, y: padT + 14, fill: '#B91C1C', 'font-size': 11, 'font-weight': 800 }, `F_crit = ${fmt(fCritHigh, 4)}`));
  }

  // Línea F_obs
  if (fObs !== null && Number.isFinite(fObs) && fObs >= xMin && fObs <= xMax) {
    const xo = toX(fObs);
    svg.appendChild(svgEl('line', { x1: xo, y1: padT, x2: xo, y2: baseY, stroke: '#6D28D9', 'stroke-width': 2.5 }));
    svg.appendChild(svgEl('text', {
      x: xo + (xo > W - 140 ? -6 : 6), y: padT + 31,
      'text-anchor': xo > W - 140 ? 'end' : 'start',
      fill: '#6D28D9', 'font-size': 11.5, 'font-weight': 800
    }, `F_obs = ${fmt(fObs, 3)}`));
  }
}

function renderFDistSVGs() {
  const d1 = state.fD1;
  const d2 = state.fD2;
  const alpha = state.fAlpha;
  const tail = state.fTail;
  const fObs = state.showSampleOnF && state.currentSample ? state.currentSample.fObs : null;

  drawFCurveIntoSVG(document.getElementById('svg-fdist'), d1, d2, alpha, tail, fObs, false);
  drawFCurveIntoSVG(document.getElementById('svg-fdist-zoom'), d1, d2, alpha, tail, fObs, true);

  const fCritLow = tail === 'two' ? fInv(alpha / 2, d1, d2) : tail === 'left' ? fInv(alpha, d1, d2) : 0;
  const fCritHigh = tail === 'two' ? fInv(1 - alpha / 2, d1, d2) : tail === 'right' ? fInv(1 - alpha, d1, d2) : Infinity;

  document.getElementById('fvc-norej-title').textContent = `1 − α = ${Math.round((1 - alpha) * 100)} %`;
  document.getElementById('fvc-norej-desc').textContent =
    tail === 'two'
      ? `Zona de no rechazo: [${fmt(fCritLow, 4)}, ${fmt(fCritHigh, 4)}]`
      : tail === 'right'
        ? `Zona de no rechazo: [0, ${fmt(fCritHigh, 4)}]`
        : `Zona de no rechazo: [${fmt(fCritLow, 4)}, +∞)`;

  document.getElementById('fvc-rej-title').textContent = `α = ${fmt(alpha * 100, 0)} %`;
  document.getElementById('fvc-rej-desc').textContent =
    tail === 'two'
      ? `Dos colas (${fmt((alpha / 2) * 100, 1)} % c/u): < ${fmt(fCritLow, 4)} o > ${fmt(fCritHigh, 4)}`
      : tail === 'right'
        ? `Cola derecha: F > ${fmt(fCritHigh, 4)}`
        : `Cola izquierda: F < ${fmt(fCritLow, 4)}`;

  if (fObs !== null) {
    const cdf = fCDF(fObs, d1, d2);
    const pVal = tail === 'right' ? 1 - cdf : tail === 'left' ? cdf : Math.min(1, 2 * Math.min(cdf, 1 - cdf));
    document.getElementById('fvc-obs-title').textContent = `F_obs = ${fmt(fObs, 3)} · p = ${fmtPval(pVal)}`;
    document.getElementById('fvc-obs-desc').textContent = pVal < alpha
      ? 'El área violeta es menor que α → se rechaza H₀.'
      : 'El área violeta supera α → no se rechaza H₀.';
  } else {
    document.getElementById('fvc-obs-title').textContent = 'Sin muestra activa';
    document.getElementById('fvc-obs-desc').textContent = 'Extrae una muestra en la Pestaña 1 para proyectar F_obs aquí.';
  }
}

/* =========================================================
   VISTA 3: ESQUEMA VISUAL DE LOS 3 CASOS ALREDEDOR DE 1
   ========================================================= */

function renderThreeCasesSVG() {
  const svg = document.getElementById('svg-three-cases');
  svg.innerHTML = '';
  const W = 540, H = 190, x1 = 230;

  svg.appendChild(svgEl('line', { x1: x1, y1: 18, x2: x1, y2: H - 22, stroke: '#64748B', 'stroke-width': 2, 'stroke-dasharray': '5 4' }));
  svg.appendChild(svgEl('text', { x: x1, y: H - 6, 'text-anchor': 'middle', fill: '#334155', 'font-size': 11.5, 'font-weight': 800 }, '1 (σA² = σB²)'));

  const cases = [
    { y: 46, a: 280, b: 445, mid: 350, color: '#1E40AF', label: 'Todo > 1  →  σA² > σB²' },
    { y: 98, a: 155, b: 325, mid: 245, color: '#B45309', label: 'Contiene 1  →  Compatible con σA² = σB²' },
    { y: 150, a: 62, b: 195, mid: 120, color: '#0D9488', label: 'Todo < 1  →  σB² > σA²' }
  ];

  cases.forEach((c) => {
    svg.appendChild(svgEl('line', { x1: c.a, y1: c.y, x2: c.b, y2: c.y, stroke: c.color, 'stroke-width': 5, 'stroke-linecap': 'round' }));
    svg.appendChild(svgEl('line', { x1: c.a, y1: c.y - 8, x2: c.a, y2: c.y + 8, stroke: c.color, 'stroke-width': 2.5 }));
    svg.appendChild(svgEl('line', { x1: c.b, y1: c.y - 8, x2: c.b, y2: c.y + 8, stroke: c.color, 'stroke-width': 2.5 }));
    svg.appendChild(svgEl('circle', { cx: c.mid, cy: c.y, r: 5.5, fill: '#FFFFFF', stroke: c.color, 'stroke-width': 2.5 }));
    svg.appendChild(svgEl('text', { x: 18, y: c.y - 13, fill: c.color, 'font-size': 11.5, 'font-weight': 800 }, c.label));
  });
}

/* =========================================================
   VISTA 4: EJERCICIO DE CLASE / CALCULADORA F
   ========================================================= */

function renderClassCalcView() {
  const n1 = Math.max(2, parseInt(document.getElementById('calc-n1').value, 10) || 11);
  const s1 = Math.max(0.01, parseFloat(document.getElementById('calc-s1').value) || 2);
  const n2 = Math.max(2, parseInt(document.getElementById('calc-n2').value, 10) || 11);
  const s2 = Math.max(0.01, parseFloat(document.getElementById('calc-s2').value) || 1);
  const alpha = parseFloat(document.getElementById('calc-alpha').value) || 0.05;
  const tail = document.getElementById('calc-tail').value || 'right';

  const d1 = n1 - 1, d2 = n2 - 1;
  const v1 = s1 * s1, v2 = s2 * s2;
  const fObs = v1 / v2;

  let fCritLow = 0, fCritHigh = Infinity, pVal = 1, reject = false, ciTxt = '';
  if (tail === 'right') {
    fCritHigh = fInv(1 - alpha, d1, d2);
    pVal = 1 - fCDF(fObs, d1, d2);
    reject = fObs > fCritHigh;
    ciTxt = `[${fmt(fObs / fCritHigh, 4)}, +∞)`;
  } else if (tail === 'left') {
    fCritLow = fInv(alpha, d1, d2);
    pVal = fCDF(fObs, d1, d2);
    reject = fObs < fCritLow;
    ciTxt = `(0, ${fmt(fObs * fInv(1 - alpha, d2, d1), 4)}]`;
  } else {
    fCritLow = fInv(alpha / 2, d1, d2);
    fCritHigh = fInv(1 - alpha / 2, d1, d2);
    const cdf = fCDF(fObs, d1, d2);
    pVal = Math.min(1, 2 * Math.min(cdf, 1 - cdf));
    reject = fObs < fCritLow || fObs > fCritHigh;
    ciTxt = `[${fmt(fObs / fCritHigh, 4)}, ${fmt(fObs * fInv(1 - alpha / 2, d2, d1), 4)}]`;
  }

  const critStr = tail === 'two'
    ? `F_{\\text{inf}}=${fmt(fCritLow, 4)},\\; F_{\\text{sup}}=${fmt(fCritHigh, 4)}`
    : tail === 'right'
      ? `F_{\\text{crit}} = ${fmt(fCritHigh, 4)}`
      : `F_{\\text{crit}} = ${fmt(fCritLow, 4)}`;

  const box = document.getElementById('calc-result-box');
  box.innerHTML = `
    <div id="calc-tex-line"></div>
    <div class="calc-verdict-row">
      <span><strong>Intervalo de confianza (${Math.round((1 - alpha) * 100)} %):</strong> ${ciTxt} · <strong>Diferencia sA² − sB²:</strong> ${fmt(v1 - v2, 3)}</span>
      <span class="verdict-badge ${reject ? 'verdict-miss' : 'verdict-hit'}">
        ${reject ? '✓ Rechazamos H₀ (evidencia de distinta variabilidad)' : 'No rechazamos H₀ (sin evidencia suficiente)'}
      </span>
    </div>
  `;

  renderTexInto(
    document.getElementById('calc-tex-line'),
    `s_A^2=${fmt(v1, 3)},\\; s_B^2=${fmt(v2, 3)} \\;\\Rightarrow\\; F_{\\text{obs}} = \\frac{${fmt(v1, 3)}}{${fmt(v2, 3)}} = ${fmt(fObs, 4)} \\;\\;(\\nu_1=${d1},\\,\\nu_2=${d2}) \\quad|\\quad ${critStr} \\quad|\\quad p = ${fmtPval(pVal)}`,
    true
  );

  drawFCurveIntoSVG(document.getElementById('svg-calc-f'), d1, d2, alpha, tail, fObs, false);
}

/* =========================================================
   VISTA 5: POBLACIÓN REAL (HISTOGRAMAS A vs B)
   ========================================================= */

function renderPopulationSVG() {
  const svg = document.getElementById('svg-population');
  svg.innerHTML = '';
  const W = 860, H = 320, padL = 54, padR = 30, padT = 36, padB = 46;

  if (!state.rhoUnlocked) {
    svg.appendChild(svgEl('rect', { x: 160, y: 92, width: 540, height: 120, rx: 16, fill: '#F8FAFC', stroke: '#CBD5E1', 'stroke-dasharray': '6 4' }));
    svg.appendChild(svgEl('text', { x: W / 2, y: 142, 'text-anchor': 'middle', fill: '#334155', 'font-size': 16, 'font-weight': 800 }, '🔒 Censo de puntuaciones oculto'));
    svg.appendChild(svgEl('text', { x: W / 2, y: 170, 'text-anchor': 'middle', fill: '#64748B', 'font-size': 13, 'font-weight': 600 }, 'Extrae y verifica tu primera muestra en la Pestaña 1 para revelar las distribuciones reales de A y B.'));
    return;
  }

  const bins = 40;
  const hA = new Float64Array(bins);
  const hB = new Float64Array(bins);
  for (let i = 0; i < GROUP_SIZE; i++) {
    const ba = Math.min(bins - 1, Math.floor((state.popA[i] / 10) * bins));
    const bb = Math.min(bins - 1, Math.floor((state.popB[i] / 10) * bins));
    hA[ba]++;
    hB[bb]++;
  }
  let maxC = 1;
  for (let b = 0; b < bins; b++) {
    if (hA[b] > maxC) maxC = hA[b];
    if (hB[b] > maxC) maxC = hB[b];
  }

  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const baseY = padT + plotH;
  const toX = (v) => padL + (v / 10) * plotW;
  const toY = (c) => padT + plotH - (c / (maxC * 1.12)) * plotH;
  const bw = plotW / bins;

  for (let b = 0; b < bins; b++) {
    const x = padL + b * bw;
    svg.appendChild(svgEl('rect', {
      x: x + 0.5, y: toY(hA[b]), width: Math.max(1, bw - 1), height: baseY - toY(hA[b]),
      fill: 'rgba(30,64,175,0.34)', stroke: 'rgba(30,64,175,0.55)', 'stroke-width': 0.7
    }));
    svg.appendChild(svgEl('rect', {
      x: x + 0.5, y: toY(hB[b]), width: Math.max(1, bw - 1), height: baseY - toY(hB[b]),
      fill: 'rgba(13,148,136,0.34)', stroke: 'rgba(13,148,136,0.55)', 'stroke-width': 0.7
    }));
  }

  // Eje X 0..10
  svg.appendChild(svgEl('line', { x1: padL, y1: baseY, x2: W - padR, y2: baseY, stroke: '#475569', 'stroke-width': 1.4 }));
  for (let t = 0; t <= 10; t++) {
    const x = toX(t);
    svg.appendChild(svgEl('line', { x1: x, y1: baseY, x2: x, y2: baseY + 5, stroke: '#64748B' }));
    svg.appendChild(svgEl('text', { x, y: baseY + 19, 'text-anchor': 'middle', fill: '#475569', 'font-size': 11, 'font-weight': 700 }, `${t}`));
  }
  svg.appendChild(svgEl('text', { x: W / 2, y: H - 8, 'text-anchor': 'middle', fill: '#334155', 'font-size': 12, 'font-weight': 700 }, 'Calificación otorgada al candidato (escala 0 a 10)'));

  // Etiquetas de varianzas reales
  svg.appendChild(svgEl('text', { x: padL, y: 20, fill: '#1E3A8A', 'font-size': 12, 'font-weight': 800 },
    `Candidato A: μA = ${fmt(state.meanAReal, 2)} · σA = ${fmt(state.sdAReal, 2)} · σA² = ${fmt(state.varAReal, 2)}`
  ));
  svg.appendChild(svgEl('text', { x: W - padR, y: 20, 'text-anchor': 'end', fill: '#0F766E', 'font-size': 12, 'font-weight': 800 },
    `Candidato B: μB = ${fmt(state.meanBReal, 2)} · σB = ${fmt(state.sdBReal, 2)} · σB² = ${fmt(state.varBReal, 2)}`
  ));
}

/* =========================================================
   SIMULACIÓN EN LOTES SECUENCIALES (+5 / +20)
   ========================================================= */

function runBatch(count) {
  if (state.batchTimer) clearInterval(state.batchTimer);
  let done = 0;
  const step = () => {
    const s = drawTwoSamples();
    verifySampleObj(s);
    state.currentSample = s;
    updateAllViews();
    done++;
    if (done >= count) {
      clearInterval(state.batchTimer);
      state.batchTimer = null;
    }
  };
  step();
  if (count > 1) state.batchTimer = setInterval(step, 90);
}

/* =========================================================
   EVENTOS E INICIALIZACIÓN
   ========================================================= */

function bindEvents() {
  // Pestañas
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.tab-btn').forEach((b) => { b.classList.remove('active'); b.setAttribute('aria-selected', 'false'); });
      document.querySelectorAll('.view').forEach((v) => v.classList.remove('active'));
      btn.classList.add('active');
      btn.setAttribute('aria-selected', 'true');
      document.getElementById(`view-${btn.dataset.tab}`).classList.add('active');
      updateAllViews();
    });
  });

  // Confianza
  document.querySelectorAll('#conf-pills .pill-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#conf-pills .pill-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.confLevel = parseFloat(btn.dataset.conf);
      state.fAlpha = Math.round((1 - state.confLevel) * 100) / 100;
      syncFViewControls();
      recalculateAll();
      updateAllViews();
    });
  });

  // Tipo de cola
  document.querySelectorAll('#tail-pills .pill-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#tail-pills .pill-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.tailType = btn.dataset.tail;
      state.fTail = state.tailType;
      syncFViewControls();
      recalculateAll();
      updateAllViews();
    });
  });

  // Tamaños muestrales
  const syncN = () => {
    state.n1 = Math.max(4, Math.min(500, parseInt(document.getElementById('input-n1').value, 10) || 11));
    state.n2 = Math.max(4, Math.min(500, parseInt(document.getElementById('input-n2').value, 10) || 11));
    state.fD1 = state.n1 - 1;
    state.fD2 = state.n2 - 1;
    document.getElementById('in-f-d1').value = state.fD1;
    document.getElementById('in-f-d2').value = state.fD2;
    document.querySelectorAll('#n-quick-pills .pill-btn').forEach((b) => {
      const v = parseInt(b.dataset.npill, 10);
      b.classList.toggle('active', state.n1 === v && state.n2 === v);
    });
    updateControlsState();
    renderFDistSVGs();
  };

  document.getElementById('input-n1').addEventListener('change', syncN);
  document.getElementById('input-n2').addEventListener('change', syncN);
  document.querySelectorAll('#n-quick-pills .pill-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      const v = parseInt(btn.dataset.npill, 10);
      document.getElementById('input-n1').value = v;
      document.getElementById('input-n2').value = v;
      syncN();
    });
  });

  // Botones de acción
  document.getElementById('btn-draw').addEventListener('click', () => {
    state.currentSample = drawTwoSamples();
    state.selectedExpId = null;
    updateAllViews();
  });

  document.getElementById('btn-verify').addEventListener('click', () => {
    if (state.currentSample && !state.currentSample.verified) {
      verifySampleObj(state.currentSample);
      updateAllViews();
    }
  });

  document.getElementById('btn-quick-one').addEventListener('click', () => runBatch(1));
  document.getElementById('btn-quick-five').addEventListener('click', () => runBatch(5));
  document.getElementById('btn-quick-twenty').addEventListener('click', () => runBatch(20));

  document.getElementById('btn-scale-mode').addEventListener('click', () => {
    state.logScale = !state.logScale;
    updateAllViews();
  });

  document.getElementById('btn-clear-history').addEventListener('click', () => {
    if (state.batchTimer) clearInterval(state.batchTimer);
    state.experiments = [];
    state.currentSample = null;
    state.selectedExpId = null;
    updateAllViews();
  });

  document.getElementById('select-scenario').addEventListener('change', (e) => {
    state.scenario = e.target.value;
    generatePopulation(false);
    updateAllViews();
  });

  document.getElementById('btn-new-pop').addEventListener('click', () => {
    if (state.batchTimer) clearInterval(state.batchTimer);
    generatePopulation(false);
    updateAllViews();
  });

  // Controles Vista 2 (Distribución F)
  document.querySelectorAll('#f-alpha-pills .pill-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#f-alpha-pills .pill-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.fAlpha = parseFloat(btn.dataset.falpha);
      renderFDistSVGs();
    });
  });

  document.querySelectorAll('#f-tail-pills .pill-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('#f-tail-pills .pill-btn').forEach((b) => b.classList.remove('active'));
      btn.classList.add('active');
      state.fTail = btn.dataset.ftail;
      renderFDistSVGs();
    });
  });

  document.getElementById('in-f-d1').addEventListener('input', (e) => {
    state.fD1 = Math.max(1, Math.min(500, parseInt(e.target.value, 10) || 10));
    renderFDistSVGs();
  });
  document.getElementById('in-f-d2').addEventListener('input', (e) => {
    state.fD2 = Math.max(1, Math.min(500, parseInt(e.target.value, 10) || 10));
    renderFDistSVGs();
  });
  document.getElementById('chk-show-sample-f').addEventListener('change', (e) => {
    state.showSampleOnF = e.target.checked;
    renderFDistSVGs();
  });

  // Controles Vista 4 (Calculadora ejercicio de clase)
  ['calc-n1', 'calc-s1', 'calc-n2', 'calc-s2', 'calc-alpha', 'calc-tail'].forEach((id) => {
    document.getElementById(id).addEventListener('input', renderClassCalcView);
    document.getElementById(id).addEventListener('change', renderClassCalcView);
  });

  document.getElementById('btn-reset-class-ex').addEventListener('click', () => {
    document.getElementById('calc-n1').value = 11;
    document.getElementById('calc-s1').value = 2;
    document.getElementById('calc-n2').value = 11;
    document.getElementById('calc-s2').value = 1;
    document.getElementById('calc-alpha').value = '0.05';
    document.getElementById('calc-tail').value = 'right';
    renderClassCalcView();
  });
}

function syncFViewControls() {
  document.querySelectorAll('#f-alpha-pills .pill-btn').forEach((b) => {
    b.classList.toggle('active', Math.abs(parseFloat(b.dataset.falpha) - state.fAlpha) < 1e-6);
  });
  document.querySelectorAll('#f-tail-pills .pill-btn').forEach((b) => {
    b.classList.toggle('active', b.dataset.ftail === state.fTail);
  });
}

window.addEventListener('DOMContentLoaded', () => {
  generatePopulation(true);
  bindEvents();
  updateAllViews();
  setTimeout(renderAllMath, 180);
});
