/* script.js — AI-AMC Web Interface */

let mainChart = null;
let sweepData = null;
let activeTab = 'ber';

const MCS_COLORS = ['#3B82F6', '#10B981', '#F59E0B', '#EF4444'];
const MCS_LABELS = ['QPSK', '16-QAM', '64-QAM', '256-QAM'];

// ── DOM Refs ──────────────────────────────────────────────────────────────
const slider       = document.getElementById('snrSlider');
const snrInput     = document.getElementById('snrInput');
const predictBtn   = document.getElementById('predictBtn');
const resultsSection = document.getElementById('resultsSection');

// ── Sync slider ↔ number input ─────────────────────────────────────────────
slider.addEventListener('input', () => {
  snrInput.value = slider.value;
  updateSliderTrack(slider.value);
});

snrInput.addEventListener('input', () => {
  slider.value = snrInput.value;
  updateSliderTrack(snrInput.value);
});

function updateSliderTrack(val) {
  const pct = (val / 25) * 100;
  slider.style.background = `linear-gradient(to right, #1C7293 0%, #1C7293 ${pct}%, #E2E8F0 ${pct}%)`;
}
updateSliderTrack(slider.value);

// ── Preset buttons ─────────────────────────────────────────────────────────
document.querySelectorAll('.preset-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    const snr = btn.dataset.snr;
    slider.value = snr;
    snrInput.value = snr;
    updateSliderTrack(snr);
    runPrediction();
  });
});

// ── Predict ────────────────────────────────────────────────────────────────
predictBtn.addEventListener('click', runPrediction);
snrInput.addEventListener('keydown', e => { if (e.key === 'Enter') runPrediction(); });

async function runPrediction() {
  const snr = parseFloat(snrInput.value);
  if (isNaN(snr)) return;

  predictBtn.textContent = 'Predicting...';
  predictBtn.disabled = true;

  try {
    const resp = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ snr })
    });
    const data = await resp.json();
    displayResults(data);
  } catch (err) {
    console.error('Prediction error:', err);
  } finally {
    predictBtn.textContent = 'Predict MCS →';
    predictBtn.disabled = false;
  }
}

function displayResults(data) {
  resultsSection.classList.remove('hidden');

  const ai   = data.ai;
  const trad = data.traditional;

  // AI card
  document.getElementById('aiLabel').textContent = ai.mcs_label;
  document.getElementById('aiLabel').style.background = ai.color;
  document.getElementById('aiMod').textContent   = ai.mcs_label;
  document.getElementById('aiBits').textContent  = ai.bits_per_symbol + ' bits/sym';
  document.getElementById('aiBer').textContent   = ai.ber.toExponential(2);
  document.getElementById('aiTput').textContent  = ai.throughput.toFixed(3) + ' b/s';

  // Confidence bars
  const confBars = document.getElementById('confBars');
  confBars.innerHTML = '';
  ai.confidence.forEach((c, i) => {
    const pct = (c * 100).toFixed(1);
    confBars.innerHTML += `
      <div class="conf-bar-row">
        <span class="conf-bar-label">${MCS_LABELS[i]}</span>
        <div class="conf-bar-track">
          <div class="conf-bar-fill" style="width:${pct}%; background:${MCS_COLORS[i]}"></div>
        </div>
        <span class="conf-pct">${pct}%</span>
      </div>`;
  });

  // Traditional card
  document.getElementById('tradLabel').textContent = trad.mcs_label;
  document.getElementById('tradLabel').style.background = trad.color;
  document.getElementById('tradMod').textContent   = trad.mcs_label;
  document.getElementById('tradBits').textContent  = trad.bits_per_symbol + ' bits/sym';
  document.getElementById('tradBer').textContent   = trad.ber.toExponential(2);
  document.getElementById('tradTput').textContent  = trad.throughput.toFixed(3) + ' b/s';

  const banner = document.getElementById('agreementBanner');
  if (data.agreement) {
    banner.textContent = '✅ Both methods agree on MCS selection';
    banner.className   = 'agreement-banner agreement-yes';
  } else {
    banner.textContent = `⚠️ AI selects ${ai.mcs_label}, Traditional selects ${trad.mcs_label}`;
    banner.className   = 'agreement-banner agreement-no';
  }

  // Highlight reference table row
  document.querySelectorAll('.mcs-row').forEach(r => r.classList.remove('highlight'));
  const row = document.querySelector(`.mcs-row[data-mcs="${ai.mcs_index}"]`);
  if (row) row.classList.add('highlight');

  // Update chart marker
  if (sweepData) renderChart(activeTab);
}

// ── Chart ──────────────────────────────────────────────────────────────────
async function loadSweepData() {
  try {
    const resp = await fetch('/api/sweep');
    sweepData  = await resp.json();
    document.getElementById('chartLoading').style.display = 'none';
    renderChart('ber');
  } catch (e) {
    document.getElementById('chartLoading').textContent = 'Chart data unavailable.';
  }
}

function renderChart(type) {
  activeTab = type;
  if (!sweepData) return;

  const ctx = document.getElementById('mainChart').getContext('2d');
  if (mainChart) mainChart.destroy();

  const labels = sweepData.map(d => d.snr);
  let datasets;

  if (type === 'ber') {
    datasets = [
      { label: 'AI-Based AMC',     data: sweepData.map(d => d.ai_ber),   borderColor: '#1C7293', backgroundColor: 'rgba(28,114,147,0.08)', borderWidth: 2.5, fill: true, tension: 0.3, pointRadius: 2 },
      { label: 'Traditional AMC',  data: sweepData.map(d => d.trad_ber), borderColor: '#F96167', backgroundColor: 'rgba(249,97,103,0.08)',  borderWidth: 2.5, fill: true, tension: 0.3, pointRadius: 2, borderDash: [6,3] },
    ];
  } else if (type === 'tput') {
    datasets = [
      { label: 'AI-Based AMC',    data: sweepData.map(d => d.ai_throughput),   borderColor: '#1C7293', borderWidth: 2.5, fill: false, tension: 0.3, pointRadius: 2 },
      { label: 'Traditional AMC', data: sweepData.map(d => d.trad_throughput), borderColor: '#F96167', borderWidth: 2.5, fill: false, tension: 0.3, pointRadius: 2, borderDash: [6,3] },
    ];
  } else {
    datasets = [
      { label: 'AI-Based AMC',    data: sweepData.map(d => d.ai_mcs),   borderColor: '#1C7293', borderWidth: 2.5, stepped: 'after', fill: false, pointRadius: 2 },
      { label: 'Traditional AMC', data: sweepData.map(d => d.trad_mcs), borderColor: '#F96167', borderWidth: 2.5, stepped: 'after', fill: false, pointRadius: 2, borderDash: [6,3] },
    ];
  }

  const yScaleOptions = type === 'ber'
    ? { type: 'logarithmic', title: { display: true, text: 'BER (log scale)' } }
    : type === 'tput'
    ? { title: { display: true, text: 'Throughput (bits/symbol)' }, min: 0, max: 9 }
    : { title: { display: true, text: 'MCS Index' }, min: -0.2, max: 3.2,
        ticks: { callback: v => ['QPSK','16-QAM','64-QAM','256-QAM'][v] ?? '' } };

  mainChart = new Chart(ctx, {
    type: 'line',
    data: { labels, datasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { title: { display: true, text: 'SNR (dB)' }, grid: { color: '#E2E8F0' } },
        y: { ...yScaleOptions, grid: { color: '#E2E8F0' } },
      },
      plugins: {
        legend: { position: 'top' },
        tooltip: { mode: 'index', intersect: false },
      },
      interaction: { mode: 'nearest', axis: 'x', intersect: false },
    }
  });
}

// ── Tab buttons ────────────────────────────────────────────────────────────
document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    renderChart(btn.dataset.chart);
  });
});

// ── Init ───────────────────────────────────────────────────────────────────
loadSweepData();
// Auto-run initial prediction
setTimeout(runPrediction, 300);
