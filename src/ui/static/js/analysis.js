/* Panel "Analisis Hasil Eksperimen": akurasi uji, validasi vs uji, komunikasi, F1 per kelas.
   Data dari /api/analysis (hanya run selesai yang punya metrik uji; tidak ada data sintetis). */
(function () {
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const SLOT = { fedavg: '--s1', fedprox: '--s2', scaffold: '--s3', fedbn: '--s4', fedbb: '--s5', fedsol: '--s6' };
  const NAMES = {
    fedavg: 'FedAvg', 'fedavg-sgd': 'FedAvg-SGD', fedprox: 'FedProx', scaffold: 'SCAFFOLD',
    fedbn: 'FedBN', fedbb: 'FedBB', fedsol: 'FedSOL',
    'fedbb-pnb-saja': 'FedBB (PNB saja)', 'fedbb-cbr-saja': 'FedBB (CBR saja)'
  };
  const baseOf = (k) => k.startsWith('fedavg') ? 'fedavg' : (k.startsWith('fedbb') ? 'fedbb' : k);
  const colorOf = (k) => css(SLOT[baseOf(k)] || '--text-muted');
  // varian (SGD / ablasi) memakai warna metode induk dengan transparansi agar tetap terbaca sebagai keluarga
  const fillOf = (k) => (k === baseOf(k) ? colorOf(k) : colorOf(k) + 'aa');
  const nameOf = (k) => NAMES[k] || k;
  const fmt = (v, d = 4) => (v == null || Number.isNaN(v) ? '—' : Number(v).toFixed(d));

  let data = null;
  let charts = {};
  let activePane = 'paneAcc';

  function tooltipBase() {
    return {
      backgroundColor: css('--sheet'), titleColor: css('--ink'), bodyColor: css('--ink'),
      borderColor: css('--ink'), borderWidth: 3, padding: 12, cornerRadius: 0, boxPadding: 4,
      usePointStyle: true,
      bodyFont: { family: "'Space Mono', monospace", size: 11 },
      titleFont: { family: "'Space Grotesk', sans-serif", weight: '700', size: 13 }
    };
  }
  function axisBase(title) {
    const grid = document.documentElement.getAttribute('data-theme') === 'light' ? 'rgba(17,17,17,0.12)' : 'rgba(243,239,228,0.14)';
    return {
      title: title ? { display: true, text: title, color: css('--ink'), font: { size: 11, weight: '700' } } : { display: false },
      ticks: { color: css('--ink'), font: { size: 10, family: "'Space Mono', monospace" } },
      grid: { color: grid }, border: { display: false }
    };
  }
  function destroy(k) { if (charts[k]) { charts[k].destroy(); charts[k] = null; } }

  // ± SD dan titik per seed di atas batang
  const seedMarks = {
    id: 'seedMarks',
    afterDatasetsDraw(chart, _a, opts) {
      if (!opts || !opts.items) return;
      const { ctx, scales: { x, y } } = chart;
      const meta = chart.getDatasetMeta(0);
      ctx.save();
      opts.items.forEach((it, i) => {
        const bar = meta.data[i];
        if (!bar) return;
        const cx = bar.x, w = 6;
        if (it.sd != null) {
          const y1 = y.getPixelForValue(it.mean - it.sd), y2 = y.getPixelForValue(it.mean + it.sd);
          ctx.strokeStyle = css('--ink'); ctx.lineWidth = 2.5;
          ctx.beginPath(); ctx.moveTo(cx, y1); ctx.lineTo(cx, y2);
          ctx.moveTo(cx - w, y1); ctx.lineTo(cx + w, y1); ctx.moveTo(cx - w, y2); ctx.lineTo(cx + w, y2); ctx.stroke();
        }
        (it.seeds || []).forEach((v) => {
          if (v == null) return;
          ctx.beginPath(); ctx.arc(cx, y.getPixelForValue(v), 3.2, 0, Math.PI * 2);
          ctx.fillStyle = css('--sheet'); ctx.fill();
          ctx.lineWidth = 2.5; ctx.strokeStyle = css('--ink'); ctx.stroke();
        });
      });
      ctx.restore();
    }
  };

  function renderAcc() {
    const keys = data.order;
    const items = keys.map((k) => {
      const m = data.methods[k];
      return { mean: m.test_f1_mean, sd: m.test_f1_sd, seeds: m.n_runs > 1 ? m.test_f1_by_seed : [] };
    });
    destroy('acc');
    const maxV = Math.max(...items.map((i) => (i.mean || 0) + (i.sd || 0)), 0.1);
    charts.acc = new Chart(document.getElementById('analysisAccChart'), {
      type: 'bar',
      data: {
        labels: keys.map(nameOf),
        datasets: [{
          label: 'Macro-F1 uji', data: items.map((i) => i.mean),
          backgroundColor: keys.map(fillOf), borderColor: css('--ink'), borderWidth: 2,
          borderRadius: { topLeft: 4, topRight: 4 }, maxBarThickness: 44
        }]
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          seedMarks: { items },
          tooltip: {
            ...tooltipBase(),
            callbacks: {
              label: (c) => {
                const m = data.methods[keys[c.dataIndex]];
                return [` Macro-F1: ${fmt(m.test_f1_mean)}${m.test_f1_sd != null ? ' ± ' + fmt(m.test_f1_sd) : ''}`,
                        ` AUROC: ${fmt(m.test_auroc_mean)}`, ` n seed: ${m.n_runs}`];
              }
            }
          }
        },
        scales: { x: { ...axisBase(), grid: { display: false } },
                  y: { ...axisBase('Macro-F1 (data uji)'), min: 0, suggestedMax: Math.min(1, maxV * 1.15) } }
      },
      plugins: [seedMarks]
    });

    const tb = document.querySelector('#analysisAccTable tbody');
    tb.innerHTML = keys.map((k) => {
      const m = data.methods[k];
      return `<tr><td><span class="method-dot" style="background:${fillOf(k)}"></span>${nameOf(k)}</td>
        <td>${m.n_runs}</td>
        <td class="mono">${fmt(m.test_f1_mean)}${m.test_f1_sd != null ? ' ± ' + fmt(m.test_f1_sd) : ''}</td>
        <td class="mono">${fmt(m.test_auroc_mean)}</td>
        <td class="mono">${m.sec_per_round != null ? m.sec_per_round.toFixed(0) + ' s' : '—'}</td></tr>`;
    }).join('');
  }

  function populateSelect() {
    const sel = document.getElementById('analysisMethodSelect');
    const keep = sel.value;
    sel.innerHTML = data.order.map((k) => `<option value="${k}">${nameOf(k)}</option>`).join('');
    if (keep && data.order.includes(keep)) sel.value = keep;
  }

  function renderCurve() {
    const k = document.getElementById('analysisMethodSelect').value || data.order[0];
    const m = data.methods[k];
    const c = m.curve;
    destroy('curve');
    const bestIdx = c.rounds.indexOf(c.best_round);
    const vline = {
      id: 'bestRound',
      afterDatasetsDraw(chart) {
        if (bestIdx < 0) return;
        const meta = chart.getDatasetMeta(0).data[bestIdx];
        if (!meta) return;
        const { ctx, chartArea } = chart;
        ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = css('--text-muted'); ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(meta.x, chartArea.top); ctx.lineTo(meta.x, chartArea.bottom); ctx.stroke();
        ctx.setLineDash([]); ctx.fillStyle = css('--text-sub'); ctx.font = '10px Inter, sans-serif';
        const nearRight = meta.x > chartArea.right - 90;
        ctx.textAlign = nearRight ? 'right' : 'left';
        ctx.fillText('round terpilih', meta.x + (nearRight ? -6 : 6), chartArea.top + 11);
        ctx.restore();
      }
    };
    const col = colorOf(k);
    charts.curve = new Chart(document.getElementById('analysisCurveChart'), {
      type: 'line',
      data: {
        labels: c.rounds,
        datasets: [
          { label: 'Validasi', data: c.val_f1, borderColor: col, backgroundColor: 'transparent', borderWidth: 2,
            tension: 0.25, pointRadius: 2.5, pointHoverRadius: 6, pointBackgroundColor: css('--bg-card'), pointBorderColor: col, pointBorderWidth: 1.5 },
          { label: 'Uji', data: c.test_f1, borderColor: css('--text-main'), backgroundColor: 'transparent', borderWidth: 2, borderDash: [5, 4],
            tension: 0.25, pointRadius: 2.5, pointHoverRadius: 6, pointBackgroundColor: css('--bg-card'), pointBorderColor: css('--text-main'), pointBorderWidth: 1.5 }
        ]
      },
      options: {
        responsive: true, maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: { position: 'top', labels: { usePointStyle: true, boxWidth: 8, boxHeight: 8, color: css('--text-sub'), font: { size: 11 } } },
          tooltip: { ...tooltipBase(), callbacks: { title: (i) => `Ronde ${i[0].label}`, label: (x) => ` ${x.dataset.label}: ${fmt(x.parsed.y)}` } }
        },
        scales: { x: axisBase('Ronde federasi'), y: axisBase('Macro-F1 global') }
      },
      plugins: [vline]
    });
  }

  function renderComm() {
    const keys = data.order.filter((k) => (data.methods[k].comm.up_mib || []).some((v) => v != null));
    destroy('comm');
    const avg = (arr) => { const v = (arr || []).filter((x) => x != null); return v.length ? v.reduce((a, b) => a + b, 0) / v.length : null; };
    const down = keys.map((k) => avg(data.methods[k].comm.down_mib));
    const up = keys.map((k) => avg(data.methods[k].comm.up_mib));
    charts.comm = new Chart(document.getElementById('analysisCommChart'), {
      type: 'bar',
      data: {
        labels: keys.map(nameOf),
        datasets: [
          { label: 'Unduh (server → client)', data: down, backgroundColor: css('--s1'), borderColor: css('--ink'), borderWidth: 2, maxBarThickness: 40 },
          { label: 'Unggah (client → server)', data: up, backgroundColor: css('--s2'), borderColor: css('--ink'), borderWidth: 2, maxBarThickness: 40 }
        ]
      },
      options: {
        responsive: true, maintainAspectRatio: false, interaction: { mode: 'index', intersect: false },
        plugins: {
          legend: { position: 'top', labels: { usePointStyle: true, boxWidth: 8, boxHeight: 8, color: css('--text-sub'), font: { size: 11 } } },
          tooltip: {
            ...tooltipBase(),
            callbacks: {
              label: (c) => ` ${c.dataset.label}: ${c.parsed.y == null ? '—' : c.parsed.y.toFixed(1)} MiB`,
              footer: (items) => `Total/round: ${items.reduce((s, i) => s + (i.parsed.y || 0), 0).toFixed(1)} MiB`
            }
          }
        },
        scales: { x: { ...axisBase(), stacked: true, grid: { display: false } },
                  y: { ...axisBase('MiB per round (3 client)'), stacked: true, beginAtZero: true } }
      }
    });
  }

  function renderHeatmap() {
    const k = document.getElementById('analysisMethodSelect').value || data.order[0];
    const m = data.methods[k];
    const ORDER = ['ptbxl', 'chapman', 'g12ec'];
    const ds = Object.keys(m.per_class_f1).sort((x, y) => (ORDER.indexOf(x) + 9) % 9 - (ORDER.indexOf(y) + 9) % 9);
    const classes = (window.__ecgClasses || ['IAVB','AF','AFL','Brady','CRBBB','IRBBB','LAnFB','LAD','LBBB','LQRSV','NSIVCB','PR','PAC','PVC','LPR','LQT','QAb','RAD','RBBB','SA','SB','NSR','STach','SVPB','TAb','TInv','VPB']);
    const el = document.getElementById('analysisHeatmap');
    el.style.setProperty('--cols', ds.length || 1);
    const hi = css('--heat-hi');
    let h = '<div></div>' + ds.map((d) => `<div class="hm-h">${({ ptbxl: 'PTB-XL', chapman: 'Chapman', g12ec: 'G12EC' })[d] || d}</div>`).join('');
    classes.forEach((c) => {
      h += `<div class="hm-r">${c}</div>`;
      ds.forEach((d) => {
        const v = m.per_class_f1[d][c];
        if (v == null) { h += '<div class="hm-c na" title="Tidak ada sampel positif di data uji">—</div>'; return; }
        const a = Math.max(0.08, Math.min(1, v));
        h += `<div class="hm-c" style="background: rgba(${hi}, ${a.toFixed(2)})" title="${nameOf(k)} · ${d} · ${c}: F1 ${v.toFixed(3)}">${v.toFixed(2)}</div>`;
      });
    });
    el.innerHTML = h;
  }

  function renderActive() {
    if (!data) return;
    const empty = !data.order.length;
    document.getElementById('analysisEmpty').style.display = empty ? 'flex' : 'none';
    document.querySelectorAll('.analysis-pane').forEach((p) => {
      p.style.display = empty ? 'none' : '';
    });
    document.getElementById('analysisMethodSelect').style.display =
      !empty && (activePane === 'paneCurve' || activePane === 'paneClass') ? '' : 'none';
    if (empty) return;
    if (activePane === 'paneAcc') renderAcc();
    if (activePane === 'paneCurve') renderCurve();
    if (activePane === 'paneComm') renderComm();
    if (activePane === 'paneClass') renderHeatmap();
  }

  async function load() {
    try {
      const r = await fetch('/api/analysis');
      data = await r.json();
      populateSelect();
      renderActive();
    } catch (e) { /* dasbor tetap berjalan tanpa panel ini */ }
  }

  document.addEventListener('DOMContentLoaded', () => {
    const tabs = document.getElementById('analysisTabs');
    if (!tabs) return;
    tabs.addEventListener('click', (e) => {
      const b = e.target.closest('.seg-btn');
      if (!b) return;
      tabs.querySelectorAll('.seg-btn').forEach((x) => x.classList.toggle('active', x === b));
      activePane = b.dataset.pane;
      document.querySelectorAll('.analysis-pane').forEach((p) => p.classList.toggle('active', p.id === activePane));
      renderActive();
    });
    document.getElementById('analysisMethodSelect').addEventListener('change', renderActive);
    // tautan langsung ke tab, mis. /#analisis=paneComm
    const m = /analisis=(pane\w+)/.exec(location.hash);
    if (m && document.getElementById(m[1])) {
      const btn = tabs.querySelector(`[data-pane="${m[1]}"]`);
      if (btn) btn.click();
    }
    document.getElementById('btnRefreshAnalysis').addEventListener('click', load);
    // ganti tema -> gambar ulang dengan token warna baru
    new MutationObserver(() => renderActive()).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
    load();
    setInterval(load, 30000);
  });
})();
