/* ECG-FL Orchestrator: logika dasbor (mengikuti Design Guideline).
   Data hanya dari API server; panel tanpa data menampilkan keadaan kosong, bukan angka contoh. */
(() => {
  'use strict';
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

  /* ---------- format Indonesia ---------- */
  const nf = (v, d = 4) => (v == null || Number.isNaN(Number(v)) ? '—' : Number(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d }));
  const sgn = (v, d = 3) => (v == null ? '—' : (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d }));

  /* ---------- nama + warna metode (token) ---------- */
  const NAMES = { fedavg: 'FedAvg', 'fedavg-sgd': 'FedAvg-SGD', fedprox: 'FedProx', scaffold: 'SCAFFOLD', fedbn: 'FedBN', fedbb: 'FedBB', fedsol: 'FedSOL', 'fedbb-pnb-saja': 'FedBB (PNB saja)', 'fedbb-cbr-saja': 'FedBB (CBR saja)' };
  const CURVE_METHODS = ['fedavg', 'fedavg-sgd', 'fedprox', 'scaffold', 'fedbn', 'fedbb', 'fedsol'];
  const base = (m) => (m = m.replace(/-w\d+$/, ''), m.startsWith('fedavg') ? 'fedavg' : m.startsWith('fedbb') ? 'fedbb' : m);
  const lineColor = (m) => css(base(m) === 'fedavg' ? '--method-fedavg' : `--method-${base(m)}-line`);
  const fillColor = (m) => css(base(m) === 'fedavg' ? '--method-fedavg' : `--method-${base(m)}-fill`);
  const nameOf = (m) => { const w = /-w(\d+)$/.exec(m); const k = w ? m.slice(0, w.index) : m; return (NAMES[k] || k) + (w ? ` (lebar ${w[1]})` : ''); };
  const CLIENTS = { vm2: { name: 'PTB-XL', ds: 'ptbxl', token: '--client-ptbxl', pt: 'circle' }, vm3: { name: 'Chapman-Shaoxing', ds: 'chapman', token: '--client-chapman', pt: 'rect' }, vm4: { name: 'G12EC', ds: 'g12ec', token: '--client-g12ec', pt: 'triangle' } };
  const CLASSES = ['IAVB', 'AF', 'AFL', 'Brady', 'CRBBB', 'IRBBB', 'LAnFB', 'LAD', 'LBBB', 'LQRSV', 'NSIVCB', 'PR', 'PAC', 'PVC', 'LPR', 'LQT', 'QAb', 'RAD', 'SA', 'SB', 'NSR', 'STach', 'TAb', 'TInv'];

  const S = { curveSeed: (() => { try { return localStorage.getItem('ecg_fl_curve_seed') || ''; } catch (e) { return ''; } })(), status: null, analysis: null, metric: 'f1', hidden: new Set(), dim: null, prev: null, charts: {}, hist: { vm1: { cpu: [], ram: [] }, vm2: { cpu: [], ram: [] }, vm3: { cpu: [], ram: [] }, vm4: { cpu: [], ram: [] } }, cmpView: 'acc', logSrc: 'server', histOpen: false, runs: [] };

  /* ---------- tema ---------- */
  function setTheme(t) {
    document.documentElement.dataset.theme = t;
    try { localStorage.setItem('ecg_fl_theme_ds', t); } catch (e) {}
    $('#btnTheme use').setAttribute('href', t === 'dark' ? '#i-sun' : '#i-moon');
    rebuildCharts();
  }
  // ikon bulan (sprite hanya berisi matahari; bulan ditambahkan di sini agar sprite tetap satu)
  (function addMoon() {
    const sym = document.createElementNS('http://www.w3.org/2000/svg', 'symbol');
    sym.id = 'i-moon'; sym.setAttribute('viewBox', '0 0 24 24');
    sym.innerHTML = '<path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/>';
    $('svg.sr-only').appendChild(sym);
  })();

  /* ---------- tema grafik (satu fungsi) ---------- */
  function applyChartTheme() {
    const C = Chart.defaults;
    C.font.family = "'Space Mono', monospace"; C.font.size = 12; C.color = css('--ink-muted'); C.borderColor = css('--subtle');
    C.elements.line.borderWidth = 2.5; C.elements.line.tension = 0;
    C.elements.point.radius = 0; C.elements.point.hoverRadius = 5;
    C.elements.bar.borderWidth = 2; C.elements.bar.borderColor = css('--ink'); C.elements.bar.borderRadius = 0;
    C.plugins.legend.display = false;
    C.plugins.tooltip.enabled = false;
    // Ubah properti, jangan ganti objeknya: mengganti Chart.defaults.animation membuat animasi warna kehilangan
    // tipe 'color' -> "this._fn is not a function" -> animator Chart.js berhenti dan grafik lain tidak tergambar.
    if (reduceMotion) C.animation.duration = 0; else { C.animation.duration = 400; C.animation.easing = 'easeOutQuart'; }
    C.maintainAspectRatio = false; C.responsive = true; C.locale = 'id-ID';
  }
  const axis = (title, extra = {}) => ({
    border: { color: css('--ink'), width: 2 },
    grid: { color: css('--subtle'), lineWidth: 1, drawTicks: false },
    ticks: { padding: 8 },
    title: { display: !!title, text: title, color: css('--ink'), font: { family: "'Space Grotesk', sans-serif", size: 12, weight: '700' } },
    ...extra
  });
  // tooltip eksternal berbentuk kartu .tip
  function externalTip(ctx) {
    const { chart, tooltip } = ctx;
    const wrap = chart.canvas.parentNode;
    let el = $('.tip', wrap);
    if (!el) { el = document.createElement('div'); el.className = 'tip'; wrap.appendChild(el); }
    if (tooltip.opacity === 0) { el.hidden = true; return; }
    const fmt = chart.config.options.tipFormat;   // opsi mentah: chart.options me-resolve fungsi sebagai opsi scriptable
    const lines = fmt ? fmt(tooltip.dataPoints || []) : (tooltip.body || []).flatMap((b) => b.lines);
    el.textContent = '';
    lines.forEach((l, i) => { const d = document.createElement(i === 0 ? 'b' : 'div'); d.textContent = l; if (i === 0) d.className = 'tip__title'; el.appendChild(d); });
    el.hidden = false;
    const x = Math.min(tooltip.caretX + 12, wrap.clientWidth - el.offsetWidth - 4);
    el.style.left = Math.max(4, x) + 'px'; el.style.top = Math.max(4, tooltip.caretY - el.offsetHeight - 8) + 'px';
  }
  const tipOpts = () => ({ enabled: false, external: externalTip });

  // label langsung di ujung kanan garis
  const endLabels = {
    id: 'endLabels',
    afterDatasetsDraw(chart) {
      const { ctx, chartArea } = chart; const items = [];
      chart.data.datasets.forEach((ds, i) => {
        if (!chart.isDatasetVisible(i)) return;
        let k = ds.data.length - 1; while (k >= 0 && ds.data[k] == null) k--;
        if (k < 0) return;
        const pt = chart.getDatasetMeta(i).data[k]; if (!pt) return;
        items.push({ y: pt.y, x: pt.x, text: ds.label, color: ds.__line, dim: ds.__dim });
      });
      items.sort((a, b) => a.y - b.y);
      for (let i = 1; i < items.length; i++) if (items[i].y - items[i - 1].y < 14) items[i].y = items[i - 1].y + 14;
      ctx.save(); ctx.font = `700 12px 'Space Grotesk', sans-serif`; ctx.textBaseline = 'middle';
      items.forEach((it) => { ctx.globalAlpha = it.dim ? 0.35 : 1; ctx.fillStyle = it.color; ctx.fillText(it.text, Math.max(it.x + 8, chartArea.right + 8), it.y); });
      ctx.restore();
    }
  };
  // garis vertikal putus-putus di round terbaik
  const bestLine = {
    id: 'bestLine',
    afterDatasetsDraw(chart, _a, o) {
      if (!o || o.index == null || o.index < 0 || !chart.isDatasetVisible(o.ds)) return;
      const pt = chart.getDatasetMeta(o.ds).data[o.index]; if (!pt) return;
      const { ctx, chartArea } = chart; ctx.save();
      ctx.setLineDash([6, 4]); ctx.strokeStyle = css('--ink-muted'); ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(pt.x, chartArea.top); ctx.lineTo(pt.x, chartArea.bottom); ctx.stroke(); ctx.restore();
    }
  };
  // titik, whisker, dan label nilai untuk grafik batang horizontal
  const dotPlot = {
    id: 'dotPlot',
    afterDatasetsDraw(chart, _a, o) {
      if (!o || !o.items) return;
      const { ctx, scales: { x }, chartArea } = chart; const meta = chart.getDatasetMeta(0);
      ctx.save();
      if (o.ref != null) { const rx = x.getPixelForValue(o.ref); ctx.setLineDash([6, 4]); ctx.strokeStyle = css('--ink-muted'); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(rx, chartArea.top); ctx.lineTo(rx, chartArea.bottom); ctx.stroke(); ctx.setLineDash([]); ctx.fillStyle = css('--ink-muted'); ctx.font = "500 12px 'Space Grotesk', sans-serif"; ctx.textAlign = 'left'; ctx.fillText('FedAvg', rx + 4, chartArea.top + 12); }
      o.items.forEach((it, i) => {
        const bar = meta.data[i]; if (!bar || it.value == null) return; const cy = bar.y; const px = x.getPixelForValue(it.value);
        ctx.setLineDash([]); ctx.strokeStyle = css('--ink'); ctx.lineWidth = 2;
        if (o.dots) {
          if (it.sd != null) { const a = x.getPixelForValue(it.value - it.sd), b = x.getPixelForValue(it.value + it.sd); ctx.beginPath(); ctx.moveTo(a, cy); ctx.lineTo(b, cy); ctx.moveTo(a, cy - 5); ctx.lineTo(a, cy + 5); ctx.moveTo(b, cy - 5); ctx.lineTo(b, cy + 5); ctx.stroke(); }
          (it.seeds || []).forEach((s) => { if (s == null) return; ctx.beginPath(); ctx.arc(x.getPixelForValue(s), cy, 3, 0, 7); ctx.fillStyle = css('--sheet'); ctx.fill(); ctx.stroke(); });
          ctx.beginPath(); ctx.arc(px, cy, 7, 0, 7); ctx.fillStyle = it.fill; ctx.fill(); ctx.stroke();
        }
        ctx.fillStyle = css('--ink'); ctx.font = "700 12px 'Space Mono', monospace"; ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
        const end = o.dots && it.sd != null ? x.getPixelForValue(it.value + it.sd) : px;
        ctx.fillText(it.text, Math.max(end, px) + 10, cy);
      });
      ctx.restore();
    }
  };
  function killChart(k) { if (S.charts[k]) { S.charts[k].destroy(); S.charts[k] = null; } }

  /* ============ HERO ============ */
  function setKpi(id, value, delta, deltaClass) {
    const el = $(id); const v = $('.kpi__value', el); const d = $('.kpi__delta', el);
    if (v.textContent !== value) { v.textContent = value; if (!reduceMotion && S.prev) { el.classList.remove('is-flash'); void el.offsetWidth; el.classList.add('is-flash'); } }
    d.textContent = delta || ''; d.className = 'kpi__delta' + (deltaClass ? ' kpi__delta--' + deltaClass : '');
  }
  const bestOf = (arr, low = false) => { let bi = -1, bv = null; (arr || []).forEach((v, i) => { if (v == null) return; if (bv == null || (low ? v < bv : v > bv)) { bv = v; bi = i; } }); return [bi, bv]; };

  function renderHero(d) {
    // Tidak ada run berjalan -> penghitung kembali ke 0 / 0; ringkasan run terakhir pindah ke teks fase.
    const running = Boolean(d.is_running); const lastCur = d.current_round || 0; const lastTotal = d.total_rounds || 0;
    const cur = running ? lastCur : 0; const total = running ? (lastTotal || 30) : 0;
    const strat = (d.strategy || '').toLowerCase();
    $('#heroRound').textContent = `Round ${cur} / ${total}`;
    const badge = $('#heroBadge');
    badge.className = 'badge ' + (running ? 'badge--run' : 'badge--idle');
    $('#heroBadgeText').textContent = running ? 'Berjalan' : 'Standby';
    const bm = d.batch_methods || []; const bIdx = d.batch_index; const bTot = d.batch_total || bm.length; const multiSeed = (d.batch_seeds || []).length > 1;
    $('#heroMethod').textContent = !running ? '' : strat ? nameOf(strat) + (bTot > 1 && bIdx ? ` · ${multiSeed ? 'run' : 'metode'} ${bIdx}/${bTot}${multiSeed && d.batch_seed != null ? ` · seed ${d.batch_seed}` : ''}` : '') : '—';
    $('#heroPhase').textContent = running ? (d.phase || '') : strat && lastCur > 0
      ? `Run terakhir: ${nameOf(strat)} ${lastTotal && lastCur >= lastTotal ? 'selesai' : 'berhenti di round'} ${lastCur}/${lastTotal || '—'}` : 'Belum ada run berjalan';

    const m = d.metrics || {}; const [bi, bv] = bestOf(m.f1_macro);
    const cells = Math.max(1, total);   // satu sel kosong saat 0 / 0 agar tinggi bilah tetap
    const rounds = $('#rounds'); rounds.style.setProperty('--n', cells);
    if (rounds.children.length !== cells) rounds.replaceChildren(...Array.from({ length: cells }, () => document.createElement('i')));
    const bestRound = running && bi >= 0 ? (m.rounds || [])[bi] : null;
    Array.from(rounds.children).forEach((c, i) => {
      const r = i + 1; let cls = '';
      if (running && r < cur) cls = 'is-done';
      if (running && r === cur) cls = 'is-now';
      if (bestRound === r) cls = 'is-best';
      c.className = cls;
    });
    rounds.setAttribute('aria-label', `Round ${cur} dari ${total}`);

    const fa = ((d.strategy_comparison || {}).strategies || {}).fedavg; const [, faBest] = bestOf(fa && fa.f1_macro);
    let delta = '', dc = '';
    if (bv != null && faBest != null && strat && strat !== 'fedavg') { const df = bv - faBest; delta = `${sgn(df)} vs FedAvg`; dc = df >= 0 ? 'up' : 'down'; }
    setKpi('#kpiF1', bv != null ? nf(bv) : '—', delta, dc);
    setKpi('#kpiEta', running ? (d.eta_formatted || 'menghitung') : '—', running ? `berjalan ${d.elapsed_formatted || '—'}${d.batch_eta_formatted ? ' · batch ' + d.batch_eta_formatted : ''}` : '');
    setKpi('#kpiSpeed', d.speed_formatted || '—', '');
  }

  /* ============ KURVA UTAMA ============ */
  const METRIC = { f1: { key: 'f1_macro', title: 'Macro-F1 validasi per round', y: 'Macro-F1', low: false }, auroc: { key: 'auroc', title: 'AUROC validasi per round', y: 'AUROC', low: false }, loss: { key: 'val_loss', title: 'Loss validasi per round', y: 'Loss', low: true } };

  function renderChips() {
    const box = $('#methodChips'); if (box.children.length) return;
    CURVE_METHODS.forEach((m) => {
      const b = document.createElement('button'); b.type = 'button'; b.className = 'chip'; b.setAttribute('aria-pressed', 'true'); b.dataset.m = m;
      b.innerHTML = `<span class="chip__line${m === 'fedavg-sgd' ? ' chip__line--dash' : ''}"></span>${nameOf(m)}`; b.firstChild.style.setProperty('--c', lineColor(m));
      b.addEventListener('click', () => { const on = b.getAttribute('aria-pressed') !== 'true'; b.setAttribute('aria-pressed', String(on)); on ? S.hidden.delete(m) : S.hidden.add(m); renderCurve(); });
      b.addEventListener('mouseenter', () => { S.dim = m; applyDim(); }); b.addEventListener('mouseleave', () => { S.dim = null; applyDim(); });
      box.appendChild(b);
    });
  }
  function refreshChipColors() { $$('#methodChips .chip').forEach((b) => b.firstChild.style.setProperty('--c', lineColor(b.dataset.m))); }
  function applyDim() {
    const c = S.charts.curve; if (!c) return;
    c.data.datasets.forEach((ds) => { ds.__dim = S.dim != null && ds.__m !== S.dim; ds.borderColor = ds.__dim ? ds.__line + '59' : ds.__line; });
    c.update('none');
  }

  function renderCurve() {
    const d = S.status; if (!d) return; renderChips();
    const M = METRIC[S.metric]; const strats = (d.strategy_comparison || {}).strategies || {};
    let maxLen = 0; const series = [];
    CURVE_METHODS.forEach((m) => { const arr = (strats[m] || {})[M.key] || []; if (arr.some((v) => v != null)) { series.push({ m, arr, rounds: strats[m].rounds || [] }); maxLen = Math.max(maxLen, arr.length); } });
    const wrap = $('#curveWrap'); const has = series.length > 0; curveSeedOptions(d.strategy_comparison || {});
    $('#curveTitle').textContent = M.title;
    $('#curveDesc').textContent = has ? `Satu garis per metode, round terbaik ditandai lingkaran penuh` : 'Belum ada round yang selesai';
    const sc = d.strategy_comparison || {}; const off = CURVE_METHODS.filter((m) => (strats[m] || {}).mode === 'none').map(nameOf);
    const lv = CURVE_METHODS.filter((m) => (strats[m] || {}).mode === 'live').map(nameOf);
    $('#curveSource').textContent = sc.seed == null
      ? (has ? 'Run yang sedang berjalan atau run utama terbaru tiap metode, data validasi' : '')
      : `Seed ${sc.seed}: run sesuai pilihan di Bandingkan › Per seed (otomatis = terbaru)${lv.length ? ` · sedang berjalan: ${lv.join(', ')}` : ''}${off.length ? ` · tidak dipakai: ${off.join(', ')}` : ''}, data validasi`;
    $('#curveNote').textContent = has ? 'Garis putus-putus vertikal menandai round terbaik metode yang sedang berjalan.' : 'Mulai run untuk melihat kurvanya.';
    if (!has) { killChart('curve'); wrap.replaceChildren(Object.assign(document.createElement('canvas'), { id: 'curveChart' })); return; }
    if (!$('#curveChart')) wrap.replaceChildren(Object.assign(document.createElement('canvas'), { id: 'curveChart' }));
    const labels = Array.from({ length: maxLen }, (_, i) => i + 1);
    const active = (d.strategy || '').toLowerCase();
    const datasets = series.map(({ m, arr }) => {
      const [bi] = bestOf(arr, M.low); const line = lineColor(m);
      return { label: nameOf(m), data: arr, hidden: S.hidden.has(m), borderDash: m === 'fedavg-sgd' ? [6, 4] : [], borderColor: line, backgroundColor: line, __line: line, __m: m, __best: bi,
        pointRadius: (c) => (c.dataIndex === bi ? 6 : 0), pointBackgroundColor: line, pointBorderColor: css('--ink'), pointBorderWidth: 2 };
    });
    let act = datasets.findIndex((x) => (strats[x.__m] || {}).live); if (act < 0) act = datasets.findIndex((x) => x.__m === active);
    const opts = {
      layout: { padding: { right: innerWidth < 768 ? 72 : 96, top: 8 } }, interaction: { mode: 'index', intersect: false },
      plugins: { tooltip: tipOpts(), bestLine: { ds: Math.max(0, act), index: act >= 0 ? datasets[act].__best : -1 } },
      scales: { x: axis('Round'), y: axis(M.y, M.low ? { beginAtZero: false } : { min: 0, max: 1 }) },
      tipFormat: (pts) => { if (!pts.length) return []; const i = pts[0].dataIndex; const fa = pts.find((p) => p.dataset.__m === 'fedavg'); return [`Round ${i + 1}`, ...pts.map((p) => `${p.dataset.label}: ${nf(p.parsed.y)}${fa && p.dataset.__m !== 'fedavg' && p.parsed.y != null && fa.parsed.y != null ? ` (${sgn(p.parsed.y - fa.parsed.y)})` : ''}`)]; }
    };
    const c = S.charts.curve;
    if (c) { c.data.labels = labels; c.data.datasets = datasets; Object.assign(c.options.scales, opts.scales); c.options.plugins.bestLine = opts.plugins.bestLine; c.config.options.tipFormat = opts.tipFormat; c.update(); }
    else { S.charts.curve = new Chart($('#curveChart'), { type: 'line', data: { labels, datasets }, options: opts, plugins: [endLabels, bestLine] }); }
    $('#curveChart').setAttribute('aria-label', `${M.title}: ${series.map((s) => nameOf(s.m)).join(', ')}`);
    if (!$('#curveTableWrap').hidden) renderCurveTable(labels, datasets, M);
  }
  /* Pilihan sumber kurva: "Run terbaru" atau seed tertentu (run per metode mengikuti pemilih di Bandingkan). */
  function curveSeedOptions(sc) {
    const sel = $('#curveSeed'); const seeds = sc.seeds || []; const cur = S.curveSeed;
    const want = ['', ...seeds.map(String)]; if (cur !== '' && !want.includes(cur)) want.push(cur);
    const have = Array.from(sel.options).map((o) => o.value);
    if (want.join(',') !== have.join(',')) sel.innerHTML = want.map((v) => `<option value="${v}">${v === '' ? 'Run terbaru' : 'Seed ' + v}</option>`).join('');
    sel.value = cur;
  }
  function renderCurveTable(labels, datasets, M) {
    const w = $('#curveTableWrap'); const vis = datasets.filter((x) => !x.hidden);
    const best = vis.map((x) => bestOf(x.data, M.low)[0]);
    w.innerHTML = `<table class="table"><thead><tr><th>Round</th>${vis.map((x) => `<th class="r">${x.label}</th>`).join('')}</tr></thead><tbody>${labels.map((l, i) => `<tr><td class="num">${l}</td>${vis.map((x, j) => `<td class="r${best[j] === i ? ' is-best' : ''}">${nf(x.data[i])}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
  }

  /* ============ TOPOLOGI ============ */
  function sparkSvg(vals) {
    const v = vals.filter((x) => x != null); if (v.length < 2) return '<svg class="spark" viewBox="0 0 100 24" aria-hidden="true"></svg>';
    const pts = v.map((y, i) => `${((i / (v.length - 1)) * 100).toFixed(1)} ${(22 - (Math.min(100, y) / 100) * 20).toFixed(1)}`);
    return `<svg class="spark" viewBox="0 0 100 24" preserveAspectRatio="none" aria-hidden="true"><path d="M${pts.join(' L')}"/></svg>`;
  }
  function nodeHtml(name, status, kind, h, cpu, ram) {
    const cls = kind === 'run' ? 'badge--run' : kind === 'ok' ? 'badge--ok' : kind === 'fail' ? 'badge--fail' : 'badge--idle';
    return `<div class="node__top"><span class="node__name">${name}</span><span class="badge ${cls}"><span class="dot"></span>${status}</span></div>
      <div class="node__meta"><span class="small muted">CPU</span>${sparkSvg(h.cpu)}<span class="num small">${cpu == null ? '—' : nf(cpu, 0) + ' %'}</span>
      <span class="small muted">RAM</span>${sparkSvg(h.ram)}<span class="num small">${ram == null ? '—' : nf(ram, 1) + ' %'}</span></div>`;
  }
  // Elemen topologi dibuat sekali lalu diperbarui di tempat, agar animasi CSS tidak terulang dari awal tiap polling.
  function topoSkeleton() {
    const box = $('#nodeClients'); if (box.children.length) return;
    box.innerHTML = '<i class="pkt" aria-hidden="true"></i><i class="pkt" aria-hidden="true"></i><i class="pkt" aria-hidden="true"></i>' +
      ['vm2', 'vm3', 'vm4'].map((k) => `<div class="node node--client" data-k="${k}" style="--c:var(${CLIENTS[k].token})"><div class="node__body"></div>
        <div class="node__bar" aria-hidden="true"><i></i></div><p class="node__step small muted"></p></div>`).join('');
  }
  function renderTopo(d) {
    const push = (k, cpu, ram) => { const h = S.hist[k]; h.cpu.push(cpu); h.ram.push(ram); if (h.cpu.length > 60) { h.cpu.shift(); h.ram.shift(); } };
    topoSkeleton();
    const ph = d.is_running ? d.phase_index : 0;
    const sv = d.server_node || {}; push('vm1', sv.cpu_percent, sv.ram_percent);
    const srv = $('#nodeServer');
    srv.innerHTML = nodeHtml('VM 1 · Server', d.is_running ? (ph === 3 ? 'Menggabungkan' : 'Berjalan') : 'Online', d.is_running ? 'run' : 'ok', S.hist.vm1, sv.cpu_percent, sv.ram_percent);
    srv.classList.toggle('is-agg', ph === 3);
    const cl = d.clients || {};
    ['vm2', 'vm3', 'vm4'].forEach((k) => {
      const c = cl[k] || {}; push(k, c.cpu_percent, c.ram_percent);
      const node = $(`#nodeClients .node[data-k="${k}"]`);
      const training = c.status === 'training' || c.status === 'evaluating';
      const st = c.status === 'evaluating' ? ['Evaluasi', 'run'] : c.status === 'training' ? ['Melatih', 'run'] : c.status === 'online' ? ['Online', 'ok'] : ['Terputus', 'fail'];
      $('.node__body', node).innerHTML = nodeHtml(`${k.toUpperCase().replace('VM', 'VM ')} · ${CLIENTS[k].name}`, st[0], st[1], S.hist[k], c.cpu_percent, c.ram_percent);
      const tb = c.total_batches || 0; const pct = training && tb ? Math.min(100, (100 * (c.batch || 0)) / tb) : 0;
      node.classList.toggle('is-train', training); node.classList.toggle('is-off', c.status === 'offline' || !c.status);
      $('.node__bar i', node).style.width = (training ? Math.max(pct, 4) : 0) + '%';
      $('.node__step', node).textContent = training ? (tb ? `Batch ${c.batch || 0} / ${tb}` : 'Menyiapkan data') : (d.is_running && c.status === 'online' ? (ph === 1 ? 'Menerima model global' : ph === 3 ? 'Bobot dikirim ke server' : 'Selesai, menunggu client lain') : '');
    });
    const topo = $('#topo'); topo.classList.toggle('is-down', ph === 1); topo.classList.toggle('is-up', ph === 3); topo.classList.toggle('is-train', ph === 2);
    // ujung batang vertikal = tengah kartu client terakhir
    const last = $('#nodeClients .node:last-of-type'); if (last) $('#nodeClients').style.setProperty('--trunk-end', `${last.offsetTop + last.offsetHeight / 2}px`);
    $('#topoDesc').textContent = ph === 1 ? 'Server mengirim model global ke client' : ph === 2 ? 'Client melatih dengan data lokal' : ph === 3 ? 'Client mengirim bobot, server menggabungkan' : 'Garis bergerak hanya saat data dikirim';
  }

  /* ============ PERBANDINGAN ============ */
  // Filter Bandingkan: disimpan sebagai pengecualian, sehingga seed/metode baru otomatis ikut.
  const CF_KEY = 'ecg_fl_cmp_filter';
  S.cf = (() => { try { return { exclSeeds: [], exclMethods: [], rounds: null, width: null, metric: 'f1', complete: true, ...JSON.parse(localStorage.getItem(CF_KEY) || '{}') }; } catch (e) { return { exclSeeds: [], exclMethods: [], rounds: null, width: null, metric: 'f1', complete: true }; } })();
  const saveCf = () => { try { localStorage.setItem(CF_KEY, JSON.stringify(S.cf)); } catch (e) {} };
  async function loadAnalysis() {
    const cf = S.cf; const av = (S.analysis && S.analysis.available) || {}; const q = new URLSearchParams();
    if (cf.width != null) q.set('width', cf.width); if (cf.rounds != null) q.set('rounds', cf.rounds);
    if (cf.exclSeeds.length && av.seeds) { const s = av.seeds.filter((x) => !cf.exclSeeds.includes(x)); q.set('seeds', s.length ? s.join(',') : '-1'); }
    if (cf.exclMethods.length && av.methods) { const m = av.methods.filter((x) => !cf.exclMethods.includes(x)); q.set('methods', m.length ? m.join(',') : '-'); }
    q.set('complete', cf.complete ? '1' : '0');
    let r; try { r = await fetch('/api/analysis?' + q); } catch (e) { return; }
    if (!r.ok) { staleServer(r.status); return; }   // proses dasbor lama (belum di-restart) menolak query filter
    try { S.analysis = await r.json(); } catch (e) { return; }
    $('#cmpEmpty').classList.remove('is-stale');
    renderFilters(); renderCompare();
  }
  /* Server dasbor masih kode lama: jangan tampilkan angka yang mungkin tercampur run uji, beri tahu cara memperbaikinya. */
  function staleServer(code) {
    S.analysis = null; killChart('cmp');
    ['#cmpFilters', '#cmpChartWrap', '#cmpMultiples', '#cmpHeat', '#cmpSeed'].forEach((sel) => { $(sel).hidden = true; });
    const box = $('#cmpEmpty'); box.hidden = false; box.classList.add('is-stale');
    box.innerHTML = `<strong>Server dasbor masih versi lama (HTTP ${code}).</strong><span>Halaman sudah baru, tetapi proses server dasbor di VM1 belum di-restart sejak pembaruan. Bandingkan, filter, dan pemilih run aktif setelah restart. Restart menghentikan run yang sedang berjalan, jadi lakukan saat tidak ada run.</span><code>docker compose restart dashboard</code>`;
    $('#cmpTitle').textContent = 'Perbandingan belum tersedia'; $('#cmpNote').textContent = ''; $('#cmpSource').textContent = '';
  }
  function renderFilters() {
    const A = S.analysis; const av = A.available || {}; const f = A.filters || {}; const cf = S.cf;
    $('#cmpFilters').hidden = !(av.methods && av.methods.length);
    const opts = (sel, vals, cur, fmt) => { sel.innerHTML = vals.map((v) => `<option value="${v}">${fmt(v)}</option>`).join(''); sel.value = String(cur); };
    opts($('#fRounds'), av.rounds || [], f.rounds, (v) => `${v} round`);
    opts($('#fWidth'), av.widths || [], f.width, (v) => `${v}`);
    $('#fMetric').value = cf.metric; $('#fComplete').checked = cf.complete;
    const chipRow = (box, vals, excl, label, color) => {
      box.innerHTML = vals.map((v) => `<button type="button" class="chip" data-v="${v}" aria-pressed="${!excl.includes(v)}">${color ? `<span class="chip__line" style="--c:${color(v)}"></span>` : ''}${label(v)}</button>`).join('');
    };
    chipRow($('#fSeeds'), av.seeds || [], cf.exclSeeds, (v) => v);
    (f.dropped_seeds || []).forEach((sd) => { const b = $(`#fSeeds .chip[data-v="${sd}"]`); if (b) { b.classList.add('is-drop'); b.title = 'Tidak dipakai: belum ada di semua metode terpilih'; } });
    chipRow($('#fMethods'), av.methods || [], cf.exclMethods, nameOf, lineColor);
    const used = f.seeds || []; const drop = f.dropped_seeds || [];
    $('#fInfo').textContent = (used.length ? `Rata-rata ${used.length} seed (${used.join(', ')}) · ${f.rounds} round · lebar ${f.width}.` : 'Tidak ada run yang cocok dengan filter.') +
      (drop.length ? ` Seed ${drop.join(', ')} tidak dipakai karena belum ada di semua metode terpilih (matikan "Seed lengkap saja" untuk tetap memakainya).` : '');
  }
  function bindFilters() {
    const toggle = (box, key, num) => $(box).addEventListener('click', (e) => {
      const b = e.target.closest('.chip'); if (!b) return; const v = num ? Number(b.dataset.v) : b.dataset.v;
      const ex = S.cf[key]; const i = ex.indexOf(v); i >= 0 ? ex.splice(i, 1) : ex.push(v); saveCf(); loadAnalysis();
    });
    toggle('#fSeeds', 'exclSeeds', true); toggle('#fMethods', 'exclMethods', false);
    $('#fRounds').addEventListener('change', (e) => { S.cf.rounds = Number(e.target.value); saveCf(); loadAnalysis(); });
    $('#fWidth').addEventListener('change', (e) => { S.cf.width = Number(e.target.value); S.cf.rounds = null; saveCf(); loadAnalysis(); });
    $('#fMetric').addEventListener('change', (e) => { S.cf.metric = e.target.value; saveCf(); renderCompare(); });
    $('#fComplete').addEventListener('change', (e) => { S.cf.complete = e.target.checked; saveCf(); loadAnalysis(); });
  }
  function hbar(canvasId, items, o) {
    killChart('cmp'); const cv = $(canvasId);
    const x = o.x || { min: 0, max: 1 };
    S.charts.cmp = new Chart(cv, {
      type: 'bar',
      data: { labels: items.map((i) => i.label), datasets: [{ data: items.map((i) => i.value), backgroundColor: items.map((i) => (o.dots ? 'transparent' : i.fill)), borderWidth: o.dots ? 0 : 2, maxBarThickness: o.dots ? 28 : 26 }] },
      options: {
        indexAxis: 'y', layout: { padding: { right: 70 } },
        plugins: { tooltip: tipOpts(), dotPlot: { items, ref: o.ref, dots: o.dots } },
        scales: { x: axis(o.xTitle, { ...x }), y: { ...axis(), grid: { display: false }, ticks: { padding: 8, color: css('--ink'), font: { family: "'Space Grotesk', sans-serif", size: 12, weight: '500' } } } },
        tipFormat: (pts) => { const i = pts[0].dataIndex; return o.tip(items[i]); }
      },
      plugins: [dotPlot]
    });
  }
  function renderCompare() {
    const A = S.analysis; if (!A) return; const keys = A.order || [];
    const empty = !keys.length; $('#cmpEmpty').hidden = !empty; $('#cmpChartWrap').hidden = empty || ['client', 'class', 'seed'].includes(S.cmpView); $('#cmpSeed').hidden = empty || S.cmpView !== 'seed';
    $('#cmpMultiples').hidden = empty || S.cmpView !== 'client'; $('#cmpHeat').hidden = empty || S.cmpView !== 'class'; $('#cmpMethod').hidden = empty || S.cmpView !== 'class';
    if (empty) { $('#cmpNote').textContent = ''; $('#cmpSource').textContent = ''; return; }
    const M = A.methods; const au = S.cf.metric === 'auroc'; const MN = au ? 'AUROC' : 'Macro-F1';
    const mean = (k) => (au ? M[k].test_auroc_mean : M[k].test_f1_mean); const sdv = (k) => (au ? M[k].test_auroc_sd : M[k].test_f1_sd);
    const bySeed = (k) => (au ? M[k].test_auroc_by_seed : M[k].test_f1_by_seed) || [];
    const fa = M.fedavg ? mean('fedavg') : null; const used = (A.filters && A.filters.seeds) || [];
    $('#cmpSource').textContent = `Rata-rata ${used.length} seed (${used.join(', ') || '—'}), data uji, round dipilih dari validasi`;
    const v = S.cmpView;
    if (v === 'acc') {
      const items = keys.filter((k) => mean(k) != null).map((k) => ({ key: k, label: nameOf(k), value: mean(k), sd: sdv(k), seeds: M[k].n_runs > 1 ? bySeed(k) : [], fill: fillColor(k), text: nf(mean(k), 3) })).sort((a, b) => b.value - a.value);
      if (!items.length) { killChart('cmp'); $('#cmpTitle').textContent = `${MN} per metode`; $('#cmpNote').textContent = `Belum ada nilai ${MN} pada run yang cocok dengan filter.`; return; }
      const top = items[0];
      $('#cmpTitle').textContent = `${top.label} unggul dengan ${MN} uji ${nf(top.value, 3)}`;
      $('#cmpNote').textContent = 'Titik besar = rata-rata, titik kecil = tiap seed, garis = ± simpangan baku (jika ≥ 2 seed).';
      const lo = Math.min(...items.map((i) => Math.min(i.value - (i.sd || 0), ...i.seeds.filter((x) => x != null)))), hi = Math.max(...items.map((i) => Math.max(i.value + (i.sd || 0), ...i.seeds.filter((x) => x != null))));
      const xr = { min: Math.max(0, Math.floor((lo - 0.03) * 20) / 20), max: Math.min(1, Math.ceil((hi + 0.03) * 20) / 20) };   // titik tidak butuh nol; zoom ke rentang data
      hbar('#cmpChart', items, { dots: true, ref: fa, x: xr, xTitle: `${MN} (data uji)`, tip: (i) => [i.label, `${MN}: ${nf(i.value)}${i.sd != null ? ' ± ' + nf(i.sd) : ''}`, au ? `Macro-F1: ${nf(M[i.key].test_f1_mean)}` : `AUROC: ${nf(M[i.key].test_auroc_mean)}`, `Seed: ${M[i.key].seeds.join(', ')}`] });
    } else if (v === 'delta') {
      if (fa == null) { killChart('cmp'); $('#cmpTitle').textContent = 'Selisih terhadap FedAvg'; $('#cmpNote').textContent = 'Butuh run FedAvg yang selesai sebagai acuan (aktifkan FedAvg di filter Metode).'; return; }
      const items = keys.filter((k) => k !== 'fedavg' && mean(k) != null).map((k) => { const dv = mean(k) - fa; return { key: k, label: nameOf(k), value: dv, fill: dv >= 0 ? css('--status-ok') : css('--status-fail'), text: sgn(dv) }; }).sort((a, b) => b.value - a.value);
      const mx = Math.max(0.05, ...items.map((i) => Math.abs(i.value))) * 1.2;
      $('#cmpTitle').textContent = `Selisih ${MN} uji terhadap FedAvg`;
      $('#cmpNote').textContent = 'Batang ke kanan lebih baik daripada FedAvg, ke kiri lebih buruk. Tanda wajib dibaca bersama selisih antar seed.';
      hbar('#cmpChart', items, { x: { min: -mx, max: mx }, xTitle: `Selisih ${MN}`, tip: (i) => [i.label, `Selisih: ${sgn(i.value)}`] });
    } else if (v === 'time' || v === 'comm') {
      const val = (k) => (v === 'time' ? M[k].sec_per_round : (() => { const c = M[k].comm; const f = (a) => { const z = (a || []).filter((x) => x != null); return z.length ? z.reduce((p, q) => p + q, 0) / z.length : null; }; const u = f(c.up_mib), dn = f(c.down_mib); return u == null && dn == null ? null : (u || 0) + (dn || 0); })());
      const items = keys.map((k) => ({ key: k, label: nameOf(k), value: val(k), fill: fillColor(k) })).filter((i) => i.value != null).sort((a, b) => b.value - a.value);
      items.forEach((i) => { i.text = v === 'time' ? `${nf(i.value, 1)} s` : `${nf(i.value, 1)} MiB`; });
      const mx = Math.max(1, ...items.map((i) => i.value)) * 1.1;
      $('#cmpTitle').textContent = v === 'time' ? 'Waktu per round tiap metode' : 'Data yang dikirim per round (unduh + unggah, 3 client)';
      $('#cmpNote').textContent = v === 'time' ? 'Rata-rata durasi satu round, dalam detik.' : '1 MiB = 1.048.576 byte. FedBN lebih kecil (tanpa BatchNorm); SCAFFOLD sekitar dua kali lipat.';
      if (!items.length) { killChart('cmp'); $('#cmpNote').textContent = 'Belum ada data pada run yang selesai.'; return; }
      hbar('#cmpChart', items, { x: { min: 0, max: mx }, xTitle: v === 'time' ? 'Detik per round' : 'MiB per round', ref: (() => { const f = items.find((i) => i.key === 'fedavg'); return f ? f.value : null; })(), tip: (i) => [i.label, i.text] });
    } else if (v === 'seed') { renderSeedTable(keys, M, au, MN); }
    else if (v === 'client') { renderMultiples(keys, M); }
    else if (v === 'class') { renderHeat(keys); }
    $('#cmpChart').setAttribute('aria-label', $('#cmpTitle').textContent);
  }
  /* Tabel metode x seed: nilai tiap seed, rata-rata ± SD, dan selisih BERPASANGAN terhadap FedAvg
     (seed yang sama dikurangkan dulu, baru dirata-rata) beserta jumlah seed yang menang. */
  function renderSeedTable(keys, M, au, MN) {
    const val = (k) => { const m = M[k]; const arr = (au ? m.test_auroc_by_seed : m.test_f1_by_seed) || []; const o = {}; (m.seeds || []).forEach((s, i) => { o[s] = arr[i]; }); return o; };
    const stat = (xs) => { const z = xs.filter((x) => x != null); if (!z.length) return [null, null, 0]; const mu = z.reduce((a, b) => a + b, 0) / z.length; const sd = z.length > 1 ? Math.sqrt(z.reduce((a, b) => a + (b - mu) ** 2, 0) / (z.length - 1)) : null; return [mu, sd, z.length]; };
    const seeds = [...new Set(keys.flatMap((k) => M[k].seeds || []))].filter((s) => s != null).sort((a, b) => a - b);
    const fa = M.fedavg ? val('fedavg') : null;
    const rows = keys.map((k) => {
      const v = val(k); const [mu, sd] = stat(seeds.map((s) => v[s]));
      let d = null;
      if (fa && k !== 'fedavg') { const ps = seeds.filter((s) => v[s] != null && fa[s] != null); const ds = ps.map((s) => v[s] - fa[s]); const [dm, dsd, n] = stat(ds); d = { dm, dsd, n, win: ds.filter((x) => x > 0).length }; }
      return { k, v, mu, sd, d };
    }).filter((r) => r.mu != null).sort((a, b) => b.mu - a.mu);
    const best = {}; seeds.forEach((s) => { best[s] = Math.max(...rows.map((r) => (r.v[s] == null ? -Infinity : r.v[s]))); });
    const bestMu = rows.length ? rows[0].mu : null;
    $('#cmpTitle').textContent = `${MN} uji tiap seed dan rata-ratanya`;
    $('#cmpNote').textContent = 'Kuning = nilai tertinggi di kolom itu. Selisih vs FedAvg dihitung berpasangan: tiap seed dikurangi FedAvg pada seed yang sama, lalu dirata-rata (± SD antar seed). "Menang" = jumlah seed yang lebih tinggi daripada FedAvg.';
    const cell = (x, isBest) => `<td class="r${isBest ? ' is-best' : ''}">${nf(x, 3)}</td>`;
    let h = `<table class="table" aria-label="${MN} per seed"><thead><tr><th>Metode</th>${seeds.map((s) => `<th class="r">Seed ${s}</th>`).join('')}<th class="r">Rata-rata ± SD</th><th class="r">Selisih vs FedAvg</th><th class="r">Menang</th></tr></thead><tbody>`;
    rows.forEach((r) => {
      const dTxt = r.k === 'fedavg' ? 'acuan' : r.d && r.d.n ? `${sgn(r.d.dm)}${r.d.dsd != null ? ' ± ' + nf(r.d.dsd, 3) : ''}` : '—';
      const wTxt = r.k === 'fedavg' ? '—' : r.d && r.d.n ? `${r.d.win}/${r.d.n}` : '—';
      h += `<tr><td>${nameOf(r.k)}</td>${seeds.map((s) => cell(r.v[s], r.v[s] != null && r.v[s] === best[s])).join('')}<td class="r${r.mu === bestMu ? ' is-best' : ''}">${nf(r.mu, 3)}${r.sd != null ? ' ± ' + nf(r.sd, 3) : ''}</td><td class="r">${dTxt}</td><td class="r">${wTxt}</td></tr>`;
    });
    $('#cmpSeed').innerHTML = (rows.length ? h + '</tbody></table>' : `<p class="small muted">Belum ada nilai ${MN} pada run yang cocok dengan filter.</p>`) + runPicker();
  }
  /* Pemilih run per (metode, seed): otomatis = run terbaru; bisa dipin ke run tertentu atau dikecualikan.
     Disimpan di server (results/analysis_selection.json), jadi berlaku di semua browser. */
  function runPicker() {
    const C = (S.analysis && S.analysis.candidates) || []; if (!C.length) return '';
    const when = (t) => (t ? new Date(t * 1000).toLocaleString('id-ID', { dateStyle: 'short', timeStyle: 'short' }) : '—');
    const lr = (r) => (r.lr != null ? `lr ${r.lr}${r.optimizer ? ' ' + r.optimizer : ''}` : '');
    const multi = C.filter((c) => c.runs.length > 1 || c.mode !== 'auto').length;
    let h = `<details class="picker"${S.pickerOpen ? ' open' : ''}><summary>Pilih run yang dipakai tiap seed <span class="muted">(${multi} sel punya lebih dari satu run atau sudah diatur)</span></summary><div class="picker__grid">`;
    C.forEach((c) => {
      const cur = c.mode === 'auto' ? '' : c.mode === 'none' ? 'none' : c.chosen;
      const latest = c.runs[0];
      const opt = (v, t) => `<option value="${v}"${v === cur ? ' selected' : ''}>${t}</option>`;
      h += `<label class="picker__row${c.mode !== 'auto' ? ' is-set' : ''}"><span>${nameOf(c.label)} · seed ${c.seed ?? '—'}</span><select class="input" data-pick="${c.label}|${c.seed}">`
        + opt('', `Otomatis: terbaru (${latest.run_id})`)
        + c.runs.map((r) => opt(r.run_id, `${lr(r)} · F1 ${nf(r.test_f1, 3)} · ${r.run_id} · ${when(r.started_at)}`)).join('')
        + opt('none', 'Jangan dipakai') + '</select></label>';
    });
    return h + '</div><p class="small muted">Pilihan disimpan di server dan langsung dipakai semua tab Bandingkan. "Jangan dipakai" membuang sel itu; dengan "Seed lengkap saja", seed tersebut ikut terbuang untuk semua metode.</p></details>';
  }
  async function pickRun(e) {
    const el = e.target.closest('[data-pick]'); if (!el) return;
    const [label, seed] = el.dataset.pick.split('|'); S.pickerOpen = true; el.disabled = true;
    try {
      const r = await fetch('/api/analysis/select', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ label, seed: seed === 'null' ? null : Number(seed), run_id: el.value || null }) });
      if (!r.ok) throw new Error((await r.json()).message || r.status);
      toast('Pilihan run disimpan', `${nameOf(label)} · seed ${seed}: ${el.value === 'none' ? 'tidak dipakai' : el.value || 'otomatis (terbaru)'}`);
    } catch (err) { toast('Gagal menyimpan pilihan', String(err.message || err)); }
    loadAnalysis();
  }
  function renderMultiples(keys, M) {
    $('#cmpTitle').textContent = 'Client mana yang tertinggal'; $('#cmpNote').textContent = 'Macro-F1 uji per client dengan skala sama (0 sampai 1). Bentuk penanda berbeda tiap client.';
    const box = $('#cmpMultiples'); Object.keys(S.charts).filter((k) => k.startsWith('mul')).forEach(killChart); box.replaceChildren();
    ['vm2', 'vm3', 'vm4'].forEach((k) => {
      const c = CLIENTS[k]; const sec = document.createElement('div'); sec.innerHTML = `<h3 class="label">${c.name}</h3><div class="chart chart--sm"><canvas></canvas></div>`; box.appendChild(sec);
      const items = keys.map((m) => ({ label: nameOf(m), v: (M[m].client_test_f1 || {})[c.ds] })).filter((i) => i.v != null).sort((a, b) => b.v - a.v);
      S.charts['mul' + k] = new Chart($('canvas', sec), {
        type: 'line', data: { labels: items.map((i) => i.label), datasets: [{ data: items.map((i) => i.v), showLine: false, pointStyle: c.pt, pointRadius: 7, pointBackgroundColor: css(c.token), pointBorderColor: css('--ink'), pointBorderWidth: 2 }] },
        options: { indexAxis: 'y', layout: { padding: { right: 8 } }, plugins: { tooltip: tipOpts() }, scales: { x: axis('', { min: 0, max: 1 }), y: { ...axis(), grid: { display: false }, ticks: { color: css('--ink'), padding: 8, font: { family: "'Space Grotesk', sans-serif", size: 12 } } } }, tipFormat: (p) => [p[0].label, `Macro-F1: ${nf(p[0].parsed.x)}`] }
      });
    });
  }
  function renderHeat(keys) {
    const A = S.analysis; const sel = $('#cmpMethod'); const keep = sel.value;
    sel.innerHTML = keys.map((k) => `<option value="${k}">${nameOf(k)}</option>`).join(''); if (keep && keys.includes(keep)) sel.value = keep;
    const m = A.methods[sel.value || keys[0]]; const ds = ['ptbxl', 'chapman', 'g12ec'].filter((d) => m.per_class_f1[d]);
    $('#cmpTitle').textContent = `Kelas yang gagal dikenali oleh ${nameOf(sel.value || keys[0])}`; $('#cmpNote').textContent = 'F1 per kelas pada data uji. Garis diagonal = tidak ada sampel positif di data uji client itu.';
    const heat = $('#cmpHeat'); const names = { ptbxl: 'PTB-XL', chapman: 'Chapman', g12ec: 'G12EC' };
    let h = `<div class="heat" style="--cols:${ds.length}"><div></div>${ds.map((d) => `<div class="heat__h">${names[d]}</div>`).join('')}`;
    CLASSES.forEach((c) => { h += `<div class="heat__r">${c}</div>`; ds.forEach((d) => { const val = m.per_class_f1[d][c]; if (val == null) { h += '<div class="heat__c is-na" title="Tidak ada sampel positif">—</div>'; return; } const lv = val < 0.125 ? 0 : val < 0.375 ? 1 : val < 0.625 ? 2 : val < 0.875 ? 3 : 4; h += `<div class="heat__c" data-h="${lv}" title="${names[d]} · ${c}: F1 ${nf(val, 3)}">${nf(val, 2)}</div>`; }); });
    heat.innerHTML = h + '</div>';
  }

  /* ============ DATA (halaman Tentang) ============ */
  function renderData(k = $('#dataTabs [aria-selected="true"]').dataset.client) {
    const d = S.status; killChart('data'); const note = $('#dataNote');
    const prof = d && d.clients && d.clients[k] && d.clients[k].class_profile; if (!prof) { note.textContent = 'Profil kelas belum tersedia.'; return; }
    const rows = [...(prof.top_classes || []), ...(prof.minority_classes || [])].sort((a, b) => b.count - a.count);
    note.textContent = `${nf(prof.total_samples, 0)} rekaman. ${prof.non_iid_type}: ${prof.non_iid_desc}`;
    S.charts.data = new Chart($('#dataChart'), {
      type: 'bar', data: { labels: rows.map((r) => r.code), datasets: [{ data: rows.map((r) => r.count), backgroundColor: css(CLIENTS[k].token) }] },
      options: { indexAxis: 'y', plugins: { tooltip: tipOpts() }, scales: { x: axis('Rekaman'), y: { ...axis(), grid: { display: false }, ticks: { autoSkip: false, color: css('--ink'), font: { family: "'Space Mono', monospace", size: 12 } } } }, tipFormat: (p) => { const r = rows[p[0].dataIndex]; return [r.name || r.code, `${nf(r.count, 0)} rekaman (${nf(r.pct, 1)} %)`]; } }
    });
  }

  /* ============ RIWAYAT ============ */
  async function loadRuns() {
    try { S.runs = (await (await fetch('/api/runs')).json()).runs || []; } catch (e) { return; }
    const sel = $('#histMethod'); const keep = sel.value; const ms = [...new Set(S.runs.map((r) => r.strategy))];
    sel.innerHTML = '<option value="all">Semua metode</option>' + ms.map((m) => `<option value="${m}">${nameOf(m)}</option>`).join(''); if (ms.includes(keep)) sel.value = keep;
    renderRuns();
  }
  function renderRuns() {
    const fm = $('#histMethod').value, fs = $('#histStatus').value;
    const rows = S.runs.filter((r) => (fm === 'all' || r.strategy === fm) && (fs === 'all' || r.status === fs));
    const stat = { completed: ['ok', 'Selesai'], running: ['run', 'Berjalan'], interrupted: ['idle', 'Dihentikan'], failed: ['fail', 'Gagal'], incomplete: ['idle', 'Tidak lengkap'] };
    $('#histRows').innerHTML = rows.length ? rows.map((r) => {
      const [c, t] = stat[r.status] || ['idle', r.status || '—']; const cfg = r.config || {}; const when = r.started_at ? new Date(r.started_at * 1000).toLocaleString('id-ID', { dateStyle: 'short', timeStyle: 'short' }) : '—';
      return `<tr><td class="num">${r.run_id}</td><td>${when}</td><td>${nameOf(r.strategy)}</td><td class="r">${cfg.seed ?? '—'}</td><td class="r">${r.rounds_done} / ${cfg.num_rounds ?? '—'}</td><td><span class="badge badge--${c}"><span class="dot"></span>${t}</span></td><td class="r">${nf(r.best_f1)}</td><td>${r.has_best_model ? `<a href="/api/download-model?run=${r.run_id}&tag=best">best.pt</a> · ` : ''}<a href="/api/download-metrics?run=${r.run_id}" target="_blank" rel="noopener">metrics.json</a></td></tr>`;
    }).join('') : '<tr><td colspan="8" class="muted">Belum ada run yang cocok dengan filter.</td></tr>';
  }

  /* ============ SHEET KONTROL ============ */
  const sheet = $('#sheet'), scrim = $('#scrim');
  function openSheet(open) { sheet.classList.toggle('is-open', open); scrim.classList.toggle('is-open', open); sheet.setAttribute('aria-hidden', String(!open)); if (open) $('#fStrategy').focus(); else setEditMode(null); }
  function syncFields() { const s = $('#fStrategy').value; $$('[data-for]', sheet).forEach((f) => { f.hidden = !(s === f.dataset.for || s === 'all'); }); seedInfo(); }
  /* Ringkasan ulangan: seed yang akan dijalankan dan jumlah run (seed x metode, urutan seed dulu) */
  function seedInfo() {
    const f = $('#runForm'); const custom = parseSeeds(f.elements.seeds.value); const s0 = Number(f.elements.seed.value) || 0; const n0 = Math.max(1, Math.min(10, Number(f.elements.repeats.value) || 1));
    const seeds = custom.length ? custom : Array.from({ length: n0 }, (_, i) => s0 + i); const n = seeds.length;
    f.elements.seed.disabled = f.elements.repeats.disabled = custom.length > 0;
    const m = $('#fStrategy').value === 'all' ? $$('#fStrategy option').filter((o) => o.value !== 'all').length : 1;
    const v = variantOf(formPayload()); const vt = v ? ` Varian ablasi: ${nameOf(v)}${v === 'fedbb-cbr-saja' && Number(f.elements.fedbb_alpha.value) === 0 ? ' (Alpha 0 tanpa PNB setara FedAvg)' : ''}. Run ablasi tidak masuk tabel utama.` : '';
    $('#fSeedInfo').textContent = ((n > 1 || m > 1 || custom.length ? `Seed: ${seeds.join(', ')}${custom.length ? ' (daftar khusus; seed awal dan ulangan diabaikan)' : ''} · total ${n * m} run${m > 1 ? ` (${m} metode × ${n} seed; semua metode seed ${seeds[0]} dulu, lalu seed berikutnya)` : ''}. Setup lain sama persis.` : '') + vt).trim();
  }
  async function startRun(e) {
    e.preventDefault(); if (S.editQ) { saveQueueItem(); return; } const payload = formPayload();
    try { const r = await fetch('/api/experiment/start', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) }); if (!r.ok) throw new Error((await r.json()).message || r.status); openSheet(false); toast('Run dimulai', `${methodOf(payload)} · ${payload.num_rounds} round${payload.repeats > 1 ? ` · ${payload.repeats} seed` : ''}`); poll(); }
    catch (err) { toast('Run gagal dimulai', String(err.message || err)); }
  }

  /* ============ ANTREAN RUN ============ */
  const parseSeeds = (v) => String(v || '').split(/[\s,;]+/).map((x) => x.trim()).filter((x) => /^\d+$/.test(x)).map(Number).slice(0, 10);
  const escH = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
  function formPayload() {
    const fe = $('#runForm'); const f = new FormData(fe); const num = (k) => Number(fe.elements[k].value);
    const p = { strategy: f.get('strategy'), num_rounds: num('num_rounds'), local_epochs: num('local_epochs'), batch_size: num('batch_size'), learning_rate: num('learning_rate'), learning_rate_sgd: num('learning_rate_sgd'), seed: num('seed'), repeats: num('repeats') || 1, optimizer: f.get('optimizer'), base_filters: num('base_filters'), proximal_mu: num('proximal_mu'), fedbb_alpha: num('fedbb_alpha'), fedbb_use_pnb: fe.elements.fedbb_use_pnb.checked, fedsol_rho: num('fedsol_rho'), active_clients: f.getAll('client') };
    const seeds = parseSeeds(fe.elements.seeds.value); if (seeds.length) { p.seeds = seeds; p.seed = seeds[0]; p.repeats = seeds.length; }
    return p;
  }
  function fillForm(p) {
    const fe = $('#runForm'); fe.reset();
    Object.entries(p || {}).forEach(([k, v]) => { const el = fe.elements[k]; if (el && !(el instanceof RadioNodeList) && k !== 'seeds' && el.type !== 'checkbox') el.value = v; });
    fe.elements.fedbb_use_pnb.checked = !(p && [false, 0, '0', 'false'].includes(p.fedbb_use_pnb));
    fe.elements.seeds.value = (p.seeds || []).join(', ');
    $$('input[name="client"]', fe).forEach((c) => { c.checked = !p.active_clients || p.active_clients.includes(c.value); });
    syncFields();
  }
  const seedsOf = (p) => (p.seeds && p.seeds.length ? p.seeds : Array.from({ length: Math.max(1, Math.min(10, Number(p.repeats) || 1)) }, (_, i) => Number(p.seed ?? 42) + i));
  /* Varian ablasi FedBB, sama dengan _analysis_label di server: PNB mati -> CBR saja; alpha 0 -> PNB saja */
  const variantOf = (p) => { if (p.strategy !== 'fedbb' && p.strategy !== 'all') return null; if ([false, 0, '0', 'false'].includes(p.fedbb_use_pnb)) return 'fedbb-cbr-saja'; if (Number(p.fedbb_alpha ?? 0.5) === 0) return 'fedbb-pnb-saja'; return null; };
  const methodOf = (p) => { const v = variantOf(p); return p.strategy === 'all' ? `Semua metode${v ? ` (FedBB: ${nameOf(v)})` : ''}` : nameOf(v || p.strategy || '—'); };
  const optOf = (p) => (p.strategy === 'scaffold' || p.optimizer === 'sgd' ? `SGD · ${p.learning_rate_sgd ?? 0.03}` : `Adam · ${p.learning_rate ?? 0.001}`);
  const clientsOf = (p) => (p.active_clients || ['vm2', 'vm3', 'vm4']).map((k) => (CLIENTS[k] || { name: k }).name).join(', ');
  const runsOf = (p) => seedsOf(p).length * (p.strategy === 'all' ? $$('#fStrategy option').filter((o) => o.value !== 'all').length : 1);
  function setEditMode(id) {
    S.editQ = id || null;
    $('#sheetTitle').textContent = id ? 'Ubah item antrean' : 'Mulai run baru';
    $('#btnStart').hidden = Boolean(id); $('#btnEnqueue').textContent = id ? 'Simpan perubahan' : 'Tambah ke antrean';
    if (S.queue) renderQueue(S.queue, true);
  }
  async function queueAct(action, extra) {
    try {
      const r = await fetch('/api/queue', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ action, ...extra }) });
      const j = await r.json().catch(() => null);
      if (!j) throw new Error(r.status === 404 ? 'server dasbor di VM1 belum di-restart sejak pembaruan (jalankan: docker compose restart dashboard)' : `HTTP ${r.status}`);
      if (!r.ok) throw new Error(j.message || r.status); renderQueue(j.queue, true); return j;
    }
    catch (err) { toast('Antrean gagal diubah', String(err.message || err)); return null; }
  }
  async function enqueue() {
    if (S.editQ) { saveQueueItem(); return; }
    const p = formPayload(); if (await queueAct('add', { params: p })) { openSheet(false); toast('Masuk antrean', `${methodOf(p)} · seed ${seedsOf(p).join(', ')}`); }
  }
  async function saveQueueItem() {
    const p = formPayload(); if (await queueAct('update', { id: S.editQ, params: p })) { openSheet(false); toast('Item antrean diubah', `${methodOf(p)} · seed ${seedsOf(p).join(', ')}`); }
  }
  function editQueueItem(id) {
    const it = ((S.queue || {}).items || []).find((x) => x.id === id); if (!it) return;
    fillForm(it.params); openSheet(true); setEditMode(id);
  }
  function renderQueue(q, force) {
    if (!$('#queueRows')) return;
    if (!q || !Array.isArray(q.items)) {   // server dasbor lama mengirim queue berupa list (atau tidak sama sekali)
      if (S.queueSig === 'stale') return; S.queueSig = 'stale'; S.queue = null;
      $('#queueDesc').textContent = 'Antrean belum aktif: server dasbor di VM1 masih versi lama.';
      const n = $('#queueNotice'); n.hidden = false; n.textContent = 'Restart server dasbor saat tidak ada run: cd /opt/ecg-fl-project && docker compose restart dashboard';
      $('#queueRows').innerHTML = '<tr><td colspan="9" class="muted">Tidak tersedia sampai server dasbor di-restart.</td></tr>';
      ['#btnQueuePause', '#btnQueueClear', '#btnQueueAdd', '#btnEnqueue'].forEach((x) => { $(x).disabled = true; }); return;
    }
    ['#btnQueueAdd', '#btnEnqueue'].forEach((x) => { $(x).disabled = false; });
    const sig = JSON.stringify(q) + (S.editQ || '');
    if (!force && sig === S.queueSig) return; S.queue = q; S.queueSig = sig;
    const items = q.items || [], cur = q.current, running = Boolean(S.status && S.status.is_running);
    $('#btnQueuePause').textContent = q.paused ? 'Lanjutkan' : 'Jeda'; $('#btnQueuePause').disabled = !items.length && !q.paused; $('#btnQueueClear').disabled = !items.length;
    const nRuns = items.reduce((a, it) => a + runsOf(it.params || {}), 0);
    $('#queueDesc').textContent = items.length
      ? `${items.length} item · ${nRuns} run menunggu. ${q.paused ? 'Antrean dijeda: tekan Lanjutkan untuk menjalankan.' : running ? 'Item pertama mulai otomatis setelah run yang berjalan selesai.' : 'Item pertama segera dimulai (jeda ±20 detik agar client siap).'}`
      : 'Antrean kosong. Isi form lalu pilih Tambah ke antrean.';
    const n = $('#queueNotice'); n.hidden = !q.notice; n.textContent = q.notice || '';
    const row = (p, i, status, acts, cls) => `<tr class="${cls || ''}"><td class="r">${i}</td><td>${status}</td><td>${escH(methodOf(p))}</td><td class="num">${escH(seedsOf(p).join(', '))}</td><td class="r">${escH(p.num_rounds ?? '—')}</td><td>${escH(optOf(p))}</td><td class="r">${escH(p.base_filters ?? 64)}</td><td>${escH(clientsOf(p))}</td><td>${acts}</td></tr>`;
    const btn = (act, id, label, title, dis) => `<button type="button" class="btn btn--ghost btn--sm" data-qact="${act}" data-qid="${escH(id)}" title="${title}" aria-label="${title}"${dis ? ' disabled' : ''}>${label}</button>`;
    let html = cur ? row(cur.params || {}, '▶', '<span class="badge badge--run"><span class="dot"></span>Berjalan</span>', '<span class="muted small">pakai Hentikan</span>', 'is-current') : '';
    html += items.map((it, i) => row(it.params || {}, i + 1, `<span class="badge badge--idle"><span class="dot"></span>${q.paused ? 'Dijeda' : i === 0 ? 'Berikutnya' : 'Menunggu'}</span>`,
      `<div class="queue__acts">${btn('up', it.id, '↑', 'Naikkan', i === 0)}${btn('down', it.id, '↓', 'Turunkan', i === items.length - 1)}${btn('edit', it.id, 'Ubah', 'Ubah setup dan seed')}${btn('dup', it.id, 'Salin', 'Gandakan item')}${btn('remove', it.id, 'Hapus', 'Keluarkan dari antrean')}</div>`, it.id === S.editQ ? 'is-editing' : '')).join('');
    $('#queueRows').innerHTML = html || '<tr><td colspan="9" class="muted">Tidak ada item di antrean.</td></tr>';
    const hist = q.history || []; $('#queueHist').hidden = !hist.length; $('#queueHistSum').textContent = `Riwayat antrean (${hist.length})`;
    const t = (x) => (x ? new Date(x * 1000).toLocaleString('id-ID', { dateStyle: 'short', timeStyle: 'short' }) : '—');
    $('#queueHistRows').innerHTML = hist.map((h) => `<tr><td>${escH(methodOf(h.params || {}))}</td><td class="num">${escH(seedsOf(h.params || {}).join(', '))}</td><td>${t(h.started_at)}</td><td>${t(h.finished_at)}</td><td>${escH(h.result || '—')}</td><td>${btn('requeue', h.id, 'Antrekan lagi', 'Masukkan lagi ke antrean')}</td></tr>`).join('');
  }
  async function onQueueClick(e) {
    const b = e.target.closest('[data-qact]'); if (!b) return; const id = b.dataset.qid, act = b.dataset.qact; const q = S.queue || {};
    if (act === 'up' || act === 'down') queueAct('move', { id, delta: act === 'up' ? -1 : 1 });
    else if (act === 'edit') editQueueItem(id);
    else if (act === 'remove') { if (confirm('Keluarkan item ini dari antrean?')) { if (S.editQ === id) openSheet(false); queueAct('remove', { id }); } }
    else if (act === 'dup') { const i = (q.items || []).findIndex((x) => x.id === id); if (i >= 0) queueAct('add', { params: q.items[i].params, position: i + 1 }); }
    else if (act === 'requeue') { const h = (q.history || []).find((x) => x.id === id); if (h) { await queueAct('add', { params: h.params }); toast('Masuk antrean lagi', methodOf(h.params || {})); } }
  }

  /* ============ LOG ============ */
  let logTimer = null;
  async function loadLog() { try { const j = await (await fetch('/api/logs?source=' + S.logSrc)).json(); const pre = $('#logPre'); const stick = pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 24; pre.textContent = j.logs; if (stick) pre.scrollTop = pre.scrollHeight; } catch (e) { /* abaikan */ } }
  function toggleLog(open) { const bar = $('#logbar'); bar.classList.toggle('is-open', open); $('#logHead').setAttribute('aria-expanded', String(open)); clearInterval(logTimer); if (open) { loadLog(); logTimer = setInterval(loadLog, 2500); } }

  /* ============ TOAST ============ */
  function toast(title, text) {
    const t = document.createElement('div'); t.className = 'toast'; const b = document.createElement('b'); b.textContent = title; t.appendChild(b); if (text) t.appendChild(document.createTextNode(text));
    const box = $('#toasts'); box.appendChild(t); while (box.children.length > 3) box.firstChild.remove();
    setTimeout(() => { t.classList.add('is-out'); setTimeout(() => t.remove(), 260); }, 4000);
  }

  /* ============ POLLING STATUS ============ */
  async function poll() {
    let d; try { const r = await fetch('/api/status' + (S.curveSeed !== '' ? '?curve_seed=' + encodeURIComponent(S.curveSeed) : '')); if (!r.ok) throw 0; d = await r.json(); } catch (e) { const b = $('#connBadge'); b.className = 'badge badge--fail'; $('#connText').textContent = 'Terputus'; return; }
    const prev = S.status; S.status = d; const running = Boolean(d.is_running);
    const b = $('#connBadge'); b.className = 'badge ' + (running ? 'badge--run' : 'badge--ok'); $('#connText').textContent = running ? 'Berjalan' : 'Online';
    $('#btnStop').hidden = !running; $('#btnStart').disabled = running;
    renderHero(d); renderCurve(); renderTopo(d); renderQueue(d.queue); if ($('#page-tentang').classList.contains('is-active') && !S.charts.data) renderData();
    if (prev) {
      if (!prev.is_running && running) toast('Run dimulai', `${nameOf((d.strategy || '').toLowerCase())} · ${d.total_rounds} round`);
      if (prev.is_running && !running) { const ok = (d.current_round || 0) >= (d.total_rounds || 1); toast(ok ? 'Run selesai' : 'Run berhenti', `${nameOf((d.strategy || '').toLowerCase())} · round ${d.current_round} dari ${d.total_rounds}`); loadRuns(); loadAnalysis(); }
      ['vm2', 'vm3', 'vm4'].forEach((k) => { const a = (prev.clients || {})[k], c = (d.clients || {})[k]; if (a && c && a.status !== c.status && (a.status === 'offline' || c.status === 'offline')) toast(`${CLIENTS[k].name} ${c.status === 'offline' ? 'terputus' : 'terhubung'}`); });
    }
    S.prev = true;
  }

  /* ============ ROUTER + TEMA GRAFIK ============ */
  function route() {
    const p = (location.hash || '#pantau').slice(1); const page = ['pantau', 'bandingkan', 'tentang'].includes(p) ? p : 'pantau';
    $$('.page').forEach((s) => s.classList.toggle('is-active', s.id === 'page-' + page));
    $$('.nav a').forEach((a) => (a.dataset.page === page ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current')));
    if (page === 'bandingkan') loadAnalysis(); if (page === 'tentang') renderData();
    window.scrollTo({ top: 0 });
  }
  function rebuildCharts() { applyChartTheme(); Object.keys(S.charts).forEach(killChart); refreshChipColors(); if (S.status) renderCurve(); if (S.analysis) renderCompare(); if ($('#page-tentang').classList.contains('is-active')) renderData(); }

  /* ---------- pasang event ---------- */
  function tabs(root, attr, cb) { $(root).addEventListener('click', (e) => { const t = e.target.closest('.tab'); if (!t) return; $$('.tab', $(root)).forEach((x) => x.setAttribute('aria-selected', String(x === t))); cb(t.dataset[attr]); }); }
  document.addEventListener('DOMContentLoaded', () => {
    let saved = 'light'; try { saved = localStorage.getItem('ecg_fl_theme_ds') || 'light'; } catch (e) {}
    document.documentElement.dataset.theme = saved; $('#btnTheme use').setAttribute('href', saved === 'dark' ? '#i-sun' : '#i-moon'); applyChartTheme();
    $('#btnTheme').addEventListener('click', () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark'));
    addEventListener('hashchange', route); route();
    tabs('#metricTabs', 'metric', (m) => { S.metric = m; renderCurve(); });
    tabs('#cmpTabs', 'view', (v) => { S.cmpView = v; renderCompare(); });
    tabs('#dataTabs', 'client', (k) => renderData(k));
    tabs('#logTabs', 'src', (s) => { S.logSrc = s; loadLog(); });
    $('#cmpMethod').addEventListener('change', renderCompare); bindFilters();
    $('#cmpSeed').addEventListener('change', pickRun);
    $('#curveSeed').addEventListener('change', (e) => { S.curveSeed = e.target.value; try { localStorage.setItem('ecg_fl_curve_seed', S.curveSeed); } catch (err) { /* abaikan */ } poll(); }); $('#cmpSeed').addEventListener('toggle', (e) => { if (e.target.matches('.picker')) S.pickerOpen = e.target.open; }, true);
    $('#btnCurveTable').addEventListener('click', () => { const w = $('#curveTableWrap'); w.hidden = !w.hidden; $('#curveWrap').hidden = !w.hidden; $('#btnCurveTable').textContent = w.hidden ? 'Lihat tabel' : 'Lihat grafik'; renderCurve(); });
    $('#btnOpenSheet').addEventListener('click', () => openSheet(true)); $$('[data-open-sheet]').forEach((b) => b.addEventListener('click', () => openSheet(true)));
    $('#btnCloseSheet').addEventListener('click', () => openSheet(false)); scrim.addEventListener('click', () => openSheet(false));
    addEventListener('keydown', (e) => { if (e.key === 'Escape') openSheet(false); });
    $('#fStrategy').addEventListener('change', syncFields); $('#runForm').addEventListener('input', (e) => { if (['seed', 'repeats', 'seeds', 'fedbb_alpha', 'fedbb_use_pnb'].includes(e.target.name)) seedInfo(); });
    $('#btnEnqueue').addEventListener('click', () => { if ($('#runForm').reportValidity()) enqueue(); });
    $('#btnQueueAdd').addEventListener('click', () => { setEditMode(null); openSheet(true); });
    $('#btnQueuePause').addEventListener('click', () => queueAct((S.queue || {}).paused ? 'resume' : 'pause'));
    $('#btnQueueClear').addEventListener('click', () => { if (confirm('Kosongkan semua item antrean? Run yang sedang berjalan tidak ikut dihentikan.')) { openSheet(false); queueAct('clear'); } });
    $('#panelQueue').addEventListener('click', onQueueClick); $('#runForm').addEventListener('reset', () => setTimeout(syncFields)); syncFields(); $('#runForm').addEventListener('submit', startRun);
    $('#btnStop').addEventListener('click', async () => { if (confirm('Hentikan run yang sedang berjalan?')) { await fetch('/api/experiment/stop', { method: 'POST' }); toast('Run dihentikan'); poll(); } });
    $('#btnReset').addEventListener('click', async () => { if (confirm('Reset konfigurasi dan status run?')) { await fetch('/api/experiment/reset', { method: 'POST' }); toast('Konfigurasi di-reset'); poll(); } });
    $('#logHead').addEventListener('click', () => toggleLog(!$('#logbar').classList.contains('is-open')));
    $('#logHead').addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); toggleLog(!$('#logbar').classList.contains('is-open')); } });
    $('#btnHistToggle').addEventListener('click', () => { S.histOpen = !S.histOpen; $('#histBody').hidden = !S.histOpen; $('#btnHistToggle').textContent = S.histOpen ? 'Sembunyikan' : 'Tampilkan'; $('#btnHistToggle').setAttribute('aria-expanded', String(S.histOpen)); });
    $('#histMethod').addEventListener('change', renderRuns); $('#histStatus').addEventListener('change', renderRuns);
    poll(); loadRuns(); setInterval(poll, 2500); setInterval(loadRuns, 30000); setInterval(() => { if ($('#page-bandingkan').classList.contains('is-active')) loadAnalysis(); }, 30000);
  });
})();
