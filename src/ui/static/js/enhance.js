/* Lapisan peningkatan UI: hero live, navigasi seksi, reveal, toast, penjelasan lipat, alat grafik.
   Membaca state.cachedStatusData yang sudah diisi app.js (tidak ada polling tambahan). */
(function () {
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
  const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  const cssv = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

  /* ---------- tinggi header -> offset sticky nav ---------- */
  function setHeaderHeight() {
    const h = $('#appHeader');
    if (h) document.documentElement.style.setProperty('--header-h', h.offsetHeight + 'px');
  }

  /* ---------- reveal saat scroll ---------- */
  function initReveal() {
    const els = $$('main .card, main .hero');
    if (reduce || !('IntersectionObserver' in window)) return;
    const io = new IntersectionObserver((entries) => {
      entries.forEach((e) => { if (e.isIntersecting) { e.target.classList.add('in'); io.unobserve(e.target); } });
    }, { rootMargin: '0px 0px -8% 0px', threshold: 0.04 });
    els.forEach((el, i) => {
      if (el.getBoundingClientRect().top < window.innerHeight) return;   // yang sudah terlihat tidak perlu animasi
      el.classList.add('reveal');
      el.style.transitionDelay = Math.min(i * 40, 160) + 'ms';
      io.observe(el);
    });
  }

  /* ---------- scroll-spy navigasi ---------- */
  function initNav() {
    const links = $$('#sectionNav a');
    const map = new Map(links.map((a) => [a.dataset.target, a]));
    const targets = links.map((a) => document.getElementById(a.dataset.target)).filter(Boolean);
    if (!('IntersectionObserver' in window)) return;
    const vis = new Map();
    const io = new IntersectionObserver((entries) => {
      entries.forEach((e) => vis.set(e.target.id, e.isIntersecting ? e.intersectionRatio : 0));
      let best = null, bestR = 0;
      vis.forEach((r, id) => { if (r > bestR) { bestR = r; best = id; } });
      if (best) links.forEach((a) => a.classList.toggle('active', a === map.get(best)));
    }, { rootMargin: '-120px 0px -45% 0px', threshold: [0, 0.1, 0.25, 0.5, 0.75, 1] });
    targets.forEach((t) => io.observe(t));
  }

  /* ---------- penjelasan bisa dilipat ---------- */
  function initExplainerToggle() {
    const card = $('#sectionExplainerGuide');
    if (!card) return;
    const hdrRight = $('.card-header > div:last-child', card);
    const btn = document.createElement('button');
    btn.type = 'button'; btn.className = 'explainer-toggle';
    btn.innerHTML = '<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><polyline points="18 15 12 9 6 15"/></svg><span></span>';
    const label = $('span', btn);
    const set = (collapsed) => {
      card.classList.toggle('is-collapsed', collapsed);
      label.textContent = collapsed ? 'Tampilkan panduan' : 'Sembunyikan panduan';
      btn.setAttribute('aria-expanded', String(!collapsed));
      try { localStorage.setItem('ecg_fl_explainer', collapsed ? 'closed' : 'open'); } catch (e) {}
    };
    btn.addEventListener('click', () => set(!card.classList.contains('is-collapsed')));
    if (hdrRight) hdrRight.appendChild(btn);
    let saved = null; try { saved = localStorage.getItem('ecg_fl_explainer'); } catch (e) {}
    set(saved === 'closed');   // kunjungan pertama: terbuka
  }

  /* ---------- toast ---------- */
  let stack;
  function toast(title, text, kind = '') {
    if (!stack) { stack = document.createElement('div'); stack.className = 'toast-stack'; stack.setAttribute('role', 'status'); document.body.appendChild(stack); }
    const t = document.createElement('div');
    t.className = 'toast ' + kind;
    t.innerHTML = `<div><b></b><span></span></div>`;
    $('b', t).textContent = title; $('span', t).textContent = text || '';
    stack.appendChild(t);
    while (stack.children.length > 4) stack.firstChild.remove();
    setTimeout(() => { t.classList.add('out'); setTimeout(() => t.remove(), 380); }, 5200);
  }
  window.uiToast = toast;

  /* ---------- hero live ---------- */
  const prev = { running: null, round: null, clients: {} };
  const shown = {};   // nilai angka terakhir per KPI (untuk count-up)

  function countTo(el, to, decimals, key) {
    if (to == null || Number.isNaN(to)) { el.textContent = '—'; shown[key] = null; return; }
    const from = shown[key] == null ? to : shown[key];
    shown[key] = to;
    if (reduce || from === to) { el.textContent = to.toFixed(decimals); return; }
    el.classList.remove('flash'); void el.offsetWidth; el.classList.add('flash');
    const t0 = performance.now(), dur = 700;
    const step = (t) => {
      const k = Math.min(1, (t - t0) / dur), e = 1 - Math.pow(1 - k, 3);
      el.textContent = (from + (to - from) * e).toFixed(decimals);
      if (k < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  function spark(svg, vals, goodUp = true) {
    const v = (vals || []).filter((x) => x != null);
    svg.innerHTML = '';
    if (v.length < 2) return;
    const W = 120, H = 34, pad = 3;
    const lo = Math.min(...v), hi = Math.max(...v), span = hi - lo || 1;
    const pts = v.map((y, i) => [pad + (i / (v.length - 1)) * (W - 2 * pad), H - pad - ((y - lo) / span) * (H - 2 * pad)]);
    const d = pts.map((p, i) => (i ? 'L' : 'M') + p[0].toFixed(1) + ' ' + p[1].toFixed(1)).join(' ');
    const ns = 'http://www.w3.org/2000/svg';
    const mk = (tag, attrs) => { const n = document.createElementNS(ns, tag); Object.entries(attrs).forEach(([k, a]) => n.setAttribute(k, a)); svg.appendChild(n); return n; };
    mk('path', { class: 'area', d: d + ` L ${W - pad} ${H} L ${pad} ${H} Z` });
    const line = mk('path', { class: 'line', d });
    try { line.style.setProperty('--len', Math.ceil(line.getTotalLength()) + 2); } catch (e) {}
    const last = pts[pts.length - 1];
    mk('path', { class: 'last', d: `M ${last[0].toFixed(1)} ${last[1].toFixed(1)} h0` });
  }

  function setKpi(id, series, opts) {
    const card = $(id); if (!card) return;
    const valEl = $('.kpi-value', card), dEl = $('.kpi-delta', card);
    const v = (series || []).filter((x) => x != null);
    if (!v.length) { valEl.textContent = '—'; dEl.textContent = ''; dEl.className = 'kpi-delta'; $('.spark', card).innerHTML = ''; shown[id] = null; return; }
    const shownVal = opts.pick ? opts.pick(v) : v[v.length - 1];
    countTo(valEl, shownVal, opts.dec || 4, id);
    if (v.length > 1) {
      const d = v[v.length - 1] - v[v.length - 2];
      const good = opts.goodUp ? d >= 0 : d <= 0;
      dEl.className = 'kpi-delta ' + (d === 0 ? '' : (good ? 'up' : 'down'));
      dEl.textContent = (d > 0 ? '▲ +' : d < 0 ? '▼ ' : '• ') + d.toFixed(4) + ' vs ronde lalu';
    } else { dEl.textContent = 'ronde pertama'; dEl.className = 'kpi-delta'; }
    spark($('.spark', card), v);
  }

  const STEP_NAMES = ['Standby', 'Broadcast model global', 'Latih lokal di klien', 'Agregasi di server', 'Evaluasi model global'];

  function renderHero() {
    const d = (typeof state !== 'undefined' && state.cachedStatusData) || null;
    const hero = $('#heroLive'); if (!hero || !d) return;
    const running = Boolean(d.is_running ?? (d.status === 'running'));
    const cur = d.current_round ?? 0, total = d.total_rounds ?? 40;
    const strat = (d.strategy || '').toUpperCase();
    hero.classList.toggle('is-running', running);

    $('#heroDot').classList.toggle('on', running);
    $('#heroTitle').textContent = running ? 'Pelatihan berjalan' : (cur > 0 && cur >= total ? 'Eksperimen selesai' : 'Standby');
    $('#heroStrat').textContent = strat || '—';
    $('#heroSub').textContent = running
      ? `${strat} · ronde ${cur} dari ${total}. ${d.phase || ''}`.trim()
      : (cur > 0 ? `Run terakhir: ${strat}, ${cur}/${total} ronde.` : 'Menunggu eksperimen dimulai. Atur parameter di bagian Kontrol lalu tekan Mulai.');

    // cincin progres
    const pct = total > 0 ? Math.min(1, cur / total) : 0;
    $('#ringFg').style.strokeDashoffset = String(364.4 * (1 - pct));
    $('#ringBig').innerHTML = `${cur}<span>/${total}</span>`;
    $('#ringSmall').textContent = `${Math.round(pct * 100)}% selesai`;

    // stepper fase
    const idx = running ? (d.phase_index ?? 0) : 0;
    $$('#heroStepper li').forEach((li) => {
      const n = Number(li.dataset.step);
      li.classList.toggle('active', idx === n);
      li.classList.toggle('done', idx > n);
    });

    // klien
    const cl = d.clients || {};
    $$('#heroClients .hc').forEach((el) => {
      const info = cl[el.dataset.k] || {};
      const st = info.status === 'training' ? 'training' : (info.status === 'online' ? 'online' : 'offline');
      el.dataset.s = st;
      let txt = info.status_label || (st === 'offline' ? 'Offline' : 'Online');
      let w = 0;
      if (st === 'training' && info.total_batches > 0) {
        w = Math.round((info.batch / info.total_batches) * 100);
        txt = `Latih · epoch ${info.epoch || 1}/${info.total_epochs || 1} · ${w}%`;
      }
      $('.hc-state', el).textContent = txt;
      $('.hc-bar i', el).style.width = w + '%';
    });

    // KPI dari seri metrik
    const m = d.metrics || {};
    const f1 = m.f1_macro || [], tf1 = m.test_f1_macro || [];
    setKpi('#kpiVal', f1, { goodUp: true, pick: (v) => Math.max(...v) });
    const fv = f1.filter((x) => x != null);
    const bi = fv.length ? f1.indexOf(Math.max(...fv)) : -1;
    setKpi('#kpiTest', tf1, { goodUp: true, pick: (v) => (bi >= 0 && tf1[bi] != null ? tf1[bi] : v[v.length - 1]) });
    setKpi('#kpiLoss', m.val_loss || [], { goodUp: false });

    const tk = $('#kpiTime');
    $('.kpi-value', tk).textContent = running ? (d.elapsed_formatted || '—') : (d.elapsed_formatted && cur > 0 ? d.elapsed_formatted : '—');
    $('.kpi-delta', tk).textContent = running ? (d.eta_formatted ? 'ETA ' + d.eta_formatted : 'menghitung ETA…') : (d.speed_formatted || '');
    const dur = (m.round_duration || []).filter((x) => x != null);
    spark($('.spark', tk), dur);

    // toast untuk perubahan keadaan penting (bukan saat muat pertama)
    if (prev.running !== null) {
      if (!prev.running && running) toast('Run dimulai', `${strat} · ${total} ronde`, 'good');
      if (prev.running && !running) toast(cur >= total ? 'Run selesai' : 'Run berhenti', `${strat} · ${cur}/${total} ronde`, cur >= total ? 'good' : 'warn');
      if (running && prev.round != null && cur > prev.round && fv.length) {
        toast(`Ronde ${cur - 1} selesai`, `Macro-F1 validasi ${fv[fv.length - 1].toFixed(4)}`);
      }
      Object.keys(cl).forEach((k) => {
        const was = prev.clients[k], now = cl[k].status;
        if (was && was !== now && (was === 'offline' || now === 'offline')) {
          toast(`${cl[k].name || k} ${now === 'offline' ? 'terputus' : 'terhubung'}`, '', now === 'offline' ? 'bad' : 'good');
        }
      });
    }
    prev.running = running; prev.round = cur;
    Object.keys(cl).forEach((k) => { prev.clients[k] = cl[k].status; });
  }

  let lastRef = null;
  function loop() {
    if (typeof state !== 'undefined' && state.cachedStatusData && state.cachedStatusData !== lastRef) {
      lastRef = state.cachedStatusData;
      try { renderHero(); } catch (e) { console.error('hero', e); }
    }
    setTimeout(loop, 700);
  }

  /* ---------- alat grafik: skala 0-1, tabel, PNG ---------- */
  function initChartTools() {
    const bFocus = $('#btnChartFocus'), bTable = $('#btnChartTable'), bPng = $('#btnChartExport');
    if (!bFocus) return;
    bFocus.textContent = 'Skala 0–1';
    bFocus.title = 'Kunci sumbu-Y pada 0–1 (nilai F1/AUROC tampil apa adanya, tanpa dibesarkan)';
    bFocus.addEventListener('click', () => {
      state.chartFixedScale = !state.chartFixedScale;
      bFocus.classList.toggle('on', state.chartFixedScale);
      applyScale();
    });
    bTable.addEventListener('click', () => {
      const on = !bTable.classList.contains('on');
      bTable.classList.toggle('on', on);
      $('#chartCanvasWrap').hidden = on; $('#chartTableWrap').hidden = !on;
      if (on) renderChartTable();
    });
    bPng.addEventListener('click', () => {
      if (!state.chartInstance) return;
      const a = document.createElement('a');
      a.href = state.chartInstance.toBase64Image('image/png', 1);
      a.download = `kurva-${state.activeMetric}-${Date.now()}.png`; a.click();
    });
    // segarkan tabel bila grafik berubah
    document.addEventListener('chart:updated', () => { applyScale(); if (!$('#chartTableWrap').hidden) renderChartTable(); });
  }
  function applyScale() {
    const c = typeof state !== 'undefined' && state.chartInstance; if (!c) return;
    const isLoss = state.activeMetric === 'loss';
    if (state.chartFixedScale && !isLoss) { c.options.scales.y.min = 0; c.options.scales.y.max = 1; }
    else { delete c.options.scales.y.min; delete c.options.scales.y.max; }
    c.update('none');
  }
  function renderChartTable() {
    const c = state.chartInstance, wrap = $('#chartTableWrap'); if (!c) return;
    const labels = c.data.labels, sets = c.data.datasets.filter((d, i) => !c.getDatasetMeta(i).hidden);
    if (!sets.length) { wrap.innerHTML = '<p class="analysis-note">Tidak ada seri yang ditampilkan.</p>'; return; }
    const bests = sets.map((d) => { const v = d.data.filter((x) => x != null); return state.activeMetric === 'loss' ? Math.min(...v) : Math.max(...v); });
    let h = '<table><thead><tr><th>Ronde</th>' + sets.map((d) => `<th>${d.label}</th>`).join('') + '</tr></thead><tbody>';
    labels.forEach((l, i) => {
      h += `<tr><td>${l}</td>` + sets.map((d, j) => {
        const v = d.data[i];
        return `<td class="${v != null && v === bests[j] ? 'best' : ''}">${v == null ? '—' : Number(v).toFixed(4)}</td>`;
      }).join('') + '</tr>';
    });
    wrap.innerHTML = h + '</tbody></table>';
  }

  document.addEventListener('DOMContentLoaded', () => {
    setHeaderHeight(); window.addEventListener('resize', setHeaderHeight);
    initExplainerToggle();
    initNav();
    initReveal();
    initChartTools();
    loop();
  });
})();
