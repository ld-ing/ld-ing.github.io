(() => {
  const root = document.documentElement;
  const button = document.querySelector('.theme-toggle');
  const systemTheme = window.matchMedia('(prefers-color-scheme: dark)');
  const reducedMotion = window.matchMedia('(prefers-reduced-motion: reduce)');
  const coarsePointer = window.matchMedia('(hover: none)');
  let preference = root.dataset.theme || null;
  let onThemeChange = () => {};

  function currentTheme() {
    return preference || (systemTheme.matches ? 'dark' : 'light');
  }

  function updateButton() {
    if (!button) return;
    const dark = currentTheme() === 'dark';
    button.dataset.dark = String(dark);
    button.setAttribute('aria-label', dark ? 'Switch to light theme' : 'Switch to dark theme');
    button.title = button.getAttribute('aria-label');
    onThemeChange();
  }

  if (button) {
    updateButton();
    button.hidden = false;
    button.addEventListener('click', () => {
      preference = currentTheme() === 'dark' ? 'light' : 'dark';
      root.dataset.theme = preference;
      try { localStorage.setItem('theme', preference); } catch (_) { /* Retain the choice for this visit. */ }
      updateButton();
    });
    systemTheme.addEventListener('change', updateButton);
    window.addEventListener('storage', (event) => {
      if (event.key !== 'theme' && event.key !== null) return;
      preference = event.newValue === 'dark' || event.newValue === 'light' ? event.newValue : null;
      if (preference) root.dataset.theme = preference;
      else delete root.dataset.theme;
      updateButton();
    });
  }

  const year = document.getElementById('copyright-year');
  if (year) year.textContent = new Date().getFullYear();

  /* Click-to-copy email */
  const toast = document.getElementById('copy-toast');
  let toastTimer = null;

  function showToast(message) {
    if (!toast) return;
    toast.textContent = message;
    toast.classList.add('is-visible');
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toast.classList.remove('is-visible'), 1600);
  }

  function copyToClipboard(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(text).catch(() => fallbackCopy(text));
    }
    fallbackCopy(text);
    return Promise.resolve();
  }

  function fallbackCopy(text) {
    const el = document.createElement('textarea');
    el.value = text;
    el.setAttribute('readonly', '');
    el.style.position = 'fixed';
    el.style.opacity = '0';
    document.body.appendChild(el);
    el.select();
    try { document.execCommand('copy'); } catch (_) { /* Ignore if unavailable. */ }
    document.body.removeChild(el);
  }

  document.querySelectorAll('[data-copy-email]').forEach((btn) => {
    let copyTimer = null;
    btn.addEventListener('click', () => {
      const email = btn.dataset.copyEmail || 'liding256@gmail.com';
      copyToClipboard(email).finally(() => {
        showToast(`Copied ${email}`);
        const hint = btn.querySelector('.copy-hint');
        if (hint) {
          btn.classList.add('is-copied');
          hint.textContent = 'copied ✓';
          clearTimeout(copyTimer);
          copyTimer = setTimeout(() => {
            btn.classList.remove('is-copied');
            hint.textContent = 'copy';
          }, 1600);
        }
      });
    });
  });

  /* Research Topography */
  const topoCard = document.getElementById('research-topo');
  const canvas = document.getElementById('topo-canvas');
  const svg = document.getElementById('topo-svg');
  const readout = document.getElementById('topo-readout');
  const listEl = document.getElementById('research-list');

  if (!topoCard || !canvas || !svg || !listEl) return;

  const PAPERS = [
    {
      id: 'gemini4',
      pub: 'Gemini 4 Argon Safety Report', year: '2026', conf: 'Safety report',
      title: 'Gemini 4 Argon Safety & Security Report',
      short: 'Gemini 4 Safety',
      x: 646, y: 62, anchor: 'end', dx: -12, baseAmp: 1.05
    },
    {
      id: 'agents',
      pub: 'Securing the future of AI agents', year: '2026', conf: 'Research blog',
      title: 'Securing the future of AI agents',
      short: 'AI Control',
      x: 558, y: 108, anchor: 'start', dx: 12, baseAmp: 0.96
    },
    {
      id: 'qdhf',
      pub: 'Quality Diversity through Human Feedback', year: '2024', conf: 'ICML',
      title: 'Open-ended discovery with human feedback',
      short: 'Quality Diversity',
      x: 142, y: 74, anchor: 'start', dx: 12, baseAmp: 0.96
    },
    {
      id: 'pareto',
      pub: 'Pareto-Optimal Learning from Preferences', year: '2025', conf: 'RLC',
      title: 'Learning from different human preferences',
      short: 'Pluralistic Alignment',
      x: 368, y: 120, anchor: 'start', dx: 12, baseAmp: 0.90
    },
    {
      id: 'gemma4',
      pub: 'Gemma 4 Technical Report', year: '2026', conf: 'Technical report',
      title: 'Gemma 4 Technical Report',
      short: 'Gemma 4 Pretraining',
      x: 226, y: 162, anchor: 'start', dx: 12, baseAmp: 0.94
    },
    {
      id: 'ondevice',
      pub: 'On-Device LM Personalization', year: '2026', conf: 'Preprint',
      title: 'Personalizing language models on-device',
      short: 'LLM Adaptation',
      x: 422, y: 178, anchor: 'start', dx: 12, baseAmp: 0.88
    }
  ];

  const ARCHIVE_DOTS = [
    {
      id: 'objectives',
      pub: 'Objectives Are All You Need', year: '2023', conf: 'NeurIPS ALOE',
      title: 'Objectives Are All You Need: Solving Deceptive Problems Without Explicit Diversity Maintenance',
      url: 'https://arxiv.org/abs/2311.02283',
      x: 104, y: 52, baseAmp: 0.36
    },
    {
      id: 'plexicase',
      pub: 'Probabilistic Lexicase Selection', year: '2023', conf: 'GECCO',
      title: 'Probabilistic Lexicase Selection',
      url: 'https://arxiv.org/abs/2305.11681',
      x: 214, y: 48, baseAmp: 0.42
    },
    {
      id: 'particularity',
      pub: 'Particularity', year: '2023', conf: 'GPTP',
      title: 'Particularity',
      url: 'https://arxiv.org/abs/2306.06812',
      x: 296, y: 86, baseAmp: 0.34
    },
    {
      id: 'gradlex',
      pub: 'Gradient Lexicase Selection', year: '2022', conf: 'ICLR',
      title: 'Optimizing Neural Networks with Gradient Lexicase Selection',
      url: 'https://openreview.net/forum?id=J_2xNmVcY4',
      x: 184, y: 114, baseAmp: 0.44
    },
    {
      id: 'actionseg',
      pub: 'Weakly-Supervised Action Segmentation', year: '2018', conf: 'CVPR',
      title: 'Weakly-Supervised Action Segmentation',
      url: 'https://openaccess.thecvf.com/content_cvpr_2018/html/Ding_Weakly-Supervised_Action_Segmentation_CVPR_2018_paper.html',
      x: 62, y: 166, baseAmp: 0.34
    },
    {
      id: 'driveseg',
      pub: 'MIT DriveSeg', year: '2021', conf: 'IEEE T-IV',
      title: 'Value of Temporal Dynamics in Driving Scene Segmentation (MIT DriveSeg)',
      url: 'https://ieeexplore.ieee.org/abstract/document/9478305',
      x: 110, y: 142, baseAmp: 0.40
    },
    {
      id: 'avt',
      pub: 'MIT-AVT Study', year: '2019', conf: 'IEEE Access',
      title: 'MIT Advanced Vehicle Technology Study: Driver Behavior and Interaction with Automation',
      url: 'https://arxiv.org/abs/1711.06976',
      x: 114, y: 186, baseAmp: 0.36
    },
    {
      id: 'clera',
      pub: 'CLERA: Cognitive Load & Eye Analysis', year: '2023', conf: 'ACM TOCHI',
      title: 'CLERA: Unified Cognitive Load and Eye Region Analysis in the Wild',
      url: 'https://arxiv.org/abs/2306.15073',
      x: 164, y: 184, baseAmp: 0.36
    },
    {
      id: 'quantum',
      pub: 'Evolutionary Quantum Architecture Search', year: '2023', conf: 'Entropy',
      title: 'Multi-Objective Evolutionary Architecture Search for Parameterized Quantum Circuits',
      url: 'https://www.mdpi.com/1099-4300/25/1/93',
      x: 254, y: 124, baseAmp: 0.34
    },
    {
      id: 'ev3',
      pub: 'Ever Evolving Evaluator (EV3)', year: '2023', conf: 'NeurIPS-W',
      title: 'Ever Evolving Evaluator (EV3): Meta-Optimization for Knowledge Distillation',
      url: 'https://arxiv.org/abs/2310.18893',
      x: 308, y: 188, baseAmp: 0.38
    },
    {
      id: 'arguing',
      pub: 'Arguing Machines', year: '2019', conf: 'CVPR-W',
      title: 'Arguing Machines: Human Supervision of Black Box AI Systems',
      url: 'https://arxiv.org/abs/1710.04459',
      x: 594, y: 152, baseAmp: 0.42
    }
  ];

  const TOPO_W = 760;
  const TOPO_H = 230;
  const GRID_COLS = 120;
  const GRID_ROWS = 40;
  const LEVELS = [0.24, 0.44, 0.64, 0.86, 1.08, 1.32];
  const grid = new Float32Array((GRID_COLS + 1) * (GRID_ROWS + 1));

  const MAJOR_IDS = new Set(PAPERS.map((p) => p.id));
  const ALL_ITEMS = [...PAPERS, ...ARCHIVE_DOTS];
  const ITEM_BY_ID = new Map(ALL_ITEMS.map((item) => [item.id, item]));
  const MAJOR_PEAKS = PAPERS.map((p) => ({ id: p.id, x: p.x / TOPO_W, y: p.y / TOPO_H, sigX: 0.105, sigY: 0.24 }));
  const ARCHIVE_PEAKS = ARCHIVE_DOTS.map((d) => ({ id: d.id, x: d.x / TOPO_W, y: d.y / TOPO_H, sigX: 0.068, sigY: 0.16 }));
  const entries = Array.from(listEl.querySelectorAll('.research-entry'));
  const curAmps = Object.fromEntries(ALL_ITEMS.map((item) => [item.id, item.baseAmp]));
  let hoveredId = null;
  let animFrame = null;
  let resizeFrame = null;
  let flashTimer = null;

  topoCard.hidden = false;

  const escAttr = (str) => str.replace(/&/g, '&amp;').replace(/"/g, '&quot;');
  const lerp = (a, b, lvl) => (lvl - a) / ((b - a) || 1e-6);

  function targetAmp(item) {
    if (hoveredId !== item.id) return item.baseAmp;
    return item.baseAmp * (MAJOR_IDS.has(item.id) ? 1.32 : 1.75);
  }

  function animateCanvas() {
    let needsMore = false;
    const instant = reducedMotion.matches;
    for (const item of ALL_ITEMS) {
      const target = targetAmp(item);
      const diff = target - curAmps[item.id];
      if (!instant && Math.abs(diff) > 0.004) {
        curAmps[item.id] += diff * 0.18;
        needsMore = true;
      } else {
        curAmps[item.id] = target;
      }
    }
    drawTopoCanvas();
    if (needsMore) {
      animFrame = requestAnimationFrame(animateCanvas);
    } else {
      animFrame = null;
    }
  }

  function requestTerrainUpdate() {
    if (reducedMotion.matches) {
      for (const item of ALL_ITEMS) curAmps[item.id] = targetAmp(item);
      drawTopoCanvas();
      return;
    }
    if (!animFrame) animFrame = requestAnimationFrame(animateCanvas);
  }

  function drawTopoCanvas() {
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = rect.width;
    const h = rect.height;
    const targetW = Math.round(w * dpr);
    const targetH = Math.round(h * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';

    for (let j = 0; j <= GRID_ROWS; j++) {
      const ny = j / GRID_ROWS;
      const rowOffset = j * (GRID_COLS + 1);
      for (let i = 0; i <= GRID_COLS; i++) {
        const nx = i / GRID_COLS;
        let val = 0;
        for (const pk of MAJOR_PEAKS) {
          const dx = (nx - pk.x) / pk.sigX;
          const dy = (ny - pk.y) / pk.sigY;
          val += curAmps[pk.id] * Math.exp(-0.5 * (dx * dx + dy * dy));
        }
        let aMax = 0;
        for (const pk of ARCHIVE_PEAKS) {
          const dx = (nx - pk.x) / pk.sigX;
          const dy = (ny - pk.y) / pk.sigY;
          const v = curAmps[pk.id] * 0.36 * Math.exp(-0.5 * (dx * dx + dy * dy));
          if (v > aMax) aMax = v;
        }
        grid[rowOffset + i] = val + aMax + 0.07 * Math.sin(nx * 9.5 + ny * 3.2);
      }
    }

    const isDark = currentTheme() === 'dark';
    const inkRgb = isDark ? '168, 174, 181' : '98, 105, 112';
    const accRgb = isDark ? '156, 194, 230' : '49, 94, 135';
    const dx = w / GRID_COLS;
    const dy = h / GRID_ROWS;
    const stride = GRID_COLS + 1;

    LEVELS.forEach((lvl, idx) => {
      ctx.beginPath();
      const high = idx >= 4;
      ctx.strokeStyle = high
        ? `rgba(${accRgb}, ${hoveredId ? (isDark ? 0.48 : 0.44) : (isDark ? 0.32 : 0.28)})`
        : `rgba(${inkRgb}, ${isDark ? 0.20 : 0.16})`;
      ctx.lineWidth = high ? 1.1 : 0.85;

      for (let j = 0; j < GRID_ROWS; j++) {
        const r0 = j * stride;
        const r1 = r0 + stride;
        for (let i = 0; i < GRID_COLS; i++) {
          const v0 = grid[r0 + i];
          const v1 = grid[r0 + i + 1];
          const v2 = grid[r1 + i + 1];
          const v3 = grid[r1 + i];
          const pts = [];

          if ((v0 < lvl) !== (v1 < lvl)) pts.push([(i + lerp(v0, v1, lvl)) * dx, j * dy]);
          if ((v1 < lvl) !== (v2 < lvl)) pts.push([(i + 1) * dx, (j + lerp(v1, v2, lvl)) * dy]);
          if ((v2 < lvl) !== (v3 < lvl)) pts.push([(i + 1 - lerp(v2, v3, lvl)) * dx, (j + 1) * dy]);
          if ((v3 < lvl) !== (v0 < lvl)) pts.push([i * dx, (j + 1 - lerp(v3, v0, lvl)) * dy]);

          for (let k = 0; k + 1 < pts.length; k += 2) {
            ctx.moveTo(pts[k][0], pts[k][1]);
            ctx.lineTo(pts[k + 1][0], pts[k + 1][1]);
          }
        }
      }
      ctx.stroke();
    });
  }

  const pinEls = new Map();
  const archiveEls = new Map();
  let arcEl = null;

  function bindPointerFocus(el, id) {
    el.addEventListener('mouseenter', () => setHover(id));
    el.addEventListener('mouseleave', () => setHover(null));
    el.addEventListener('focus', () => setHover(id));
    el.addEventListener('blur', () => setHover(null));
  }

  function mountTopoSvg() {
    const arcPath = `
      <path class="topo-arc" d="M 142 74 C 232 74, 294 102, 368 120 C 446 136, 502 126, 558 108 C 598 94, 624 78, 646 62"
        fill="none" stroke="var(--accent)" stroke-width="1.25" stroke-dasharray="4 4" opacity="0.40" />
    `;

    const axes = `
      <text x="16" y="22" class="topo-axis topo-halo">OPEN-ENDED DISCOVERY</text>
      <text x="744" y="22" text-anchor="end" class="topo-axis topo-halo">AI CONTROL &amp; SAFETY</text>
      <text x="16" y="216" class="topo-axis topo-halo">MODELS &amp; PRETRAINING</text>
      <text x="744" y="216" text-anchor="end" class="topo-axis topo-halo">AGENTS &amp; ALIGNMENT</text>
    `;

    const archiveDots = ARCHIVE_DOTS.map((d) => `
      <g class="archive-dot" data-archive="${d.id}" tabindex="0" role="link"
        aria-label="${escAttr(`${d.title} (${d.year}, ${d.conf})`)}" opacity="0.72">
        <circle cx="${d.x}" cy="${d.y}" r="10" fill="transparent" />
        <circle class="dot-glow" cx="${d.x}" cy="${d.y}" r="9" fill="var(--accent)" opacity="0" />
        <circle class="dot-focus" cx="${d.x}" cy="${d.y}" r="7.5" fill="none" stroke="var(--accent)" stroke-width="1.35" />
        <circle class="dot-core" cx="${d.x}" cy="${d.y}" r="2.3" fill="var(--muted)" />
      </g>
    `).join('');

    const pins = PAPERS.map((p) => `
      <g class="topo-pin" data-paper="${p.id}" tabindex="0" role="button"
        aria-label="${escAttr(`${p.title} (${p.year}, ${p.conf})`)}" opacity="1">
        <circle cx="${p.x}" cy="${p.y}" r="12" fill="transparent" />
        <circle class="pin-pulse topo-ring-pulse" cx="${p.x}" cy="${p.y}" r="16" fill="var(--accent)" style="display:none" />
        <circle class="pin-focus" cx="${p.x}" cy="${p.y}" r="10.5" fill="none" stroke="var(--accent)" stroke-width="1.5" />
        <circle class="pin-ring" cx="${p.x}" cy="${p.y}" r="5"
          fill="var(--background)" stroke="var(--accent)" stroke-width="1.8" />
        <path class="pin-cross" d="M ${p.x - 2.4} ${p.y} h 4.8 M ${p.x} ${p.y - 2.4} v 4.8"
          stroke="var(--accent)" stroke-width="1.1" />
        <text class="pin-label topo-halo" x="${p.x + p.dx}" y="${p.y + 4}" text-anchor="${p.anchor}"
          font-size="11.5" font-weight="500" fill="var(--muted)">${p.short}</text>
      </g>
    `).join('');

    svg.innerHTML = axes + arcPath + archiveDots + pins;
    arcEl = svg.querySelector('.topo-arc');

    svg.querySelectorAll('.topo-pin').forEach((el) => {
      const id = el.dataset.paper;
      pinEls.set(id, {
        group: el,
        pulse: el.querySelector('.pin-pulse'),
        ring: el.querySelector('.pin-ring'),
        cross: el.querySelector('.pin-cross'),
        label: el.querySelector('.pin-label')
      });
      const activate = () => {
        const row = listEl.querySelector(`[data-paper-id="${id}"]`);
        if (row) {
          row.scrollIntoView({ behavior: reducedMotion.matches ? 'auto' : 'smooth', block: 'nearest' });
          setHover(id);
          clearTimeout(flashTimer);
          flashTimer = setTimeout(() => {
            if (!el.matches(':hover') && !row.matches(':hover') && document.activeElement !== el) setHover(null);
          }, 1200);
        }
      };
      bindPointerFocus(el, id);
      el.addEventListener('click', activate);
      el.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          activate();
        }
      });
    });

    svg.querySelectorAll('.archive-dot').forEach((el) => {
      const id = el.dataset.archive;
      const dot = ITEM_BY_ID.get(id);
      archiveEls.set(id, {
        group: el,
        glow: el.querySelector('.dot-glow'),
        core: el.querySelector('.dot-core')
      });
      const openDoc = () => {
        if (dot && dot.url) window.open(dot.url, '_blank', 'noopener,noreferrer');
      };
      bindPointerFocus(el, id);
      el.addEventListener('click', () => {
        if (coarsePointer.matches && hoveredId !== id) {
          setHover(id);
          return;
        }
        openDoc();
      });
      el.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          openDoc();
        }
      });
    });
  }

  function updateTopoSvg() {
    if (arcEl) arcEl.setAttribute('opacity', hoveredId ? '0.24' : '0.40');

    for (const d of ARCHIVE_DOTS) {
      const ref = archiveEls.get(d.id);
      if (!ref) continue;
      const active = hoveredId === d.id;
      const op = hoveredId && !active ? 0.30 : 0.72;
      ref.group.setAttribute('opacity', String(op));
      ref.glow.setAttribute('opacity', active ? '0.20' : '0');
      ref.core.setAttribute('r', active ? '3.8' : '2.3');
      ref.core.setAttribute('fill', active ? 'var(--accent)' : 'var(--muted)');
    }

    for (const p of PAPERS) {
      const ref = pinEls.get(p.id);
      if (!ref) continue;
      const active = hoveredId === p.id;
      const op = hoveredId && !active ? 0.36 : 1;
      ref.group.setAttribute('opacity', String(op));
      ref.pulse.style.display = active ? '' : 'none';
      ref.ring.setAttribute('r', active ? '6.4' : '5');
      ref.ring.setAttribute('fill', active ? 'var(--accent)' : 'var(--background)');
      ref.cross.setAttribute('stroke', active ? 'var(--background)' : 'var(--accent)');
      ref.label.setAttribute('font-weight', active ? '600' : '500');
      ref.label.setAttribute('fill', active ? 'var(--text)' : 'var(--muted)');
    }
  }

  function setHover(id) {
    clearTimeout(flashTimer);
    if (hoveredId === id) return;
    hoveredId = id;
    const item = id ? ITEM_BY_ID.get(id) : null;
    const isMajor = MAJOR_IDS.has(id);
    if (readout) {
      readout.textContent = item
        ? `${item.pub} · ${item.year} · ${item.conf}${isMajor ? '' : ' ↗'}`
        : '';
    }
    listEl.classList.toggle('has-active', isMajor);
    entries.forEach((row) => {
      row.classList.toggle('is-active', row.dataset.paperId === id);
    });
    updateTopoSvg();
    requestTerrainUpdate();
  }

  entries.forEach((row) => {
    const id = row.dataset.paperId;
    row.addEventListener('mouseenter', () => setHover(id));
    row.addEventListener('mouseleave', () => setHover(null));
    row.addEventListener('focusin', () => setHover(id));
    row.addEventListener('focusout', (e) => {
      if (!row.contains(e.relatedTarget)) setHover(null);
    });
  });

  document.addEventListener('click', (e) => {
    if (coarsePointer.matches && hoveredId && !topoCard.contains(e.target)) {
      setHover(null);
    }
  });

  onThemeChange = () => {
    drawTopoCanvas();
  };

  function scheduleRedraw() {
    if (resizeFrame) return;
    resizeFrame = requestAnimationFrame(() => {
      resizeFrame = null;
      drawTopoCanvas();
    });
  }

  if (typeof ResizeObserver !== 'undefined') {
    new ResizeObserver(scheduleRedraw).observe(canvas);
  } else {
    window.addEventListener('resize', scheduleRedraw);
  }

  mountTopoSvg();
  updateTopoSvg();
  drawTopoCanvas();
})();
