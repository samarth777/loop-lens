// Loop-Lens shared chart helpers (pastel palette, line panels, tooltips, legends).
// Loaded once by the article head; embeds fall back to loading it themselves (see LL loader in each embed).
(() => {
  if (window.LLCharts) return;


  const STYLE = `
  .ll-tip{position:absolute;top:0;left:0;z-index:20;pointer-events:none;opacity:0;transform:translate(-9999px,-9999px);transition:opacity .12s ease;
    padding:8px 11px;border-radius:10px;font-size:12px;line-height:1.45;min-width:120px;
    background:color-mix(in srgb,var(--page-bg,#fff) 90%,transparent);-webkit-backdrop-filter:blur(10px);backdrop-filter:blur(10px) saturate(1.1);
    border:1px solid var(--border-color);color:var(--text-color);box-shadow:0 6px 24px rgba(40,30,70,.12)}
  .ll-tip__head{font-weight:600;margin-bottom:4px;color:var(--text-color)}
  .ll-tip__row{display:flex;align-items:center;gap:2px;white-space:nowrap}
  .ll-tip__row b{margin-left:auto;padding-left:14px;font-weight:600;font-variant-numeric:tabular-nums}
  .ll-tip__note{color:var(--muted-color);margin-top:4px;max-width:260px;white-space:normal}
  .ll-legend{display:flex;flex-wrap:wrap;gap:6px 16px;align-items:center;font-size:12.5px;color:var(--text-color);margin:2px 0 8px}
  .ll-legend__title{font-weight:600;color:var(--muted-color);margin-right:2px}
  .ll-legend__item{display:inline-flex;align-items:center;cursor:default}
  .ll-panel-title{font-size:13px;font-weight:600;fill:var(--text-color)}
  .ll-axis text, text.ll-axis{font-size:11.5px;fill:var(--muted-color);font-variant-numeric:tabular-nums}
  .ll-axis-label{font-size:11.5px;fill:var(--muted-color)}
  .ll-hl-label{font-size:10.5px;fill:var(--muted-color);letter-spacing:.02em}
  .ll-direct{font-size:12px;fill:var(--text-color)}
  .ll-val{font-size:11.5px;fill:var(--text-color);font-variant-numeric:tabular-nums}
  .ll-series,.ll-direct{transition:opacity .15s ease}
  .ll-pills{display:flex;flex-wrap:wrap;gap:6px;margin:0 0 10px}
  .ll-pill{font:inherit;font-size:12.5px;padding:4px 12px;border-radius:999px;border:1px solid var(--border-color);background:transparent;color:var(--text-color);cursor:pointer;transition:background .15s,border-color .15s}
  .ll-pill:hover{border-color:var(--primary-color)}
  .ll-pill[aria-pressed="true"]{background:color-mix(in srgb,var(--primary-color) 10%,transparent);border-color:var(--primary-color);color:var(--text-color);font-weight:600}
  .ll-row{display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center}
  .ll-sub{font-size:12px;color:var(--muted-color)}
  .ll-legend .ll-sub{margin-left:5px}
  `;
  if (!document.getElementById('ll-charts-style')) { const st = document.createElement('style'); st.id = 'll-charts-style'; st.textContent = STYLE; document.head.appendChild(st); }

  // Pill toggle group: options [{key,label}], returns {el,set(key)}
  function pills(host, options, active, onChange, label) {
    const el = document.createElement('div'); el.className = 'll-pills'; el.setAttribute('role', 'group'); if (label) el.setAttribute('aria-label', label);
    options.forEach((o) => { const b = document.createElement('button'); b.type = 'button'; b.className = 'll-pill'; b.textContent = o.label; b.dataset.key = o.key;
      b.setAttribute('aria-pressed', String(o.key === active)); b.addEventListener('click', () => { set(o.key); onChange(o.key); }); el.appendChild(b); });
    function set(k) { el.querySelectorAll('.ll-pill').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.key === String(k)))); }
    host.appendChild(el); return { el, set };
  }

  const cssVar = (el, name) => getComputedStyle(el).getPropertyValue(name).trim();

  // Fixed entity -> slot assignments, so a benchmark keeps its color across every figure.
  const ENTITY = {
    ai2d: 1, visual_count: 3, visual_chart: 4, visual_nhop: 5,
    normal: 1, freeze_img: 3, mask_img: 2, mask_ctrl: 'gray', target: 2, distractor: 5,
    image: 3, text: 1, answer: 4,
    follows_corruption: 2, verbalized_correction: 5, silent_override: 1, other_error: 'gray',
    fixed: 1, entropy: 4, random: 'gray',
  };
  const SHAPE = { ai2d: 'circle', visual_count: 'square', visual_chart: 'diamond', visual_nhop: 'triangle',
    image: 'square', text: 'circle', answer: 'diamond', fixed: 'circle', entropy: 'diamond', random: 'square' };

  function palette(root) {
    const v = (n, fb) => cssVar(root, n) || fb;
    const P = {
      1: v('--ll-1', '#316FBB'), 2: v('--ll-2', '#F78EB9'), 3: v('--ll-3', '#8B467F'), 4: v('--ll-4', '#9E7ED9'), 5: v('--ll-5', '#46C2FC'),
      gray: v('--ll-gray', '#B3ADB8'), primary: v('--primary-color', '#b509ac'),
      wash: { 1: v('--ll-1-wash', '#E8EFF8'), 2: v('--ll-2-wash', '#FEEEF5'), 3: v('--ll-3-wash', '#F3ECF2'), 4: v('--ll-4-wash', '#F2EEFA'), 5: v('--ll-5-wash', '#E6F6FE') },
      ink: v('--text-color', '#222'), muted: v('--muted-color', '#666'), grid: v('--grid-color', 'rgba(0,0,0,.08)'),
      axis: v('--axis-color', '#999'), surface: v('--page-bg', '#fff'), border: v('--border-color', 'rgba(0,0,0,.1)'),
    };
    P.of = (key) => P[ENTITY[key] ?? 1] || P[1];
    P.washOf = (key) => P.wash[ENTITY[key]] || 'transparent';
    return P;
  }

  const symbolType = (name) => ({ circle: d3.symbolCircle, square: d3.symbolSquare, diamond: d3.symbolDiamond, triangle: d3.symbolTriangle }[name] || d3.symbolCircle);
  const shapeOf = (key) => SHAPE[key] || 'circle';
  const symbolPath = (name, size = 72) => d3.symbol().type(symbolType(name)).size(name === 'diamond' ? size * 0.85 : name === 'triangle' ? size * 1.05 : size)();

  // ---------- tooltip ----------
  function tooltip(root) {
    root.style.position = 'relative';
    let tip = root.querySelector(':scope > .ll-tip');
    if (!tip) { tip = document.createElement('div'); tip.className = 'll-tip'; root.appendChild(tip); }
    return {
      show(html, x, y) {
        tip.innerHTML = html; tip.style.opacity = '1';
        const rw = root.clientWidth, tw = tip.offsetWidth, th = tip.offsetHeight;
        let left = x + 14; if (left + tw > rw - 4) left = x - tw - 14; left = Math.max(4, left);
        let top = y - th - 10; if (top < 0) top = y + 16;
        tip.style.transform = `translate(${left}px, ${top}px)`;
      },
      hide() { tip.style.opacity = '0'; tip.style.transform = 'translate(-9999px,-9999px)'; },
    };
  }
  const swatch = (color, shape = 'circle') => `<svg width="12" height="12" viewBox="-6 -6 12 12" style="vertical-align:-1px;margin-right:6px"><path d="${symbolPath(shape, 60)}" fill="${color}"/></svg>`;

  // ---------- legend ----------
  function legend(host, items, opts = {}) {
    let el = host.querySelector(':scope > .ll-legend');
    if (!el) { el = document.createElement('div'); el.className = 'll-legend'; host.insertBefore(el, host.firstChild); }
    el.innerHTML = (opts.title ? `<span class="ll-legend__title">${opts.title}</span>` : '') + items.map((it) =>
      `<span class="ll-legend__item" data-key="${it.key}">${it.line ? `<svg width="22" height="12" viewBox="0 0 22 12" style="vertical-align:-1px;margin-right:6px"><line x1="1" x2="21" y1="6" y2="6" stroke="${it.color}" stroke-width="2.25" stroke-linecap="round" ${it.dashed ? 'stroke-dasharray="3 3"' : ''}/>${it.shape ? `<path transform="translate(11,6)" d="${symbolPath(it.shape, 46)}" fill="${it.color}"/>` : ''}</svg>` : swatch(it.color, it.shape || 'square')}${it.label}</span>`).join('');
    if (opts.onHover) el.querySelectorAll('.ll-legend__item').forEach((n) => {
      n.addEventListener('pointerenter', () => opts.onHover(n.dataset.key));
      n.addEventListener('pointerleave', () => opts.onHover(null));
    });
    return el;
  }

  // ---------- separate overlapping direct labels ----------
  function relax(labels, minGap, lo, hi) {
    labels.sort((a, b) => a.y - b.y);
    for (let it = 0; it < 60; it++) {
      let moved = false;
      for (let i = 1; i < labels.length; i++) {
        const d = labels[i].y - labels[i - 1].y;
        if (d < minGap) { const s = (minGap - d) / 2; labels[i].y += s; labels[i - 1].y -= s; moved = true; }
      }
      labels.forEach((l) => { l.y = Math.max(lo, Math.min(hi, l.y)); });
      if (!moved) break;
    }
    return labels;
  }

  // ---------- line panel ----------
  // opts: { x: [values], xLabel, xTickFormat, y: [lo,hi], yTicks, yFormat, yLabel, title, series:[{key,label,color,shape,dashed,points:[{x,y,lo,hi}]}],
  //         highlightX, highlightLabel, directLabels, tip, tipFormat, P, w, h, margin, refLine:{y,label} }
  function linePanel(g, o) {
    const P = o.P; const m = Object.assign({ top: o.title ? 30 : 14, right: o.directLabels ? 104 : 16, bottom: 40, left: o.yLabel ? 58 : 44 }, o.margin || {});
    const iw = Math.max(60, o.w - m.left - m.right), ih = Math.max(60, o.h - m.top - m.bottom);
    g.selectAll('*').remove();
    const root = g.append('g').attr('transform', `translate(${m.left},${m.top})`);
    const xs = o.x;
    const x = d3.scalePoint().domain(xs).range([0, iw]).padding(0.25);
    const y = d3.scaleLinear().domain(o.y).range([ih, 0]);
    if (o.title) fit(g.append('text').attr('class', 'll-panel-title').attr('x', m.left).attr('y', 14).text(o.title), o.w - m.left - 2);
    // highlight column
    if (o.highlightX != null && xs.includes(o.highlightX)) {
      const step = x.step();
      root.append('rect').attr('x', x(o.highlightX) - step / 2).attr('y', 0).attr('width', step).attr('height', ih).attr('rx', 8)
        .style('fill', P.wash[4]);
      if (o.highlightLabel) root.append('text').attr('class', 'll-hl-label').attr('x', x(o.highlightX)).attr('y', 11).attr('text-anchor', 'middle').text(o.highlightLabel);
    }
    // grid + axes
    const yt = o.yTicks || y.ticks(5);
    root.append('g').selectAll('line').data(yt).join('line').attr('x1', 0).attr('x2', iw).attr('y1', y).attr('y2', y)
      .style('stroke', P.grid).attr('shape-rendering', 'crispEdges');
    const fmtY = o.yFormat || ((v) => v);
    root.append('g').attr('class', 'll-axis').selectAll('text').data(yt).join('text').attr('x', -8).attr('y', y).attr('dy', '0.32em').attr('text-anchor', 'end').text(fmtY);
    root.append('g').attr('class', 'll-axis').selectAll('text').data(xs).join('text').attr('x', x).attr('y', ih + 18).attr('text-anchor', 'middle').text(o.xTickFormat || ((v) => v));
    if (o.xLabel) fit(root.append('text').attr('class', 'll-axis-label').attr('x', iw / 2).attr('y', ih + 35).attr('text-anchor', 'middle').text(o.xLabel), iw + 2 * Math.min(m.left, m.right) - 4);
    if (o.yLabel) fit(root.append('text').attr('class', 'll-axis-label').attr('transform', `translate(${-m.left + 12},${ih / 2}) rotate(-90)`).attr('text-anchor', 'middle').text(o.yLabel), ih + m.top - 4);
    if (o.refLine) {
      root.append('line').attr('x1', 0).attr('x2', iw).attr('y1', y(o.refLine.y)).attr('y2', y(o.refLine.y)).style('stroke', P.muted).style('stroke-dasharray', '3 4').style('opacity', 0.7);
      if (o.refLine.label) root.append('text').attr('class', 'll-hl-label').attr('x', 4).attr('y', y(o.refLine.y) - 5).text(o.refLine.label);
    }
    const line = d3.line().defined((d) => d.y != null).x((d) => x(d.x)).y((d) => y(d.y)).curve(d3.curveMonotoneX);
    const area = d3.area().defined((d) => d.lo != null).x((d) => x(d.x)).y0((d) => y(d.lo)).y1((d) => y(d.hi)).curve(d3.curveMonotoneX);
    const sg = root.append('g');
    const groups = sg.selectAll('g.ll-series').data(o.series, (d) => d.key).join('g').attr('class', 'll-series').attr('data-key', (d) => d.key);
    groups.filter((d) => d.points.some((p) => p.lo != null)).append('path').attr('class', 'll-band').attr('d', (d) => area(d.points.filter((p) => p.lo != null)))
      .style('fill', (d) => d.color).style('opacity', 0.16);
    groups.append('path').attr('class', 'll-line').attr('d', (d) => line(d.points)).style('fill', 'none').style('stroke', (d) => d.color)
      .style('stroke-width', 2.25).style('stroke-linecap', 'round').style('stroke-linejoin', 'round').style('stroke-dasharray', (d) => d.dashed ? '5 4' : null);
    groups.each(function (d) {
      d3.select(this).selectAll('path.ll-mark').data(d.points.filter((p) => p.y != null)).join('path').attr('class', 'll-mark')
        .attr('transform', (p) => `translate(${x(p.x)},${y(p.y)})`).attr('d', symbolPath(d.shape || 'circle', d.markSize || 70))
        .style('fill', d.hollow ? P.surface : d.color).style('stroke', d.hollow ? d.color : P.surface).style('stroke-width', 2);
    });
    // direct labels at the last defined point
    if (o.directLabels) {
      const labs = o.series.map((s) => { const last = [...s.points].reverse().find((p) => p.y != null); return last ? { s, x: x(last.x), y: y(last.y), y0: y(last.y) } : null; }).filter(Boolean);
      relax(labs, 14, 4, ih);
      const lg = root.append('g');
      labs.forEach((l) => {
        lg.append('text').attr('class', 'll-direct').attr('x', iw + 10).attr('y', l.y).attr('dy', '0.32em').text(l.s.label).attr('data-key', l.s.key);
        lg.append('path').attr('d', `M${l.x + 7},${l.y0} C${(l.x + iw) / 2 + 6},${l.y0} ${(l.x + iw) / 2 + 2},${l.y} ${iw + 6},${l.y}`)
          .style('fill', 'none').style('stroke', l.s.color).style('stroke-width', 1).style('opacity', Math.abs(l.y - l.y0) > 2 || iw - l.x > 12 ? 0.7 : 0);
      });
    }
    // crosshair + tooltip
    if (o.tip) {
      const rule = root.append('line').attr('y1', 0).attr('y2', ih).style('stroke', P.muted).style('stroke-width', 1).style('opacity', 0).style('pointer-events', 'none');
      root.append('rect').attr('width', iw).attr('height', ih).style('fill', 'transparent').style('cursor', 'crosshair')
        .on('pointermove', (ev) => {
          const [px] = d3.pointer(ev); const i = Math.max(0, Math.min(xs.length - 1, Math.round((px - x(xs[0])) / x.step())));
          const xv = xs[i]; rule.attr('x1', x(xv)).attr('x2', x(xv)).style('opacity', 0.35);
          const rows = o.series.map((s) => ({ s, p: s.points.find((p) => p.x === xv) })).filter((r) => r.p && r.p.y != null).sort((a, b) => b.p.y - a.p.y);
          const head = o.tipTitle ? o.tipTitle(xv) : `${o.xLabel || ''} ${xv}`;
          const html = `<div class="ll-tip__head">${head}</div>` + rows.map((r) => `<div class="ll-tip__row">${swatch(r.s.color, r.s.shape)}<span>${r.s.label}</span><b>${(o.tipFormat || fmtY)(r.p.y, r.p)}</b></div>`).join('');
          const [rx, ry] = d3.pointer(ev, o.tip.root);
          o.tip.show(html, rx, ry);
          groups.selectAll('path.ll-mark').style('opacity', (p) => (p.x === xv ? 1 : 0.55));
        })
        .on('pointerleave', () => { rule.style('opacity', 0); o.tip.hide(); groups.selectAll('path.ll-mark').style('opacity', 1); });
    }
    const focus = (key) => { groups.style('opacity', (d) => (key == null || d.key === key ? 1 : 0.18)); root.selectAll('text.ll-direct').style('opacity', function () { return key == null || this.dataset.key === key ? 1 : 0.3; }); };
    return { x, y, iw, ih, m, root, focus };
  }

  // Rounded-end horizontal bar path anchored at x0 (4px radius on the data end only).
  function hbarPath(x0, x1, yTop, h, r = 4) {
    const w = x1 - x0; if (w <= 0.5) return `M${x0},${yTop}h0.5v${h}h-0.5Z`;
    r = Math.min(r, w, h / 2);
    return `M${x0},${yTop}H${x1 - r}Q${x1},${yTop} ${x1},${yTop + r}V${yTop + h - r}Q${x1},${yTop + h} ${x1 - r},${yTop + h}H${x0}Z`;
  }

  // shrink SVG text to fit maxW px (floor 9px) so long titles and axis labels never spill past the chart
  const fit = (sel, maxW) => { sel.each(function () { const L = this.getComputedTextLength ? this.getComputedTextLength() : 0; if (!L || L <= maxW) return;
    const fs = parseFloat(getComputedStyle(this).fontSize) || 12; this.style.fontSize = `${Math.max(9, (fs * maxW) / L).toFixed(2)}px`; }); return sel; };
  const pct = (v, d = 1) => (v == null ? '–' : `${(v * 100).toFixed(d)}%`);
  window.LLCharts = { pills, palette, tooltip, legend, linePanel, symbolPath, shapeOf, swatch, hbarPath, pct, relax, ENTITY , fit};
})();
