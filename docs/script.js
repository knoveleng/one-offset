// One Offset, Many Models project page. Every plotted value comes from data.js (DATA), which
// scripts/paper/make_page_data.py writes from results/analysis; this file holds layout only.

const ARXIV_URL = '';   // set to the arXiv abstract URL once the paper is online

const C = { ours: '#2b6cb0', oursLight: '#8db3dd', rel: '#6b7280', relPt: '#9ca3af', rem: '#c0712b', ctrl: '#b8bdc6',
            ink: '#1a2230', ink2: '#475569', ink3: '#64748b', line: '#e2e8f0', grid: '#f1f5f9', tint: '#f6f8fb' };
const BASES = {
    qwen4b: { name: 'Qwen3.5-4B', color: '#2a9d8f', marker: 'circle' },
    qwen2b: { name: 'Qwen3.5-2B', color: '#8e6bbf', marker: 'square' },
    gemma: { name: 'Gemma-4-E4B', color: '#c9892c', marker: 'triangle' },
};
const ORDER = ['qwen4b', 'qwen2b', 'gemma'];

// ---------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------
const NS = 'http://www.w3.org/2000/svg';
function el(tag, attrs = {}, parent = null, text = null) {
    const e = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    // Computer Modern runs small and thin on screen: set chart text 20% larger
    if ((tag === 'text' || tag === 'tspan') && attrs['font-size']) e.setAttribute('font-size', (+attrs['font-size'] * 1.2).toFixed(1));
    if (text !== null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
}
const tip = () => document.getElementById('tooltip');
function showTip(evt, html) {
    const t = tip(); t.innerHTML = html; t.classList.add('show');
    const pad = 14, w = t.offsetWidth, h = t.offsetHeight;
    let x = evt.clientX + pad, y = evt.clientY + pad;
    if (x + w > window.innerWidth - 8) x = evt.clientX - w - pad;
    if (y + h > window.innerHeight - 8) y = evt.clientY - h - pad;
    t.style.left = x + 'px'; t.style.top = y + 'px';
}
function hideTip() { tip().classList.remove('show'); }
function hover(node, html) {
    node.addEventListener('mousemove', e => showTip(e, typeof html === 'function' ? html() : html));
    node.addEventListener('mouseleave', hideTip);
}
const fmt = (v, d = 1) => (v > 0 ? '+' : v < 0 ? '−' : '') + Math.abs(v).toFixed(d);
const median = a => { const s = [...a].sort((x, y) => x - y), m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const linear = (d0, d1, r0, r1) => v => r0 + (v - d0) / (d1 - d0) * (r1 - r0);

// one marker per base, as in the paper's Figure 1a
function marker(parent, shape, x, y, r, fill, stroke, sw = 1.6) {
    if (shape === 'square') return el('rect', { x: x - r * 0.88, y: y - r * 0.88, width: r * 1.76, height: r * 1.76, fill, stroke, 'stroke-width': sw }, parent);
    if (shape === 'triangle') {
        const h = r * 1.15;
        return el('path', { d: `M${x},${y - h} L${x + h},${y + h * 0.75} L${x - h},${y + h * 0.75} Z`, fill, stroke, 'stroke-width': sw, 'stroke-linejoin': 'round' }, parent);
    }
    return el('circle', { cx: x, cy: y, r, fill, stroke, 'stroke-width': sw }, parent);
}

// x axis with gridlines; returns nothing
function xAxis(svg, X, ticks, y0, y1, label, opts = {}) {
    for (const v of ticks) {
        el('line', { x1: X(v), y1: y0, x2: X(v), y2: y1, stroke: v === 0 ? '#cbd5e1' : C.grid, 'stroke-width': v === 0 ? 1.2 : 1 }, svg);
        el('text', { x: X(v), y: y1 + 15, 'font-size': 10, 'text-anchor': 'middle', fill: C.ink3 }, svg, v === 0 ? '0' : fmt(v, 0));
    }
    if (label) el('text', { x: opts.cx ?? (X(ticks[0]) + X(ticks[ticks.length - 1])) / 2, y: y1 + 34, 'font-size': 11, 'text-anchor': 'middle', fill: C.ink2 }, svg, label);
}

// horizontal interval bar: whisker [lo, hi] and a point or bar at est
function ciBar(g, X, y, [est, lo, hi], color, h = 12, kind = 'bar') {
    if (kind === 'bar') el('rect', { x: Math.min(X(0), X(est)), y: y - h / 2, width: Math.max(Math.abs(X(est) - X(0)), 1.5), height: h, fill: color, rx: 2 }, g);
    el('line', { x1: X(lo), y1: y, x2: X(hi), y2: y, stroke: kind === 'bar' ? C.ink : color, 'stroke-width': 1.3 }, g);
    for (const v of [lo, hi]) el('line', { x1: X(v), y1: y - 4, x2: X(v), y2: y + 4, stroke: kind === 'bar' ? C.ink : color, 'stroke-width': 1.3 }, g);
}

const REL = DATA.releases, REGULAR = REL.filter(r => !r.exc);

// ---------------------------------------------------------------------------------------------
// 1. Split widget: Release / Remainder / Offset of one release, against the base's Shared Offset
// ---------------------------------------------------------------------------------------------
const SW = { base: 'qwen4b', name: 'H2O-Lightning-4B' };

function fillReleaseSelect() {
    const sel = document.getElementById('sw-release');
    sel.innerHTML = '';
    REL.filter(r => r.base === SW.base).sort((a, b) => b.rel - a.rel).forEach(r => {
        const o = document.createElement('option'); o.value = r.name;
        o.textContent = `${r.name}  (release ${fmt(r.rel)})${r.exc ? '  · exception' : ''}`;
        sel.appendChild(o);
    });
    if (!REL.some(r => r.base === SW.base && r.name === SW.name)) SW.name = sel.options[0].value;
    sel.value = SW.name;
}

function drawSplit() {
    const svg = document.getElementById('sw-svg'); if (!svg) return;
    svg.innerHTML = '';
    const r = REL.find(x => x.base === SW.base && x.name === SW.name), B = DATA.bases[SW.base];
    const x0 = 104, x1 = 404, X = linear(-12, 26, x0, x1), top = 22;
    xAxis(svg, X, [-10, 0, 10, 20], top - 10, 176, 'gain over the base, DI average (points)');
    // the Shared Offset of this base, for reference
    const so = B.shared[0];
    el('rect', { x: X(B.shared[1]), y: top - 10, width: X(B.shared[2]) - X(B.shared[1]), height: 186, fill: C.ours, 'fill-opacity': 0.08 }, svg);
    el('line', { x1: X(so), y1: top - 10, x2: X(so), y2: 176, stroke: C.ours, 'stroke-dasharray': '4 3', 'stroke-width': 1.3 }, svg);
    el('text', { x: X(so) + 4, y: top - 12, 'font-size': 9.5, fill: C.ours, 'font-weight': 600 }, svg, `Shared Offset ${fmt(so)}`);
    const rows = [['Release', r.rel, C.rel, 'reads the prompt'], ['Remainder', r.rem, C.rem, 'update minus offset'], ['Offset', r.off, C.ours, 'constant only']];
    rows.forEach(([lab, v, col, sub], i) => {
        const y = top + 22 + i * 50;
        el('text', { x: x0 - 8, y: y - 1, 'font-size': 12, 'font-weight': 700, 'text-anchor': 'end', fill: col }, svg, lab);
        el('text', { x: x0 - 8, y: y + 13, 'font-size': 9, 'text-anchor': 'end', fill: C.ink3 }, svg, sub);
        const bar = el('rect', { x: Math.min(X(0), X(v)), y: y - 13, width: Math.max(Math.abs(X(v) - X(0)), 1.5), height: 26, fill: col, rx: 3, 'fill-opacity': lab === 'Offset' ? 1 : 0.9 }, svg);
        const inside = Math.abs(X(v) - X(0)) > 52;
        el('text', { x: v >= 0 ? (inside ? X(v) - 6 : X(v) + 6) : (inside ? X(v) + 6 : X(v) - 6), y: y + 4, 'font-size': 11, 'font-weight': 700,
                     'text-anchor': (v >= 0) === inside ? 'end' : 'start', fill: inside ? '#fff' : col }, svg, fmt(v));
        hover(bar, `<b>${r.name}</b> &middot; ${B.name}<br>${lab}: ${fmt(v, 2)} points`);
    });
    const share = r.off / r.rel, kept = r.rem / r.rel, extra = r.rel - r.off;
    const set = (id, txt, col) => { const e = document.getElementById(id); e.textContent = txt; e.style.color = col; };
    set('ro-share', Math.round(100 * share) + '%', C.ours);
    set('ro-kept', Math.round(100 * kept) + '%', C.rem);
    set('ro-extra', fmt(extra), C.ink);
    const note = document.getElementById('sw-note');
    note.innerHTML = (r.exc ? `<b>An exception</b>: its offset reaches less than half of min(release gain, 8). ` : '') +
        `${B.name} base accuracy ${B.acc}%. Of the items the Offset model fixes, the Remainder model also fixes ${Math.round(r.redund)}%. ` +
        `<a href="https://huggingface.co/${r.repo}" target="_blank">${r.repo}</a>`;
}

function initSplit() {
    if (!document.getElementById('sw-svg')) return;
    document.querySelectorAll('#sw-base .seg-btn').forEach(b => b.addEventListener('click', () => {
        document.querySelectorAll('#sw-base .seg-btn').forEach(x => x.classList.toggle('active', x === b));
        SW.base = b.dataset.base; fillReleaseSelect(); drawSplit();
    }));
    document.getElementById('sw-release').addEventListener('change', e => { SW.name = e.target.value; drawSplit(); });
    fillReleaseSelect(); drawSplit();
}

// ---------------------------------------------------------------------------------------------
// 2. RQ1 scatter: offset (or remainder) gain against release gain; points glide between the two
// ---------------------------------------------------------------------------------------------
const PL = { part: 'off', nodes: [] };
const PL_GEOM = { l: 70, r: 735, t: 18, b: 360 };
const PL_X = linear(0, 26, PL_GEOM.l, PL_GEOM.r), PL_Y = linear(-12, 26, PL_GEOM.b, PL_GEOM.t);
const plateau = (() => { const big = REGULAR.filter(r => r.rel >= 8).map(r => r.off); return [Math.min(...big), Math.max(...big)]; })();

function drawPlateauFrame() {
    const svg = document.getElementById('pl-svg'); if (!svg) return;
    svg.innerHTML = '';
    const { l, r, t, b } = PL_GEOM, X = PL_X, Y = PL_Y;
    for (const v of [-10, 0, 10, 20]) {
        el('line', { x1: l, y1: Y(v), x2: r, y2: Y(v), stroke: v === 0 ? '#cbd5e1' : C.grid, 'stroke-width': v === 0 ? 1.2 : 1 }, svg);
        el('text', { x: l - 8, y: Y(v) + 4, 'font-size': 10.5, 'text-anchor': 'end', fill: C.ink3 }, svg, v === 0 ? '0' : fmt(v, 0));
    }
    for (const v of [0, 5, 10, 15, 20, 25]) el('text', { x: X(v), y: b + 17, 'font-size': 10.5, 'text-anchor': 'middle', fill: C.ink3 }, svg, v === 0 ? '0' : '+' + v);
    el('line', { x1: l, y1: b, x2: r, y2: b, stroke: C.ink3 }, svg);
    el('text', { x: (l + r) / 2, y: b + 40, 'font-size': 11.5, 'text-anchor': 'middle', fill: C.ink2 }, svg, 'release gain over the base, DI average (points)');
    el('text', { id: 'pl-ylab', x: 16, y: (t + b) / 2, 'font-size': 11.5, 'text-anchor': 'middle', fill: C.ink2, transform: `rotate(-90 16 ${(t + b) / 2})` }, svg, '');
    // plateau band and the diagonal (part = release)
    const band = el('g', { id: 'pl-band', style: 'transition: opacity 0.4s ease' }, svg);
    el('rect', { x: X(8), y: Y(plateau[1]), width: X(26) - X(8), height: Y(plateau[0]) - Y(plateau[1]), fill: C.ours, 'fill-opacity': 0.1 }, band);
    el('text', { x: X(25.6), y: Y(plateau[1]) - 6, 'font-size': 11, 'text-anchor': 'end', fill: C.ours, 'font-weight': 700 }, band, `Plateau: ${fmt(plateau[0])} to ${fmt(plateau[1])}`);
    el('line', { x1: X(8), y1: t, x2: X(8), y2: b, stroke: C.ink3, 'stroke-dasharray': '2 4' }, band);
    el('text', { x: X(8) + 4, y: b - 6, 'font-size': 9.5, fill: C.ink3 }, band, 'gain ≥ 8');
    el('line', { x1: X(0), y1: Y(0), x2: X(26), y2: Y(26), stroke: '#a0a8b5', 'stroke-dasharray': '5 4' }, svg);
    el('text', { x: X(23.2), y: Y(23.2) - 8, 'font-size': 10, fill: C.ink3, 'text-anchor': 'end', transform: '' }, svg, 'equal to the release');

    PL.nodes = REL.map(rel => {
        const B = BASES[rel.base];
        const g = el('g', { style: 'transition: transform 0.6s cubic-bezier(.4,0,.2,1)' }, svg);
        marker(g, B.marker, 0, 0, 5.6, rel.exc ? '#fff' : B.color, B.color, 1.8);
        el('circle', { cx: 0, cy: 0, r: 11, fill: 'transparent' }, g);
        hover(g, () => `<b>${rel.name}</b> &middot; ${B.name}${rel.exc ? ' &middot; exception' : ''}<br>` +
            `<span class="t-rel">release ${fmt(rel.rel)}</span><br><span class="t-ours">offset ${fmt(rel.off)}</span> ` +
            `<span class="t-mute">(${Math.round(100 * rel.off / rel.rel)}% of it)</span><br>` +
            `<span class="t-rem">remainder ${fmt(rel.rem)}</span> <span class="t-mute">(${Math.round(100 * rel.rem / rel.rel)}%)</span>`);
        return { rel, g };
    });
    // labels for a few named releases (the exceptions and the strongest)
    el('g', { id: 'pl-labels' }, svg);
}

function updatePlateau() {
    const svg = document.getElementById('pl-svg'); if (!svg) return;
    const part = PL.part;
    PL.nodes.forEach(({ rel, g }) => { g.style.transform = `translate(${PL_X(rel.rel)}px, ${PL_Y(rel[part])}px)`; });
    document.getElementById('pl-band').style.opacity = part === 'off' ? 1 : 0.15;
    document.getElementById('pl-ylab').textContent = part === 'off' ? 'offset gain (points)' : 'remainder gain (points)';
    const labs = document.getElementById('pl-labels'); labs.innerHTML = '';
    const named = part === 'off' ? { 'joey-1': [8, 4], 'karpo-2B': [-8, 14, 'end'], 'akiray1-bbh': [8, 4], 'Intern-Decision-4B': [-8, 14, 'end'] } : { 'joey-1': [8, 14], 'Intern-Decision-4B': [8, 4] };
    for (const [name, [dx, dy, anchor]] of Object.entries(named)) {
        const r = REL.find(x => x.name === name);
        el('text', { x: PL_X(r.rel) + dx, y: PL_Y(r[part]) + dy, 'font-size': 10, 'text-anchor': anchor || 'start', fill: C.ink2, style: 'opacity:0; transition: opacity .4s ease .35s' }, labs, name);
    }
    requestAnimationFrame(() => labs.querySelectorAll('text').forEach(t => { t.style.opacity = 1; }));
    const big = REL.filter(r => r.rel >= 8), keep = median(big.map(r => r.rem / r.rel));
    document.getElementById('pl-caption').textContent = part === 'off'
        ? `The Offset model (constant only). Above 8 points, ${REGULAR.filter(r => r.rel >= 8).length} of ${big.length} releases sit in the plateau band; hollow markers are the four exceptions, two of which lose points.`
        : `The Remainder model (update minus its offset) stays near the diagonal: the ${big.length} releases that gain 8 points or more keep a median ${Math.round(100 * keep)}% of their gain without the constant.`;
    const lg = document.getElementById('pl-legend');
    lg.innerHTML = ORDER.map(b => `<span>${legendMarker(BASES[b])}${BASES[b].name}</span>`).join('') +
        `<span>${legendMarker({ marker: 'circle', color: '#64748b' }, true)}exception</span>`;
}
function legendMarker(B, hollow = false) {
    const fill = hollow ? '#fff' : B.color;
    const shape = B.marker === 'square' ? `<rect x="2.5" y="2.5" width="9" height="9" fill="${fill}" stroke="${B.color}" stroke-width="1.6"/>`
        : B.marker === 'triangle' ? `<path d="M7,1.8 L12.4,11.6 L1.6,11.6 Z" fill="${fill}" stroke="${B.color}" stroke-width="1.6" stroke-linejoin="round"/>`
        : `<circle cx="7" cy="7" r="5" fill="${fill}" stroke="${B.color}" stroke-width="1.6"/>`;
    return `<svg width="14" height="14" viewBox="0 0 14 14">${shape}</svg>`;
}

function initPlateau() {
    if (!document.getElementById('pl-svg')) return;
    drawPlateauFrame(); updatePlateau();
    document.querySelectorAll('#pl-part .seg-btn').forEach(b => b.addEventListener('click', () => {
        document.querySelectorAll('#pl-part .seg-btn').forEach(x => x.classList.toggle('active', x === b));
        PL.part = b.dataset.part; updatePlateau();
    }));
}

// ---------------------------------------------------------------------------------------------
// 3. RQ2: constants on the untouched base, and the exchange test
// ---------------------------------------------------------------------------------------------
function drawShared() {
    const svg = document.getElementById('sh-svg'); if (!svg) return;
    svg.innerHTML = '';
    const x0 = 96, x1 = 420, X = linear(-2, 26, x0, x1), top = 10, groupH = 98;
    xAxis(svg, X, [0, 5, 10, 15, 20, 25], top, top + groupH * 3 + 2, 'gain over the base (points)');
    const rows = [['Prior', 'prior', C.ctrl], ['Bias', 'bias', C.ctrl], ['Bias-B', 'biasB', '#9aa1ac'], ['Shared Offset', 'shared', C.ours]];
    ORDER.forEach((b, gi) => {
        const B = DATA.bases[b], y0 = top + gi * groupH;
        if (gi % 2 === 0) el('rect', { x: 2, y: y0 + 1, width: x1 + 16, height: groupH - 2, fill: C.tint, rx: 6 }, svg);
        el('text', { x: 8, y: y0 + 16, 'font-size': 10.5, 'font-weight': 700, fill: C.ink }, svg, B.name);
        // releases of this base, as dots
        const rels = REL.filter(r => r.base === b);
        rels.forEach(r => {
            const d = el('circle', { cx: X(r.rel), cy: y0 + 19, r: 3.2, fill: C.relPt, 'fill-opacity': 0.85 }, svg);
            hover(d, `<b>${r.name}</b><br>release gain ${fmt(r.rel)}`);
        });
        el('text', { x: X(26), y: y0 + 11, 'font-size': 8.5, 'text-anchor': 'end', fill: C.ink3 }, svg, 'each dot: a release');
        rows.forEach(([lab, key, col], i) => {
            const y = y0 + 33 + i * 16, v = B[key];
            el('text', { x: x0 - 6, y: y + 3.5, 'font-size': 9.5, 'text-anchor': 'end', fill: key === 'shared' ? C.ours : C.ink2, 'font-weight': key === 'shared' ? 700 : 400 }, svg, lab);
            const g = el('g', {}, svg);
            ciBar(g, X, y, v, col, 9);
            el('text', { x: X(Math.max(v[2], 0)) + 5, y: y + 3.5, 'font-size': 9, fill: key === 'shared' ? C.ours : C.ink3, 'font-weight': key === 'shared' ? 700 : 400 }, g, fmt(v[0]));
            el('rect', { x: x0, y: y - 7, width: x1 - x0, height: 14, fill: 'transparent' }, g);
            hover(g, `<b>${B.name}</b> &middot; ${lab}<br>${fmt(v[0])} points [${fmt(v[1])}, ${fmt(v[2])}]`);
        });
    });
}

function drawExchange() {
    const svg = document.getElementById('ex-svg'); if (!svg) return;
    svg.innerHTML = '';
    const x0 = 132, x1 = 420, X = linear(0, 16, x0, x1), top = 14, rowH = 29;
    const rows = DATA.exchange;
    xAxis(svg, X, [0, 2, 4, 6, 8, 10, 12, 14, 16], top - 6, top + rowH * rows.length, 'DI gain on the untouched base (points)');
    let prev = null;
    rows.forEach((e, i) => {
        const y = top + i * rowH + rowH / 2;
        if (e.base !== prev) {
            if (prev !== null) el('line', { x1: 4, y1: y - rowH / 2, x2: x1, y2: y - rowH / 2, stroke: C.line }, svg);
            el('text', { x: x1, y: y - rowH / 2 + 9, 'font-size': 8, 'text-anchor': 'end', fill: C.ink3, 'font-weight': 600 }, svg, BASES[e.base].name.toUpperCase());
            prev = e.base;
        }
        el('text', { x: x0 - 8, y: y + 4, 'font-size': 10.5, 'text-anchor': 'end', fill: C.ink }, svg, e.name);
        const g = el('g', {}, svg);
        el('line', { x1: X(e.own[0]), y1: y, x2: X(e.others[0]), y2: y, stroke: '#cbd5e1', 'stroke-width': 2 }, g);
        ciBar(g, X, y - 4, e.own, C.oursLight, 0, 'pt');
        ciBar(g, X, y + 4, e.others, C.ours, 0, 'pt');
        el('circle', { cx: X(e.own[0]), cy: y - 4, r: 4.5, fill: '#fff', stroke: C.ours, 'stroke-width': 1.8 }, g);
        el('circle', { cx: X(e.others[0]), cy: y + 4, r: 4.5, fill: C.ours }, g);
        el('rect', { x: x0, y: y - rowH / 2, width: x1 - x0, height: rowH, fill: 'transparent' }, g);
        hover(g, `<b>${e.name}</b> &middot; ${BASES[e.base].name}<br>own offset ${fmt(e.own[0])} [${fmt(e.own[1])}, ${fmt(e.own[2])}]<br>` +
            `<span class="t-ours">others' offset ${fmt(e.others[0])} [${fmt(e.others[1])}, ${fmt(e.others[2])}]</span><br>difference ${fmt(e.others[0] - e.own[0])}`);
    });
    const ly = top + rowH * rows.length + 52;
    el('circle', { cx: x0, cy: ly - 4, r: 4.5, fill: '#fff', stroke: C.ours, 'stroke-width': 1.8 }, svg);
    el('text', { x: x0 + 9, y: ly, 'font-size': 10, fill: C.ink2 }, svg, 'own offset');
    el('circle', { cx: x0 + 100, cy: ly - 4, r: 4.5, fill: C.ours }, svg);
    el('text', { x: x0 + 109, y: ly, 'font-size': 10, fill: C.ink2 }, svg, "others' offset (average)");
}

// ---------------------------------------------------------------------------------------------
// 4. RQ3: releases vs. non-decision fine-tunes; our adapters
// ---------------------------------------------------------------------------------------------
function drawOrigin() {
    const svg = document.getElementById('or-svg'); if (!svg) return;
    svg.innerHTML = '';
    const x0 = 96, x1 = 420, X = linear(-12, 12, x0, x1), top = 8, groupH = 80;
    xAxis(svg, X, [-10, -5, 0, 5, 10], top, top + groupH * 3, 'offset gain over the base (points)');
    const jit = i => ((i * 37) % 11 - 5) * 1.3;
    ORDER.forEach((b, gi) => {
        const y0 = top + gi * groupH;
        if (gi % 2 === 0) el('rect', { x: 2, y: y0 + 1, width: x1 + 16, height: groupH - 2, fill: C.tint, rx: 6 }, svg);
        el('text', { x: 8, y: y0 + 15, 'font-size': 10.5, 'font-weight': 700, fill: C.ink }, svg, BASES[b].name);
        const rows = [['releases', REL.filter(r => r.base === b), 30], ['other fine-tunes', DATA.controls.filter(c => c.base === b), 58]];
        for (const [lab, items, dy] of rows) {
            const y = y0 + dy;
            el('text', { x: x0 - 6, y: y + 3.5, 'font-size': 9, 'text-anchor': 'end', fill: C.ink2 }, svg, lab);
            items.forEach((it, i) => {
                const isRel = 'rel' in it, g = el('g', {}, svg);
                const fill = isRel ? (it.exc ? '#fff' : C.ours) : C.ctrl, stroke = isRel ? C.ours : '#8b929d';
                el('circle', { cx: X(it.off), cy: y + jit(i), r: 4.4, fill, stroke, 'stroke-width': 1.4, 'fill-opacity': isRel && !it.exc ? 0.85 : 1 }, g);
                el('circle', { cx: X(it.off), cy: y + jit(i), r: 9, fill: 'transparent' }, g);
                hover(g, isRel ? `<b>${it.name}</b>${it.exc ? ' &middot; exception' : ''}<br><span class="t-ours">offset gain ${fmt(it.off)}</span> of release ${fmt(it.rel)}`
                    : `<b>${it.name}</b> &middot; ${it.purpose}<br>offset gain ${fmt(it.off)}`);
            });
        }
    });
}

function drawAdapters() {
    const svg = document.getElementById('ad-svg'); if (!svg) return;
    svg.innerHTML = '';
    const x0 = 118, x1 = 420, X = linear(0, 22, x0, x1), top = 10, rowH = 40;
    const rows = DATA.adapters;
    xAxis(svg, X, [0, 5, 10, 15, 20], top, top + rowH * rows.length, 'gain over the base, full item set (points)');
    const so = DATA.bases.qwen4b.shared;
    el('line', { x1: X(so[0]), y1: top, x2: X(so[0]), y2: top + rowH * rows.length, stroke: C.ours, 'stroke-dasharray': '4 3' }, svg);
    el('text', { x: X(so[0]) + 4, y: top + 7, 'font-size': 8.5, fill: C.ours }, svg, `Shared Offset ${fmt(so[0])}`);
    rows.forEach((a, i) => {
        const y = top + i * rowH + rowH / 2, ours = a.name !== 'H2O-Lightning-4B';
        if (!ours) el('line', { x1: 4, y1: y - rowH / 2, x2: x1, y2: y - rowH / 2, stroke: C.line }, svg);
        el('text', { x: x0 - 8, y: y + 4, 'font-size': 10.5, 'text-anchor': 'end', fill: ours ? C.ink : C.ink2, 'font-style': ours ? 'normal' : 'italic' }, svg, a.name);
        const g = el('g', {}, svg);
        ciBar(g, X, y - 6, a.rel, C.relPt, 10);
        ciBar(g, X, y + 6, a.off, C.ours, 10);
        el('rect', { x: x0, y: y - rowH / 2, width: x1 - x0, height: rowH, fill: 'transparent' }, g);
        hover(g, `<b>${a.name}</b>${ours ? '' : ' (released, reference)'}<br><span class="t-rel">model ${fmt(a.rel[0])} [${fmt(a.rel[1])}, ${fmt(a.rel[2])}]</span><br>` +
            `<span class="t-ours">offset ${fmt(a.off[0])} [${fmt(a.off[1])}, ${fmt(a.off[2])}]</span> <span class="t-mute">(${Math.round(100 * a.off[0] / a.rel[0])}%)</span>`);
    });
    const ly = top + rowH * rows.length + 52;
    el('rect', { x: x0, y: ly - 9, width: 14, height: 9, fill: C.relPt, rx: 2 }, svg);
    el('text', { x: x0 + 19, y: ly, 'font-size': 10, fill: C.ink2 }, svg, 'model');
    el('rect', { x: x0 + 70, y: ly - 9, width: 14, height: 9, fill: C.ours, rx: 2 }, svg);
    el('text', { x: x0 + 89, y: ly, 'font-size': 10, fill: C.ink2 }, svg, 'its offset');
}

// ---------------------------------------------------------------------------------------------
// 5. RQ4: offset gain + extra gain of the regular releases
// ---------------------------------------------------------------------------------------------
function drawBeyond() {
    const svg = document.getElementById('be-svg'); if (!svg) return;
    svg.innerHTML = '';
    const rows = [...REGULAR].sort((a, b) => b.rel - a.rel);
    const l = 50, r = 750, t = 26, b = 220, Y = linear(0, 26, b, t), bw = (r - l) / rows.length;
    for (const v of [0, 5, 10, 15, 20, 25]) {
        el('line', { x1: l, y1: Y(v), x2: r, y2: Y(v), stroke: v === 0 ? '#cbd5e1' : C.grid }, svg);
        el('text', { x: l - 8, y: Y(v) + 4, 'font-size': 10, 'text-anchor': 'end', fill: C.ink3 }, svg, v === 0 ? '0' : '+' + v);
    }
    el('text', { x: 14, y: (t + b) / 2, 'font-size': 11, 'text-anchor': 'middle', fill: C.ink2, transform: `rotate(-90 14 ${(t + b) / 2})` }, svg, 'gain over the base (points)');
    rows.forEach((x, i) => {
        const cx = l + i * bw + bw / 2, w = bw * 0.68, g = el('g', {}, svg);
        el('rect', { x: cx - w / 2, y: Y(x.off), width: w, height: Y(0) - Y(x.off), fill: C.ours }, g);
        el('rect', { x: cx - w / 2, y: Y(x.rel), width: w, height: Y(x.off) - Y(x.rel), fill: C.relPt, 'fill-opacity': 0.75 }, g);
        el('rect', { x: cx - w / 2 - 2, y: t - 10, width: w + 4, height: b - t + 10, fill: 'transparent' }, g);
        const lab = el('text', { x: cx + 3, y: b + 8, 'font-size': 8.6, 'text-anchor': 'end', fill: C.ink2, transform: `rotate(-55 ${cx + 3} ${b + 8})` }, svg, x.name);
        lab.setAttribute('fill', BASES[x.base].color);
        hover(g, `<b>${x.name}</b> &middot; ${BASES[x.base].name}<br><span class="t-rel">release ${fmt(x.rel)}</span><br>` +
            `<span class="t-ours">offset ${fmt(x.off)}</span><br>extra gain ${fmt(x.rel - x.off)}`);
    });
    ORDER.forEach((k, i) => el('text', { x: r - (2 - i) * 92, y: t - 10, 'font-size': 10, 'text-anchor': 'end', fill: BASES[k].color, 'font-weight': 600 }, svg, BASES[k].name));
    const ly = t - 10;
    el('rect', { x: l + 4, y: ly - 9, width: 14, height: 10, fill: C.ours }, svg);
    el('text', { x: l + 23, y: ly, 'font-size': 10, fill: C.ink2 }, svg, 'offset gain');
    el('rect', { x: l + 110, y: ly - 9, width: 14, height: 10, fill: C.relPt, 'fill-opacity': 0.75 }, svg);
    el('text', { x: l + 129, y: ly, 'font-size': 10, fill: C.ink2 }, svg, 'extra gain (release minus offset)');
}

// ---------------------------------------------------------------------------------------------
// Page plumbing
// ---------------------------------------------------------------------------------------------
function initCopy() {
    document.querySelectorAll('.code-copy').forEach(b => b.addEventListener('click', () => {
        navigator.clipboard.writeText(document.getElementById(b.dataset.target).textContent).then(() => {
            const old = b.textContent; b.textContent = 'Copied!'; setTimeout(() => { b.textContent = old; }, 1600);
        });
    }));
}

function initArxiv() {
    document.querySelectorAll('.arxiv-link').forEach(a => {
        if (ARXIV_URL) { a.href = ARXIV_URL; return; }
        a.classList.add('disabled'); a.title = 'Coming soon'; a.removeAttribute('target');
        a.addEventListener('click', e => e.preventDefault());
    });
}

function initNav() {
    const nav = document.getElementById('topnav'), hero = document.querySelector('.hero');
    const onScroll = () => nav.classList.toggle('visible', window.scrollY > hero.offsetHeight - 80);
    window.addEventListener('scroll', onScroll, { passive: true }); onScroll();
    const links = [...document.querySelectorAll('.topnav-links a')];
    const obs = new IntersectionObserver(entries => entries.forEach(en => {
        if (en.isIntersecting) links.forEach(a => a.classList.toggle('active', a.getAttribute('href') === '#' + en.target.id));
    }), { rootMargin: '-45% 0px -50% 0px' });
    links.forEach(a => { const s = document.querySelector(a.getAttribute('href')); if (s) obs.observe(s); });
}

function initLightbox() {
    document.querySelectorAll('.gallery-grid img, .method-fig img').forEach(img => img.addEventListener('click', () => {
        const o = document.createElement('div'); o.className = 'lightbox'; o.innerHTML = `<img src="${img.src}" alt="${img.alt}">`;
        const close = () => { o.remove(); document.removeEventListener('keydown', onKey); };
        const onKey = e => { if (e.key === 'Escape') close(); };
        o.addEventListener('click', close); document.addEventListener('keydown', onKey); document.body.appendChild(o);
    }));
}

document.addEventListener('DOMContentLoaded', () => {
    // respect reduced-motion: show the poster frame with controls instead of autoplaying
    const heroVideo = document.querySelector('.hero-media video');
    if (heroVideo && window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
        heroVideo.removeAttribute('autoplay'); heroVideo.pause(); heroVideo.controls = true;
    }
    initArxiv(); initNav(); initCopy(); initLightbox();
    initSplit(); initPlateau(); drawShared(); drawExchange(); drawOrigin(); drawAdapters(); drawBeyond();
    if (window.renderMathInElement) {
        renderMathInElement(document.body, { delimiters: [{ left: '$$', right: '$$', display: true }, { left: '\\(', right: '\\)', display: false }] });
    }
});
