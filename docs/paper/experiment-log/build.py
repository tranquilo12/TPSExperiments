"""Build the chronological edition from local records. No model or network access."""
from base64 import b64encode
from dataclasses import dataclass
from html import escape
import json
from pathlib import Path
import re
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EXP = ROOT / 'experiments'
LOCK = json.loads((HERE.parent / 'publication.lock.json').read_text())
V = LOCK['values']
TITLE = 'Chasing 100 TPS on Metal'
SERIES = 'The Experiment Log'
PARTS = {
    1: ('I', 'Getting past 100 tokens per second', '23–25 November', 'part-1'),
    2: ('II', 'Making the improvement repeatable', '26–30 November', 'part-2'),
    3: ('III', 'Finding the practical limit', '1–11 December', 'part-3'),
}


def record(n):
    folder, = EXP.glob(f'{n:02}-*')
    return folder


def run(n, pattern):
    p, = (record(n) / 'runs').glob(pattern)
    return p


def read(n, pattern):
    return json.loads(run(n, pattern).read_text())


def local(path, label, anchor='', print_label=None):
    assert path.is_file(), path
    href = '../../../' + quote(path.relative_to(ROOT).as_posix()) + anchor
    plabel = print_label or path.name
    return f'<a class="local" href="{href}"><span class="screen">{label}</span><span class="print">{escape(plabel)}</span></a>'


def bench(path, label, lines=''):
    target = ROOT / 'bench' / 'inkling-bench' / path
    return local(target, label, lines, target.name)


def css():
    parts = ['/* ' + (HERE / 'Newsreader-OFL.txt').read_text() + ' */']
    for name, weight, style in [('Regular',400,'normal'),('SemiBold',600,'normal'),('Italic',400,'italic')]:
        data = b64encode((HERE / f'Newsreader-Text-{name}.ttf').read_bytes()).decode()
        parts.append('@font-face{font-family:Newsreader;font-style:%s;font-weight:%s;'
                     'src:url(data:font/ttf;base64,%s) format("truetype")}' % (style,weight,data))
    return '\n'.join(parts + [(HERE / 'reader.css').read_text()])


def row(body, note='', full=False):
    attr = ' full' if full else ''
    aside = f'<aside>{note}</aside>' if note else ''
    return f'<div class="row{attr}"><div>{body}</div>{aside}</div>\n'


def para(body, note=''):
    return row('<p>' + body.replace('\n\n', '</p><p>') + '</p>', note)


def decision(body, note=''):
    return para('<span class="rubric">Decision. </span>' + body, note)


def figure(body, caption):
    return f'<figure>{body}<figcaption>{caption}</figcaption></figure>'


def grid(cols, rows, caption='', kind='', focus=None, align=None, print_col=False):
    align = align or {}
    html = f'<table class="{kind}"><thead><tr>'
    for j, c in enumerate(cols):
        cls = []
        if print_col and j == len(cols) - 1:
            cls.append('print-col')
        if j in align:
            cls.append(align[j])
        attr = f' class="{" ".join(cls)}"' if cls else ''
        html += f'<th scope="col"{attr}>{c}</th>'
    html += '</tr></thead><tbody>'
    for i, cells in enumerate(rows):
        assert len(cells) == len(cols), cells
        html += '<tr class="focus">' if i == focus else '<tr>'
        rcls = f' class="{align[0]}"' if 0 in align else ''
        html += f'<th scope="row"{rcls}>{cells[0]}</th>'
        for j, cell in enumerate(cells[1:], 1):
            cls = []
            if print_col and j == len(cols) - 1:
                cls.append('print-col')
            if j in align:
                cls.append(align[j])
            cattr = f' class="{" ".join(cls)}"' if cls else ''
            uattr = f' data-unit="{cols[j]}"' if kind.startswith('setup') and j > 1 else ''
            html += f'<td{cattr}{uattr}>{cell}</td>'
        html += '</tr>'
    html += '</tbody></table>'
    return figure(html, caption) if caption else html


def change(before, after, note='', labels=('Before','After')):
    # Every fragment is pseudocode, even when a line matches the archived source.
    tagged = (f'{labels[0]} · pseudocode', f'{labels[1]} · pseudocode')
    sides = ''.join(f'<div><span class="heading">{label}</span><code>{escape(code)}</code></div>'
                    for label, code in zip(tagged,(before,after)))
    return row('<div class="steps">' + sides + '</div>', note)


def lines(entries, caption, selected=-1):
    high = max(float(x[1]) for x in entries)
    html = '<div class="chart">'
    for i,(label, value) in enumerate(entries):
        tag = 'b' if i == selected else 'span'
        mode = 'hit' if i == selected else ''
        html += (f'<div>{label}</div><span aria-hidden="true" class="{mode}" '
                 f'style="--pct:{100*float(value)/high:.3f}%"></span>'
                 f'<div class="number">{f"<b>{value}</b>" if tag=="b" else value}</div>')
    return figure(html + '</div>', caption)


def spine(steps):
    return '<ol class="spine">' + ''.join(
        f'<li><b>{key}</b><span>{value}</span></li>' for key,value in steps) + '</ol>'


def weight(group, bits=''):
    return ('<span class="weight"><i>W</i>' + (f'<sup>{bits}b</sup>' if bits else '') +
            f'<sub>{group}</sub></span>')


def turbo(groups, name):
    return (f'<span class="label" role="img" aria-label="Turbo with {name}">Turbo + '
            + ' + '.join(groups) + '</span>')


ORIG = turbo([weight('orig')], 'the original weights')
HEAD = turbo([weight('head',8)], 'eight-bit weights in the vocabulary head')
BOTH = turbo([weight('head',8),weight('QVGO',8)], 'eight-bit weights in the vocabulary head, query, value, gate and attention output')
LABELS = [ORIG, HEAD, BOTH]
NAMES = ['Original weights','8-bit vocabulary head','8-bit head + Q, V, G, O attention']
KEY = ('<b>Q</b> query · <b>V</b> value · <b>G</b> gate · <b>O</b> attention output. '
       'The key projection stays at 16 bits. The vocabulary head scores the next token.')
NOTATION = ('<i>W</i> means weights. The lower label names them. The upper label gives the bits per weight. '
            'The plus sign means “with”. We keep all other weights as supplied.')
READ = ('<b>Two choices.</b> Greedy decoding takes the highest score. Sampling draws a token from the model’s probability distribution.')
PROMPTS = [('short_code','Short code'),('long_code','Long code'),('math_reasoning','Math'),('chat_prose','Chat')]


@dataclass
class Page:
    n: int
    date: str
    slug: str
    title: str
    outcome: str
    lead: str
    lead_note: str
    body: str
    sources: tuple
    @property
    def part(self):
        return 1 if self.n <= 6 else 2 if self.n <= 11 else 3


pages = []


def page(n, date, slug, title, outcome, body, *sources, lead='', lead_note=''):
    assert lead, f'Missing Layer 1 lead on {slug}'
    pages.append(Page(n,date,slug,title,outcome,lead,lead_note,body,sources))


def setup_table(values, caption, headers, baseline='DFlash 2', baseline_note='Original weights'):
    labels = [f'<span class="label">{baseline}</span>'] + LABELS
    notes = [baseline_note] + NAMES
    kind = 'setup cols-2' if len(headers) == 2 else 'setup'
    return row(grid(['Setup','Weights'] + headers,
                    [[labels[i],notes[i],*cells] for i,cells in enumerate(values)],
                    caption,kind,3),full=True)


def source(n, pattern, label):
    target = run(n, pattern)
    plabel = target.name
    if '/' in pattern and plabel == 'summary.json':
        sub = re.sub(r'^\d{4}(?:-\d{2}-\d{2}|\d{4}T\d+Z?)-', '', target.parent.name)
        plabel = f'{sub}/{plabel}'
    return local(target, label, print_label=plabel)


def _svg(w, h, body, label):
    return (f'<svg class="svg-fig" viewBox="0 0 {w} {h}" role="img" aria-label="{escape(label)}">'
            f'{body}</svg>')


def series_svg():
    # Exact dated 4-prompt greedy decode rates from archived run JSONs.
    u7 = read(7, 'unsloth_b12649_m3max.json')['modes']['b12649_dspark_off']['inkling_bench']['t0']
    tf6 = read(6, 'turbo_final_bench.json')['t0']
    u10 = read(10, 'unified_m3max.json')['arms']
    t2 = read(11, 'm3max_turbo2_final.json')['t0']
    t3 = read(11, 'm3max_turbo3_final.json')['t0_summary']
    pts = [
        ('Desktop · no drafter (26 Nov)', u7['mean_of_means_tps'], False),
        ('Stock MLX (27 Nov)', u10['stock_mlx_no_draft']['t0']['mean_tps'], False),
        ('Fused Metal (27 Nov)', u10['fused_metal_no_draft']['t0']['mean_tps'], False),
        ('DFlash 2 (25 Nov)', tf6['base']['mean_tps'], False),
        ('Turbo v1 (25 Nov)', tf6['C']['mean_tps'], True),
        ('Turbo v2 (28 Nov)', t2['turbo2_mean_tps'], True),
        ('Turbo v3 (29 Nov)', t3['turbo3_tps'], True),
    ]
    x0, span, mx = 166.0, 256.0, 120.0
    x100 = x0 + span * 100.0 / mx
    out = [f'<line x1="{x100:.1f}" y1="14" x2="{x100:.1f}" y2="144" stroke="var(--rule)" stroke-dasharray="3 3"/>',
           f'<text x="{x100:.1f}" y="10" font-size="10" fill="var(--accent)" text-anchor="middle">100 tok/s</text>']
    for i, (name, val, hit) in enumerate(pts):
        y = 26 + i * 19
        xv = x0 + span * val / mx
        col = 'var(--accent)' if hit else 'var(--ink)'
        trk = 'var(--accent)' if hit else 'var(--note)'
        fw = '600' if hit else '400'
        out.append(f'<text x="{x0 - 8:.1f}" y="{y + 4}" font-size="11" fill="var(--ink)" text-anchor="end">{escape(name)}</text>')
        out.append(f'<line x1="{x0:.1f}" y1="{y}" x2="{xv:.1f}" y2="{y}" stroke="{trk}" stroke-width="{"2" if hit else "1.2"}"/>')
        out.append(f'<circle cx="{xv:.1f}" cy="{y}" r="{"3.8" if hit else "3"}" fill="{col}"/>')
        out.append(f'<text x="476" y="{y + 4}" font-size="11" font-weight="{fw}" fill="{col}" text-anchor="end">{val:.2f}</text>')
    return _svg(480, 150, ''.join(out), 'Selected greedy decode rates ordered by speed')


def schedule_svg():
    # Scaled 8-route / 4-slot schematic of 64 routes -> 32 slots (Exp 03).
    out = []
    out.append('<text x="0" y="32" font-size="11" font-weight="600" fill="var(--ink)">Original (8 slots)</text>')
    out.append('<text x="0" y="84" font-size="11" font-weight="600" fill="var(--accent)">Compact (4 slots)</text>')
    slots = [('E1', True), ('exit', False), ('E2', True), ('E3', True), ('exit', False), ('E4', True), ('exit', False), ('E5', True)]
    for i, (lbl, active) in enumerate(slots):
        x = 114 + i * 44
        stroke = 'var(--ink)' if active else 'var(--note)'
        dash = '' if active else ' stroke-dasharray="3 2"'
        fill = 'var(--ink)' if active else 'var(--note)'
        out.append(f'<rect x="{x}" y="16" width="38" height="20" fill="none" stroke="{stroke}"{dash}/>')
        out.append(f'<text x="{x + 19}" y="30" font-size="10" fill="{fill}" text-anchor="middle">{lbl}</text>')
    for a, b, lbl in [(0, 1, 'E1×2'), (2, 2, 'E2'), (3, 4, 'E3×2'), (5, 6, 'E4×2'), (7, 7, 'E5')]:
        xa, xb = 114 + a * 44, 114 + b * 44 + 38
        out.append(f'<line x1="{xa}" y1="11" x2="{xb}" y2="11" stroke="var(--rule)"/>')
        out.append(f'<text x="{(xa + xb)/2:.1f}" y="9" font-size="10" fill="var(--note)" text-anchor="middle">{lbl}</text>')
    for i, lbl in enumerate(['S0: E1', 'S1: E2', 'S2: E3', 'S3: E4']):
        x = 114 + i * 62
        out.append(f'<rect x="{x}" y="68" width="54" height="20" fill="none" stroke="var(--ink)"/>')
        out.append(f'<text x="{x + 27}" y="82" font-size="10" fill="var(--ink)" text-anchor="middle">{lbl}</text>')
    out.append('<rect x="396" y="68" width="64" height="20" fill="none" stroke="var(--accent)" stroke-width="1.3"/>')
    out.append('<text x="428" y="82" font-size="10" font-weight="600" fill="var(--accent)" text-anchor="middle">S0: E5</text>')
    out.append('<path d="M 141 68 C 141 52, 428 52, 428 66" fill="none" stroke="var(--accent)" stroke-width="1.2"/>')
    out.append('<polygon points="425,63 431,63 428,68" fill="var(--accent)"/>')
    out.append('<text x="284" y="50" font-size="10" fill="var(--accent)" text-anchor="middle">Slot 0 steps by +4 to remaining expert E5</text>')
    return _svg(480, 94, ''.join(out), 'Eight routes grouped into five expert runs and visited by four slots')


def dotplot_svg(probs):
    # Paired dot-plot of "compose" vs "coding" probabilities from LOCK['charts']['13'].
    names = ['Original', 'Broad 8-bit', 'Head + QVGO 8-bit']
    lo, hi, x0, x1 = 8.0, 26.0, 146.0, 446.0

    def xp(v):
        return x0 + (x1 - x0) * (v - lo) / (hi - lo)
    out = [
        '<circle cx="150" cy="10" r="3.8" fill="var(--accent)"/>',
        '<text x="158" y="14" font-size="11" fill="var(--accent)">“compose”</text>',
        '<circle cx="236" cy="10" r="3.8" fill="var(--paper)" stroke="var(--ink)" stroke-width="1.5"/>',
        '<text x="244" y="14" font-size="11" fill="var(--ink)">“coding”</text>',
    ]
    for tick in (10, 15, 20, 25):
        tx = xp(tick)
        out.append(f'<line x1="{tx:.1f}" y1="22" x2="{tx:.1f}" y2="96" stroke="var(--rule)"/>')
        out.append(f'<text x="{tx:.1f}" y="110" font-size="10" fill="var(--note)" text-anchor="middle">{tick}%</text>')
    for i, (name, (comp, cod)) in enumerate(zip(names, probs)):
        y = 36 + i * 26
        xc, xd = xp(comp), xp(cod)
        flipped = cod > comp
        lcol = 'var(--accent)' if flipped else 'var(--note)'
        out.append(f'<text x="{x0 - 10:.1f}" y="{y + 4}" font-size="11" font-weight="{"600" if flipped else "400"}" fill="{"var(--accent)" if flipped else "var(--ink)"}" text-anchor="end">{name}</text>')
        out.append(f'<line x1="{min(xc, xd):.1f}" y1="{y}" x2="{max(xc, xd):.1f}" y2="{y}" stroke="{lcol}" stroke-width="{"1.8" if flipped else "1.2"}"/>')
        out.append(f'<circle cx="{xc:.1f}" cy="{y}" r="4" fill="var(--accent)"/>')
        out.append(f'<circle cx="{xd:.1f}" cy="{y}" r="4" fill="var(--paper)" stroke="var(--ink)" stroke-width="1.5"/>')
        if comp >= cod:
            out.append(f'<text class="halo" x="{xd - 7:.1f}" y="{y + 4}" font-size="10" fill="var(--ink)" text-anchor="end">{cod:.2f}%</text>')
            out.append(f'<text class="halo" x="{xc + 7:.1f}" y="{y + 4}" font-size="10" fill="var(--accent)" text-anchor="start">{comp:.2f}%</text>')
        else:
            out.append(f'<text class="halo" x="{xc - 7:.1f}" y="{y + 4}" font-size="10" fill="var(--accent)" text-anchor="end">{comp:.2f}%</text>')
            out.append(f'<text class="halo" x="{xd + 7:.1f}" y="{y + 4}" font-size="10" font-weight="600" fill="var(--ink)" text-anchor="start">{cod:.2f}%</text>')
    return _svg(480, 114, ''.join(out), 'Probability of compose and coding across three weight settings')


def dcut_svg():
    # Two-panel 2-level D-Cut tree schematic (Part II cutoff).
    out = ['<line x1="238" y1="6" x2="238" y2="140" stroke="var(--rule)"/>']
    for panel_idx, dx in enumerate((0, 250)):
        title = 'No cutoff · 5 nodes checked' if panel_idx == 0 else 'Cutoff 0.25 · 2 nodes checked'
        out.append(f'<text x="{dx}" y="14" font-size="11" font-weight="600" fill="var(--ink)">{title}</text>')
        rx, ry = dx + 18, 72
        n1 = [(dx + 104, 38, 'cat', '0.60', True), (dx + 104, 74, 'dog', '0.24', panel_idx == 0), (dx + 104, 110, 'fox', '0.16', panel_idx == 0)]
        # Edges level 0 -> level 1
        for x, y, word, score, kept in n1:
            is_target = word == 'dog'
            col = 'var(--accent)' if (panel_idx == 0 and is_target) else ('var(--ink)' if kept else 'var(--note)')
            dash = '' if kept else ' stroke-dasharray="3 2"'
            sw = '1.7' if (panel_idx == 0 and is_target) else '1.1'
            out.append(f'<line x1="{rx + 18}" y1="{ry}" x2="{x - 30}" y2="{y}" stroke="{col}" stroke-width="{sw}"{dash}/>')
        # Edges level 1 -> level 2
        for y1, w2, kept, is_target in [(38, 'sleeps', True, False), (74, 'barks', panel_idx == 0, True)]:
            x1, x2 = dx + 104, dx + 190
            col = 'var(--accent)' if (panel_idx == 0 and is_target) else ('var(--ink)' if kept else 'var(--note)')
            dash = '' if kept else ' stroke-dasharray="3 2"'
            sw = '1.7' if (panel_idx == 0 and is_target) else '1.1'
            out.append(f'<line x1="{x1 + 32}" y1="{y1}" x2="{x2 - 8}" y2="{y1}" stroke="{col}" stroke-width="{sw}"{dash}/>')
            out.append(f'<text x="{x2}" y="{y1 + 4}" font-size="10" font-weight="{"600" if (panel_idx == 0 and is_target) else "400"}" fill="{col}">“{w2}”</text>')
        # Root & Level 1 labels
        out.append(f'<text x="{rx}" y="{ry + 4}" font-size="11" fill="var(--ink)" text-anchor="middle">“the”</text>')
        for x, y, word, score, kept in n1:
            is_target = word == 'dog'
            col = 'var(--accent)' if (panel_idx == 0 and is_target) else ('var(--ink)' if kept else 'var(--note)')
            fw = '600' if (panel_idx == 0 and is_target) else '400'
            out.append(f'<text x="{x}" y="{y + 4}" font-size="10" font-weight="{fw}" fill="{col}" text-anchor="middle">“{word}” {score}</text>')
        if panel_idx == 1:
            out.append(f'<text x="{dx + 190}" y="90" font-size="10" fill="var(--note)">pruned</text>')
        foot = 'Picks “dog”, accepts “barks” → 2+ tokens' if panel_idx == 0 else 'Supplies “dog”, ends round → 1 token'
        fcol = 'var(--accent)' if panel_idx == 0 else 'var(--note)'
        out.append(f'<text x="{dx}" y="136" font-size="10" font-weight="{"600" if panel_idx == 0 else "400"}" fill="{fcol}">{foot}</text>')
    return _svg(480, 144, ''.join(out), 'Two-level draft tree without and with a 0.25 cutoff')


def scatter_svg():
    # Tokens per round vs ms per round across six archived configurations (Part III opener).
    u10 = read(10, 'unified_m3max.json')['arms']
    s12 = read(12, '*12a*/summary.json')['comparisons']['legacy_T0_all']
    pts = [
        ('Stock MLX (30.2)', u10['stock_mlx_no_draft']['t0']['mean_ms_per_round'], u10['stock_mlx_no_draft']['t0']['mean_accept'], 6, 4, 'start', False),
        ('Fused + DSpark (74.4)', u10['fused_metal_dspark']['t0']['mean_ms_per_round'], u10['fused_metal_dspark']['t0']['mean_accept'], 6, 4, 'start', False),
        ('Fused + DFlash 2 (96.5)', u10['fused_metal_dflash2']['t0']['mean_ms_per_round'], u10['fused_metal_dflash2']['t0']['mean_accept'], 44, 15, 'end', False),
        ('Turbo v1 (106.0)', u10['turbo_cand_c_qvgo8']['t0']['mean_ms_per_round'], u10['turbo_cand_c_qvgo8']['t0']['mean_accept'], -6, -8, 'end', False),
        ('Turbo v3 · 8b (108.9)', s12['v3_mxfp8']['pooled']['ms_per_round'], s12['v3_mxfp8']['pooled']['mean_accept_len'], -6, -8, 'end', False),
        ('4-bit (102.3 tok/s)', s12['v3_nvfp4']['pooled']['ms_per_round'], s12['v3_nvfp4']['pooled']['mean_accept_len'], -8, 1, 'end', True),
    ]
    x0, x1, y0, y1 = 44.0, 460.0, 114.0, 16.0
    xlo, xhi, ylo, yhi = 30.0, 48.0, 0.5, 4.8

    def px(v):
        return x0 + (x1 - x0) * (v - xlo) / (xhi - xlo)

    def py(v):
        return y0 - (y0 - y1) * (v - ylo) / (yhi - ylo)
    out = []
    for yv in (1, 2, 3, 4):
        yy = py(yv)
        out.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x1}" y2="{yy:.1f}" stroke="var(--rule)"/>')
        out.append(f'<text x="{x0 - 6}" y="{yy + 3.5:.1f}" font-size="10" fill="var(--note)" text-anchor="end">{yv}</text>')
    for xv in (32, 36, 40, 44, 48):
        xx = px(xv)
        out.append(f'<text x="{xx:.1f}" y="{y0 + 14}" font-size="10" fill="var(--note)" text-anchor="middle">{xv} ms</text>')
    out.append(f'<text x="{x0}" y="11" font-size="10" fill="var(--note)">Tokens / round</text>')
    # 100 tok/s hairline: y = 0.1 * x
    out.append(f'<line x1="{px(30):.1f}" y1="{py(3.0):.1f}" x2="{px(48):.1f}" y2="{py(4.8):.1f}" stroke="var(--accent)" stroke-dasharray="4 3"/>')
    out.append(f'<text x="{px(47.8):.1f}" y="{py(4.8) - 4:.1f}" font-size="10" fill="var(--accent)" text-anchor="end">100 tok/s line</text>')
    # Arrow from 8-bit to 4-bit
    x8, y8 = px(pts[4][1]), py(pts[4][2])
    x4, y4 = px(pts[5][1]), py(pts[5][2])
    dxv, dyv = x4 - x8, y4 - y8
    dist = (dxv * dxv + dyv * dyv) ** 0.5
    ux, uy = dxv / dist, dyv / dist
    ax0, ay0 = x8 + ux * 4.5, y8 + uy * 4.5
    ax1, ay1 = x4 - ux * 5.0, y4 - uy * 5.0
    bx, by = ax1 - ux * 5.0, ay1 - uy * 5.0
    px1, py1 = bx - uy * 2.8, by + ux * 2.8
    px2, py2 = bx + uy * 2.8, by - ux * 2.8
    out.append(f'<line x1="{ax0:.1f}" y1="{ay0:.1f}" x2="{bx:.1f}" y2="{by:.1f}" stroke="var(--accent)" stroke-width="1.3"/>')
    out.append(f'<polygon points="{ax1:.1f},{ay1:.1f} {px1:.1f},{py1:.1f} {px2:.1f},{py2:.1f}" fill="var(--accent)"/>')
    for lbl, ms, acc, dx, dy, anc, hit in pts:
        cx, cy = px(ms), py(acc)
        col = 'var(--accent)' if hit else 'var(--ink)'
        out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{"4" if hit else "3.3"}" fill="{col}"/>')
        out.append(f'<text class="halo" x="{cx + dx:.1f}" y="{cy + dy:.1f}" font-size="10" font-weight="{"600" if hit else "400"}" fill="{col}" text-anchor="{anc}">{lbl}</text>')
    return _svg(480, 134, ''.join(out), 'Tokens per round versus milliseconds per round across six settings')


def union_svg():
    # Expert-union micro-schematic (Part III four-users).
    out = []

    def box(x, y, txt, hit=False):
        col = 'var(--accent)' if hit else 'var(--ink)'
        fw = '600' if hit else '400'
        out.append(f'<rect x="{x}" y="{y}" width="32" height="22" fill="none" stroke="{col}" stroke-width="{"1.4" if hit else "1"}"/>')
        out.append(f'<text x="{x + 16}" y="{y + 15}" font-size="10" font-weight="{fw}" fill="{col}" text-anchor="middle">{txt}</text>')
    out.append('<text x="0" y="13" font-size="10" fill="var(--note)">Token A (2 routes)</text>')
    box(4, 20, 'E2')
    box(40, 20, 'E5', True)
    out.append('<text x="96" y="35" font-size="11" fill="var(--note)" text-anchor="middle">+</text>')
    out.append('<text x="118" y="13" font-size="10" fill="var(--note)">Token B (2 routes)</text>')
    box(122, 20, 'E5', True)
    box(158, 20, 'E7')
    out.append('<text x="218" y="35" font-size="11" fill="var(--note)" text-anchor="middle">→</text>')
    out.append('<text x="242" y="13" font-size="10" font-weight="600" fill="var(--accent)">3 distinct experts read</text>')
    box(246, 20, 'E2')
    box(282, 20, 'E5', True)
    box(318, 20, 'E7')
    return _svg(480, 50, ''.join(out), 'Two tokens sharing expert E5 require three distinct weight reads')


def tie_svg(splits):
    # 9-row bf16 ULP step ruler across all greedy splits (Part III output).
    x0, x1, mx = 152.0, 392.0, 0.25

    def xp(v):
        return x0 + (x1 - x0) * v / mx
    xstep = xp(0.125)
    out = [
        '<text x="0" y="13" font-size="10" font-weight="600" fill="var(--note)">Model · prompt</text>',
        f'<text x="{x0:.1f}" y="13" font-size="10" fill="var(--note)" text-anchor="middle">0</text>',
        f'<text x="{xstep:.1f}" y="13" font-size="10" font-weight="600" fill="var(--accent)" text-anchor="middle">0.125 (1 bf16 step)</text>',
        f'<text x="{x1:.1f}" y="13" font-size="10" fill="var(--note)" text-anchor="middle">0.25</text>',
        '<text x="476" y="13" font-size="10" font-weight="600" fill="var(--note)" text-anchor="end">Full list</text>',
        f'<line x1="{x0:.1f}" y1="20" x2="{x0:.1f}" y2="196" stroke="var(--rule)"/>',
        f'<line x1="{xstep:.1f}" y1="20" x2="{xstep:.1f}" y2="196" stroke="var(--accent)" stroke-dasharray="3 3"/>',
        f'<line x1="{x1:.1f}" y1="20" x2="{x1:.1f}" y2="196" stroke="var(--rule)"/>',
    ]
    for i, s in enumerate(splits):
        y = 32 + i * 19
        xs, xe = xp(s['s_gap']), xp(s['e_gap'])
        over = not s['tie']
        full_new = s['full'] == 'New'
        near = abs(xs - xe) < 6.0
        ye, ys = (y - 2.2, y + 2.2) if near else (y, y)
        out.append(f'<line x1="{x0:.1f}" y1="{y}" x2="{x1:.1f}" y2="{y}" stroke="var(--rule)" opacity="0.45"/>')
        out.append(f'<text x="{x0 - 8:.1f}" y="{y + 3.5}" font-size="10" font-weight="{"600" if over else "400"}" fill="{"var(--ink)" if over else "var(--note)"}" text-anchor="end">{escape(s["label"])}</text>')
        out.append(f'<line x1="{min(xs, xe):.1f}" y1="{y}" x2="{max(xs, xe):.1f}" y2="{y}" stroke="{"var(--ink)" if over else "var(--note)"}" stroke-width="1.3"/>')
        out.append(f'<circle cx="{xe:.1f}" cy="{ye:.1f}" r="3.2" fill="var(--ink)"/>')
        out.append(f'<circle cx="{xs:.1f}" cy="{ys:.1f}" r="3.2" fill="var(--paper)" stroke="var(--ink)" stroke-width="1.4"/>')
        if over:
            # Place numeric gaps cleanly away from the left label column and 0.125 divider.
            if xe < xstep - 30 and xs > xstep + 30:
                out.append(f'<text x="{xe + 6:.1f}" y="{y - 4.5}" font-size="10" fill="var(--note)" text-anchor="start">{s["e_gap"]:.3f}</text>')
                out.append(f'<text x="{xs - 6:.1f}" y="{y - 4.5}" font-size="10" fill="var(--note)" text-anchor="end">{s["s_gap"]:.3f}</text>')
            else:
                note = f'{s["s_gap"]:.3f} / {s["e_gap"]:.3f}'
                out.append(f'<text x="{min(xs, xe) - 6:.1f}" y="{y + 3.5}" font-size="10" fill="var(--note)" text-anchor="end">{note}</text>')
        fcol = 'var(--accent)' if full_new else 'var(--ink)'
        out.append(f'<text x="476" y="{y + 3.5}" font-size="10" font-weight="{"600" if full_new else "400"}" fill="{fcol}" text-anchor="end">{"New" if full_new else "Old"}</text>')
    out.append('<circle cx="156" cy="212" r="3.2" fill="var(--paper)" stroke="var(--ink)" stroke-width="1.4"/>')
    out.append('<text x="164" y="216" font-size="10" fill="var(--note)">Old-list replay gap</text>')
    out.append('<circle cx="272" cy="212" r="3.2" fill="var(--ink)"/>')
    out.append('<text x="280" y="216" font-size="10" fill="var(--note)">New-list replay gap</text>')
    return _svg(480, 224, ''.join(out), 'Score gaps at all nine splits against one bf16 step of 0.125')


def controlled_nov27_svg():
    # Controlled 27 Nov four-prompt greedy decode rates (256 tokens, single stream) from publication.lock.json.
    bars = [
        ('Original MLX (no drafter)', float(V['s0']), False),
        ('Combined Metal (no drafter)', float(V['f0']), False),
        ('Combined Metal + DSpark', float(V['x0']), False),
        ('DFlash 2 (original weights)', float(V['c0']), False),
        ('Turbo + 8-bit head & QVGO', float(V['C0']), True),
    ]
    x0, span, mx = 178.0, 242.0, 120.0
    x100 = x0 + span * 100.0 / mx
    out = [f'<line x1="{x100:.1f}" y1="14" x2="{x100:.1f}" y2="112" stroke="var(--rule)" stroke-dasharray="3 3"/>',
           f'<text x="{x100:.1f}" y="10" font-size="10" fill="var(--accent)" text-anchor="middle">100 tok/s</text>']
    for i, (name, val, hit) in enumerate(bars):
        y = 26 + i * 20
        xv = x0 + span * val / mx
        col = 'var(--accent)' if hit else 'var(--ink)'
        trk = 'var(--accent)' if hit else 'var(--note)'
        fw = '600' if hit else '400'
        out.append(f'<text x="{x0 - 8:.1f}" y="{y + 4}" font-size="11" font-weight="{fw}" fill="{col}" text-anchor="end">{escape(name)}</text>')
        out.append(f'<line x1="{x0:.1f}" y1="{y}" x2="{xv:.1f}" y2="{y}" stroke="{trk}" stroke-width="{"2.2" if hit else "1.3"}"/>')
        out.append(f'<circle cx="{xv:.1f}" cy="{y}" r="{"4" if hit else "3"}" fill="{col}"/>')
        out.append(f'<text x="476" y="{y + 4}" font-size="11" font-weight="{fw}" fill="{col}" text-anchor="end">{val:.2f}</text>')
    return _svg(480, 122, ''.join(out), 'Controlled 27 November greedy decode rates on the same four prompts')


def part_one():
    first, second = [read(1, f'bench_bf16_{d}_t0.json') for d in ('dspark','dflash2')]
    rows = [[label, *(f"{d['prompts'][p]['median_decode_tps']:.2f}" for d in (first,second))]
            for p,label in PROMPTS]
    rows.append(['Mean', *[f"{d['mean_median_decode_tps']:.2f}" for d in (first,second)]])
    page(1,'23–25 Nov','first-draft','How did we first pass 100 tokens per second?', 'Kept DFlash 2. Chat fell short.',
        para('Moving to MLX and pairing the main model with a small speculative drafter let one check accept several tokens at once, raising average speed past 100 tokens/s.',
             'With llama.cpp and DSpark we saw 37.9 tokens/s on short code; the tests below switched to MLX.') +
        row(grid(['Illustration','First','Second','Third'],[
            ['Draft','read','the','disk'],['Main model','read','the','cache']],
            '<b>One verification round.</b> The target accepts two proposals (“read”, “the”) and supplies “cache”, yielding three tokens from one check.','words'),
            'A token is a word, part of a word, or punctuation. The drafter proposes ahead; the target verifies.') +
        change('drafter = DSpark\nmax_draft = 5','drafter = DFlash2\nmax_draft = 7',
               'We changed both the drafter model and its draft cap, so this test measures their combined effect.') +
        row(grid(['Prompt','DSpark','DFlash 2'],rows,
                 '<b>Greedy decode, tokens/s.</b> Two runs per prompt with a 192-token limit; table averages the four medians.',focus=4),READ) +
        decision('We kept DFlash 2. Its four-prompt mean exceeded 100, yet open chat reached only 70.53 and two tasks failed. '
                 'Next we tested whether cutting draft length early saved wasted work when proposals missed.',
                 'A separate test used eight bits across more of the target and a limit of three. It reached 88.97 tokens/s and failed the probability check.'),
        source(1,'bench_bf16_dspark_t0.json','DSpark'),source(1,'bench_bf16_dflash2_t0.json','DFlash 2'),
        source(1,'tier4_live_dflash2.json','Task results'),
        lead='A small draft model lifted average greedy speed past 100 tokens per second with DFlash 2, though open chat reached only 70.53 and two quality tasks still failed.',
        lead_note='Baseline desktop software ran 25–27 tokens/s across four prompts (192-token limit).')
    confirmation = read(2,'council_confirmation.json')
    joint = confirmation['joint']
    cases = {(r['case'],r['temp']):r for r in confirmation['cells']}
    def pct(x):
        return f'{100*(x-1):+.1f}%'.replace('-','−')
    def median_pair(prompt, mode):
        result = cases[prompt,mode]
        return f"{result['control']:.1f} → {result['candidate']:.1f}"

    page(2,'25 Nov','draft-length','When should the drafter stop early?', 'Kept the fixed limit of seven.',
        para('Tracking trailing acceptance across the last four rounds dropped the draft limit to five whenever the mean fell to ≤ 0.50.',
             'Requests started at seven; rates between 0.50 and 0.75 left the active cap unchanged.') +
        row(grid(['Round','1','2','3','4','Mean'],[['Accepted','½','¼','½','¾','½']],
                 '<b>Control threshold.</b> Trailing mean 0.50 triggers five drafts next.'),
            'Applies only to the following round.') +
        change('limit = 7','if mean <= .50: limit = 5\nif mean >= .75: limit = 7',
               'Adjusts the next round without cutting active drafts.') +
        row(grid(['Prompt','Greedy','Sampled'], [
                 [name,median_pair(prompt,0),median_pair(prompt,1)] for prompt,name in PROMPTS],
                 '<b>Median tokens/s.</b> Fixed seven-token cap vs adaptive threshold.'),
            'Math slowed in both modes while code and chat gained slightly.') +
        para(f'Combined gain across pairs was <b>{pct(joint["ratio"])}</b> '
             f'(95% CI {pct(joint["lower"])} to {pct(joint["upper"])})—below our 3% bar—while 8-bit drafter weights or wider GPU blocks slowed chat 16.7% and code 19.5%.',
             '6 greedy and 16 sampled pairs per prompt.') +
        decision('We kept seven draft tokens and turned to trimming target verification.'),
        source(2,'council_protocol.json','Rule'),source(2,'council_confirmation.json','Pairs'),
        source(2,'council_quality_decision.json','Quality'),source(2,'council_expert_tile.json','GPU work'),
        lead='Shortening drafts to five after slow rounds passed all 22 tasks yet missed our 3% bar and risked a slowdown. We kept the fixed limit of seven.',
        lead_note='24 greedy and 64 sampled pairs across four prompts.')
    grid_runs = [read(3,f'fixed_grid_m3max{s}.json')['median_ms'] for s in ('','_confirm')]
    results = []
    for name, measurements in zip(('First','Repeat'),grid_runs):
        for key, prompt in [('chat_prose','Chat'),('short_code','Code')]:
            pair = measurements[key+'/w8']
            old,new = pair['installed'],pair['compact_fixed']
            results.append([name+' · '+prompt, f'{old:.2f}', f'{new:.2f}', f'{100*(1-new/old):.2f}%'])
    page(3,'25 Nov','verification','Could the GPU check eight rows faster?', 'Kept the existing schedule.',
        para('For each of eight candidate token positions (“rows”), the target activates eight of 128 small specialist networks called experts—64 selections in all. '
             'Grouping matching experts lets duplicate follower lanes exit early, so a 32-slot compact schedule can step cleanly over the remaining active work.',
             'In real eight-row checks, 52–54% of the original 64 lanes exited empty.') +
        row(figure(schedule_svg(),
                   '<b>Scaled example (8 routes, 4 slots).</b> Slots 0–3 process experts E1–E4; slot 0 then advances by +4 to finish trailing expert E5.'),
            'Slot 0 returns only when more distinct experts remain active than compact slots available.') +
        change('slots = 8 * rows','slots = min(32, 8 * rows)',
               'Compact lanes advance by 32 across active expert groups without altering any numerical outputs.') +
        row(grid(['Session · prompt','64 slots','32 slots','Saved'], results,
                 '<b>Median check time, ms.</b> Twelve pairs per cell; percentages computed before display rounding.'),
            'We required at least 3% time saved to replace the verified 64-slot GPU schedule.') +
        decision('All 24 answer pairs matched, and the median check time fell in all four comparisons, yet even the largest saving stayed below 3% so we kept the 64-slot schedule. '
                 'Could offering twice as many candidate choices help chat match more tokens?'),
        source(3,'fixed_grid_m3max.json','First session'),source(3,'fixed_grid_m3max_confirm.json','Repeat'),
        lead='Grouping active experts let a 32-slot schedule trim median checks with 24/24 matches, yet savings stayed under 3%. We kept 64 slots.',
        lead_note='Occasional short-code trials still ran slower on the compact schedule.')
    data = read(4,'selector_width_summary.json')['cells']
    samples = [('neighbour','Neighbour'),('repair_cafe','Repair café'),('cold_glass','Cold glass'),('invite_revision','Dinner invitation')]
    choices = [[name, *[f"{data[f'{prompt}/T1/K{k}/short']['tps']:.2f}" for k in (16,32)]] for prompt,name in samples]
    page(4,'25 Nov','more-choices','Would twice as many choices help chat?', 'Kept 16 choices.',
        para('At each draft position, the drafter retains a candidate pool of likely tokens; expanding that pool from 16 to 32 lets tokens ranked 17th–32nd enter the tree, '
             'such as when “glass” slips just outside the top 16—though the drafter must still pick that branch when it matters.',
             'Probability coverage at position 1 rose from 92.7% to 95.8% without lengthening drafts.') +
        change('choices = top(scores, 16)','choices = top(scores, 32)',
               'First-position distributional overlap barely moved (71.0% to 71.2%).') +
        row(grid(['Chat prompt','16 choices','32 choices'],choices,
                 '<b>Sampled decode, tokens/s.</b> Widening the candidate pool sped up two chats and slowed two.'),
            'No chat prompt came close to 100 tokens/s at either candidate width.') +
        para('Worse, an unmodified reference model rated the 32-choice text less natural: perplexity penalty jumped from 1.048 to 1.106 (+0.058 nats, natural-log surprise units, per token), '
             'with an upper 95% bound of 0.081 exceeding our 0.050 limit.',
             'Four seeds across 3,072 token positions; higher nats mean lower reference agreement.') +
        decision('We rejected 32 choices because chat stayed below 100 tokens/s and reference drift broke our 0.050-nat rule. Next we checked whether each expert could read shared inputs only once.'),
        source(4,'selector_width_summary.json','Selection and output'),
        lead='Doubling the drafter’s candidate pool from 16 to 32 tokens helped two chats, slowed two others, and pushed text surprise above our quality cutoff. We stayed at 16 choices.',
        lead_note='Measured across four held-out chat prompts (3,072 sampled positions).')
    timings = [[line[0], *(V[k][i][-1] for k in ('initialRows','joinRows','acRows'))]
               for i,line in enumerate(V['initialRows'])]
    page(5,'25 Nov','shared-input','Could two calculations share the same input?', 'Rejected all three versions.',
        para('Each expert computes a value and a gate from one input vector via dot products; merging both reads into one pass kept all 36 outputs identical.',
             'Each weight row multiplies the input vector and sums the products.') +
        row(grid(['Input','× 2','× 3','× 1','Sum'],[
            ['Value weights','4 × 2','1 × 3','2 × 1','13'],
            ['Gate weights','1 × 2','2 × 3','3 × 1','11']],
            '<b>One input, two rows.</b> <span id="sums">The value is 8 + 3 + 2. The gate starts with 2 + 6 + 3.</span> Illustrative weights.','math') +
            '<div class="demo"><label for="first-value">Change the first input</label>'
            '<input type="range" min="0" max="6" value="2" id="first-value">'
            '<button type="button" id="restore">Reset</button>'
            '<output id="results" for="first-value" aria-live="polite">Input 2. Value 13. Gate 11.</output></div>',
            'The gate passes through an activation function before scaling the value.') +
        change('up   = dot(read(x), w0)\ngate = dot(read(x), w1)',
               'v = read(x)\nup   = dot(v, w0)\ngate = dot(v, w1)',
               'One loop loads inputs into <code>values</code> for separate weights and sums.') +
        row(grid(['Prompt','First','Repeat','AC power'],timings,
                 '<b>Check time change (8 rows).</b> Negative is faster; baselines ran 92–119 ms (battery) and 41–44 ms (AC).'),
            'Cold glass is held-out chat; unchanged code varied 7.87% on repeat short code.') +
        decision('All 36 split-thread and single-launch pairs also matched yet missed 3% across prompts; we shelved all three kernels, eyeing <a href="part-3.html#training">drafter training</a><span class="print"> (Part III)</span> after testing smaller weights.'),
        bench('inkling_bench/fused_projection.metal','Metal loop','#L63-L72'),
        *[source(5,'fused_projections_m3max'+suffix+'.json',label) for suffix,label in [('','First'),('_confirm','Repeat'),('_ac','AC')]],
        local(ROOT/'docs/reports/why-inkling-mlx-throughput-improved-thread.md','Research notes','#L1136'),
        lead='Reading each expert input once for value and gate looked faster on battery, then reversed on repeat and AC runs. None of the three kernels met 3% everywhere.',
        lead_note='All 36 pairs matched; battery vs AC baselines mattered.')
    rates = read(6,'turbo_final_bench.json')['t0']
    quality = read(6,'turbo_tier4_results.json')['arms']
    rows = [[f"{rates[key]['mean_ms_per_round']:.2f}",f"{rates[key]['mean_tps']:.2f}",quality[key]['capability']['score']]
            for key in ('base','A','B','C')]
    page(6,'25 Nov','turbo','Which weights could we store in eight bits?', 'Kept the head and four projections at eight bits.',
        para('Turbo grouped expert work and combined attention steps, yet ran slower on original 16-bit weights (92.29 vs 96.58 tokens/s). '
             'Quantizing 64-weight rows from 16 to eight bits cuts data movement from 128 to 64 bytes (plus one scale and offset): first the scoring head, then four attention projections.',
             'The scoring head rates candidate tokens; attention selects context across prior tokens.') +
        change('head = original.head\nattn = original.attn',
               'head = quantize(head, 8)\nfor w in [Q, V, G, O]:\n    set_bits(w, 8)',
               KEY.replace('16 bits', '<a href="part-2.html#token-scores">16 bits</a><span class="print"> (Part II)</span>') +
               ' Step 0.01 stores 0.374 as 37 → 0.370 (0.004 rounding error).') +
        setup_table(rows,'<b>Greedy decode, 25 November.</b> Four prompts, 256 tokens; Q, V, G, O are query, value, gate, output (keys 16-bit); 22 tasks graded.',
                    ['ms/round','tokens/s','Tasks']) +
        para(NOTATION + ' Here, <i>orig</i> denotes the unmodified release weights.',
             'Archive rows A, B, and C; the winning final configuration uses <code>head_qvgo</code>.') +
        decision('Only eight-bit head plus four attention projections exceeded 100 tokens/s (105.45) and passed all 22 tasks. '
                 'We next checked whether an updated desktop app closed the speed gap.'),
        bench('scripts/run_turbo_gates.py','Weight conversion','#L41-L87'),
        source(6,'turbo_final_bench.json','Speed'),source(6,'turbo_tier4_results.json','Task scores'), source(6,'turbo_quality_gates.json','Token checks'),
        lead='Storing the scoring head and four attention projections in eight bits pushed Turbo to 105.45 tokens/s and passed all 22 quality tasks.',
        lead_note='KL ≤ 0.005, perplexity drift ≤ 0.5%, 0 large shifts (6/622 top shifts).')


def part_two():
    mlx_short = read(6,'turbo_final_bench.json')['t0']['C']['short_code']['tps']
    page(7,'26 Nov','desktop','Did the new desktop software close the gap?', 'Kept MLX for the next tests.',
        para('With MLX Turbo above 100 tokens/s, an updated llama.cpp release prompted a direct check on prompt waiting time and generation speed.',
             'Desktop ran Uncensored GGUF weights; the earlier MLX Turbo comparison ran base weights.') +
        change('build = b12631\ndraft_limit = 2','build = b12649\ndraft_limit = 2',
               'Same short-code prompt tested before/after DSpark alongside no-drafter b12649.') +
        row(lines([('New · no drafter','28.44'),('Earlier · DSpark','37.89'),('New · DSpark','40.99'),('MLX Turbo (base)',f'{mlx_short:.2f}')],
                  '<b>Short code, tokens/s.</b> Greedy decode (192 tokens on desktop; 256 on MLX Turbo from 25 November).',3),
            'Desktop gained 3.10 tokens/s (+8.2%), still below half of MLX Turbo.') +
        para('On a 4,347-token prompt, initial wait dropped from 14.55 s (one earlier trial) to 12.21 s (three-trial average). '
             'Across four prompts desktop averaged 38.40 tokens/s vs Turbo’s 105.45; software, weights, and output parity were not matched.') +
        decision('We kept MLX because desktop generation stayed below 41 tokens/s, turning next to how two concurrent requests shared one Mac.'),
        source(7,'unsloth_b12649_m3max.json','Versions and trials'),
        lead='An updated llama.cpp desktop build read a long prompt 2.34 seconds faster and hit 40.99 tokens/s on short code, yet still trailed MLX Turbo by more than half. We kept MLX.',
        lead_note='Both software and weight files differed; output equivalence was not tested.')
    r8 = {s['name']: s for s in read(8,'*/results.json')['scenarios']}
    ab = read(8,'*/ab_results.json')
    regimes = [
        ('First · 1 copy', '1', r8['S1_single_c1_cold']),
        ('First · 2 copies', '2', r8['S3_pool2_c2_cold']),
        ('Alternating · 1 copy', '1', ab['A_1rep_c1']),
        ('Alternating · 2 copies', '2', ab['B_2rep_c2']),
        ('Repeat · 2 copies', '2', r8['S5_pool2_c2_warm_prefix']),
    ]
    user_rows = [[lbl, copies, f"{d['pooled_gpu_watts_mean']:.2f}", f"{d['pooled_aggregate_tps']:.2f}",
                  f"{d['ttft_ms']['p50']:,.0f}"] for lbl, copies, d in regimes]
    page(8,'26 Nov','two-users','Did a second copy help two users?', 'More total output, longer first wait.',
        para('Because each model worker handles one request at a time, running two copies lets two users execute simultaneously on unified memory. '
             'A 21-watt power drop in sequential tests despite a nominal macOS thermal state pushed us to add alternating interleaved blocks.',
             'Two copies duplicate model runtime state while sharing the same physical GPU.') +
        change('copies = 1\nactive_requests = 1','copies = 2\nactive_requests = 2',
               'Twelve requests totaling 1,920 output tokens per regime.') +
        row(grid(['Test','Copies','GPU watts','Total tokens/s','First token, ms'],user_rows,
                 '<b>Three concurrency regimes.</b> Aggregate throughput spans both streams; repeat runs reused > 2,000 prompt tokens.'),
            'Alternating gained +2.25 total tokens/s at +755 ms median wait; sticky repeat reuse hit 69.48 tokens/s and 535 ms.') +
        para('Warm prompt-cache reuse—not raw parallel compute—drove the sticky speedup; cold requests gain little, and alternating blocks did not grade answers.') +
        decision('Two copies lifted aggregate throughput only modestly while lengthening first-token wait for fresh prompts. The unexplained 21-watt drop sent us to inspect cooling next.'),
        source(8,'*/results.json','First tests'),source(8,'*/ab_results.json','Alternating tests'),
        lead='Serving two simultaneous users with two model copies added 2.25 total tokens/s in alternating tests, while median wait for the first token grew by 755 ms. An unexplained 21-watt power drop also appeared.',
        lead_note='Only prompt-cache reuse pushed two copies to 69.48 total tokens/s.')
    cooling = read(9,'*/summary.json')
    temp = [[name, f"{d['tokens']:,}", f"{d['seconds']:.2f}",f"{d['pooled_tps']:.2f}"]
            for name,d in [('Automatic',cooling['automatic']),('60% request',cooling['policy'])]]
    page(9,'27 Nov','cooling','Did higher fan speed sustain the gain?', 'Could not isolate fan speed.',
        para('We requested 60% fan speed across alternating load blocks and logged telemetry to see whether the Mac actually held the manual fan policy.',
             'Both conditions ran two concurrent copies; only the fan policy request changed.') +
        change('fan_mode = automatic','request_fan_speed(60%)',
               'Automatic brackets wrapped two middle 60% blocks; a separate start from idle traced handoff timing.') +
        row(spine([('Start','Requested 60% fan speed.'),('20.5 s','Last sample under manual control.'),
                   ('22.5 s','First sample under system control.'),('Steady load','macOS governed all 96 steady samples.')]),
            'All 96 steady-state measurement samples ran under OS thermal control.') +
        row(grid(['Requested','Tokens','Seconds','Total tokens/s'],temp,
                 '<b>Two blocks per setting.</b> 32 warmup requests preceded 64 timed requests per block.'),
            '20,480 tokens ÷ 360.76 s ≈ 56.77 tokens/s across zero failed requests.') +
        para('Although 60%-requested blocks ran 2.4% faster, identical OS fan governance across both arms leaves thermal causality unresolved.') +
        decision('We kept automatic thermal control, dropped the second concurrent copy, and re-ran all single-stream November changes under one controlled prompt suite.'),
        source(9,'*/summary.json','Timing and fan samples'),
        lead='Trying to lock fans at 60% failed to isolate cooling because macOS reclaimed automatic fan control within 23 seconds from idle and governed all 96 steady samples. We kept automatic fan control.',
        lead_note='The 2.4% gap between blocks cannot be assigned to fan policy.')
    page(10,'27 Nov','same-prompts','What changed when we held the test fixed?', 'Confirmed the selective weights.',
        para('Timing DSpark before and after fusing GPU launches on four 256-token prompts isolated software effects cleanly.',
             'Kernel fusion merges separate GPU launches into one pass.') +
        change('kernels = stock\ntry_with_and_without(DSpark)',
               'kernels = fused\ntry_with_and_without(DSpark)', 'One request; 2 greedy passes, 3 sampling seeds.') +
        row(grid(['GPU programs','Alone','With DSpark','Gain'],
                 [[name,V[a],V[b],'+'+V[c]] for name,a,b,c in [('Original','s0','d0','stockGain'),('Combined','f0','x0','fusedGain')]],
                 '<b>Greedy decode, tokens/s.</b> DSpark added 5.59 on original kernels and 27.47 on combined.'),
            'With DSpark, round time fell from 84.02 to 41.06 ms (~3 tokens/rd).') +
        setup_table([[V[k+'0'],V[k+'1']] for k in ('c','A','B','C')],
                    '<b>DFlash 2, 27 November, tokens/s.</b> Q, V, G, O are query, value, gate, output (keys 16-bit).',['Greedy','Sampled']) +
        para('With servers stopped, Turbo + <i>W</i><sub>orig</sub> rose from 92.29 to 99.08 (long code 84.89 → 96.44), passing DFlash 2 (96.52); '
             'selective 8-bit Turbo reached <b>105.98</b> (81.57 end-to-end; chat 84.63).',KEY) +
        decision('We kept selective 8-bit weights and inspected how shrinking layers shifted token scores.',
                 'Over 255 later tokens only: 99.72 (head) and 105.57 (QVGO).'),
        local(record(10)/'run_unified_bench.py','Test code'),source(10,'unified_m3max.json','Measurements'),
        lead='Holding prompts at 256 tokens showed fused kernels lifted DSpark’s gain (5.59 to 27.47 tok/s) and put Turbo at 105.98 (81.57 end-to-end).',
        lead_note='Single-stream controlled baseline; background servers stopped.')
    probs = LOCK['charts']['13']['data']
    page(10,'27 Nov','token-scores','What word comes after “Looped transformers de”?', 'Kept keys at 16 bits.',
        para('Stopping cleanly at one fixed prefix let us isolate how quantization shifted next-token scores without upstream wording differences cascading forward. '
             'Because scores follow the Part I <a href="part-1.html#shared-input">dot product</a>, tiny rounding perturbations can invert closely ranked candidates.',
             'Prefix came from a systems passage; score formula <i>s</i> = <i>W</i><sub>head</sub> <i>x</i> feeds normalized probabilities.') +
        change('convert_many_layers(bits=8)','set_bits(head, 8)\nset_bits([Q,V,G,O], 8)',
               KEY,('Broad conversion','Selective conversion')) +
        row(figure(dotplot_svg(probs),
                   '<b>Two endings for “de”.</b> Broad 8-bit weights reversed the ranking, putting “coding” ahead by 2.40 points; selective 8-bit weights preserved “compose”.'),
            'Remaining vocabulary tokens hold the rest of the probability mass.') +
        para('Quantizing attention keys to eight bits narrowed “compose” to 16.9% vs 15.5% (a 1.4-point margin with a 15× KL spike); the actual source continued with “couple”, matched by none.') +
        decision('We kept attention keys at 16 bits to preserve headroom for “compose” without confusing reference agreement with ground truth. Next we pruned unlikely branches during verification.'),
        source(10,'unified_m3max.json','Token probabilities'),
        lead='Broadly converting layers to eight bits flipped “compose” behind “coding” after a shared prefix, whereas keeping attention keys at 16 bits preserved the ranking. Neither prediction matched the passage’s actual continuation (“couple”).',
        lead_note='Same exact prefix removes multi-step drift from the probability check.')
    t2 = read(11,'m3max_turbo2_final.json')
    t3 = read(11,'m3max_turbo3_final.json')
    page(11,'28 Nov','cutoff','Which branches can the target skip?', 'Advanced Turbo v2 to the next test.',
        para('Turbo v2 pruned draft branches below D-Cut (0.25 greedy, 0.12 sampled) so the target skipped unlikely paths in exchange for lower latency.',
             'A draft tree explores branches across steps.') +
        row(figure(dcut_svg(),
                   '<b>Two-level draft tree.</b> Without cutting, the target follows “dog” (0.24) and accepts “barks”. At 0.25, both vanish so the target supplies “dog” alone.'),
            'Illustrative scores showing depth vs speed.') +
        change('cutoff = off','greedy_cutoff = 0.25\nsampled_cutoff = 0.12',
               'Bundled with updated drafter code.') +
        row(grid(['Mode','First Turbo','Turbo v2','Gain'],[
            [name,f"{d['base_mean_tps']:.2f}",f"{d['turbo2_mean_tps']:.2f}",f"{d['gain_pct']:+.2f}%"]
            for name,d in [('Greedy',t2['t0']),('Sampled',t2['t1'])]],
            '<b>28 November, tokens/s.</b> Re-timed against First Turbo (selective 8-bit, 16-bit keys).'),
            'Greedy rounds dropped 4.39 ms (40.23 to 35.84 ms).') +
        para('Short code and math stayed identical through 256 tokens; long code diverged after 193 tokens and chat after 165.') +
        decision('Saving 4.39 ms/rd (+6.62% greedy, +12.07% sampled) advanced v2; next we shrank the draft vocabulary.'),
        local(record(11)/'scripts/bench_m3max_final.py','Comparison code'),source(11,'m3max_turbo2_final.json','Speed and tokens'),
        lead='Pruning branches below 0.25 cut greedy round time 4.39 ms and reached 112.17 tokens/s (+6.62%). Short replies matched; longer answers diverged.',
        lead_note='Bundled cutoff thresholds with drafter-code changes.')
    page(11,'29 Nov','shorter-list','How much of the vocabulary did the drafter need?', 'Kept Turbo v3 for replay.',
        para('Instead of scoring all 200,058 tokens per step, Turbo v3 scored a 65,536-token shortlist plus up to 2,048 prompt tokens, moved tree assembly to Metal, and lowered greedy cutoff to 0.20.',
             'Prompts over 5% non-ASCII fell back to full 200,058-token drafting; the target always verified the full vocabulary.') +
        change('list = full_vocabulary\nbuild_tree = standard\ngreedy_cutoff = 0.25',
               'list = shortlist + extras\nbuild_tree = Metal\ngreedy_cutoff = 0.20',
               'Sampled cutoffs shifted from fixed 0.12 to 0.08 × 1.35^level; borderline 0.22 branches survive greedy pruning.',
               ('Turbo v2','Turbo v3')) +
        row(grid(['Mode','Turbo v2','Turbo v3','Gain'],[
            [name,f"{d['turbo2_tps']:.2f}",f"{d['turbo3_tps']:.2f}",f"{d['gain_pct']:+.2f}%"]
            for name,d in [('Greedy',t3['t0_summary']),('Sampled',t3['t1_summary'])]],
            '<b>29 November, tokens/s.</b> Re-timed Turbo v2 baseline started at 107.84 rather than 28 November’s 112.17.'),
            'Several bundled settings changed at once; target GPU kernels stayed fixed.') +
        para('On short code, accepting 3.88 vs 3.66 tokens per round more than offset a slight +0.64 ms rise per round (35.49 vs 34.85 ms).',
             'Verification checks alone yielded 255 later tokens across 66 rounds (3.86/check).') +
        decision(f"We kept v3 after gains of {t3['t0_summary']['gain_pct']:.2f}% greedy and {t3['t1_summary']['gain_pct']:.2f}% sampled on exact GPU checks, and traced the exact token where both code outputs diverged."),
        local(record(11)/'scripts/bench_m3max_turbo3.py','Comparison code'),source(11,'m3max_turbo3_final.json','Recorded settings and results'),
        lead='Scoring 65,536 common tokens plus prompt extras with Metal tree building and a 0.20 cutoff raised greedy speed 4.83% to 113.05 tokens/s. Both code answers still diverged despite identical GPU round checks.',
        lead_note='Sampled decode gained 4.16%; target verification kernels remained fixed.')
    page(11,'30 Nov','first-difference','What happened at the first different token?', 'Passed 22 tasks. Code quality stayed open.',
        para('Because one token shift alters every subsequent step, we fed each common prefix to an unmodified reference model to inspect its exact next choice; both versions had already drifted from the reference earlier.',
             'Position 1 is the first generated token; short code shared 182 tokens before diverging at position 183.') +
        change('compare(answer_v2, answer_v3)','prefix = common_start(v2, v3)\nchoice = reference(prefix)',
               'Prefix replays included full input prompts and ended at the split.',
               ('Full answers','Replay at split')) +
        row(grid(['Code prompt','Position','v2','v3','Reference'],[
            ['Short',V['firstshort_code'],'“ mapping”','“ key”','“ mapping”'],
            ['Long',V['firstlong_code'],'“ They”','“ And”','“ They”']],
            '<b>First divergence between versions.</b> Both splits matched v2 in the unmodified reference; quoted tokens include leading spaces, and both runs spent 256 tokens reasoning without Python.',
            'words', align={1:'num'}),
            'Prefixes cannot grade unfinished code; separately, v3 passed all 22 visible-answer tasks.') +
        para('<span class="subhead">Chat cutoffs</span><br>In 19 of 82 greedy rounds under <a href="#cutoff">D-Cut</a>, pruning hid the branch the target wanted; restoring them yielded more tokens in all 19 rounds at extra check cost.',
             'Chat rounds averaged 32.87 ms, hitting 3.122 tokens/round instead of the 3.287 needed for 100 tokens/s.') +
        para('<span class="subhead">Long-prompt cache</span><br>Capping cache at 16,384 tokens cut cache memory 31% while raising eight-row verification from 39.98 to 40.63 ms.',
             'Archive holds summary cache tables without raw trial logs.') +
        decision('We made Turbo v3 the December baseline (noting “ mapping” vs “ key” returned in <a href="part-3.html#output">Experiment 15</a>) and tested next whether smaller expert weights could trim memory and round time.'),
        source(11,'*code-stock-scores.json','Reference scores'),source(11,'*chat-diagnosis/summary.json','Chat'),
        source(11,'*v3-quality/tier4-visible.json','Visible answers'),local(HERE.parent/'m3max-turbo-v2-v3.md','Cache table'),
        lead='At the first differing code tokens (positions 183 and 127), an unmodified reference model chose Turbo v2’s token twice. In an independent visible-answer test, Turbo v3 still passed all 22 tasks.',
        lead_note='Code replays preceded Python output and cannot score completed programs.')


def part_three():
    page(12,'1 Dec','four-bits','Why did a faster round give us fewer tokens per second?', 'Kept eight-bit experts.',
        para('Compressing the last four 8-bit (MXFP8) expert layers to four bits (NVFP4) freed <b>1.911 GB</b> and shaved 1.21 ms off each round (−3.4%). '
             'However, altered target predictions cut accepted tokens by 0.36 per round (−9.3%), dragging overall decode speed down.',
             'A layer routes each token through eight active experts out of 128.') +
        change('last_four.experts = MXFP8','last_four.experts = NVFP4',
               'Vocabulary head, attention projections, and unchanged drafter remained fixed.') +
        row(grid(['Weight format','ms/round','Tokens/round','Tokens/s'],
                 [[name]+V[key].split(' | ') for name,key in [('8-bit MXFP8','eight'),('4-bit NVFP4','four')]],
                 '<b>Greedy decode.</b> Pooled tokens divided by pooled decode seconds (tokens/round includes prompt-stage token).'),
            'Eight bits: 3.89 ÷ 0.03574 ≈ 108.8 tokens/s.<br>Four bits: 3.53 ÷ 0.03453 ≈ 102.2 tokens/s (rounded inputs).') +
        para('Single-position text perplexity drift reached 0.532% at four bits—above our 0.50% gate vs 0.262% at eight bits—accompanied by a syntax error that failed one task.',
             'Four bits passed four- and eight-position perplexity checks yet failed one of four prompt comparisons.') +
        decision('We kept eight-bit experts and all 22 passing tasks, asking next whether sharing expert reads across four concurrent users could lift throughput.'),
        source(12,'*12a*/summary.json','Weights and task checks'),source(12,'*12b*/summary.json','Chat and timing checks'),
        lead='Shrinking the final four expert layers to four bits freed 1.911 GB and trimmed round time 3.4%, yet altered target predictions so fewer draft proposals matched and total speed fell. It also failed perplexity checks and one task, so we kept eight bits.',
        lead_note='Eight bits held all 22 tasks and kept 108.94 tokens/s vs 102.26 at four bits.')
    experts = LOCK['charts']['32']['data']
    page(13,'1 Dec','four-users','Could four users share the same work?', 'Stopped at a forecast.',
        para('Concurrent tokens share weight fetches only when routing overlaps; mixing chat and code lifted distinct experts per layer visit from 25.31 to 31.85.',
             'Eight-row probes count unique experts visited per layer, not bytes transferred.') +
        row(figure(union_svg(),
                   '<b>Expert sharing.</b> Overlapping routes reduce four selections to three unique weights.'),
            'Broader mixes need more distinct experts.') +
        change('rows = one_chat[:8]','rows = chat[:4] + code[:4]',
               'Eight-row probe comparing homogeneous chat vs mixed chat and code.') +
        row(lines([(name,f'{x[0]:.2f}') for name,x in zip(['One chat','Two chats','Chat and code'],experts)],
                  '<b>Mean distinct experts per layer visit.</b> Chat + code reached 31.85.',-1),
            'Component counts only; not a live run.') +
        para('Summing component times for four users verifying four positions each projected 61.03 ms/round against one sample trace.') +
        row(grid(['Output limit','Later tokens / rounds','Forecast per user'],[
            ['128','127 ÷ 41','50.76 tokens/s'],['256','255 ÷ 96','43.53 tokens/s']],
            '<b>Forecast only.</b> Tokens per round ÷ 0.0610279 s; both share the first 128 tokens.'),
            'Bar ≥ 50 tok/s/user and ≥ 145 total; an earlier 43.70 figure counted one extra token.') +
        decision('Missing 50 tok/s/user (with batched drafting altering one chat reply) ended four-user tests; we returned to drafter training.'),
        source(13,'*/expert_union_and_latency.json','Expert counts'),source(13,'*/summary.json','Forecast inputs'),
        source(13,'*/short_width_acceptance.json','Draft checks'),
        lead='Expert reuse narrows sharply when chat and code mix; a 256-token projection fell to 43.53 tokens/s per user (below 50), halting before a live test.',
        lead_note='Batched draft verification also altered one of four sample chat replies.')
    page(14,'7–10 Dec','training','Could we teach the drafter to predict more of the answer?', 'Kept the original drafter.',
        para('We distilled 532 teacher examples (Base and Uncensored: 500 train, 32 validate) across three attempts to raise acceptance after bf16 merging.',
             'Adapters merge small offsets into 16-bit Mac weights.') +
        para('<span class="rubric">Attempts 1–2. </span>Naive bf16 rounding shifted 10/28 top-16 positions; simulated rounding aligned all 112 validation checks yet regressed speed across all 42 matched base pairs (four greedy anchor pairs fell from 107.92 to 97.65 tokens/s).') +
        change('output = apply(W + change)','output = apply(bf16(W + change))',
               '32-bit masters simulated 16-bit rounding on each step.',
               ('First attempt','Second attempt')) +
        para('<span class="rubric">Attempt 3. </span>Bias correction and clipped loss sharpened Attempt 2’s flattened branch count (5.33 to 3.31).') +
        row(grid(['Third attempt','Versions','Best step','Score'],[
            ['Original drafter','—','—','2.3200'],
            ['Adapters, convolution and selector',*V['joint_calibrated'].split(' | ')],
            ['Adapters only',*V['lora_only_control'].split(' | ')]],
            '<b>Expected proposals accepted per round.</b> Equal greedy and sampled weight, excluding bonus tokens.'),
            'Best candidate: (2.6562 + 1.9779) ÷ 2 ≈ 2.3171 (−0.0029, CI crosses zero).') +
        decision('Missing 2.3200 ended training without a third timing run; next we reshaped the token shortlist.'),
        source(14,'*Z-exp14/parity_check.json','First merge'),source(14,'*run2/merge_best.json','Final merge'),
        source(14,'*run2/paired_eval_partial.json','Timing'),
        source(14,'*run3/summary.json','Training scores'),
        lead='Three training refinements fell 0.0029 short of the stock drafter’s 2.3200 bar (within noise); we kept the original drafter and skipped a third timing run.',
        lead_note='An interim checkpoint fixed rounding parity yet regressed across 42 base pairs.')
    page(15,'10–11 Dec','list-selection','Which tokens deserved a place on the list?', 'Chose 49,152 entries for timing.',
        para('Auditing newer MLX releases and community drafters showed no verified speedup at eight rows (preserving all 24 greedy answers on compatibility fixes alone). Keeping the original drafter, we built a frequency-ranked shortlist of 1,688 fixed slots plus 47,464 frequent tokens.',
             'Only the drafter uses the shortlist; the target always scores all 200,058 vocabulary tokens.') +
        change('tokens = old_list[:65536]','tokens = fixed + frequent[:47464]',
               'Adds up to 2,048 prompt tokens; > 5% non-ASCII prompts fall back to full 200,058 tokens.') +
        para('At 32,768 entries mixed coverage dipped below the existing list (19,400 vs 19,427 of 19,648 tokens), eliminating 32k. '
             'When only 14 of 24 native-language prompts triggered full-vocabulary fallback even under the old list, we amended the rule—while the second control block was underway, before candidate timing—to require exact fallback parity prompt for prompt.') +
        row(grid(['Selection method','Entries','Same 16 choices'],[
            ['Original','65,536',V['oldCode']],['Original','49,152',V['sameSize']],['Frequency','49,152',V['newCode']]],
            '<b>Code, 17,906 draft positions.</b> Matches the exact top-16 token set of the full vocabulary in any order.',focus=2),
            'At 49,152 entries, frequency ranking lifted top-16 matches from 12,570 to 15,886.') +
        decision('Only the 49,152-token frequency list cleared the revised offline gates; next we timed it against control noise and verified whether any answers changed.'),
        local(record(15)/'UPSTREAM_AUDIT.md','Software review'),source(15,'*/f1_f2_f3_amendment.json','Rule change'),
        source(15,'*/shortlist_offline_eval.json','List comparison'),
        lead='Ranking tokens by corpus frequency let a smaller 49,152-entry draft list lift top-16 code coverage from 12,570 to 15,886 positions. A 32,768 list lost mixed coverage, so the 49,152 list advanced to live timing.',
        lead_note='Amending the native-language rule required matching the old list’s fallback choice prompt for prompt.')
    page(15,'11 Dec','timing','How much of a small gain could we trust?', 'Both speed tests passed.',
        para('Running the existing 65,536-token list against itself established baseline noise before timing the candidate: single prompts can look misleadingly positive, whereas alternating blocks cleanly bracket zero.',
             'Blocks were selected as the analysis unit during the second control block before candidate tests.') +
        row(grid(['Unchanged list','95% interval'],[
            ['Four greedy prompts in the first block',V['controlSamples']],['Two base blocks',V['controlBaseCI']],
            ['With a third block on Uncensored',V['controlBlocksCI']]],
            '<b>Timing control.</b> Both multi-block intervals span zero, separating run-to-run jitter from real speedups.'),
            'Each block alternates two outer control passes and two inner candidate passes.') +
        change('run(old, old, old, old)','run(old, new, new, old)',
               'In-process tested Base; branch runs tested two Base blocks plus one Uncensored block.',
               ('Control','Timed comparison')) +
        row(grid(['What changed','Mean gain','95% interval'],[
            ['List in one process',V['proc'],V['procCI']],['Software version',V['branch'],V['branchCI']]],
            '<b>Decode speed.</b> Mean of three paired block gains with Student’s t intervals.'),
            'In-process block gains: 1.89%, 1.59%, 1.75%. On November prompts alone, base slipped 0.55% greedy and 0.60% sampled.') +
        row(grid(['Speed gate','Required rule'],[
            ['List in one process','Mean gain ≥ +0.5% and lower 95% bound > 0'],
            ['Software version','No mean loss and no prompt set below −1%']],
            '<b>Pre-set speed gates.</b> Both timing criteria passed.','words')) +
        decision('Clearing both speed gates moved the 49,152-token list to a 12-prompt greedy output check on both models.'),
        source(15,'*/f3-inproc-base.json','One process'),source(15,'*/shortlist_paired_eval.json','Paired results'),
        lead='Using alternating blocks to isolate jitter, the 49,152 list cleared both speed gates (+1.74% in-process, +1.73% branch). Next came output checks.',
        lead_note='A/B controls showed individual prompts can suggest false differences.')
    splits = []
    for model_label, tag in (('Base', 'base'), ('Uncensored', 'uncensored')):
        ta = read(15, f'*/f3-greedy-tie-audit-{tag}.json')
        fh = {tuple(d['unit']): d for d in read(15, f'*/fullhead-control-{tag}.json')['differences']}
        for d in ta['differences']:
            u = tuple(d['unit'])
            fd = fh.get(u)
            full = 'New' if fd and fd['full_text'] == d['emp_text'] else 'Old'
            name = u[1].replace('chat_', '').replace('_prose', ' prose').replace('_', ' ')
            name = 'TCP' if name == 'tcp' else name
            splits.append(dict(label=f'{model_label} · {name}', s_gap=d['S']['gap'], e_gap=d['E']['gap'],
                               tie=d['verified_tie'], full=full))
    page(15,'11 Dec','output','Did faster decoding change the words?', 'Local use only. Nine outputs differed.',
        para('The shorter list altered <b>9 of 24</b> greedy replies, violating our identical-output requirement (<code>F3 = failed</code>). Replaying each divergence with the unconstrained 200,058-token drafter measured both the score margin and which token the full vocabulary chose.',
             'Earlier draft rounds may have left small 16-bit cache differences; a controlled clean-cache replay remains open.') +
        change('draft_list = old_or_new','draft_list = all_200058',
               'Each split compared both draft lists against an unconstrained full-vocabulary pass.',
               ('Original comparison','Additional check')) +
        row(figure(tie_svg(splits),
                   '<b>Two distinct sets of seven.</b> Seven margins fall within one 0.125 bf16 step (six New, one Old); seven matched the full list (six sub-step plus Memo). Outliers: Memo (0.235 vs 0.013) and TCP (0.246 vs 0.215).'),
            'On Base short code (pos 183), the new list switched “ key” back to “ mapping”, recalling <a href="part-2.html#first-difference">Part II</a>.') +
        decision('We kept the 49,152 list locally by explicit exception despite failing identical output: seven splits matched the full list and speed gains held. '
                 'Agreement alone cannot tell us which answer was better.') +
        para('<span class="rubric">Still open. </span>Replay the split with identical cached keys/values, and grade complete answers across the nine splits.'),
        source(15,'*/f3-greedy-tie-audit-base.json','Base model'),source(15,'*/f3-greedy-tie-audit-uncensored.json','Uncensored'),
        source(15,'*/fullhead-control-base.json','Full list (base)'),source(15,'*/fullhead-control-uncensored.json','Full list (Uncensored)'),
        lead='The faster list altered 9 of 24 greedy replies and failed identical-output rules; seven splits matched the full list or fell within one step, earning local retention.',
        lead_note='Speed gates passed, yet full-answer grading stays open across the nine splits.')


LEADS = {
    1: 'We took a local model from desktop speeds past 100 tokens per second on one Mac—and proved only selective eight-bit weights passed all 22 quality tasks.',
    2: 'Serving two concurrent users raised total output slowly and increased wait times. Returning to controlled single-stream runs confirmed 105.98 tokens/s and pushed Turbo v3 to 113.05.',
    3: 'Four-bit experts, four-user sharing, and drafter training all missed their targets. Only a 49,152-token frequency list cleared December’s speed gates, earning local use despite changing 9 of 24 answers.',
}
START = {
    1: 'We began on a desktop app, then switched to MLX so Apple’s Metal interface could run custom operations on the Mac GPU. '
       'We later <a href="part-2.html#same-prompts">tested every software change under one controlled suite on 27 November</a><span class="print"> (Part II)</span>.',
    2: 'Turbo paired DFlash 2 with an eight-bit scoring head and four eight-bit attention projections (Q, V, G, O; keys stayed 16-bit). '
       '<i>W</i> denotes weights, subscripts name the layer group, superscripts set bits per weight, and + joins added changes.',
    3: 'Turbo v3 used DFlash 2 and a 65,536-token draft list while the target still checked all 200,058 vocabulary tokens throughout December.',
}
TRACK = {
    1: [('23–25 Nov','Switched to MLX with the DFlash 2 drafter.'),
        ('25 Nov','Kept the seven-token draft cap and 16-choice selector width.'),
        ('25 Nov','Adopted Turbo with eight-bit head and four eight-bit attention projections.')],
    2: [('26–27 Nov','Retained MLX and automatic thermal control; isolated single-request from server tests.'),
        ('28 Nov','Turbo v2 kept selective 8-bit weights and pruned weak draft branches.'),
        ('29–30 Nov','Turbo v3 added a 65,536 shortlist, Metal tree assembly, and 0.20 greedy cutoff.')],
    3: [('1 Dec','Retained eight-bit experts; stopped four-user batching at a 43.53 tok/s forecast.'),
        ('7–10 Dec','Kept the original DFlash 2 drafter after three training runs missed 2.3200.'),
        ('11 Dec','Adopted the 49,152 frequency shortlist locally; identical-output F3 still records a failure.')],
}
METHODS = {
    1: [('Speed','Measured generation rate after prompt reading across short code, long code, math, and chat (192 output tokens in Exp 01; 256 tokens from Turbo onward).'),
        ('Time saved','Relative saving = (old − new) ÷ old. In the shared-input table, negative values indicate faster verification checks.'),
        ('Quality & tasks','The 22-task suite spans code, math, structured output, and long prompts; probability checks measured KL drift and perplexity against original weights.')],
    2: [('Single request','Decode rate omits prompt processing time and counts the first output token; counting only 255 later tokens on 27 Nov yields 99.72 (head only) and 105.57 (head + QVGO).'),
        ('Multi-user server','Aggregate tokens/s divides combined tokens across requests by total elapsed service time; first-token latency reports single-request median wait (TTFT).'),
        ('Prefix replays','Replaying a shared text prefix locates the first token divergence without grading complete generated programs.')],
    3: [('Projections','Foregone four-user rates divide predicted tokens/round by the 61.0279 ms component sum; live service behavior was not tested.'),
        ('Training scores','Mean expected accepted drafts across greedy and sampled modes (best delta −0.0029, 95% CI −0.0792 to +0.0748 vs stock 2.3200).'),
        ('December speed gates','In-process runs required mean gain ≥ +0.5% with lower 95% CI > 0; branch runs required no overall loss and no subset below −1%.')],
}


def contents(num, external=False):
    prefix = PARTS[num][3] + '.html' if external else ''
    subset = [p for p in pages if p.part == num]
    rows = [[p.date,f'<a href="{prefix}#{p.slug}">{p.title}</a>',f'<span class="status">{p.outcome}</span>'] +
            ([] if external else [str(i)])
            for i, p in enumerate(subset, 2)]
    if not external:
        short_dates = {1: '23–25 Nov', 2: '26–30 Nov', 3: '1–11 Dec'}
        rows.append([short_dates[num],'<a href="#methods">What carried forward? (Methods & records)</a>',
                     '<span class="status">Summary &amp; source excerpts</span>',str(len(subset)+2)])
    cols = ['Date','Question','Result'] + ([] if external else ['Page'])
    return grid(cols,rows,kind='toc',print_col=not external)


def dateline(left, right):
    return f'<div class="dateline"><span>{left}</span><span>{right}</span></div>'


def folio(part, num):
    return (f'<footer class="folio"><a href="#contents">{SERIES} · Part {PARTS[part][0]}</a>'
            f'<span>Inkling-2-Mini &nbsp; / &nbsp; M3 Max</span><span>{num}</span></footer>')


def opener(num):
    roman,title,date,stem = PARTS[num]
    subset = [p for p in pages if p.part == num]
    methods_page = len(subset) + 2
    visual = ''
    if num == 3:
        visual = row(figure(scatter_svg(),
                            '<b>Why round rate governs speed.</b> Tokens/s = tokens/round ÷ seconds/round. Four-bit experts ran slightly faster rounds but stayed closer to the 100 tok/s line because fewer draft tokens survived.'),
                     '27 Nov points use four-prompt means; 1 Dec points use pooled totals.')
    return ('<section class="sheet" id="contents">' + dateline(TITLE, date+' 2026') +
            f'<h1>Part {roman} &nbsp; {title}</h1>' +
            para(LEADS[num],f'<b>{SERIES}</b><br>Inkling-2-Mini<br>Apple M3 Max · 128 GB') +
            row(contents(num),full=True) +
            visual +
            row('<h3>Where we started</h3><p>'+START[num]+'</p>',
                'A token can be part of a word. TPS means tokens per second. Each comparison uses its own starting point.') +
            para('The short code examples show the logic of each change in pseudocode. '
                 'Small arithmetic examples illustrate the calculation. The timing tables use the saved measurements.',
                 f'<a href="#methods">What we kept and how we measured it</a><span class="print"> (page {methods_page})</span>') +
            folio(num,1) + '</section>')


def chapter(p, number):
    folder = record(p.n)
    name = local(folder/'README.md',f'Experiment {p.n:02}',print_label=f'Exp {p.n:02}')
    sources = ' &nbsp;·&nbsp; '.join([name]+list(p.sources))
    lead_html = row(f'<p>{p.lead}</p>', p.lead_note).replace('<div class="row">', '<div class="row lead-row">', 1)
    return (f'<section class="sheet" id="{p.slug}">' +
            dateline(f'{SERIES} &nbsp; / &nbsp; {PARTS[p.part][0]}',p.date+' 2026') +
            f'<h2>{p.title}</h2>' + lead_html + p.body +
            f'<div class="source"><b>Evidence</b> &nbsp; {sources}</div>' +
            '<div class="return"><a href="#contents">Back to contents ↑</a></div>' +
            folio(p.part,number)+'</section>')


def excerpt(num):
    # Read the source lines directly so a transcription cannot change their meaning.
    import textwrap
    path, numbers, heading, explanation = {
        1: (ROOT/'bench/inkling-bench/inkling_bench/fused_projection.metal', (71,72),
            'One input in the Metal loop',
            'Both calls use the same <code>values</code>. Each has its own weights and sum. '
            'The shared version runs both calls because <code>SPLIT</code> is false.'),
        2: (record(11)/'scripts/bench_m3max_turbo3.py', (87,90,94,97),
            'The greedy cutoff in the test',
            'Arm A sets Turbo v2’s 0.25 cutoff; the else branch sets Turbo v3’s 0.20 cutoff.'),
        3: (record(15)/'scripts/shortlist_eval.py', (125,),
            'How the code orders tokens',
            'Read the sort keys from right to left. The fixed tokens come first. Higher frequency scores come next. '
            'For equal scores, the lower token number wins.')
    }[num]
    lines = path.read_text().splitlines()
    code = escape(textwrap.dedent('\n'.join(lines[i-1] for i in numbers)))
    anchor = f'#L{numbers[0]}' if len(numbers) == 1 else f'#L{numbers[0]}-L{numbers[-1]}'
    span = f'line {numbers[0]}' if len(numbers) == 1 else 'lines ' + ', '.join(map(str, numbers))
    label = local(path, path.name, anchor, f'{path.name}{anchor}')
    return row(f'<h3>{heading}</h3><code class="excerpt">{code}</code>'
               f'<div class="source">{label} · {span}</div><p>'+explanation+'</p>',full=True)


def appendix(num, number):
    records = sorted({p.n for p in pages if p.part==num})
    note = 'We recorded the settings and results in the experiment folders listed below. '
    note += 'The web edition links each question to its local records.'
    body = row(spine(TRACK[num]), '<b>What we kept.</b> Each step starts from the preceding setup unless the comparison names a different baseline.')
    for (title, method) in METHODS[num]:
        body += para(f'<span class="rubric">{title}. </span>{method}')
    if num == 3:
        body += para(f'<span class="rubric">Local exception. </span>Identical greedy output (<code>F3(a)</code>) failed ({V["diffs"]}/{V["total"]} changed). '
                     f'A critic review allowed local use for the {V["proc"]} speed gain and 7/9 full-list agreement; grading complete answers remains open.')
    body += excerpt(num)
    files = ' &nbsp;·&nbsp; '.join(local(record(n)/'README.md',record(n).name,print_label=record(n).name) for n in records)
    extra = {
        1: ' Next: <a href="part-2.html">Part II — Making the improvement repeatable</a>.',
        2: ' Earlier: <a href="part-1.html">Part I</a> · Next: <a href="part-3.html">Part III</a>.',
        3: ' Earlier: <a href="part-1.html">Part I</a> · <a href="part-2.html">Part II</a> · <a href="index.html">Introduction</a>.',
    }[num]
    body += row('<h3>How to check a result</h3><p>Open a dated folder under <code>experiments/</code> and follow its <code>README.md</code> and <code>runs/</code>. '
                'Compare only rows from the same test.'+extra+'</p>',note)
    body += '<div class="source">'+files+'</div>'
    return ('<section class="sheet" id="methods">'+dateline('Methods and records',PARTS[num][2]+' 2026')+
            '<h2>What carried forward?</h2>'+body+folio(num,number)+'</section>')


def site_nav(active):
    links = [
        ('intro', 'index.html', 'Introduction'),
        ('inkling', 'index.html#inkling', 'Inkling-2-Mini'),
        ('qwen4', 'index.html#next', 'Qwen4 · Next'),
        ('about', 'about.html', 'About Shriram Sunder'),
    ]
    return ''.join(
        f'<a href="{href}"{" aria-current=\"page\"" if key == active else ""}>{label}</a>'
        for key, href, label in links)


def index():
    part_summaries = {
        1: 'How I changed the work the Mac performed—combining GPU operations, adding a small drafter, and storing selected weights at eight bits—and checked whether answers still passed.',
        2: 'How I separated genuine software gains from concurrent load, power shifts, prompt length, and cutoff changes across repeated tests.',
        3: 'Where four-bit experts, four-user batching, and drafter training missed their targets—and why one shorter draft list stayed in local use despite changing 9 of 24 answers.',
    }
    body = ('<section class="sheet" id="contents">' + dateline('Local Inference · Research Log', '23 November – 11 December 2026') +
            '<h1>How far can I take AI on my own computer?</h1>'
            '<p class="author-byline">By <a href="about.html">Shriram Sunder</a></p>' +
            para('On a single Mac, I took a local model from <b>30.20 to 105.98 tokens per second</b> on controlled greedy tests '
                 '(113.05 on a longer prompt suite) while passing all 22 visible tasks. '
                 'The log also records every idea that slowed the machine down or altered the model’s answers.',
                 'Inkling-2-Mini · Apple M3 Max (128 GB)<br>15 experiments · 3 parts · <a href="#inkling">Jump to logs ↓</a>') +
            '</section>')

    body += ('<section class="sheet" id="why">' + dateline('Motivation', 'Why this work exists') +
             '<h2>The case for local models</h2>' +
             row('<h3>Access to open weights</h3>'
                 '<p>There are growing calls to restrict open-weight models—or even require government identification just to download a model’s weights. '
                 'When those weights remain downloadable, independent builders can inspect them and run the model directly on their own machines.</p>',
                 'Weights are the numerical parameters a model uses to compute answers; open access lets anyone measure real limits on ordinary hardware.') +
             row('<h3>Control over private data</h3>'
                 '<p>Private notes, customer records, and source code sit inside everyday prompts. '
                 'Sending that text—encrypted in transit or not—to third-party cloud providers hands control of where it is processed to someone else. '
                 'Running the model locally keeps computation inside the machine.</p>',
                 'Encryption in transit protects a network wire; local execution keeps computation inside the machine you own.') +
             row('<h3>Pushing personal hardware</h3>'
                 '<p>Datacenter GPUs are expensive for ordinary users, and this laptop has no NVIDIA GPU at all—only an Apple M3 Max with 128 GB of unified memory '
                 'and an efficient Metal graphics processor. Measuring how fast it can actually run open models is its own benchmark: '
                 '<em>“Why climb Everest? Because it’s there.”</em></p>',
                 'Unified memory lets the CPU and Metal GPU read the same model weights without copying them across a separate card bus.') +
             '</section>')

    body += ('<section class="sheet" id="achievement">' + dateline('Inkling-2-Mini · Achievement', '27 November – 11 December 2026') +
             '<h2>Measured results on Inkling-2-Mini</h2>' +
             para('A model writes text one token at a time—a word, part of a word, or punctuation. '
                  f'On the same four test prompts (256 output tokens, one request at a time), baseline MLX generated {V["s0"]} tokens per second after reading the prompt. '
                  f'Fusing GPU operations and storing the scoring head and four attention projections in eight bits raised that controlled greedy rate to <b>{V["C0"]} tokens per second</b> '
                  f'({V["e2e"]} including prompt reading time; chat alone reached {V["C_chat_prose"]}).',
                  'Prompt reading time delays the start of every reply; the decode rate measures how fast tokens arrive afterward.') +
             row(figure(controlled_nov27_svg(),
                        '<b>Controlled 27 November comparison.</b> Same four prompts, 256-token budget, one request at a time.'),
                 f'From original MLX ({V["s0"]}) to selective 8-bit Turbo ({V["C0"]}) under identical test conditions.') +
             para(f'In a separate 29 November test with a longer code prompt ({V["longPartII"]} input tokens vs {V["longPartI"]}), Turbo v3 reached {V["turbo3_tps0"]} tokens per second greedy and {V["turbo3_tps1"]} sampled, passing {V["visible"]} visible tasks. '
                  f'In December, a frequency-ordered draft list added {V["proc"]} in-process and {V["branch"]} across versions, while changing {V["diffs"]} of {V["total"]} greedy answers; I kept it locally only because identical-output checks failed.',
                  '105.98 and 113.05 come from separate prompt suites and cannot be treated as an identical-prompt gain.') +
             row(figure(series_svg(),
                        '<b>Selected greedy decode rates, ordered by speed.</b> Each bar comes from its own dated four-prompt test; configurations vary.'),
                 'Chronological rates depend on software, weight precision, and prompt suite.') +
             '</section>')

    body += ('<section class="sheet" id="measurement">' + dateline('Reading guide', 'Measurements &amp; notation') +
             '<h2>How speed is measured</h2>' +
             row(grid(['Measurement', 'What it measures', 'Concrete contrast (27 Nov)'], [
                 ['Prompt processing', 'Time spent reading the prompt before output starts', f'Long code ({V["longPartI"]} tok) drops full-turn rate from {V["C_long_code"]} to {V["e2eLong"]} tok/s'],
                 ['First-token wait', 'Delay until the first output token appears', 'Measured separately in server tests (TTFT, ms)'],
                 ['Decode rate', 'Token rate once generation is underway', f'{V["s0"]} → {V["C0"]} tok/s on 4-prompt greedy mean'],
                 ['Visible-answer time', 'Delay until readable text begins after internal reasoning', 'Internal reasoning tokens consume budget before visible text'],
             ], '<b>Four distinct speed measurements.</b> Benchmarks that omit prompt reading or reasoning tokens can overstate how fast an answer feels.', 'words'),
                 'Always check whether a reported tokens/s figure includes reading the prompt.') +
             row('<h3>Where the speedup came from</h3>'
                 '<p>Three changes did the work. First, fused Metal programs combined memory reads that previously ran in separate GPU launches. '
                 'Second, a smaller drafter model proposed up to seven tokens ahead so the main model verified several guesses in a single round. '
                 'Third, storing selected layers in eight bits halved the bytes moved for the scoring head and four attention projections while keeping key projections at 16 bits.</p>',
                 'Read Part I for the matrix dot product and Part II for why 8-bit keys reversed a word choice.') +
             row(grid(['Setup', 'What changed'], list(zip(LABELS, NAMES)), NOTATION, 'words'), KEY) +
             '<h3>What the experiments did not establish</h3>' +
             row(spine([
                 ('Open chat ceiling', 'Single-stream chat stayed below 100 tokens/s (84.63 on 27 Nov) because fewer draft proposals matched.'),
                 ('Context dependence', 'Generation and end-to-end rates depended heavily on input length and task type.'),
                 ('Kernel reversals', 'Faster isolated GPU subroutines sometimes slowed total generation or changed across runs (Exp 03, Exp 05).'),
                 ('Multi-user ceiling', 'Four-user sharing stopped at a forecast when projected per-user speed fell below 50 tokens/s.'),
                 ('December answers', 'The shorter draft list passed speed gates but failed identical-output rules; grading complete answers remains open.'),
             ]), 'These experiments map a specific Apple M3 Max setup; they do not claim a universal hardware ceiling.') +
             '</section>')

    body += ('<section class="sheet" id="inkling">' + dateline('Inkling-2-Mini', '15 dated experiments · 23 Nov – 11 Dec 2026') +
             '<h2>The Inkling-2-Mini experiment log</h2>' +
             para('The 15 experiments below follow chronological lab order—including negative results, rejected code changes, and repeated controls.',
                  'Each experiment opens with a plain summary followed by its technical details, pseudocode, and source JSON records.') +
             '</section>')
    for n, (roman, title, date, stem) in PARTS.items():
        body += (f'<section class="sheet" id="part-{n}">' + dateline('Part ' + roman, date + ' 2026') +
                 f'<h2><a href="{stem}.html">{title}</a></h2>' +
                 para(part_summaries[n],
                      f'<a href="{stem}.pdf">Part {roman} · PDF</a> &nbsp;·&nbsp; <a href="{stem}.html#methods">Methods &amp; records</a>') +
                 contents(n, True) + '</section>')

    body += ('<section class="sheet" id="summary">' + dateline('Summary', '11 December 2026') +
             '<h2>Where the December setup landed</h2>' +
             para('I kept Turbo v3 as the baseline for local work. A tighter frequency-ordered draft list passed both December speed comparisons, '
                  'changed 9 of 24 greedy answers, and was retained for local use only under an explicit exception while the identical-output rule still records a failure.',
                  'Dated results describe archived test runs, not the state of any live process.') +
             row(spine([('Runtime', 'MLX with Turbo v3 and the original DFlash 2 drafter.'),
                        ('Main model', 'Eight-bit vocabulary head, four eight-bit attention projections (Q, V, G, O), and 16-bit keys; last four expert layers kept at eight bits.'),
                        ('Draft list', '49,152 entries ranked by corpus frequency, adopted for local use only.'),
                        ('Open checks', 'Clean-cache token replay with identical stored keys/values, and grading the nine differing answers.')]),
                 'Verify every number against <code>publication.lock.json</code> and each experiment folder.') +
             '</section>')

    body += ('<section class="sheet" id="next">' + dateline('Next Series', 'Upcoming work') +
             '<h2>Next: Qwen4</h2>' +
             para('The next series applies the same test discipline to Qwen4—measuring how fast it runs on this Mac and recording every dead end along the way.',
                  'New findings will publish under the same controls and verification gates once testing is ready to report.') +
             '</section>')
    return body


def about():
    body = ('<section class="sheet" id="author">' + dateline('About', 'Author &amp; Independent Workbench') +
            '<h1>Shriram Sunder</h1>' +
            para('<span class="placeholder">[fill: One-sentence description of your work today.]</span>\n\n'
                 '<span class="placeholder">[fill: Relevant background and what first drew you to machine learning and local inference.]</span>\n\n'
                 'Here, I test how fast open-weight models can run on personal Apple Silicon hardware—and record what fails alongside what works.',
                 '<span class="placeholder">[fill: Location, personal website, and public code profile links.]</span>') +
            '</section>')

    body += ('<section class="sheet" id="motivation">' + dateline('Motivation', 'Why I do this work') +
             '<h2>Beyond downloading the weights</h2>' +
             para('Downloading an open model’s weights is only half of owning your tools. Running that model quickly enough for real daily work on a laptop you already bought is the other half.\n\n'
                  '<span class="placeholder">[fill: Personal example of why running models locally matters to you.]</span>',
                  'Written as a short complement to the <a href="index.html#why">Introduction</a>.') +
             '</section>')

    body += ('<section class="sheet" id="workbench">' + dateline('Workbench', 'Hardware &amp; Software') +
             '<h2>The workbench</h2>' +
             row(grid(['Component', 'Role in the Inkling log'], [
                 ['Apple M3 Max', 'Primary development and measurement machine (no NVIDIA GPU)'],
                 ['128 GB unified memory', 'Shared memory pool accessed by both CPU and GPU'],
                 ['Apple Metal GPU', 'Executes matrix math and custom fused kernels locally'],
                 ['MLX / mlx-dspark', 'Local array runtime and speculative verification stack'],
                 ['Inkling-2-Mini + DFlash 2', 'Target model and smaller draft proposer benchmarked in Parts I–III'],
             ], '<b>Recorded hardware &amp; software environment.</b> All reported benchmarks ran locally on one Apple M3 Max.', 'words'),
                 'No external cloud cluster or datacenter GPU was used for the reported M3 Max benchmarks.') +
             '</section>')

    body += ('<section class="sheet" id="method">' + dateline('Method', 'Research Discipline') +
             '<h2>How I check a result</h2>' +
             row(spine([
                 ('Control the workload', 'Hold prompts, token limits, temperature, and weight formats fixed when isolating software changes (Exp 10).'),
                 ('Check real outputs', 'Compare next-token scores and run visible task suites alongside timing rather than trusting speed alone.'),
                 ('Keep negative results', 'Document rejected ideas—fused projections (Exp 05), four-bit experts (Exp 12), and stalled training (Exp 14).'),
                 ('Separate forecasts', 'Label projections (Exp 13 four-user math) distinctly from live end-to-end benchmarks.'),
                 ('Log exceptions explicitly', 'Keep a failed rule visible (December F3 identical-output test) even when adopting a change locally.'),
             ]), f'See the {local(HERE.parent/"README.md", "publication guide", "#L29-L95", "docs/paper/README.md")} for verification checks.') +
             '</section>')

    body += ('<section class="sheet" id="independence">' + dateline('Disclosure', 'Independent Scope') +
             '<h2>Independence</h2>' +
             para('I run and publish these local inference experiments independently.\n\n'
                  '<span class="placeholder">[fill: Affiliations, collaborators, equipment support, or AI-assisted tooling disclosure to share.]</span>',
                  'No outside institution or sponsorship is implied without explicit disclosure.') +
             '</section>')

    body += ('<section class="sheet" id="records">' + dateline('Inspection', 'Reading &amp; Contact') +
             '<h2>How to inspect the work</h2>' +
             row(spine([
                 ('Series hub', '<a href="index.html">Introduction &amp; reading guide</a>'),
                 ('Experiment logs', '<a href="part-1.html">Part I</a> · <a href="part-2.html">Part II</a> · <a href="part-3.html">Part III</a>'),
                 ('Standalone PDFs', '<a href="part-1.pdf">Part I PDF</a> · <a href="part-2.pdf">Part II PDF</a> · <a href="part-3.pdf">Part III PDF</a>'),
                 ('Verification guide', local(HERE.parent/'README.md', 'docs/paper/README.md')),
                 ('Public profiles', '<span class="placeholder">[fill: Public code repository and research profile links.]</span>'),
             ]), 'Every web sheet links directly to its local source scripts and run JSON files.') +
             '<h3 id="contact">Contact</h3>' +
             para('<span class="placeholder">[fill: Preferred public contact channel and topics you welcome questions or collaboration on.]</span>',
                  'Direct questions about reproducibility or verification details are welcome.') +
             '</section>')
    return body


def render(filename, title, content, site_key, article_nav, style, klass=''):
    js = '<script>' + (HERE / 'dot.js').read_text() + '</script>' if filename == 'part-1.html' else ''
    top_site = f'<nav class="site-nav" aria-label="Site">{site_nav(site_key)}</nav>'
    top_art = f'<nav aria-label="Inkling log">{article_nav}</nav>' if article_nav else ''
    bot_nav = f'<nav aria-label="Continue">{article_nav}</nav>' if article_nav else f'<nav class="site-nav" aria-label="Site footer">{site_nav(site_key)}</nav>'
    html = ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f'<title>{title} — {SERIES}</title><style>{style}</style></head>\n'
            f'<body class="{klass}">{top_site}{top_art}<main>{content}</main>'
            f'{bot_nav}{js}</body></html>\n')
    (HERE / filename).write_text(html)


def main():
    part_one()
    part_two()
    part_three()
    assert sorted({p.n for p in pages}) == list(range(1, 16))
    assert len({p.slug for p in pages}) == len(pages)
    style = css()
    for n, (roman, title, date, stem) in PARTS.items():
        subset = [p for p in pages if p.part == n]
        nav = '<a href="index.html#inkling">All experiments</a>'
        if n > 1:
            nav += f'<a href="part-{n-1}.html">← Part {PARTS[n-1][0]}</a>'
        nav += f'<a href="{stem}.pdf">Part {roman} · PDF</a>'
        if n < 3:
            nav += f'<a href="part-{n+1}.html">Part {PARTS[n+1][0]} →</a>'
        else:
            nav += '<a href="index.html">Introduction</a>'
        content = opener(n) + ''.join(chapter(p, i) for i, p in enumerate(subset, 2)) + appendix(n, len(subset) + 2)
        render(stem + '.html', f'{TITLE} · {roman} · {title}', content, 'inkling', nav, style)
    render('index.html', 'How far can I take AI on my own computer?', index(), 'intro', '', style, 'index')
    render('about.html', 'About Shriram Sunder', about(), 'about', '', style, 'index')


if __name__ == '__main__':
    main()
