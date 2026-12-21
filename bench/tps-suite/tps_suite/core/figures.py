"""Small, immutable themes for web and print figures."""
from __future__ import annotations
import argparse
from dataclasses import dataclass
from html import escape
from pathlib import Path
import subprocess

@dataclass(frozen=True)
class Theme:
    name: str
    paper: str
    ink: str
    muted: str
    rule: str
    accent: str
    serif: str = 'Libertinus Serif, Georgia, serif'
    mono: str = 'DejaVu Sans Mono, monospace'

DARK = Theme('dark', '#171422', '#efe9da', '#b8afc8', '#352f47', '#79bca0')
LIGHT = Theme('light', '#f8f4e9', '#352541', '#544562', '#d6cebe', '#245a48')
RISO = Theme('riso', '#ffffff', '#1a1a1a', '#4a4a4a', '#737373', '#4d4d4d', 'Newsreader, Georgia, serif', 'JetBrains Mono, monospace')


def render_bars(title, values, theme: Theme, *, css_variables=False):
    if not values or any(not isinstance(v, (int, float)) or v < 0 for _, v in values):
        raise ValueError('nonnegative values required')
    colors = (lambda token, value: f'var(--fig-{token}, {value})' if css_variables else value)
    width, height = 680, 60 + 35*len(values)
    maximum = max(v for _,v in values) or 1
    rows = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">',
            f'<title>{escape(title)}</title>',
            f'<text x="0" y="20" fill="{colors("ink",theme.ink)}" font-family="{escape(theme.serif)}" font-size="16">{escape(title)}</text>']
    for i, (label, value) in enumerate(values):
        y = 50 + i*35; bar = 390*value/maximum
        rows += [f'<text x="0" y="{y}" fill="{colors("ink",theme.ink)}" font-family="{escape(theme.serif)}" font-size="12">{escape(str(label))}</text>',
                 f'<line x1="190" y1="{y-4}" x2="{190+bar:.2f}" y2="{y-4}" stroke="{colors("teal",theme.accent)}" stroke-width="2"/>',
                 f'<text x="{200+bar:.2f}" y="{y}" fill="{colors("ink",theme.ink)}" font-family="{escape(theme.mono)}" font-size="12">{value:g}</text>']
    return '\n'.join(rows + ['</svg>'])


def write_figure(title, values, web_path, pdf_path, *, converter='/opt/homebrew/bin/rsvg-convert'):
    Path(web_path).write_text(render_bars(title, values, LIGHT, css_variables=True), encoding='utf-8')
    printable = render_bars(title, values, RISO).encode()
    subprocess.run([converter, '-f', 'pdf', '-o', str(pdf_path)], input=printable, check=True)


def main(argv=None):
    import json
    p=argparse.ArgumentParser(); p.add_argument('data'); p.add_argument('--svg', required=True); p.add_argument('--pdf', required=True)
    a=p.parse_args(argv); data=json.loads(Path(a.data).read_text()); write_figure(data['title'], data['values'], a.svg, a.pdf); return 0
