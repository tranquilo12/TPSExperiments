"""Publication checks; fail closed when a required artifact is absent."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

SPICE = '/Users/shriramsunder/Projects/next-chapter/build-pdf.sh'
SITE = Path('/Users/shriramsunder/Projects/personal-website/shriramsunder-site')


def snapshot(root):
    root=Path(root)
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*')) if p.is_file() and not p.is_symlink() and '.git' not in p.relative_to(root).parts and 'node_modules' not in p.relative_to(root).parts}


def changes(before, after):
    return {p:after.get(p, '<DELETED>') for p in sorted(set(before)|set(after)) if before.get(p) != after.get(p)}


def verify_parity(results, texts):
    """Require each number and verdict in every provided representation."""
    def collect(x, key=''):
        if isinstance(x, dict):
            for k,v in x.items(): yield from collect(v, k)
        elif isinstance(x, list):
            for v in x: yield from collect(v, key)
        elif key == 'verdict' or (isinstance(x, (int,float)) and not isinstance(x,bool)):
            yield str(x)
    if not texts: raise ValueError('rendered artifacts required')
    values = set(collect(results))
    for name,text in texts.items():
        missing=[v for v in values if not re.search(r'(?<![\w.])'+re.escape(v)+r'(?![\w.])',text)]
        if missing: raise ValueError(f'{name} missing values: {missing}')
    return True


def verify_site_copy(site=SITE, *, runner=None):
    """Run site checks in an isolated temporary copy."""
    run = subprocess.run if runner is None else runner
    with tempfile.TemporaryDirectory(prefix='tps-site-verify-', dir='/tmp') as tmp:
        target=Path(tmp)/'site'
        shutil.copytree(site, target, symlinks=True, ignore=shutil.ignore_patterns('.git', 'node_modules', 'dist', '.astro'))
        # Install dependencies in the copy. A symlink would let tools mutate the source.
        run(['pnpm','install','--frozen-lockfile'],cwd=target,check=True)
        run(['pnpm','check'],cwd=target,check=True)
        run(['pnpm','build'],cwd=target,check=True)
        env={**os.environ, 'CI':'1', 'PW_PORT_AUTO':'1'}
        run(['pnpm','exec','playwright','test','tests/writing.e2e.spec.ts','tests/writing-qwen4.e2e.spec.ts','--project=unit','--project=page'],cwd=target,env=env,check=True)


FORBIDDEN_SITE_PATHS = (
    'package.json',
    'pnpm-lock.yaml',
    'astro.config.',
    'playwright.config.',
    'src/layouts/',
    'src/components/',
    'src/styles/',
    'tests/writing.e2e.spec.ts',
    'src/pages/writing/part-i.',
    'src/pages/writing/part-i-',
    'src/pages/writing/part-ii.',
    'src/pages/writing/part-ii-',
    'src/pages/writing/part-iii.',
    'src/pages/writing/part-iii-',
    'src/pages/writing/part-1.',
    'src/pages/writing/part-1-',
    'src/pages/writing/part-2.',
    'src/pages/writing/part-2-',
    'src/pages/writing/part-3.',
    'src/pages/writing/part-3-',
)

ADDITIVE_SITE_PATHS = (
    'src/pages/writing/index.astro',
    'src/pages/writing/glossary.astro',
)


def _is_qwen4_site_artifact(rel: str) -> bool:
    if rel == 'tests/writing-qwen4.e2e.spec.ts':
        return True
    allowed_roots = ('src/pages/writing/', 'public/', 'src/data/', 'src/content/')
    if rel.startswith(allowed_roots):
        low = rel.lower()
        return any(tok in low for tok in ('qwen4', 'part-iv', 'part-4'))
    return False


def validate_site_changes(changed_map, *, mode='opt-5a', require_nonempty=False):
    """Enforce additive-only opt-5a / new-only opt-5b site change boundaries."""
    if mode not in ('opt-5a', 'opt-5b'):
        raise ValueError(f'unsupported publish mode: {mode!r}')
    if require_nonempty and not changed_map:
        raise ValueError('no site changes found')
    for raw_path, status in changed_map.items():
        rel = Path(raw_path).as_posix().lstrip('./')
        if status == '<DELETED>':
            raise ValueError(f'site deletion forbidden: {rel}')
        if any(rel == fp or rel.startswith(fp) for fp in FORBIDDEN_SITE_PATHS):
            raise ValueError(f'forbidden site path modified: {rel}')
        if rel in ADDITIVE_SITE_PATHS:
            if mode == 'opt-5b':
                raise ValueError(f'mode opt-5b forbids editing existing site path: {rel}')
            continue
        if not _is_qwen4_site_artifact(rel):
            raise ValueError(f'unapproved site path modified: {rel}')
    return True


def extract_html_text(raw_html: str) -> str:
    """Strip markup/scripts/styles and unescape entities for parity checks."""
    import html as _html

    cleaned = re.sub(r'<(script|style)\b[^>]*>.*?</\1>', ' ', raw_html, flags=re.IGNORECASE | re.DOTALL)
    cleaned = re.sub(r'<[^>]+>', ' ', cleaned)
    return _html.unescape(cleaned)


def extract_pdf_text(pdf_path, *, runner=None) -> str:
    """Extract text from PDF via Poppler pdftotext and fail closed if empty."""
    run = subprocess.run if runner is None else runner
    res = run(['pdftotext', str(pdf_path), '-'], capture_output=True, text=True, check=True)
    if not (res.stdout or '').strip():
        raise ValueError(f'no extractable text found in PDF: {pdf_path}')
    return res.stdout


def build_pdf(markdown, pdf, *, runner=None):
    run = subprocess.run if runner is None else runner
    run([SPICE,'--palette','riso','--profile','digital',str(markdown),str(pdf)],check=True)


def main(argv=None):
    """Run closed publication verification subcommands (snapshot, pdf, site)."""
    p = argparse.ArgumentParser(prog='tps_suite.core.publish')
    sub = p.add_subparsers(dest='cmd', required=True)

    sp_snap = sub.add_parser('snapshot')
    sp_snap.add_argument('--site', type=Path, default=SITE)
    sp_snap.add_argument('--out', type=Path, required=True)

    sp_pdf = sub.add_parser('pdf')
    sp_pdf.add_argument('--results', type=Path, required=True)
    sp_pdf.add_argument('--markdown', type=Path, required=True)
    sp_pdf.add_argument('--html', type=Path, required=True)
    sp_pdf.add_argument('--pdf', type=Path, required=True)
    sp_pdf.add_argument('--no-build', action='store_true')

    sp_site = sub.add_parser('site')
    sp_site.add_argument('--site', type=Path, default=SITE)
    sp_site.add_argument('--before-snapshot', type=Path, required=True)
    sp_site.add_argument('--mode', choices=('opt-5a', 'opt-5b'), default='opt-5a')
    sp_site.add_argument('--require-changes', action='store_true')
    sp_site.add_argument('--skip-copy-verify', action='store_true')
    sp_site.add_argument('--results', type=Path)
    sp_site.add_argument('--markdown', type=Path)
    sp_site.add_argument('--html', type=Path)
    sp_site.add_argument('--pdf', type=Path)

    args = p.parse_args(argv)
    if args.cmd == 'snapshot':
        snap = snapshot(args.site)
        args.out.write_text(json.dumps(snap, indent=2) + '\n', encoding='utf-8')
        return 0
    if args.cmd == 'pdf':
        if not args.no_build:
            build_pdf(args.markdown, args.pdf)
        results = json.loads(args.results.read_text(encoding='utf-8'))
        texts = {
            'markdown': args.markdown.read_text(encoding='utf-8'),
            'html': extract_html_text(args.html.read_text(encoding='utf-8')),
            'pdf': extract_pdf_text(args.pdf),
        }
        verify_parity(results, texts)
        return 0
    if args.cmd == 'site':
        before = json.loads(args.before_snapshot.read_text(encoding='utf-8'))
        after = snapshot(args.site)
        diff = changes(before, after)
        validate_site_changes(diff, mode=args.mode, require_nonempty=args.require_changes)
        if args.results is not None:
            results = json.loads(args.results.read_text(encoding='utf-8'))
            texts = {}
            if args.markdown is not None:
                texts['markdown'] = args.markdown.read_text(encoding='utf-8')
            if args.html is not None:
                texts['html'] = extract_html_text(args.html.read_text(encoding='utf-8'))
            if args.pdf is not None:
                texts['pdf'] = extract_pdf_text(args.pdf)
            verify_parity(results, texts)
        if not args.skip_copy_verify:
            verify_site_copy(args.site)
        return 0
    raise AssertionError(f'unreachable cmd: {args.cmd}')
