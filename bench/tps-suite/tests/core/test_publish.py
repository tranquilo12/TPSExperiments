import pytest
from tps_suite.core.publish import snapshot, changes, verify_parity, verify_site_copy, build_pdf

def test_snapshot_and_parity(tmp_path):
    f=tmp_path/'a'; f.write_text('x'); a=snapshot(tmp_path); f.unlink(); assert changes(a,snapshot(tmp_path))=={'a':'<DELETED>'}
    assert verify_parity({'value':42,'verdict':'KEEP'},{'md':'42 KEEP','html':'42 KEEP'})
    with pytest.raises(ValueError): verify_parity({'value':42},{'pdf':'420'})

def test_commands_in_copy(tmp_path):
    site=tmp_path/'site'; site.mkdir(); (site/'x').write_text('content'); calls=[]
    def run(cmd,**kw): calls.append((cmd,kw))
    verify_site_copy(site,runner=run)
    assert [x[0][1] for x in calls]==['install','check','build','exec']
    assert all(str(x[1]['cwd'])!=str(site) for x in calls)
    build_pdf('a.md','b.pdf',runner=run)
    assert calls[-1][0][1:5]==['--palette','riso','--profile','digital']

def test_no_rendered_text():
    with pytest.raises(ValueError): verify_parity({}, {})


def test_validate_site_changes_policies():
    from tps_suite.core.publish import FORBIDDEN_SITE_PATHS, validate_site_changes

    assert 'tests/writing.e2e.spec.ts' in FORBIDDEN_SITE_PATHS
    assert validate_site_changes({
        'src/pages/writing/index.astro': 'a1',
        'src/pages/writing/glossary.astro': 'a2',
        'src/pages/writing/part-iv-qwen4.astro': 'a3',
        'tests/writing-qwen4.e2e.spec.ts': 'a4',
    }, mode='opt-5a') is True
    with pytest.raises(ValueError, match='opt-5b'):
        validate_site_changes({'src/pages/writing/index.astro': 'a1'}, mode='opt-5b')
    assert validate_site_changes({'src/pages/writing/qwen4-bench.astro': 'a1'}, mode='opt-5b') is True
    with pytest.raises(ValueError, match='deletion'):
        validate_site_changes({'src/pages/writing/part-iv-qwen4.astro': '<DELETED>'})
    with pytest.raises(ValueError, match='forbidden'):
        validate_site_changes({'tests/writing.e2e.spec.ts': 'bad'})
    with pytest.raises(ValueError, match='forbidden'):
        validate_site_changes({'src/pages/writing/part-i-intro.astro': 'bad'})
    with pytest.raises(ValueError, match='unapproved'):
        validate_site_changes({'src/pages/about.astro': 'bad'})
    with pytest.raises(ValueError, match='unapproved'):
        validate_site_changes({'src/pages/writing/unrelated-note.astro': 'bad'})
    with pytest.raises(ValueError, match='no site changes'):
        validate_site_changes({}, require_nonempty=True)
    with pytest.raises(ValueError, match='unsupported'):
        validate_site_changes({}, mode='opt-5c')


def test_verify_site_copy_isolated_env(tmp_path):
    from tps_suite.core.publish import verify_site_copy

    site = tmp_path / 'site'
    (site / 'src/pages/writing').mkdir(parents=True)
    (site / 'src/pages/writing/index.astro').write_text('ok', encoding='utf-8')
    seen = []

    def fake_run(cmd, **kw):
        seen.append((cmd, kw.get('cwd'), kw.get('env')))
        assert kw['cwd'] != site
        assert str(kw['cwd']).startswith('/tmp/tps-site-verify-')

    verify_site_copy(site, runner=fake_run)
    assert [c[0][:2] for c in seen] == [['pnpm', 'install'], ['pnpm', 'check'], ['pnpm', 'build'], ['pnpm', 'exec']]
    assert seen[-1][2]['CI'] == '1' and seen[-1][2]['PW_PORT_AUTO'] == '1'


def test_main_pdf_and_site_subcommands(tmp_path, monkeypatch):
    import json
    import subprocess
    import tps_suite.core.publish as p

    results = tmp_path / 'results.json'
    results.write_text(json.dumps({'tps': 112.5, 'verdict': 'GO'}), encoding='utf-8')
    md = tmp_path / 'report.md'
    md.write_text('# Qwen4\nverdict: GO, 112.5 tok/s\n', encoding='utf-8')
    html = tmp_path / 'sheet.html'
    html.write_text('<html><style>.x{}</style><body><p>GO at <b>112.5</b></p></body></html>', encoding='utf-8')
    pdf = tmp_path / 'report.pdf'
    pdf.write_bytes(b'%PDF-fake')

    commands = []
    def fake_run(cmd, **kwargs):
        commands.append(cmd)
        if cmd[0] == 'pdftotext':
            return subprocess.CompletedProcess(cmd, 0, stdout='Report GO 112.5 tok/s', stderr='')
        return subprocess.CompletedProcess(cmd, 0, stdout='', stderr='')

    monkeypatch.setattr(p.subprocess, 'run', fake_run)
    assert p.main(['pdf', '--results', str(results), '--markdown', str(md), '--html', str(html), '--pdf', str(pdf)]) == 0
    assert commands[0][0] == p.SPICE
    assert commands[1][0] == 'pdftotext'

    # Fail closed on empty extracted PDF text
    monkeypatch.setattr(p.subprocess, 'run', lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout='   ', stderr=''))
    with pytest.raises(ValueError, match='no extractable text'):
        p.extract_pdf_text(pdf)

    # Site subcommand with snapshot + parity + --skip-copy-verify + --mode opt-5a
    site = tmp_path / 'site'
    (site / 'src/pages/writing').mkdir(parents=True)
    (site / 'src/pages/writing/index.astro').write_text('before', encoding='utf-8')
    before_snap = tmp_path / 'before.json'
    assert p.main(['snapshot', '--site', str(site), '--out', str(before_snap)]) == 0
    (site / 'src/pages/writing/index.astro').write_text('after', encoding='utf-8')
    (site / 'src/pages/writing/qwen4-throughput.astro').write_text('new', encoding='utf-8')
    monkeypatch.setattr(p.subprocess, 'run', fake_run)
    assert p.main([
        'site',
        '--site', str(site),
        '--before-snapshot', str(before_snap),
        '--mode', 'opt-5a',
        '--require-changes',
        '--skip-copy-verify',
        '--results', str(results),
        '--markdown', str(md),
        '--html', str(html),
        '--pdf', str(pdf),
    ]) == 0
    with pytest.raises(ValueError, match='opt-5b'):
        p.main(['site', '--site', str(site), '--before-snapshot', str(before_snap), '--mode', 'opt-5b', '--skip-copy-verify'])
