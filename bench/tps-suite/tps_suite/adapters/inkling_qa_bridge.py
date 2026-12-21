"""Bridge frozen QA items to the standalone graders with sandboxed code execution."""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import re
import textwrap

ROOT = Path(__file__).resolve().parents[4]
GRADERS = ROOT / 'bench/qa-harness/inkling_qa/graders.py'
MANIFESTS = ROOT / 'bench/qa-harness/manifests'


def load_graders():
    name = '_tps_suite_qa_graders'
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, GRADERS)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try: spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def completion_answer(text, reasoning_effort):
    if reasoning_effort == 'off': return text, False
    if reasoning_effort not in ('low', 'high', 'xhigh'):
        raise ValueError('invalid reasoning effort')
    if '</think>' not in text: return '', True
    return text.split('</think>', 1)[1], False


def _quoted(path):
    return json.dumps(os.path.realpath(path))


def sandbox_python(script, timeout_sec=8):
    """Execute a program with a default-deny filesystem and network profile."""
    with tempfile.TemporaryDirectory(prefix='tps-qa-') as tmp:
        tmp = os.path.realpath(tmp)
        src = Path(tmp) / 'solution.py'
        src.write_text(script, encoding='utf-8')
        paths = ['/System', '/usr', '/Library', '/opt/homebrew', '/private/var/db', '/dev',
                 os.path.realpath(sys.executable), sys.base_prefix, sys.prefix,
                 str(Path.home()/'.local/share/tps-suite/venv')]
        # The Python interpreter can be a symlink outside its virtual environment.
        rules = '\n'.join(f'(allow file-read* (subpath {_quoted(p)}))' for p in paths)
        profile = f'''(version 1)
(allow default)
(deny network*)
(deny file-read* file-write*)
(allow file-read-metadata)
(allow file-read* (literal "/"))
{rules}
(allow file-read* file-write* (subpath {_quoted(tmp)}))
'''
        try:
            proc = subprocess.run(['/usr/bin/sandbox-exec', '-p', profile, sys.executable, '-I', str(src)],
                                  stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_sec,
                                  env={'PATH': '/usr/bin:/bin', 'TMPDIR': tmp, 'HOME': tmp}, cwd=tmp)
        except subprocess.TimeoutExpired:
            return False, 'timeout'
        return proc.returncode == 0 and '__QA_PASS__' in proc.stdout, f'rc={proc.returncode} ' + (proc.stderr or proc.stdout).strip()[-500:]


def load_manifest(name):
    if name not in ('smoke', 'standard'): raise ValueError('invalid manifest')
    items = [json.loads(line) for line in (MANIFESTS / f'{name}.jsonl').read_text().splitlines() if line.strip()]
    if len(items) != {'smoke': 36, 'standard': 300}[name]: raise ValueError('manifest size changed')
    return items


def pair_key(record):
    return (record['item_id'], record['reasoning_effort'], record['temperature'], record['seed'])


def validate_pairs(expected, actual):
    a, b = [pair_key(x) for x in expected], [pair_key(x) for x in actual]
    if len(a) != len(set(a)) or len(b) != len(set(b)) or set(a) != set(b):
        raise ValueError('pair coverage must be exactly 100%')


def grade(item, completion, reasoning_effort):
    answer, truncated = completion_answer(completion, reasoning_effort)
    if truncated: return {'passed': False, 'score': 0.0, 'detail': 'truncated reasoning'}
    graders = load_graders()
    original = graders._run_python_sandbox
    original_strip = graders.strip_thinking
    graders._run_python_sandbox = sandbox_python
    graders.strip_thinking = lambda text: (text, '')
    try: return graders.grade_item(item, answer).to_dict()
    finally:
        graders._run_python_sandbox = original
        graders.strip_thinking = original_strip



def load_sentinels():
    """Adapt the 22 fixed tasks without importing the GPU-dependent quality module."""
    name = '_tps_suite_sentinel_tasks'
    if name not in sys.modules:
        path = ROOT / 'bench/inkling-bench/inkling_bench/tasks.py'
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try: spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
    module = sys.modules[name]
    tasks = []
    for group in ('CODING_TASKS', 'MATH_TASKS', 'STRUCTURED_TASKS', 'LONG_CONTEXT_TASKS'):
        tasks.extend((group, task) for task in getattr(module, group))
    if len(tasks) != 22 or len({task.id for _, task in tasks}) != 22:
        raise ValueError('sentinel task set changed')
    return tasks


def grade_sentinel(group, task, completion, reasoning_effort):
    answer, truncated = completion_answer(completion, reasoning_effort)
    if truncated: return {'passed': False, 'detail': 'truncated reasoning'}
    graders = load_graders()
    if group == 'CODING_TASKS':
        code = graders.extract_python_code(answer)
        ok, detail = sandbox_python(code + '\n\n' + textwrap.dedent(task.test_code) + "\nprint('__QA_PASS__')\n")
    elif group == 'MATH_TASKS':
        result = graders.grade_math(answer, {'answer': task.expected})
        ok, detail = result.passed, result.detail
    elif group == 'LONG_CONTEXT_TASKS':
        missing = [x for x in task.expected_substrings if x not in answer]
        ok, detail = not missing, 'missing=' + repr(missing)
    elif group == 'STRUCTURED_TASKS':
        try:
            match = re.search(r'```(?:json)?\s*\n(.*?)```', answer, re.S)
            obj = json.loads(match.group(1) if match else answer)
            if task.check_kind == 'json_tool_plan': ok = isinstance(obj, dict) and obj.get('calls') == task.spec['expected_calls']
            elif task.check_kind == 'exact_keys': ok = obj == task.spec['expected']
            elif task.check_kind == 'json_schema_constraints':
                gates = obj.get('gates') if isinstance(obj, dict) else None
                ok = isinstance(obj, dict) and set(obj) == set(task.spec['keys']) and obj['model'] == 'Inkling-2-Mini' and type(obj['target_tps']) is int and obj['target_tps'] >= 100 and isinstance(gates, list) and len(gates) == 3 and all(isinstance(g, str) and g == g.lower() and g.strip() for g in gates) and len(set(gates)) == 3 and obj['lossless'] is True
            else: raise ValueError('unknown sentinel check')
            detail = 'ok' if ok else 'constraint mismatch'
        except (ValueError, TypeError): ok, detail = False, 'invalid JSON or constraint'
    else: raise ValueError('unknown sentinel group')
    return {'passed': bool(ok), 'detail': detail}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--manifest', choices=['smoke', 'standard'], required=True)
    p.add_argument('--responses', required=True)
    args = p.parse_args(argv)
    items = {x['item_id']: x for x in load_manifest(args.manifest)}
    records = [json.loads(line) for line in Path(args.responses).read_text().splitlines() if line.strip()]
    if set(items) != {x['item_id'] for x in records}: raise ValueError('manifest coverage must be 100%')
    keys = [pair_key(r) for r in records]
    if len(keys) != len(set(keys)): raise ValueError('duplicate pairs')
    settings = {(r['reasoning_effort'], r['temperature'], r['seed']) for r in records}
    if set(keys) != {(item_id, *setting) for item_id in items for setting in settings}:
        raise ValueError('each setting must cover the complete manifest')
    results = [{**r, 'grade': grade(items[r['item_id']], r['completion'], r['reasoning_effort'])} for r in records]
    print(json.dumps(results))
    return 0
