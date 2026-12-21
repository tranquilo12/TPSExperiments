"""Worker interface and persistent line-delimited JSON transport."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Protocol, runtime_checkable

@runtime_checkable
class WorkerProtocol(Protocol):
    def capabilities(self) -> dict[str, Any]: ...
    def generate(self, **kwargs) -> dict[str, Any]: ...
    def prefill(self, **kwargs) -> dict[str, Any]: ...
    def teacher_force_chunk(self, **kwargs) -> dict[str, Any]: ...
    def run_abba_worker(self, **kwargs) -> dict[str, Any]: ...
    def close(self) -> None: ...

class WorkerError(RuntimeError):
    pass

class SubprocessWorker:
    def __init__(self, worker: str, *, python: str | None = None, env=None):
        if not worker.isidentifier():
            raise ValueError("worker must be a module identifier")
        python = python or str(Path.home() / '.local/share/qwen4-mlx/venv/bin/python')
        self.proc = subprocess.Popen([python, '-m', f'tps_suite.workers.{worker}'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env or os.environ.copy())

    def _call(self, method, **kwargs):
        if self.proc.poll() is not None:
            raise WorkerError("worker exited")
        try:
            self.proc.stdin.write(json.dumps({'method': method, 'params': kwargs}, allow_nan=False) + '\n')
            self.proc.stdin.flush()
            line = self.proc.stdout.readline()
            response = json.loads(line)
        except (BrokenPipeError, ValueError, OSError) as exc:
            raise WorkerError("worker protocol failed") from exc
        if not isinstance(response, dict) or 'error' in response or 'result' not in response:
            raise WorkerError(str(response.get('error', 'invalid response')) if isinstance(response, dict) else 'invalid response')
        return response['result']
    def load(self, **kwargs): return self._call('load', **kwargs)
    def capabilities(self): return self._call('capabilities')
    def generate(self, **kwargs): return self._call('generate', **kwargs)
    def prefill(self, **kwargs): return self._call('prefill', **kwargs)
    def teacher_force_chunk(self, **kwargs): return self._call('teacher_force_chunk', **kwargs)
    def run_abba_worker(self, **kwargs): return self._call('run_abba_worker', **kwargs)
    def close(self):
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try: self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try: self.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.proc.kill(); self.proc.wait()
        if self.proc.stdout: self.proc.stdout.close()
    def __enter__(self): return self
    def __exit__(self, *args): self.close()
