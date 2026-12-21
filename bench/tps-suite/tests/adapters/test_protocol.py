import pytest
from tps_suite.adapters.base import SubprocessWorker, WorkerProtocol
from tps_suite.adapters.qwen4_mlx import Qwen4MLXWorker

def test_invalid_worker_name():
    with pytest.raises(ValueError): SubprocessWorker('../oops')

def test_protocol_type():
    assert hasattr(Qwen4MLXWorker,'teacher_force_chunk')
    assert hasattr(WorkerProtocol,'run_abba_worker')

def test_transport_and_lifecycle(monkeypatch):
    import io, json
    import tps_suite.adapters.base as base
    class Process:
        def __init__(self,*args,**kwargs): self.stdin=io.StringIO(); self.stdout=io.StringIO(''.join(json.dumps({'result':i})+'\n' for i in range(5))); self.done=False
        def poll(self): return 0 if self.done else None
        def wait(self,timeout=None): self.done=True
    monkeypatch.setattr(base.subprocess,'Popen',Process)
    w=SubprocessWorker('ok')
    assert w.capabilities()==0 and w.generate(a=1)==1 and w.prefill()==2 and w.teacher_force_chunk()==3 and w.run_abba_worker()==4
    assert '"method": "generate"' in w.proc.stdin.getvalue()
    w.close()
    with pytest.raises(base.WorkerError): w.capabilities()

def test_worker_errors(monkeypatch):
    import io
    import tps_suite.adapters.base as base
    class Process:
        def __init__(self,*a,**k): self.stdin=io.StringIO(); self.stdout=io.StringIO('{"error":"failure"}\n'); self.done=False
        def poll(self): return 0 if self.done else None
        def wait(self,timeout=None): self.done=True
    monkeypatch.setattr(base.subprocess,'Popen',Process)
    with SubprocessWorker('valid') as worker:
        with pytest.raises(base.WorkerError,match='failure'): worker.generate()
        with pytest.raises(base.WorkerError,match='protocol'): worker.generate()

def test_qwen_adapter(monkeypatch):
    from tps_suite.adapters import qwen4_mlx
    seen=[]; calls=[]
    monkeypatch.setattr(qwen4_mlx.SubprocessWorker,'__init__',lambda self,name,**kwargs: seen.append((name,kwargs)))
    monkeypatch.setattr(qwen4_mlx.SubprocessWorker,'_call',lambda self,method,**kwargs: calls.append((method,kwargs)) or method)
    w=qwen4_mlx.Qwen4MLXWorker(python='python')
    assert seen==[('qwen4_worker',{'python':'python'})]
    assert w.load(target='m')=='load'
    assert w.restore_prefix(tokens=[1])=='restore_prefix'
    assert w.profile_components(tokens=[1])=='profile_components'
    assert w.collect_expert_union(tokens=[1])=='collect_expert_union'
    assert w.rank_taps(tokens=[1])=='rank_taps'
    assert calls==[('load',{'target':'m'}),('restore_prefix',{'tokens':[1]}),('profile_components',{'tokens':[1]}),('collect_expert_union',{'tokens':[1]}),('rank_taps',{'tokens':[1]})]
