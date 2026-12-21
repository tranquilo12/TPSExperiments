import os
from pathlib import Path
import sys
import pytest
from tps_suite.adapters.inkling_qa_bridge import sandbox_python, completion_answer, grade, load_manifest, pair_key, validate_pairs

@pytest.mark.skipif(sys.platform != 'darwin',reason='macOS sandbox-exec required')
def test_sandbox_positive_and_negative():
    import socket
    ok, detail=sandbox_python('import numpy as np\nassert np.array([1,2]).sum()==3\nprint("__QA_PASS__")')
    assert ok and 'rc=0' in detail
    secret = Path.home() / '.zshrc'
    assert secret.is_file()
    dest = Path.home() / 'Projects' / 'tps-qa-should-not-exist'
    assert not dest.exists()
    server = socket.socket(); server.bind(('127.0.0.1',0)); server.listen()
    try:
        operations = [f'open({str(secret)!r}).read()', f'open({str(dest)!r},"w").write("bad")', f'import socket; socket.create_connection(("127.0.0.1", {server.getsockname()[1]}), timeout=1)']
        for operation in operations:
            script=f'try:\n    {operation}\nexcept PermissionError:\n    print("__QA_PASS__")\nelse:\n    raise AssertionError("access was allowed")'
            ok,detail=sandbox_python(script)
            assert ok,detail
        assert not dest.exists()
    finally:
        server.close()

@pytest.mark.skipif(sys.platform != 'darwin',reason='macOS sandbox-exec required')
def test_coding_grade_positive():
    item={'grader':'mbppplus','item_id':'test','meta':{'entry_point':'add','test_list':['assert add(2, 3) == 5']}}
    outcomes=[grade(item,'import numpy as np\ndef add(a,b): return int(np.sum([a,b]))','off')]
    assert sum(x['passed'] for x in outcomes)/len(outcomes)>0

def test_parser_and_pairs():
    assert completion_answer('answer', 'off')==('answer',False)
    assert completion_answer('reason</think>answer', 'high')==('answer',False)
    assert completion_answer('reason', 'low')==('',True)
    assert len(load_manifest('smoke'))==36 and len(load_manifest('standard'))==300
    r={'item_id':'a','reasoning_effort':'off','temperature':0,'seed':1}
    assert pair_key(r)==('a','off',0,1)
    validate_pairs([r],[r])
    with pytest.raises(ValueError): validate_pairs([r],[])

def test_main_and_validation(tmp_path,capsys):
    import json
    from tps_suite.adapters.inkling_qa_bridge import main
    items=load_manifest('smoke')
    records=[{'item_id':i['item_id'],'reasoning_effort':'high','temperature':0,'seed':1,'completion':'truncated'} for i in items]
    path=tmp_path/'responses.jsonl'; path.write_text(''.join(json.dumps(r)+'\n' for r in records))
    assert main(['--manifest','smoke','--responses',str(path)])==0
    assert len(json.loads(capsys.readouterr().out))==36
    with pytest.raises(ValueError): completion_answer('', 'other')
    with pytest.raises(ValueError): load_manifest('other')

def test_sentinel_adaptation():
    from tps_suite.adapters.inkling_qa_bridge import load_sentinels,grade_sentinel
    tasks=load_sentinels()
    assert len(tasks)==22 and len({task.id for _,task in tasks})==22
    kind,task=next((kind,task) for kind,task in tasks if task.id=='struct_03_patch_plan_json')
    assert grade_sentinel(kind,task,'{"ranked":["moe_qmv","attn_proj","head_f32"],"total_ms":32.4}','off')['passed']
    assert not grade_sentinel(kind,task,'{"ranked":[]}','off')['passed']
    assert not grade_sentinel(kind,task,'reason only','high')['passed']

def test_sentinel_groups():
    import json
    from tps_suite.adapters.inkling_qa_bridge import load_sentinels,grade_sentinel
    tasks=dict((task.id,(group,task)) for group,task in load_sentinels())
    group,task=tasks['code_05_eval_rpn_strict']
    assert not grade_sentinel(group,task,'def eval_rpn(x): return 0','off')['passed']
    group,task=tasks['math_02_modular']
    assert grade_sentinel(group,task,'FINAL_ANSWER: '+task.expected,'off')['passed']
    group,task=tasks['long_01_early_needle_past_swa']
    assert grade_sentinel(group,task,' '.join(task.expected_substrings),'off')['passed']
    group,task=tasks['struct_01_tool_call_json']
    assert grade_sentinel(group,task,json.dumps({'calls':task.spec['expected_calls']}),'off')['passed']
    group,task=tasks['struct_02_schema_constraints']
    assert grade_sentinel(group,task,'{"model":"Inkling-2-Mini","target_tps":100,"gates":["a","b","c"],"lossless":true}','off')['passed']
    assert not grade_sentinel(group,task,'not json','off')['passed']
