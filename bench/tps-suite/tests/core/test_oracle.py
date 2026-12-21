from tps_suite.core.oracle import run_stock_after_candidate

def test_close_order_and_exception():
    events=[]
    class Candidate:
        def close(self): events.append('candidate closed')
    class Oracle:
        def __init__(self): events.append('oracle opened')
        def close(self): events.append('oracle closed')
    assert run_stock_after_candidate(Candidate(), lambda _: 7, factory=Oracle)==7
    assert events==['candidate closed','oracle opened','oracle closed']
