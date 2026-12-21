import numpy as np
import pytest
from tps_suite.core.quality import (
    StreamedKLAccumulator,
    evaluate_tier1,
    evaluate_tier2,
    evaluate_tier3,
    report_class,
    summarize_tier2_calibration,
)

def test_streamed_matches_dense():
    rng=np.random.default_rng(88); ref=rng.normal(size=(513,127)).astype('f'); cand=ref+rng.normal(0,.1,ref.shape).astype('f'); ids=rng.integers(0,127,len(ref))
    a=StreamedKLAccumulator()
    for i in range(0,len(ref),256): a.update(ref[i:i+256],cand[i:i+256],ids[i:i+256])
    r=a.result()
    def logsoft(x):
        y=x-x.max(axis=1,keepdims=True); return y-np.log(np.exp(y).sum(axis=1,keepdims=True))
    x,y=logsoft(ref),logsoft(cand); rows=np.arange(len(ref))
    assert abs(r['kl_mean']-np.sum(np.exp(x)*(x-y),axis=1).mean())<1e-6
    assert abs(r['ref_nll']-(-x[rows,ids]).mean())<1e-6
    assert abs(r['cand_nll']-(-y[rows,ids]).mean())<1e-6
    dense_ref = np.sum(-x[rows,ids],dtype=np.float64)/len(ref)
    dense_cand = np.sum(-y[rows,ids],dtype=np.float64)/len(ref)
    assert abs(r['rel_ppl_delta_pct']-100*np.expm1(dense_cand-dense_ref))<1e-6
    assert r['top1_mismatches']==np.count_nonzero(ref.argmax(axis=1)!=cand.argmax(axis=1))
    row_margins = ref[rows, ref.argmax(axis=1)] - ref[rows, cand.argmax(axis=1)]
    assert abs(r['mean_disagree_margin'] - float(row_margins.mean())) < 1e-6

def test_bad_inputs():
    a=StreamedKLAccumulator()
    with pytest.raises(ValueError): a.result()
    with pytest.raises(ValueError): a.update(np.ones((257,3)), np.ones((257,3)),np.zeros(257,dtype=int))
    with pytest.raises(ValueError): a.update([[1.,2.]],[[1.,2.]],[4])
    with pytest.raises(ValueError): a.update([[float('nan'),2.]],[[1.,2.]],[0])

def test_gates():
    assert evaluate_tier1({'kernel':True},{'rollback':True},{'broken':False})['passed']
    assert not evaluate_tier1({'kernel':True},{'rollback':True},{'broken':True})['passed']
    span={'positions':1024,'skipped_positions':0,'kl_mean':0.,'rel_ppl_delta_pct':0.,'flips_margin_gt_050':0,'cache_offset':15360}
    valid={512:{**span,'positions':512},4096:{**span,'positions':4096},16384:span}
    assert evaluate_tier2(valid)['passed']
    with pytest.raises(ValueError): evaluate_tier2({512:span})
    with pytest.raises(ValueError): evaluate_tier2({**valid,16384:{**span,'cache_offset':15359}})
    assert evaluate_tier3([0.,.2],.05)['passed']
    assert not evaluate_tier3([.26],.01)['passed']
    assert not evaluate_tier3([0.],.051)['passed']
    assert report_class('A',{'one':{'passed':True}})['passed']

def test_remaining_validation():
    a=StreamedKLAccumulator()
    with pytest.raises(ValueError): a.update([[1,2]],[[1,2]],[.5])
    with pytest.raises(ValueError): evaluate_tier3([],0)
    with pytest.raises(ValueError): report_class('C',{'one':{'passed':True}})
    with pytest.raises(ValueError): report_class('A',{})


def test_evaluate_tier1_numeric_tolerances():
    import pytest
    from tps_suite.core.quality import evaluate_tier1, report_class

    base_ok = evaluate_tier1(
        {"hc": True},
        {"gdn": True},
        {"off_by_one": False},
        numeric_tolerances={"hc": {"max_abs": 1e-4, "tol": 1e-3, "max_ulp": 2, "ulp_tol": 4}},
    )
    assert base_ok["passed"] is True
    assert base_ok["numeric_tolerances"]["hc"]["passed"] is True

    bad_abs = evaluate_tier1(
        {"hc": True},
        {"gdn": True},
        {"off_by_one": False},
        numeric_tolerances={"hc": {"max_abs": 2e-3, "tol": 1e-3}},
    )
    assert bad_abs["passed"] is False

    bad_ulp = evaluate_tier1(
        {"hc": True},
        {"gdn": True},
        {"off_by_one": False},
        numeric_tolerances={"hc": {"max_abs": 1e-5, "tol": 1e-3, "max_ulp": 5, "ulp_tol": 4}},
    )
    assert bad_ulp["passed"] is False

    with pytest.raises(ValueError, match="max_ulp and ulp_tol"):
        evaluate_tier1({"hc": True}, {"gdn": True}, {"neg": False}, numeric_tolerances={"hc": {"max_abs": 0.0, "tol": 1.0, "max_ulp": 1}})

    cls_a_pass = report_class("A", {"tier1": {"passed": True}})
    assert cls_a_pass["promotable"] is True
    assert cls_a_pass["diagnostic_only"] is False

    cls_a_fail = report_class("A", {"tier1": {"passed": False}})
    assert cls_a_fail["promotable"] is False
    assert cls_a_fail["diagnostic_only"] is False

    cls_b_pass = report_class("B", {"tier1": {"passed": True}})
    assert cls_b_pass["passed"] is True
    assert cls_b_pass["promotable"] is False
    assert cls_b_pass["diagnostic_only"] is True


def test_calibrated_tier2_and_tier3():
    def make_span(pos, *, kl=0.02, rel_ppl=0.1, flips_050=2, mismatches=40, mean_margin=0.02, offset=0):
        return {
            "positions": pos,
            "skipped_positions": 0,
            "kl_mean": kl,
            "delta_nll": float(np.log1p(rel_ppl / 100.0)),
            "rel_ppl_delta_pct": rel_ppl,
            "top1_mismatches": mismatches,
            "flips_margin_gt_050": flips_050,
            "mean_disagree_margin": mean_margin,
            "cache_offset": offset,
        }

    baseline = {
        512: make_span(512, kl=0.020, rel_ppl=0.20, flips_050=4, mismatches=50, mean_margin=0.020),
        4096: make_span(4096, kl=0.022, rel_ppl=0.10, flips_050=20, mismatches=400, mean_margin=0.021),
        16384: make_span(1024, kl=0.021, rel_ppl=-0.10, flips_050=5, mismatches=100, mean_margin=0.022, offset=15360),
    }
    cal_ok = evaluate_tier2(baseline, calibration_only=True)
    assert cal_ok["passed"] is True
    assert cal_ok["role"] == "stock_m_calibration"
    assert abs(cal_ok["calibration"]["mismatch_rate"] - (550 / 5632)) < 1e-9

    bad_cal = {**baseline, 4096: make_span(4096, rel_ppl=0.80, flips_050=20)}
    assert evaluate_tier2(bad_cal, calibration_only=True)["passed"] is False

    cand_ok = {
        512: make_span(512, kl=0.0255, rel_ppl=-0.45, flips_050=5),
        4096: make_span(4096, kl=0.0225, rel_ppl=0.05, flips_050=20),
        16384: make_span(1024, kl=0.0215, rel_ppl=-0.05, flips_050=5, offset=15360),
    }
    res_ok = evaluate_tier2(cand_ok, baseline=baseline)
    assert res_ok["passed"] is True and res_ok["calibrated"] is True
    assert res_ok["pooled_excess_kl"] < 0.002

    bad_span_kl = {**cand_ok, 512: make_span(512, kl=0.031, rel_ppl=-0.20, flips_050=4)}
    assert evaluate_tier2(bad_span_kl, baseline=baseline)["passed"] is False

    bad_span_flips = {**cand_ok, 512: make_span(512, kl=0.021, rel_ppl=-0.20, flips_050=10)}
    assert evaluate_tier2(bad_span_flips, baseline=baseline)["passed"] is False

    bad_pooled_kl = {
        512: make_span(512, kl=0.026, rel_ppl=-0.20, flips_050=4),
        4096: make_span(4096, kl=0.028, rel_ppl=0.05, flips_050=20),
        16384: make_span(1024, kl=0.027, rel_ppl=-0.05, flips_050=5, offset=15360),
    }
    assert evaluate_tier2(bad_pooled_kl, baseline=baseline)["passed"] is False

    bad_pooled_flips = {
        512: make_span(512, kl=0.021, rel_ppl=-0.20, flips_050=7),
        4096: make_span(4096, kl=0.023, rel_ppl=0.05, flips_050=45),
        16384: make_span(1024, kl=0.022, rel_ppl=-0.05, flips_050=11, offset=15360),
    }
    assert evaluate_tier2(bad_pooled_flips, baseline=baseline)["passed"] is False

    bad_pooled_ppl = {
        512: make_span(512, kl=0.021, rel_ppl=-0.60, flips_050=3),
        4096: make_span(4096, kl=0.022, rel_ppl=-0.60, flips_050=20),
        16384: make_span(1024, kl=0.021, rel_ppl=-0.60, flips_050=5, offset=15360),
    }
    assert evaluate_tier2(bad_pooled_ppl, baseline=baseline)["passed"] is False

    summary = summarize_tier2_calibration(baseline)
    # 550 / 5632 ~= 0.0977, 29 / 5632 ~= 0.00515, mean_margin ~= 0.0211
    margins_ok = [0.5] * 2 + [0.1] * 4 + [0.0] * 94  # miss=0.06, f>0.50=0.0, mean=0.014
    t3_ok = evaluate_tier3(margins_ok, 0.02, baseline_calibration=summary)
    assert t3_ok["passed"] is True and t3_ok["calibrated"] is True

    assert evaluate_tier3(margins_ok, 0.051, baseline_calibration=summary)["passed"] is False
    assert evaluate_tier3([0.1] * 15 + [0.0] * 85, 0.01, baseline_calibration=summary)["passed"] is False
    assert evaluate_tier3([0.75] * 2 + [0.0] * 98, 0.01, baseline_calibration=summary)["passed"] is False
    assert evaluate_tier3([0.45] * 10 + [0.0] * 90, 0.01, baseline_calibration=summary)["passed"] is False
