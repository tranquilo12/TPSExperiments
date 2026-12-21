"""Numerical ablations only. Run this file under the suite GPU guard."""
import json
import sys
import traceback
from itertools import combinations
from pathlib import Path
from unittest.mock import patch
from tps_suite.core import results

sys.path.insert(0, str(results.REPO_ROOT / "bench/tps-suite/tests/qwen4_gpu"))
import test_turbo_kernels as tests
from tps_suite.qwen4 import turbo_model as tm
from mlx_lm.layers.recurrent import normalize_qk
import mlx.core as mx
import mlx.nn as nn

def reference_gdn(state, qkv, weight, *, inv_scale, eps, return_raw=False):
    joined = mx.concatenate([state,qkv],axis=1)
    n=qkv.shape[1]
    raw=mx.conv1d(joined, weight, groups=8192)
    q,k,v=mx.split(nn.silu(raw),[2048,4096],axis=-1)
    q,k=normalize_qk(q.reshape(1,n,16,128),k.reshape(1,n,16,128),inv_scale=inv_scale,eps=eps)
    parts=(mx.contiguous(joined[:,-3:]),q,k,v.reshape(1,n,32,128))
    return (*parts,raw) if return_raw else parts

def reference_rms(x,gate,w,*,eps):
    y=mx.fast.rms_norm(x,w,eps=eps)
    return (y*mx.sigmoid(gate.astype(mx.float32))).astype(x.dtype).reshape(1,x.shape[1],-1)

def reference_qmm(x,w,scales,biases,**opts):
    return mx.quantized_matmul(x,w,scales,biases,transpose=True,group_size=64,bits=8)

ref_ops = {
    "hc":dict(gated_residual_fused=lambda mod,x:mod(x)),
    "inject":dict(hc_inject_metal=lambda h,x,z:h+(x[...,None,:]*z[...,None]).reshape(h.shape)),
    "gdn":dict(gdn_conv_silu_qknorm_metal=reference_gdn),
    "gates":dict(rms_norm_gated_sigmoid_metal=reference_rms,
        qsa_gate_sigmoid_metal=lambda x,g:x.transpose(0,2,1,3).reshape(g.shape)*mx.sigmoid(g)),
    "qmm":dict(skinny_qmm_8bit=reference_qmm),
    "moe":dict(sparse_moe_fused=lambda mod,x,**kw:mod(x))
}

def main():
    stack = tests.stack.__wrapped__()
    for fn in (tests.test_6bit_dequant_and_moe_union_parity, tests.test_hc_and_qmm8_parity,
               tests.test_gdn_qsa_and_drafter_parity, tests.test_turbo_40layer_parity_rollback_and_neg_controls):
        try:
            fn(stack)
            print("PASS",fn.__name__)
        except Exception:
            traceback.print_exc(file=sys.stdout)
            print("FAIL",fn.__name__)
    target=stack["target"]
    la=target.layers[0].linear_attn
    mx.random.seed(33)
    cs=mx.random.normal((1,3,8192)).astype(mx.bfloat16)*0.2
    x=mx.random.normal((1,1,8192)).astype(mx.bfloat16)*0.2
    kw=dict(inv_scale=la.dk**-0.5,eps=1e-6,return_raw=True)
    ref=reference_gdn(cs,x,la.conv1d.weight,**kw)
    actual=tm.gdn_conv_silu_qknorm_metal(cs,x,la.conv1d.weight,**kw)
    for name,a,b in zip(["cstate","q","k","v","raw"],actual,ref):
        print("GDN",name,tests._err_stats(a,b),int((a!=b).sum().item()))
    print("drafter including sampled mode")
    with patch.object(tests,'gdn_conv_silu_qknorm_metal',reference_gdn), patch.object(tests,"rms_norm_gated_sigmoid_metal",reference_rms),patch.object(tests,"qsa_gate_sigmoid_metal",ref_ops['gates']['qsa_gate_sigmoid_metal']):
        try:
            tests.test_gdn_qsa_and_drafter_parity(stack)
            print("PASS DRAFT")
        except Exception:
            traceback.print_exc(file=sys.stdout)
    print('Start reference-precision projections with fused residual')
    with patch.multiple(tm,**{k:v for name in ref_ops if name != 'inject' for k,v in ref_ops[name].items()}):
        try:
            tests.test_turbo_40layer_parity_rollback_and_neg_controls(stack)
            print("PASS PACKED")
        except Exception:
            traceback.print_exc(file=sys.stdout)
    print("End packed test")
    turbo=stack["turbo"]
    tokens=json.loads((tests.MANIFESTS/"kl_corpus_qwen4.json").read_text())["sequences"][0]["token_ids"]
    base=target.make_cache()
    mx.eval(target(mx.array([tokens[:64]]),base))
    tests.flush_state(base)
    family=tuple(ref_ops)
    modes=[family,()]+[(k,) for k in family]+[tuple(x for x in family if x!=k) for k in family]
    for n in [1,6,8]:
        ids=mx.array([tokens[64:64+n]])
        ref=target(ids,tests.fork_cache(target,base))
        mx.eval(ref)
        for keep in modes:
            ops={k:v for name in family if name not in keep for k,v in ref_ops[name].items()}
            with patch.multiple(tm,**ops) if ops else __import__('contextlib').nullcontext():
                got=turbo(ids,tests.fork_cache(target,base),tap="A")
                ma,rl,_=tests._err_stats(got,ref)
                print("ABLATION",n,"+".join(keep) or "original",round(ma,6),round(rl,7))
if __name__=="__main__":
    main()
