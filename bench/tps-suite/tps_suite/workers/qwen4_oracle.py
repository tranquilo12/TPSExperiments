"""Stock MLX oracle subprocess. Import this module only in its worker process."""
from __future__ import annotations
import hashlib
import json
import sys

for _mod in sys.modules:
    if _mod.startswith(('tps_suite.qwen4', 'mlx_dspark')):
        raise RuntimeError('candidate modules present in stock oracle')


def _flush_cache(mx, cache):
    arrays = []
    for entry in cache:
        if hasattr(entry, 'caches'):
            for kv in entry.caches:
                arrays.extend((kv.keys, kv.values))
        else:
            arrays.extend(a for a in entry.cache if a is not None)
    if arrays:
        mx.eval(*arrays)


def _clone_cache(mx, model, make_prompt_cache, ArraysCache, CacheList, src):
    clone = make_prompt_cache(model)
    for s, d in zip(src, clone, strict=True):
        if isinstance(s, CacheList):
            for sk, dk in zip(s.caches, d.caches, strict=True):
                dk.offset = sk.offset
                if sk.keys is not None:
                    dk.keys, dk.values = mx.array(sk.keys), mx.array(sk.values)
        elif isinstance(s, ArraysCache):
            d.cache = list(s.cache)
            d.left_padding, d.lengths = s.left_padding, s.lengths
        else:
            raise TypeError(f'Unsupported oracle cache type: {type(s)}')
    _flush_cache(mx, clone)
    return clone


def main():
    # Imports and model load occur only on the worker side.
    protocol_stdout = sys.stdout
    sys.stdout = sys.stderr
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.models.cache import ArraysCache, CacheList, make_prompt_cache
    from mlx_lm.models.qwen4_exp import Model as StockQwen4
    import numpy as np
    model = tokenizer = cache = prefix_key = prefix_cache = None
    offset = 0
    for line in sys.stdin:
        try:
            req = json.loads(line); method = req['method']; args = req.get('params', {})
            if method == 'capabilities':
                result = {'teacher_force_chunk': True, 'generate': True, 'max_chunk': 256, 'baseline_m': 1}
            elif method == 'load':
                mx.set_cache_limit(2 * 1024**3)
                prefix_key = prefix_cache = None
                mx.clear_cache()
                model, tokenizer = mlx_lm.load(args['model'])
                if not isinstance(model, StockQwen4): raise TypeError('loaded model is not stock qwen4_exp')
                cache = make_prompt_cache(model); offset = 0; result = {'loaded': True}
            elif method == 'reset':
                if model is None: raise RuntimeError('load model first')
                cache = make_prompt_cache(model); offset = 0; mx.clear_cache(); result = {'cache_offset': 0}
            elif method == 'prefill':
                if model is None: raise RuntimeError('load model first')
                tokens = args['tokens']; chunk_size = min(256, int(args.get('chunk_size', 256)))
                if chunk_size <= 0: raise ValueError('invalid chunk size')
                if args.get('reset', False):
                    key = (len(tokens), hashlib.sha256(json.dumps(list(tokens), separators=(',', ':')).encode()).hexdigest())
                    if prefix_key == key and prefix_cache is not None:
                        cache = _clone_cache(mx, model, make_prompt_cache, ArraysCache, CacheList, prefix_cache)
                        offset = len(tokens)
                        result = {'cache_offset': offset, 'reused': True}
                    else:
                        prefix_key = prefix_cache = None
                        cache = make_prompt_cache(model); offset = 0
                        mx.clear_cache()
                        for i in range(0, len(tokens), chunk_size):
                            logits = model(mx.array([tokens[i:i+chunk_size]]), cache=cache); mx.eval(logits)
                            _flush_cache(mx, cache)
                        offset += len(tokens)
                        prefix_cache = _clone_cache(mx, model, make_prompt_cache, ArraysCache, CacheList, cache)
                        prefix_key = key
                        result = {'cache_offset': offset, 'reused': False}
                else:
                    for i in range(0, len(tokens), chunk_size):
                        logits = model(mx.array([tokens[i:i+chunk_size]]), cache=cache); mx.eval(logits)
                        _flush_cache(mx, cache)
                    offset += len(tokens); result = {'cache_offset': offset, 'reused': False}
            elif method == 'teacher_force_chunk':
                if model is None: raise RuntimeError('load model first')
                if args.get('reset', False):
                    cache = make_prompt_cache(model); offset = 0; mx.clear_cache()
                tokens = args['tokens']
                m = int(args.get('m', 1))
                if not 1 <= len(tokens) <= 256: raise ValueError('chunk size must be 1..256')
                if not 1 <= m <= 256: raise ValueError('step width m must be 1..256')
                rows = []
                for i in range(0, len(tokens), m):
                    step_logits = model(mx.array([tokens[i:i+m]]), cache=cache).astype(mx.float32)
                    mx.eval(step_logits)
                    rows.append(np.asarray(step_logits[0]))
                _flush_cache(mx, cache)
                arr = np.concatenate(rows, axis=0)
                output_path = args.get('output_path')
                if output_path is not None:
                    np.save(output_path, arr, allow_pickle=False)
                offset += len(tokens); result = {'path': output_path, 'cache_offset': offset, 'positions': len(tokens), 'm': m}
            elif method == 'generate':
                if model is None: raise RuntimeError('load model first')
                if args.get('m', 1) != 1: raise ValueError('stock generation requires M=1')
                result = {'text': mlx_lm.generate(model, tokenizer, prompt=args['prompt'], max_tokens=args.get('max_tokens', 128), verbose=False)}
            else: raise ValueError('unknown method')
            print(json.dumps({'result': result}), file=protocol_stdout, flush=True)
        except Exception as exc:
            print(json.dumps({'error': f'{type(exc).__name__}: {exc}'}), file=protocol_stdout, flush=True)

if __name__ == '__main__': main()
