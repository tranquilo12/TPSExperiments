"""Build the fixed drafter shortlist from the pinned vocabulary and selector."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np


class Shortlist:
    def __init__(self, tokenizer, draft, size=65536):
        data = json.loads(Path(tokenizer).read_text())
        vocab = data["model"]["vocab"]
        book = draft.candidate_selector.successor_codebook
        n = book.shape[0]
        rank = np.full(n, n, dtype=np.int64)
        for i, pair in enumerate(data["model"]["merges"]):
            pieces = pair.split(" ") if isinstance(pair, str) else pair
            idx = vocab.get("".join(pieces))
            if idx is not None:
                rank[idx] = min(rank[idx], i)
        # Include byte-alphabet singletons, special tokens, and common code punctuation.
        anchors = {t["id"] for t in data["added_tokens"]}
        anchors.update(
            idx
            for token, idx in vocab.items()
            if len(token) == 1
            or token
            in {
                "def",
                "return",
                "class",
                "import",
                "->",
                "==",
                "!=",
                "//",
                "()",
                "[]",
                "{}",
                "ĠĠĠĠ",
            }
        )
        if not len(anchors) <= size <= n:
            raise ValueError("Invalid shortlist size")
        # Rank fusion gives BPE frequency and successor strength equal weight.
        norm = np.concatenate(
            [
                np.asarray(
                    mx.linalg.norm(book[i : i + 4096].astype(mx.float32), axis=-1)
                )
                for i in range(0, n, 4096)
            ]
        )
        strength = np.argsort(np.argsort(-norm, kind="stable"), kind="stable")
        score = rank + strength
        score[list(anchors)] = -1
        self.ids = mx.array(
            np.sort(np.argsort(score, kind="stable")[:size]).astype(np.int32)
        )
        head = draft.lm_head
        self.weight = head.weight[self.ids]
        self.scales = head.scales[self.ids] if hasattr(head, "scales") else None
        if self.scales is not None:
            self.biases = head.biases[self.ids] if head.biases is not None else None
            self.params = dict(
                group_size=head.group_size, bits=head.bits, mode=head.mode
            )
        mx.eval(self.weight, self.ids)
        if self.scales is not None:
            mx.eval(self.scales, self.biases)

    def project(self, hidden):
        if self.scales is None:
            return hidden @ self.weight.T
        return mx.quantized_matmul(
            hidden,
            self.weight,
            self.scales,
            self.biases,
            transpose=True,
            **self.params,
        )
