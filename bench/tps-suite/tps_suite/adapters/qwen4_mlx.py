"""Qwen4 worker adapter; MLX remains in the child process."""
from .base import SubprocessWorker


class Qwen4MLXWorker(SubprocessWorker):
    """Subprocess RPC client for the Qwen4 Metal worker."""

    def __init__(self, **kwargs):
        super().__init__('qwen4_worker', **kwargs)

    def load(self, **kwargs):
        return self._call('load', **kwargs)

    def restore_prefix(self, **kwargs):
        return self._call('restore_prefix', **kwargs)

    def profile_components(self, **kwargs):
        return self._call('profile_components', **kwargs)

    def collect_expert_union(self, **kwargs):
        return self._call('collect_expert_union', **kwargs)

    def rank_taps(self, **kwargs):
        return self._call('rank_taps', **kwargs)

    def encode_chat(self, **kwargs):
        return self._call('encode_chat', **kwargs)

    def decode_tokens(self, **kwargs):
        return self._call('decode_tokens', **kwargs)
