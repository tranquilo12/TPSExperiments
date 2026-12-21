"""Each deliberate fault must break its corresponding positive invariant."""

import mlx.core as mx
import pytest

from tps_suite.qwen4.sampling import (
    RandomStream,
    sample_probs,
    truncate_probs,
    verify_sample,
)
from test_spec_cache_rollback import (
    boundary_cache,  # noqa: F401 (pytest fixture)
    copy_cache,
    first_four,  # noqa: F401 (pytest fixture)
    ids,
    verify_round,
)


@pytest.mark.parametrize(
    "fault,kind",
    [
        ("corrupt_gdn_offset", "gdn"),
        ("skip_ple_rollback", "ple"),
        ("skip_qsa_trim", "qsa"),
    ],
)
def test_corrupt_commit_fails_parity(first_four, boundary_cache, fault, kind):  # noqa: F811
    actual = copy_cache(first_four, boundary_cache)
    ref = copy_cache(first_four, boundary_cache)
    with pytest.raises(AssertionError, match=kind):
        verify_round(first_four, actual, ref, ids(2047, 8), 3, fault, kind)


def test_corrupt_proposal_q_breaks_support():
    p, q = mx.array([0.0, 1.0]), mx.array([1.0, 0.0])

    def check(corrupt):
        accepted, token = verify_sample(
            p, q, mx.array(0), RandomStream(137), corrupt_proposal_q=corrupt
        )
        assert not accepted.item() and token.item() == 1, "proposal q"

    check(False)
    with pytest.raises(AssertionError, match="proposal q"):
        check(True)


def test_verified_draws_follow_the_target_distribution():
    n = 16384
    target = mx.array([0.55, 0.30, 0.10, 0.05])
    proposal = mx.array([0.10, 0.45, 0.35, 0.10])
    p = mx.broadcast_to(target, (n, 4))
    q = mx.broadcast_to(proposal, (n, 4))

    def draw(seed):
        rng = RandomStream(seed)
        tokens = sample_probs(q, rng)
        accepted, result = verify_sample(p, q, tokens, rng)
        return accepted, result

    flags, output = draw(137)
    assert mx.array_equal(output, draw(137)[1]).item()
    assert abs(flags.astype(mx.float32).mean().item() - 0.55) < 0.025
    frequencies = mx.mean((output[:, None] == mx.arange(4)).astype(mx.float32), axis=0)
    assert mx.allclose(frequencies, target, atol=0.025, rtol=0).item()
    truncated = truncate_probs(target, top_k=3, top_p=0.88)
    assert mx.allclose(truncated, mx.array([0.55 / 0.85, 0.30 / 0.85, 0, 0])).item()
