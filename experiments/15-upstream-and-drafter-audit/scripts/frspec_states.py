"""Build several FR-Spec states on ONE bound drafter and swap them per call (exp15f-shortlist only).

install_frspec_shortlist() keeps its state in drafter.__dict__["_turbo_frspec"] and patches
drafter._lattice / prepare_frspec_prompt to read that state on every call. So after one install
the arms differ only by the state dict, and swapping it switches the shortlist in-process.
The `full` arm sets MLX_DSPARK_FRSPEC=0 for the call (the patched _lattice then delegates to
the stock full-head lattice).
"""

import hashlib
import os


def _uninstall(draft):
    for k in ("_turbo_frspec", "_lattice", "prepare_frspec_prompt"):
        draft.__dict__.pop(k, None)


def build_states(draft, arms):
    """arms: name -> (table_mode, V). Returns name -> state dict; leaves the last install active."""
    from mlx_dspark import inkling_turbo as T

    states = {}
    saved = {k: os.environ.get(k) for k in ("MLX_DSPARK_FRSPEC_TABLE", "MLX_DSPARK_FRSPEC_V")}
    try:
        for name, (mode, v) in arms.items():
            _uninstall(draft)
            os.environ["MLX_DSPARK_FRSPEC_TABLE"] = mode
            os.environ["MLX_DSPARK_FRSPEC_V"] = str(v)
            assert T.install_frspec_shortlist(draft), name
            st = draft.__dict__["_turbo_frspec"]
            assert st["v_short"] == v, (name, st["v_short"])
            states[name] = st
    finally:
        for k, val in saved.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val
    return states


def use(draft, states, name):
    if name == "full":
        os.environ["MLX_DSPARK_FRSPEC"] = "0"
        return
    os.environ["MLX_DSPARK_FRSPEC"] = "1"
    draft.__dict__["_turbo_frspec"] = states[name]


def sids_sha(state) -> str:
    return hashlib.sha256(",".join(map(str, state["sids_mx"].tolist())).encode()).hexdigest()
