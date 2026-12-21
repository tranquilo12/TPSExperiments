"""End-to-end synthetic run report generation & Tufte HTML/SVG verification."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from inkling_qa.report import analyze_and_render


def _write_arm(
    run_dir: Path,
    arm_id: str,
    tps: float,
    records: list[dict],
    kl_m8: float | None = None,
) -> None:
    adir = run_dir / "arms" / arm_id
    adir.mkdir(parents=True, exist_ok=True)
    with (adir / "responses.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            rec = {
                "arm_id": arm_id,
                "decode_tps": tps,
                "mean_accept_len": 1.0 if "stock" in arm_id else 5.5,
                **r,
            }
            f.write(json.dumps(rec) + "\n")
    if kl_m8 is not None:
        (adir / "kl_metrics.json").write_text(
            json.dumps(
                {
                    "arm_id": arm_id,
                    "by_width": {
                        "M=8": {
                            "positions": 1024,
                            "kl_mean": kl_m8,
                            "kl_max": kl_m8 * 10.0,
                            "rel_ppl_delta_pct": kl_m8 * 50.0,
                            "large_margin_mismatches": 0 if kl_m8 < 0.01 else 3,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )


class TestSyntheticReport(unittest.TestCase):
    def test_synthetic_four_arm_pipeline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "synthetic_run"
            items = []
            for i in range(60):
                ds = "coding_humanevalplus" if i < 20 else ("math_math500" if i < 40 else "instruction_ifeval")
                cat = ds.split("_")[0]
                passed_ref = i % 5 != 0  # 48/60 = 80%
                items.append((f"item_{i:02d}", ds, cat, passed_ref))

            def make_recs(fail_extra: int = 0, drift_text: bool = False):
                recs = []
                for idx, (iid, ds, cat, ref_ok) in enumerate(items):
                    ok = ref_ok and not (idx < fail_extra)
                    txt = f"Solution {iid} value={idx}" + (" (alt)" if drift_text else "")
                    recs.append(
                        {
                            "item_id": iid,
                            "dataset": ds,
                            "category": cat,
                            "temperature": 0.0,
                            "seed": 42,
                            "prompt_tokens": 100,
                            "output_tokens": 20,
                            "prompt_ids": [1, 2, 3],
                            "token_ids": [10, 11, 12] if not drift_text else [10, 99, 12],
                            "answer_text": txt,
                            "grade": {
                                "passed": ok,
                                "score": 1.0 if ok else 0.0,
                                "extracted": str(idx if ok else -1),
                                "detail": "ok" if ok else "wrong",
                            },
                        }
                    )
                return recs

            _write_arm(rdir, "stock_mlx_bf16", 30.2, make_recs(0, False))
            _write_arm(rdir, "turbo_cand_c_qvgo8", 105.9, make_recs(0, False), kl_m8=0.0021)
            _write_arm(rdir, "turbo_v3", 113.1, make_recs(0, True), kl_m8=0.0022)
            _write_arm(rdir, "ctrl_naive_tb8", 88.9, make_recs(14, True), kl_m8=0.0410)

            # Minimal oracle_scores.json
            entries = []
            scores = {}
            for arm_id, nll in (("stock_mlx_bf16", 0.45), ("turbo_v3", 0.452), ("ctrl_naive_tb8", 0.59)):
                skey = f"k_{arm_id}"
                scores[skey] = {
                    "tokens": 20,
                    "nll_sum": nll * 20,
                    "mean_nll": nll,
                    "disagreements": 0 if arm_id != "ctrl_naive_tb8" else 3,
                    "near_tie_count": 0,
                    "large_margin_count": 0 if arm_id != "ctrl_naive_tb8" else 2,
                    "max_gap": 0.0 if arm_id != "ctrl_naive_tb8" else 0.85,
                    "width": 1,
                }
                for iid, _, _, _ in items:
                    entries.append(
                        {"arm_id": arm_id, "item_id": iid, "temperature": 0.0, "seed": 42, "score_key": skey}
                    )
            (rdir / "oracle_scores.json").write_text(
                json.dumps({"scores": scores, "entries": entries}), encoding="utf-8"
            )

            jp, mp, hp = analyze_and_render(rdir)
            self.assertTrue(jp.is_file() and mp.is_file() and hp.is_file())

            summary = json.loads(jp.read_text(encoding="utf-8"))
            self.assertEqual(summary["arms"]["turbo_cand_c_qvgo8"]["overall_t0"]["verdict"], "EXACT_EQUIVALENT")
            self.assertEqual(summary["arms"]["turbo_v3"]["overall_t0"]["verdict"], "EXACT_EQUIVALENT")
            self.assertEqual(summary["arms"]["ctrl_naive_tb8"]["overall_t0"]["verdict"], "FAIL_DEGRADATION")
            self.assertGreater(len(summary["arms"]["ctrl_naive_tb8"]["regressions"]), 5)

            html_txt = hp.read_text(encoding="utf-8")
            self.assertIn("<svg", html_txt)
            self.assertIn("prefers-color-scheme: dark", html_txt)
            self.assertIn("turbo_v3", html_txt)
            self.assertIn("FAIL_DEGRADATION", html_txt)


if __name__ == "__main__":
    unittest.main()
