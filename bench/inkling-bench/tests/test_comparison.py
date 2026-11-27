import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from inkling_bench.compare import (
    CASES,
    DEFAULT_SPEC,
    GREEDY_SEEDS,
    SAMPLED_SEEDS,
    compare,
    read_trials,
)
from inkling_bench.compare_quality import compare_scores


def trials():
    rows = []
    for case in CASES:
        for temp in (0, 1):
            for seed in SAMPLED_SEEDS if temp else GREEDY_SEEDS:
                for arm, rate in [
                    ("control", 110),
                    ("candidate", 119 if case != "chat_prose" else 90),
                ]:
                    rows.append(
                        dict(
                            arm=arm,
                            workload=case,
                            temp=temp,
                            seed=seed,
                            tokens=192,
                            ids=[1] * 192,
                            prompt_ids=[2, 3],
                            decode_s=192 / rate,
                            finish="length",
                        )
                    )
    return rows


class ComparisonTests(unittest.TestCase):
    def test_a_fast_mean_does_not_prove_a_floor(self):
        result = compare(trials(), "control", "candidate")
        self.assertGreater(result["mean_cell_median"], 100)
        self.assertFalse(result["floor_100"])
        self.assertFalse(result["numeric_speed_criteria"])
        self.assertAlmostEqual(result["worst_cell_median"], 90)

    def test_incomplete_or_mismatched_pairs_cannot_pass(self):
        rows = trials()
        with self.assertRaises(KeyError):
            compare(rows[:-1], "control", "candidate")
        rows[-1]["prompt_ids"] = [9]
        with self.assertRaisesRegex(ValueError, "prompt"):
            compare(rows, "control", "candidate")

    def test_discarded_blocks_remain_in_the_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "trials.json"
            p.write_text(
                json.dumps(
                    dict(
                        rows=[
                            dict(tag="A"),
                            dict(tag="A-AA-1"),
                            dict(tag="B", block_accepted=False),
                        ]
                    )
                )
            )
            self.assertEqual(read_trials(p), [dict(tag="A")])

    def test_sampled_extension_cannot_mask_a_primary_cell_regression(self):
        spec = json.loads(DEFAULT_SPEC.read_text())
        rows = trials()
        for row in rows:
            row["health"] = {
                "valid": True,
                "requests": [3, 3],
                "sheds": [0, 0],
                "memory": [{"pressure": "normal", "swap_used_bytes": 0}] * 2,
            }
            if row["arm"] == "candidate":
                row["decode_s"] = 192 / 121
        twins = [
            dict(r, tag=f"twin-AA-{r['seed']}")
            for r in rows
            if r["arm"] == "control" and r["seed"] in spec["control_twin_seeds"]
        ]
        self.assertTrue(
            compare(rows + twins, "control", "candidate")["numeric_speed_criteria"]
        )
        for row in rows:
            if (
                row["arm"] == "candidate"
                and row["workload"] == "math_reasoning"
                and row["temp"] == 1
                and row["seed"] in GREEDY_SEEDS
            ):
                row["decode_s"] = 192 / 104
        result = compare(rows + twins, "control", "candidate")
        math_cell = next(
            c
            for c in result["cells"]
            if c["case"] == "math_reasoning" and c["temp"] == 1
        )
        self.assertGreater(result["joint"]["lower"], 1.03)
        self.assertGreater(math_cell["ratio"], 1.03)
        self.assertLess(math_cell["primary_ratio"], 0.98)
        self.assertFalse(result["numeric_speed_criteria"])

    def test_control_noise_and_health_limit_a_speed_claim(self):
        spec = json.loads(DEFAULT_SPEC.read_text())
        rows = trials()
        for r in rows:
            r["health"] = {
                "valid": True,
                "requests": [4, 4],
                "sheds": [0, 0],
                "memory": [{"pressure": "normal", "swap_used_bytes": 2}] * 2,
            }
            if r["arm"] == "candidate":
                r["decode_s"] = 192 / 120
        twins = [
            dict(r, tag="control-AA-run")
            for r in rows
            if r["arm"] == "control" and r["seed"] in spec["control_twin_seeds"]
        ]
        self.assertFalse(
            compare(rows, "control", "candidate")["numeric_speed_criteria"]
        )
        with self.assertRaises(KeyError):
            compare(rows + twins[1:], "control", "candidate")
        drift = [dict(r, decode_s=1.1 * r["decode_s"]) for r in twins]
        self.assertFalse(
            compare(rows + drift, "control", "candidate")["numeric_speed_criteria"]
        )
        with tempfile.TemporaryDirectory() as d:
            source = DEFAULT_SPEC.parent / spec["baseline_noise_file"]
            noise = json.loads(source.read_text())
            for row in noise["rows"]:
                if row["tag"] == "B":
                    row["decode_s"] *= 1.30
            (Path(d) / source.name).write_text(json.dumps(noise))
            custom = Path(d) / "test-spec.json"
            custom.write_text(json.dumps(spec))
            self.assertFalse(
                compare(rows + twins, "control", "candidate", spec_path=custom)[
                    "numeric_speed_criteria"
                ]
            )
        rows[0]["health"]["requests"] = [5, 5]
        self.assertFalse(
            compare(rows + twins, "control", "candidate")["block_health_verified"]
        )

    def test_jsonl_keeps_rejection_flags_and_observed_health(self):
        sample = {
            "time": "2026-11-25T10:00:00Z",
            "metrics": {"requests": 4},
            "health": {"memory_guard": {"sheds": 1}},
            "memory": {"pressure": "normal", "swap_used_bytes": 1024},
        }
        result = dict(
            event="result",
            precision="native",
            row=dict(
                tag="block1", arm="fixed7", workload="chat_prose", temp=0, seed=51671
            ),
            prompt_ids=[5],
            output_ids=[1],
            num_tokens=1,
            decode_seconds=0.02,
            finish_reason="stop",
            before=sample,
            after=sample,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trial.jsonl"
            path.write_text(json.dumps(dict(result, block_accepted=False)) + "\n")
            self.assertEqual(read_trials(path), [])
            path.write_text(json.dumps(dict(result, health={"valid": False})) + "\n")
            self.assertFalse(read_trials(path)[0]["health"]["valid"])
            path.write_text(
                json.dumps(dict(result, after=dict(sample, metrics={"requests": 5})))
                + "\n"
            )
            self.assertFalse(read_trials(path)[0]["health"]["valid"])

    def test_retry_uses_one_complete_clean_block(self):
        baseline = DEFAULT_SPEC.parent
        original = read_trials(
            baseline / "council_confirmation_raw.json.gz", include_twins=True
        )
        seed = GREEDY_SEEDS[0]
        block = [r for r in original if r["seed"] == seed]
        rest = [r for r in original if r["seed"] != seed]
        repeats = [dict(r, tag=r["tag"].removesuffix("-r0") + "-r1") for r in block]
        # An increase between two healthy requests invalidates the whole original block.
        bad = [dict(r) for r in block]
        bad[0]["health"] = dict(bad[0]["health"], requests=[79, 79])
        recovered = compare(rest + bad + repeats, "fixed7", "lagged")
        self.assertEqual(recovered["repeated_seeds"], [seed])
        self.assertTrue(recovered["block_health_verified"])
        self.assertEqual(
            recovered["joint"], compare(original, "fixed7", "lagged")["joint"]
        )
        with self.assertRaisesRegex(ValueError, "Both attempts failed"):
            compare(rest + bad + repeats[:-1], "fixed7", "lagged")
        with self.assertRaisesRegex(ValueError, "after a valid block"):
            compare(original + repeats, "fixed7", "lagged")
        with self.assertRaisesRegex(ValueError, "no accepted repeat"):
            compare(
                rest + [dict(r, block_accepted=False) for r in block],
                "fixed7",
                "lagged",
            )

    def test_archived_oracle_input_matches_measurement(self):
        baseline = DEFAULT_SPEC.parent
        with gzip.open(baseline / "council_oracle_input.json.gz", "rb") as f:
            input_bytes = f.read()
        oracle = json.loads((baseline / "council_confirmation_oracle.json").read_text())
        self.assertEqual(
            hashlib.sha256(input_bytes).hexdigest(), oracle["source_sha256"]
        )
        self.assertEqual(
            json.loads(input_bytes)["rows"],
            read_trials(baseline / "council_confirmation_raw.json.gz"),
        )

    def test_target_drift_blocks_a_quality_claim(self):
        data = dict(scores={}, rows=[])
        for r in trials():
            k = f"{r['arm']}-{r['workload']}-{r['temp']}"
            bad = r["arm"] == "candidate" and r["workload"] == "chat_prose"
            data["scores"][k] = dict(
                width=16 if r["temp"] else 1,
                tokens=192,
                nll_sum=192 * (1.25 if bad else 1.0),
                disagreements=[dict(gap=0.55)] if bad else [],
            )
            data["rows"].append(
                dict(
                    arm=r["arm"],
                    case=r["workload"],
                    temperature=r["temp"],
                    seed=r["seed"],
                    score_key=k,
                )
            )
        result = compare_scores(data, "control", "candidate")
        self.assertFalse(result["greedy_pass"])
        self.assertFalse(result["sampled_pass"])


if __name__ == "__main__":
    unittest.main()
