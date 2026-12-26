"""Exercise QA retries with a single saved response and no model processes."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from inkling_qa import runner


class TestResume(unittest.TestCase):
    def setUp(self) -> None:
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.manifest = root / "smoke.jsonl"
        self.manifest.write_text('{"item_id":"one","prompt":"Hello"}\n')
        self.corpus = root / "kl_corpus_smoke.json"
        self.corpus.write_text('{"segments":[]}\n')
        self.run_dir = root / "run"
        self.config = self.run_dir / "run_config.json"
        self.options: dict[str, Any] = dict(profile="smoke", manifest_dir=root, arm_ids=["stock_mlx_bf16"])

        host = self.enterContext(patch.object(runner, "check_host_state"))
        host.return_value = {"live_ports": [], "timestamp": "start"}
        self.enterContext(patch.object(runner, "check_arm_availability", return_value=(True, "")))
        self.worker = self.enterContext(patch.object(runner, "_run_subprocess"))
        self.report = self.enterContext(patch("inkling_qa.report.analyze_and_render"))
        runner.run_qa_suite(run_dir=self.run_dir, **self.options)
        self.worker.reset_mock()
        self.report.reset_mock()
        host.return_value = {"live_ports": [], "timestamp": "retry"}

        self.responses = self.run_dir / "arms/stock_mlx_bf16/responses.jsonl"
        self.responses.parent.mkdir(parents=True)
        self.responses.write_text('{"item_id":"one","temperature":0.0,"seed":42,"raw_text":"Hi"}\n')
        ref = self.run_dir / "_kl_ref/one.npy"
        ref.parent.mkdir()
        ref.write_bytes(b"reference")

    def assert_refused(self, field: str, **changes) -> None:
        def files():
            return {p: p.read_bytes() for p in self.run_dir.rglob("*") if p.is_file()}

        before = files()
        options = dict(self.options, resume_dir=self.run_dir)
        options.update(changes)
        with self.assertRaisesRegex(ValueError, field):
            runner.run_qa_suite(**options)
        self.worker.assert_not_called()
        self.report.assert_not_called()
        self.assertEqual(files(), before)

    def test_reject_changed_settings_before_reuse(self) -> None:
        for field, value in (
            ("max_tokens", 16), ("reasoning_effort", "high"), ("skip_kl", True),
            ("skip_oracle", True), ("arm_ids", ["turbo_v3"]), ("temperatures", "1.0"),
            ("seeds", "999"), ("kl_widths", "1"),
        ):
            with self.subTest(field=field):
                self.assert_refused("arms" if field == "arm_ids" else field, **{field: value})

    def test_reject_changed_inputs_at_same_paths(self) -> None:
        self.corpus.write_text('{"segments":[{"text":"different"}]}\n')
        self.assert_refused("kl_corpus")
        self.corpus.write_text('{"segments":[]}\n')
        self.manifest.write_text('{"item_id":"one","prompt":"Goodbye"}\n')
        self.assert_refused("manifest")

    def test_reject_changed_arm_settings_under_same_id(self) -> None:
        (arm,) = runner.resolve_arm_list(arm_ids=self.options["arm_ids"])
        with patch.dict(arm.loader_kwargs, kv_bits=8):
            self.assert_refused("stock_mlx_bf16")

    def test_resume_does_not_prepare_missing_input(self) -> None:
        self.manifest.unlink()
        with patch.object(runner, "prepare_manifest") as prepare:
            self.assert_refused("manifest")
            prepare.assert_not_called()

    def test_reject_unverifiable_config(self) -> None:
        saved = json.loads(self.config.read_text())
        saved.pop("manifest_sha256", None)
        for contents in (json.dumps(saved), "[]", "{"):
            self.config.write_text(contents)
            self.assert_refused("run_config.json")
        self.config.unlink()
        self.assert_refused("run_config.json")

    def test_run_dir_cannot_bypass_resume(self) -> None:
        self.assert_refused("--resume", resume_dir=None, run_dir=self.run_dir, max_tokens=16)
        self.config.unlink()
        self.assert_refused("--resume", resume_dir=None, run_dir=self.run_dir)

    def test_extension_cannot_adopt_unrecorded_rows(self) -> None:
        other = self.run_dir / "arms/turbo_v3/responses.jsonl"
        other.parent.mkdir()
        other.write_bytes(self.responses.read_bytes())
        self.assert_refused("turbo_v3", arm_ids=["stock_mlx_bf16", "turbo_v3"])

    def test_retry_preserves_config_and_rows(self) -> None:
        config = self.config.read_bytes()
        rows = self.responses.read_bytes()
        runner.run_qa_suite(resume_dir=self.run_dir, **self.options)
        self.assertEqual(self.config.read_bytes(), config)
        self.assertEqual(self.responses.read_bytes(), rows)
        module, args, _ = self.worker.call_args_list[0].args
        self.assertEqual(module, "inkling_qa.worker_mlx")
        self.assertEqual(Path(args[args.index("--out-dir") + 1]), self.responses.parent)
        self.assertNotIn("--no-resume", args)

    def test_extend_run_only_with_original_settings_and_inputs(self) -> None:
        extended = dict(
            self.options,
            arm_ids=["stock_mlx_bf16", "gguf_b12629_ud_q4km_ngram"],
            temperatures="0,1",
            seeds="42,137,999,123",
            kl_widths="1,4,8",
        )
        self.assert_refused("max_tokens", **extended, max_tokens=16)
        runner.run_qa_suite(resume_dir=self.run_dir, **extended)
        saved = json.loads(self.config.read_text())
        self.assertEqual(saved["host_start"]["timestamp"], "start")
        self.assertEqual(saved["arms"], extended["arm_ids"])
        for key in ("temperatures", "seeds", "kl_widths"):
            self.assertEqual(saved[key], extended[key])
        self.assertEqual(
            [c.args[0] for c in self.worker.call_args_list],
            ["inkling_qa.worker_mlx", "inkling_qa.worker_llama", "inkling_qa.worker_oracle"],
        )
