"""Hardware conformance tests. Opt in after building the workspace extension."""

import os
import unittest
from dataclasses import replace
from unittest.mock import patch


@unittest.skipUnless(os.getenv("INKLING_METAL_TEST") == "1", "requires the M3 Max Metal adapter")
class FixedGridContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import inkling_metal as im
        import mlx.core as mx

        cls.mx, cls.im = mx, im
        cls.gpu = mx.Device(mx.gpu)
        cls.stream = mx.default_stream(cls.gpu)
        cls.layer = im.LayerSpec(im.TARGET_REVISION, 0, (4, 4, 4))
        factor = mx.ones((128,), mx.float32)

        def packed(n, k):
            return im.Projection(
                mx.zeros((128, n, k // 8), mx.uint32), mx.zeros((128, n, k // 16), mx.uint8), factor
            )

        up = packed(1152, 2304)
        cls.weights = im.LayerWeights(up, up, packed(2304, 1152), mx.zeros(128, mx.float32))
        cls.x = mx.ones((8, 2304), mx.bfloat16)
        cls.logits = mx.zeros((8, 128), mx.float32)
        mx.eval(cls.x, cls.logits)

    def setUp(self):
        self.ctx = self.im.open_context(self.gpu)
        self.addCleanup(self.ctx.close)

    def prepare(self):
        return self.ctx.prepare(
            self.layer, self.weights, rows=8, schedule=self.im.Schedule.compact_fixed(32)
        )

    def test_capabilities_version_and_status(self):
        im = self.im
        caps = self.ctx.capabilities()
        self.assertEqual(caps.abi_version, (1, 0))
        self.assertTrue(caps.apple_family_9)
        self.assertIn("compact_fixed", caps.schedules)
        self.assertNotIn("compact_indirect", caps.schedules)
        for major, minor in ((2, 0), (1, 1)):
            with self.assertRaises(im.VersionError) as caught:
                im.open_context(self.gpu, api_major=major, min_minor=minor)
            self.assertEqual((caught.exception.phase, caught.exception.status), ("open", 4))
        with self.assertRaises(im.UnsupportedError):
            im.open_context(self.mx.Device(self.mx.cpu))

    def test_rejects_bad_plans(self):
        im = self.im
        for width, schedule, kind in (
            (9, im.Schedule.reference_grid(), im.UnsupportedError),
            (0, im.Schedule.reference_grid(), im.ValidationError),
            (8, im.Schedule("compact_indirect"), im.UnsupportedError),
            (8, im.Schedule.compact_fixed(65), im.ValidationError),
            (8, im.Schedule.compact_fixed(0), im.ValidationError),
            (1, im.Schedule("reference_grid", 1), im.ValidationError),
        ):
            with self.subTest(width=width, schedule=schedule), self.assertRaises(kind):
                self.ctx.prepare(self.layer, self.weights, rows=width, schedule=schedule)
        for layer, weights, kind in (
            (replace(self.layer, revision="other"), self.weights, im.UnsupportedError),
            (replace(self.layer, bits=(4, 6, 4)), self.weights, im.UnsupportedError),
            (self.layer, replace(self.weights, bias=self.logits), im.ValidationError),
            (
                self.layer,
                replace(self.weights, up=self.weights.up._replace(weight=self.x)),
                im.ValidationError,
            ),
        ):
            with self.assertRaises(kind):
                self.ctx.prepare(layer, weights, rows=8, schedule=im.Schedule.reference_grid())

    def test_grid_units_and_exact_ties(self):
        from mlx_dspark import inkling_kernels as kernels

        plan = self.prepare()
        self.assertEqual(plan.info.geometry[1][1:], ((1, 144, 32), (32, 2, 1)))
        self.assertEqual(plan.info.geometry[3][1:], ((1, 288, 32), (32, 2, 1)))
        trace = plan._graph(self.x, self.logits, self.stream, True)
        baseline = kernels.fused_route(self.logits, self.weights.bias, 8, 8.0)
        self.mx.eval(trace, baseline)
        for trial, expected in zip(trace[:4], baseline, strict=True):
            self.assertEqual(
                trial.view(self.mx.uint32).tolist(), expected.view(self.mx.uint32).tolist()
            )
        self.assertEqual(trace[5].item(), 8)
        self.assertEqual([v[2] for v in trace[4][:8].tolist()], [8] * 8)

    def test_input_validation_and_delayed_strides(self):
        mx, im = self.mx, self.im
        plan = self.prepare()
        for x, logits, stream in (
            (self.x[0], self.logits, self.stream),
            (self.x.astype(mx.float32), self.logits, self.stream),
            (self.x, self.logits.astype(mx.bfloat16), self.stream),
            (self.x, self.logits, mx.default_stream(mx.cpu)),
        ):
            with self.assertRaises(im.ValidationError):
                plan.forward(x, logits, stream=stream)
        a = mx.arange(8 * 2304, dtype=mx.float32).astype(mx.bfloat16).reshape(2304, 8)
        # Transpose of an unevaluated addition. Its final layout is only known at evaluation.
        with self.assertRaises(im.ValidationError) as caught:
            result = plan.forward((a + 1).T, self.logits, stream=self.stream)
            plan.complete(result, stream=self.stream)
        self.assertIn(caught.exception.phase, ("forward", "complete"))
        self.assertEqual(caught.exception.plan_id, plan.info.plan_id)

    def test_concurrent_streams_and_close(self):
        mx, im = self.mx, self.im
        plan = self.prepare()
        streams = [mx.new_stream(self.gpu) for _ in range(2)]
        outputs = [plan.forward(self.x, self.logits, stream=s) for s in streams]
        for o in outputs:
            mx.async_eval(o)
        lazy = plan.forward(self.x, self.logits, stream=self.stream)
        self.ctx.close()
        with self.assertRaises(im.ClosedError):
            plan.forward(self.x, self.logits, stream=self.stream)
        plan.close()
        plan.close()
        for o, s in zip([*outputs, lazy], [*streams, self.stream], strict=True):
            plan.complete(o, stream=s)
            self.assertEqual(o.shape, (8, 2304))
        self.assertTrue(mx.all(outputs[0] == lazy).item())
        with self.assertRaises(im.ClosedError):
            self.prepare()

    def test_completion_error_is_typed_and_not_retried(self):
        plan = self.prepare()
        with patch.object(
            self.mx, "synchronize", side_effect=RuntimeError("completion fault")
        ) as sync:
            with self.assertRaises(self.im.DeviceError) as caught:
                plan.complete(self.x, stream=self.stream)
        self.assertEqual(
            (caught.exception.status, caught.exception.phase, caught.exception.plan_id),
            (6, "complete", plan.info.plan_id),
        )
        sync.assert_called_once_with(self.stream)
