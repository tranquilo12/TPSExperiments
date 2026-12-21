"""Unit tests for the Inkling-2-Mini optimization lineage registry."""

from __future__ import annotations

import unittest

from inkling_qa.arms import ARM_SUITES, ARMS, check_arm_availability, resolve_arm_list


class TestArmsRegistry(unittest.TestCase):
    def test_unique_ids_and_stage_orders(self) -> None:
        self.assertEqual(len(ARMS), 16)
        orders = [a.stage_order for a in ARMS.values()]
        self.assertEqual(len(orders), len(set(orders)))

    def test_suites_resolve_and_put_stock_first(self) -> None:
        for sname, members in ARM_SUITES.items():
            resolved = resolve_arm_list(suite=sname)
            self.assertEqual(len(resolved), len(members), f"suite {sname}")
            self.assertEqual(resolved[0].arm_id, "stock_mlx_bf16")

    def test_env_isolation_invariants(self) -> None:
        stock = ARMS["stock_mlx_bf16"]
        self.assertEqual(stock.env["MLX_DSPARK_INKLING_FUSED"], "0")
        self.assertEqual(stock.env["MLX_DSPARK_INKLING_FAST_HEAD"], "0")
        self.assertEqual(stock.env["MLX_DSPARK_INKLING_TURBO"], "0")

        fused = ARMS["fused_bf16_dflash2"]
        self.assertEqual(fused.env["MLX_DSPARK_INKLING_FUSED"], "1")
        self.assertEqual(fused.env["MLX_DSPARK_INKLING_TURBO"], "0")

        v3 = ARMS["turbo_v3"]
        self.assertEqual(v3.env["MLX_DSPARK_INKLING_TURBO"], "1")
        self.assertEqual(v3.env["MLX_DSPARK_INKLING_TURBO_PRECISION"], "qvgo8")
        self.assertEqual(v3.env["MLX_DSPARK_DRAFTER_Q8"], "1")
        self.assertEqual(v3.env["MLX_DSPARK_FRSPEC"], "1")
        self.assertEqual(v3.env["MLX_DSPARK_METAL_TREE"], "1")

        kv8 = ARMS["turbo_v3_kv8"]
        self.assertEqual(kv8.loader_kwargs["kv_bits"], 8)
        self.assertEqual(kv8.env["MLX_DSPARK_INKLING_KV_BITS"], "8")

        nvfp4 = ARMS["turbo_v3_nvfp4"]
        self.assertEqual(nvfp4.env["MLX_DSPARK_INKLING_MXFP8_TO_NVFP4"], "1")
        self.assertFalse(nvfp4.expected_lossless)

        tb8 = ARMS["ctrl_naive_tb8"]
        self.assertEqual(tb8.env["MLX_DSPARK_INKLING_TURBO"], "0")
        self.assertEqual(tb8.loader_kwargs["target_bits"], 8)
        self.assertFalse(tb8.expected_lossless)

    def test_check_arm_availability_runs_cleanly(self) -> None:
        for aid, arm in ARMS.items():
            ok, msg = check_arm_availability(arm)
            self.assertIsInstance(ok, bool, aid)
            self.assertIsInstance(msg, str, aid)
            self.assertTrue(len(msg) > 0, aid)


if __name__ == "__main__":
    unittest.main()
