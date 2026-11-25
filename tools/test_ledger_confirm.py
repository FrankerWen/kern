"""Tests for ledger_confirm: perturbation, max-ctx, numerical gates, <1KB digest, and antagonism pruning."""

import json
import unittest

from ledger_confirm import build_digest, evaluate_confirm, record_entry


def _bench(dec_us: float, pre_us: float, cv: float = 0.01) -> dict:
    return {
        "manifest_sha256": "deadbeef" * 8,
        "scenarios": [
            {"scenario": {"id": "decode-g1-r1-kv512", "groups": 1, "rows": 1, "weight": 10}, "program": "decode", "vars": {"tokens": 1}, "graph": {"stats": {"p50": dec_us, "cv": cv, "block_medians": [dec_us, dec_us]}}},
            {"scenario": {"id": "prefill-g1-c2048-kv0", "groups": 1, "rows": 2048, "weight": 1}, "program": "prefill", "vars": {"tokens": 2048}, "graph": {"stats": {"p50": pre_us, "cv": cv, "block_medians": [pre_us, pre_us]}}},
        ],
    }


class LedgerConfirmTests(unittest.TestCase):
    def test_gates_and_regime_scoped_pruning(self) -> None:
        base_b = _bench(100.0, 1000.0)
        manifest = {"vars": {"tokens": {"max": 2048, "axis": "rows"}}}

        # 1) Reject perturbed measurement.
        bad_pert = record_entry(
            pass_id="p_pert",
            delta_bytes=b"{}",
            delta={"ops": {}, "edits": []},
            base_bench=base_b,
            cand_bench=_bench(80.0, 800.0, cv=0.15),
        )
        self.assertEqual(bad_pert["verdict"], "REJECTED")
        self.assertIn("PERTURBED_MEASUREMENT", bad_pert["failure_reason"])

        # 2) Reject missing max context gate.
        short_bench = {
            "scenarios": [
                {"scenario": {"id": "decode-g1-r1-kv128", "groups": 1, "rows": 1, "weight": 10}, "program": "decode", "vars": {"tokens": 1}, "graph": {"stats": {"p50": 80.0, "cv": 0.01, "block_medians": [80.0, 80.0]}}},
            ]
        }
        bad_ctx = record_entry(
            pass_id="p_short",
            delta_bytes=b"{}",
            delta={"ops": {}, "edits": []},
            base_bench=base_b,
            cand_bench=short_bench,
            cand_manifest=manifest,
            require_max_ctx=True,
        )
        self.assertEqual(bad_ctx["verdict"], "REJECTED")
        self.assertIn("MISSING_LONG_CONTEXT_GATE", bad_ctx["failure_reason"])

        # 3) Record two winners + digest + combo antagonism pruning on prefill.
        p1 = record_entry(
            pass_id="p1_fuse",
            delta_bytes=b'{"id":"p1"}',
            delta={"ops": {"fused": {}}, "edits": [{"kind": "replace_span"}]},
            base_bench=base_b,
            cand_bench=_bench(80.0, 900.0),
            test_report={"summary": {"verdict": {"pass": True}}},
            cand_manifest=manifest,
            require_max_ctx=True,
        )
        p2 = record_entry(
            pass_id="p2_lane",
            delta_bytes=b'{"id":"p2"}',
            delta={"ops": {}, "edits": [{"kind": "schedule_lane", "programs": ["decode", "prefill"]}]},
            base_bench=base_b,
            cand_bench=_bench(90.0, 950.0),
            test_report={"summary": {"verdict": {"pass": True}}},
        )
        self.assertEqual(p1["verdict"], "ACCEPTED")
        self.assertEqual(p2["verdict"], "ACCEPTED")

        dig = build_digest([bad_pert, bad_ctx, p1, p2], max_bytes=1024)
        self.assertLess(len(json.dumps(dig, separators=(",", ":")).encode("utf-8")), 1024)

        # In combo, decode wins (300 us saved = 100%) while prefill regresses (-50 us).
        rep, pruned = evaluate_confirm(
            {"p1_fuse": p1, "p2_lane": p2},
            ["p1_fuse", "p2_lane"],
            {
                "p1_fuse": {"edits": [{"kind": "replace_span", "programs": ["decode", "prefill"]}]},
                "p2_lane": {"edits": [{"kind": "schedule_lane", "programs": ["decode", "prefill"]}]},
            },
            base_b,
            _bench(70.0, 1050.0),
        )
        self.assertEqual(rep["verdict"], "ANTAGONISTIC_PRUNED")
        self.assertEqual(pruned["p2_lane"]["edits"][0]["programs"], ["decode"])


if __name__ == "__main__":
    unittest.main()
