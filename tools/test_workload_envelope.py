"""Tests for workload_envelope: ragged context moments, padding waste, and drift alerts."""

import unittest

from workload_envelope import analyze_entries, compute_drift_envelope, context_moments


class WorkloadEnvelopeTests(unittest.TestCase):
    def test_ragged_moments_and_padding_waste(self) -> None:
        manifest = {
            "model": "toy",
            "states": {"kv": {"bytes_per_token": 4096}},
            "buffers": {"block_table": {"dtype": "i32", "shape": ["seqs", 64], "domain": {"index_into": "kv", "stride": 16}}},
            "programs": {"decode": {"batch": {"groups": 64, "rows": 1}, "calls": []}},
        }
        u = context_moments([512, 512, 512, 512])
        r = context_moments([64, 64, 128, 1792])
        self.assertEqual(u["l_mean"], r["l_mean"])
        self.assertGreater(r["l_rms"], u["l_rms"])
        self.assertGreater(r["imbalance"], 3.0)

        res = analyze_entries(
            manifest,
            [{"kind": "step", "groups": 3, "rows": 1, "contexts": [15, 16, 31], "weight": 1}],
        )
        # g=3 rounds up to scheduler bucket 4 -> 1/4 bucket waste.
        self.assertAlmostEqual(res["bucket_row_waste_ratio"], 0.25, places=4)
        # [16, 17, 32] tokens -> paged [16, 32, 32] = 80 tokens, used 65 -> 15/80 = 0.1875 waste.
        self.assertAlmostEqual(res["page_tail_waste_ratio"], 0.1875, places=4)

    def test_drift_alert_on_shifted_distribution(self) -> None:
        manifest = {"model": "toy", "states": {}, "buffers": {}, "programs": {}}
        w0 = [{"kind": "step", "groups": 1, "rows": 1, "contexts": [128], "weight": 100}]
        w1 = [
            {"kind": "step", "groups": 1, "rows": 1, "contexts": [128], "weight": 20},
            {"kind": "step", "groups": 8, "rows": 1, "contexts": [2048] * 8, "weight": 80},
        ]
        bench = {
            "scenarios": [
                {"scenario": {"id": "decode-g1-r1-kv128", "groups": 1, "rows": 1, "chunk": False, "context": [128]}, "rank": 0, "graph": {"stats": {"p50": 100.0}}},
            ]
        }
        same = compute_drift_envelope(manifest, w0, w0, bench=bench)
        self.assertEqual(same["verdict"], "STABLE")
        self.assertEqual(same["tv_distance"], 0.0)

        shifted = compute_drift_envelope(manifest, w0, w1, bench=bench)
        self.assertEqual(shifted["verdict"], "DRIFT_ALERT")
        self.assertAlmostEqual(shifted["tv_distance"], 0.80, places=4)
        self.assertAlmostEqual(shifted["unmeasured_weight_share"], 0.80, places=4)


if __name__ == "__main__":
    unittest.main()
