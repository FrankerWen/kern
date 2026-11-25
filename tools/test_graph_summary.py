"""Tests for graph_summary: state KV bandwidth, lanes.rs conflict checks, CPM slack, and <2 KB budget."""

import json
import unittest

from graph_summary import analyze_cpm_lanes, build_summary_card, call_resources, estimate_call_bytes


class GraphSummaryTests(unittest.TestCase):
    def _fixture(self) -> tuple[dict, dict, dict]:
        manifest = {
            "model": "toy-layer",
            "vars": {"tokens": {"max": 2048, "axis": "rows"}, "seqs": {"max": 64, "axis": "groups"}},
            "states": {"kv_0": {"bytes_per_token": 4096}},
            "buffers": {
                "h": {"dtype": "bf16", "shape": ["tokens", 1024], "kind": "workspace"},
                "p": {"dtype": "bf16", "shape": ["tokens", 1024], "kind": "workspace"},
                "w": {"dtype": "bf16", "shape": [1024], "kind": "weight"},
                "n": {"dtype": "bf16", "shape": ["tokens", 1024], "kind": "workspace"},
                "g": {"dtype": "bf16", "shape": ["tokens", 2048], "kind": "workspace"},
                "u": {"dtype": "bf16", "shape": ["tokens", 2048], "kind": "workspace"},
                "out": {"dtype": "bf16", "shape": ["tokens", 1024], "kind": "workspace"},
                "bt": {"dtype": "i32", "shape": ["seqs", 512], "kind": "input"},
                "sl": {"dtype": "i32", "shape": ["seqs"], "kind": "input"},
                "peer_p": {"dtype": "bf16", "shape": ["tokens", 1024], "kind": "peer", "of": {"buf": "p"}},
            },
            "ops": {
                "residual_add": {"params": ["inout buffer<bf16>", "in buffer<bf16>"], "impl": {"launches": [{"entry": "add"}]}},
                "rmsnorm": {"params": ["in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>"], "impl": {"launches": [{"entry": "norm"}]}},
                "gate_gemm": {"params": ["in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>"], "impl": {"launches": [{"entry": "gate"}]}},
                "up_gemm": {"params": ["in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>"], "impl": {"launches": [{"entry": "up"}]}},
                "scratch_gemm": {
                    "params": ["in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>"],
                    "impl": {"scratch": {"tmp": {"dtype": "f32", "shape": [1024]}}, "launches": [{"entry": "sg"}]},
                },
                "attn": {"params": ["in buffer<bf16>", "in state", "in buffer<i32>", "in buffer<i32>", "out buffer<bf16>"], "impl": {"launches": [{"entry": "attn"}]}},
                "nccl_allreduce": {"params": ["inout buffer<bf16>"], "impl": {"launches": [{"entry": "extern:nccl_allreduce_bf16"}]}},
            },
            "programs": {
                "decode": {
                    "calls": [
                        {"label": "l0.add", "op": "residual_add", "args": [{"buf": "h"}, {"buf": "p"}]},
                        {"label": "l0.norm", "op": "rmsnorm", "args": [{"buf": "h"}, {"buf": "w"}, {"buf": "n"}]},
                        {"label": "l0.gate", "op": "gate_gemm", "args": [{"buf": "n"}, {"buf": "w"}, {"buf": "g"}]},
                        {"label": "l0.up", "op": "up_gemm", "args": [{"buf": "n"}, {"buf": "w"}, {"buf": "u"}]},
                        {"label": "l0.attn", "op": "attn", "args": [{"buf": "g"}, {"state": "kv_0"}, {"buf": "bt"}, {"buf": "sl"}, {"buf": "out"}]},
                    ]
                }
            },
        }
        bench = {
            "hardware": {"device": "NVIDIA GeForce RTX 4090 D"},
            "cost": {"total_us": 200.0},
            "scenarios": [
                {
                    "scenario": {"id": "decode-g4-r1-kv1024", "groups": 4, "rows": 1, "chunk": False, "context": [1024] * 4, "weight": 1},
                    "program": "decode",
                    "rank": 0,
                    "vars": {"tokens": 4, "seqs": 4},
                    "calls": [
                        {"index": 0, "op": "residual_add", "in_program": {"stats": {"p50": 5.0}}},
                        {"index": 1, "op": "rmsnorm", "in_program": {"stats": {"p50": 5.0}}},
                        {"index": 2, "op": "gate_gemm", "in_program": {"stats": {"p50": 50.0}}},
                        {"index": 3, "op": "up_gemm", "in_program": {"stats": {"p50": 40.0}}},
                        {"index": 4, "op": "attn", "in_program": {"stats": {"p50": 100.0}}},
                    ],
                }
            ],
        }
        test_rep = {
            "summary": {
                "verdict": {"pass": False, "summary": "mismatch at step 0"},
                "local": {
                    "findings": [
                        {"program": "decode", "span": "step 0 A[4..5) B[4..5)", "buffer": "out", "what": "differ"},
                    ]
                },
            }
        }
        return manifest, bench, test_rep

    def test_state_bytes_lanes_rules_and_card_size(self) -> None:
        m, bench, test_rep = self._fixture()
        sc = bench["scenarios"][0]
        attn_bytes = estimate_call_bytes(m, m["programs"]["decode"]["calls"][4], sc["scenario"], sc["vars"])
        # 4 * 1024 + 4*1 = 4100 tokens * 4096 B/token > 16 MiB
        self.assertGreater(attn_bytes, 16 * 1024 * 1024)

        # Verify peer.of target & per-op scratch & nccl prohibitions match lanes.rs.
        self.assertTrue(call_resources(m, {"op": "residual_add", "args": [{"buf": "h"}, {"buf": "p"}]})["side_lane_forbidden"])
        self.assertTrue(call_resources(m, {"op": "nccl_allreduce", "args": [{"buf": "h"}]})["side_lane_forbidden"])
        sc_res = call_resources(m, {"op": "scratch_gemm", "args": [{"buf": "n"}, {"buf": "w"}, {"buf": "g"}]})
        self.assertIn(("scratch", "scratch_gemm"), sc_res["writes"])

        lanes = analyze_cpm_lanes(m, bench, 1008.0)
        self.assertTrue(any(c["side_op"] == "up_gemm" and c["partner_op"] == "gate_gemm" for c in lanes))

        card = build_summary_card(m, bench, test_rep, max_bytes=2048)
        raw = json.dumps(card, separators=(",", ":"), sort_keys=True).encode("utf-8")
        self.assertLess(len(raw), 2048)
        self.assertEqual(card["hotspots"][0]["op"], "attn")
        self.assertEqual(card["error_trace"]["call_label"], "l0.attn")
        self.assertTrue(any(f["pattern"] == "residual_add->rmsnorm" for f in card["fusion_candidates"]))


if __name__ == "__main__":
    unittest.main()
