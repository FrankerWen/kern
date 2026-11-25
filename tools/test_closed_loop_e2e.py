"""End-to-end integration test linking trace_audit -> workload_envelope -> graph_summary -> apply_delta -> extract_span -> ledger_confirm."""

import hashlib
import json
import unittest

from apply_delta import apply_delta, compose_deltas
from extract_span import extract_span_contract
from graph_summary import build_summary_card
from ledger_confirm import build_digest, evaluate_confirm, record_entry
from trace_audit import analyze_shell_rows, audit_bench_report
from workload_envelope import analyze_entries


class ClosedLoopE2ETests(unittest.TestCase):
    def test_full_agent_closed_loop_contract(self) -> None:
        manifest = {
            "schema_version": 7,
            "model": "toy-loop",
            "vars": {"tokens": {"max": 512, "axis": "rows"}, "seqs": {"max": 16, "axis": "groups"}},
            "states": {"kv": {"bytes_per_token": 2048}},
            "buffers": {
                "h": {"dtype": "bf16", "shape": ["tokens", 256], "kind": "carry"},
                "p": {"dtype": "bf16", "shape": ["tokens", 256], "kind": "workspace"},
                "w": {"dtype": "bf16", "shape": [256], "kind": "weight"},
                "n": {"dtype": "bf16", "shape": ["tokens", 256], "kind": "workspace"},
                "g": {"dtype": "bf16", "shape": ["tokens", 256], "kind": "workspace"},
                "u": {"dtype": "bf16", "shape": ["tokens", 256], "kind": "workspace"},
                "y": {"dtype": "bf16", "shape": ["tokens", 256], "kind": "output"},
                "bt": {"dtype": "i32", "shape": ["seqs", 32], "kind": "input", "domain": {"index_into": "kv", "stride": 16}},
                "sl": {"dtype": "i32", "shape": ["seqs"], "kind": "input"},
                "peer_link": {"dtype": "bf16", "shape": ["tokens", 256], "kind": "peer", "of": "h"},
            },
            "modules": {"m": {"source": "m.cubin", "sha256": "1111"}},
            "ops": {
                "residual_add": {"params": ["inout buffer<bf16>", "in buffer<bf16>"], "impl": {"launches": [{"module": "m", "entry": "add", "block": [64, 1, 1], "grid": ["tokens", 1, 1]}]}},
                "rmsnorm": {"params": ["in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>"], "impl": {"launches": [{"module": "m", "entry": "norm", "block": [64, 1, 1], "grid": ["tokens", 1, 1]}]}},
                "proj": {"params": ["in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>"], "impl": {"launches": [{"module": "m", "entry": "proj", "block": [64, 1, 1], "grid": ["tokens", 1, 1]}]}},
                "join": {"params": ["in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>"], "impl": {"launches": [{"module": "m", "entry": "join", "block": [64, 1, 1], "grid": ["tokens", 1, 1], "pdl": True}]}},
            },
            "programs": {
                "decode": {
                    "batch": {"groups": 16, "rows": 1},
                    "calls": [
                        {"label": "add", "op": "residual_add", "args": [{"buf": "h"}, {"buf": "p"}]},
                        {"label": "norm", "op": "rmsnorm", "args": [{"buf": "h"}, {"buf": "w"}, {"buf": "n"}]},
                        {"label": "gate", "op": "proj", "args": [{"buf": "n"}, {"buf": "w"}, {"buf": "g"}]},
                        {"label": "up", "op": "proj", "args": [{"buf": "n"}, {"buf": "w"}, {"buf": "u"}]},
                        {"label": "out", "op": "join", "args": [{"buf": "g"}, {"buf": "u"}, {"buf": "y"}]},
                    ],
                },
                "prefill": {
                    "batch": {"groups": 1, "rows": "tokens"},
                    "calls": [
                        {"label": "add", "op": "residual_add", "args": [{"buf": "h"}, {"buf": "p"}]},
                        {"label": "norm", "op": "rmsnorm", "args": [{"buf": "h"}, {"buf": "w"}, {"buf": "n"}]},
                        {"label": "gate", "op": "proj", "args": [{"buf": "n"}, {"buf": "w"}, {"buf": "g"}]},
                        {"label": "up", "op": "proj", "args": [{"buf": "n"}, {"buf": "w"}, {"buf": "u"}]},
                        {"label": "out", "op": "join", "args": [{"buf": "g"}, {"buf": "u"}, {"buf": "y"}]},
                    ],
                },
            },
        }
        base_bench = {
            "manifest_sha256": hashlib.sha256(b"base").hexdigest(),
            "hardware": {"device": "NVIDIA GeForce RTX 4090 D"},
            "cost": {"total_us": 1000.0},
            "scenarios": [
                {
                    "scenario": {"id": "decode-g1-r1-kv256", "groups": 1, "rows": 1, "chunk": False, "context": [256], "weight": 10},
                    "program": "decode",
                    "rank": 0,
                    "vars": {"tokens": 1, "seqs": 1},
                    "graph": {"samples_us": [50.0] * 10, "stats": {"p50": 50.0, "cv": 0.01, "block_medians": [50.0, 50.0]}},
                    "calls": [{"index": i, "op": c["op"], "in_program": {"stats": {"p50": 10.0}}} for i, c in enumerate(manifest["programs"]["decode"]["calls"])],
                },
                {
                    "scenario": {"id": "prefill-g1-c512-kv0", "groups": 1, "rows": 512, "chunk": True, "context": [0], "weight": 1},
                    "program": "prefill",
                    "rank": 0,
                    "vars": {"tokens": 512, "seqs": 1},
                    "graph": {"samples_us": [500.0] * 10, "stats": {"p50": 500.0, "cv": 0.01, "block_medians": [500.0, 500.0]}},
                    "calls": [{"index": i, "op": c["op"], "in_program": {"stats": {"p50": 100.0}}} for i, c in enumerate(manifest["programs"]["prefill"]["calls"])],
                },
            ],
        }

        # 1) Trace audit + workload envelope + <2KB summary card.
        shell = analyze_shell_rows(
            [{"seq": 1, "program": "decode", "start_ns": 100, "end_ns": 600}],
            [{"seq": 1, "start_ns": 100, "dur_ns": 450, "kernel": "proj"}, {"seq": None, "start_ns": 0, "dur_ns": 50, "kernel": "copy"}],
        )
        self.assertTrue(shell["conservation_ok"])
        env = analyze_entries(manifest, [{"kind": "step", "groups": 2, "rows": 1, "contexts": [16, 48], "weight": 1}])
        self.assertEqual(env["page_unit"], 16)
        audit = audit_bench_report(base_bench)
        self.assertEqual(audit["verdict"], "CLEAN")
        card = build_summary_card(manifest, base_bench)
        self.assertLess(len(json.dumps(card, separators=(",", ":")).encode("utf-8")), 2048)

        # 2) Deltas: string peer.of prevents `h` side-lane placement; `up` on lane 1 passes cleanly.
        d1 = {
            "provenance": {"id": "p1_fuse"},
            "modules": {"mf": {"source": "mf.cubin", "sha256": "2222"}},
            "ops": {"fused_an": {"params": ["inout buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>"], "impl": {"launches": [{"module": "mf", "entry": "fan", "block": [64, 1, 1], "grid": ["tokens", 1, 1]}]}}},
            "edits": [{"kind": "replace_span", "programs": ["decode", "prefill"], "match_ops": ["residual_add", "rmsnorm"], "with_call": {"label": "$1.label", "op": "fused_an", "args": ["$0.0", "$0.1", "$1.1", "$1.2"]}}],
        }
        d2 = {
            "provenance": {"id": "p2_lane"},
            "edits": [{"kind": "schedule_lane", "programs": ["decode", "prefill"], "match_label_regex": "^up$", "lane": 1, "join_op": "join", "strip_join_pdl": True}],
        }
        merged = compose_deltas([d1, d2], manifest)
        cand_m = apply_delta(manifest, merged)
        contract, harness = extract_span_contract(cand_m, "decode", 1, 4)
        self.assertEqual(contract["dead_internals"], ["buf:g", "buf:u"])
        self.assertIn("n", harness["buffers"])

        # 3) Masked per-program lane regression inside positive global combo triggers scoping to ["decode"].
        b_p1 = json.loads(json.dumps(base_bench))
        b_p1["scenarios"][0]["graph"]["stats"]["p50"] = 45.0
        b_p1["scenarios"][1]["graph"]["stats"]["p50"] = 400.0
        b_p2 = json.loads(json.dumps(base_bench))
        b_p2["scenarios"][0]["graph"]["stats"]["p50"] = 46.0
        b_p2["scenarios"][1]["graph"]["stats"]["p50"] = 510.0  # p2 regresses on prefill (+10 us)
        b_combo = json.loads(json.dumps(base_bench))
        b_combo["scenarios"][0]["graph"]["stats"]["p50"] = 41.0
        b_combo["scenarios"][1]["graph"]["stats"]["p50"] = 410.0  # globally huge win, but p2 regressed in prefill

        e1 = record_entry(pass_id="p1_fuse", delta_bytes=b"1", delta=d1, base_bench=base_bench, cand_bench=b_p1, cand_manifest=cand_m, require_max_ctx=True)
        e2 = record_entry(pass_id="p2_lane", delta_bytes=b"2", delta=d2, base_bench=base_bench, cand_bench=b_p2, cand_manifest=cand_m, require_max_ctx=True)
        dig = build_digest([e1, e2])
        self.assertEqual(len(dig["accepted"]), 2)

        rep, pruned = evaluate_confirm({"p1_fuse": e1, "p2_lane": e2}, ["p1_fuse", "p2_lane"], {"p1_fuse": d1, "p2_lane": d2}, base_bench, b_combo)
        self.assertEqual(rep["verdict"], "ANTAGONISTIC_PRUNED")
        self.assertEqual(pruned["p2_lane"]["edits"][0]["programs"], ["decode"])


if __name__ == "__main__":
    unittest.main()
