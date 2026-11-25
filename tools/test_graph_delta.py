"""Tests for apply_delta and extract_span: preconditions, lanes rules, carry preservation, and harness extraction."""

import unittest

from apply_delta import apply_delta, compose_deltas, export_candidate
from extract_span import extract_span_contract


class GraphDeltaAndSpanTests(unittest.TestCase):
    def _manifest(self) -> dict:
        return {
            "schema_version": 7,
            "model": "toy-delta",
            "vars": {"tokens": {"max": 128, "axis": "rows"}},
            "states": {},
            "buffers": {
                "x": {"dtype": "bf16", "shape": ["tokens", 64], "kind": "input"},
                "w": {"dtype": "bf16", "shape": [64], "kind": "weight"},
                "h": {"dtype": "bf16", "shape": ["tokens", 64], "kind": "carry"},
                "p": {"dtype": "bf16", "shape": ["tokens", 64], "kind": "workspace"},
                "n": {"dtype": "bf16", "shape": ["tokens", 64], "kind": "workspace"},
                "g": {"dtype": "bf16", "shape": ["tokens", 64], "kind": "workspace"},
                "u": {"dtype": "bf16", "shape": ["tokens", 64], "kind": "workspace"},
                "y": {"dtype": "bf16", "shape": ["tokens", 64], "kind": "output"},
                "peer_p": {"dtype": "bf16", "shape": ["tokens", 64], "kind": "peer", "of": "x"},
            },
            "modules": {"m": {"source": "m.cubin", "sha256": "aaaa"}},
            "ops": {
                "add": {"params": ["inout buffer<bf16>", "in buffer<bf16>"], "impl": {"launches": [{"module": "m", "entry": "add", "block": [64, 1, 1], "grid": ["tokens", 1, 1]}]}},
                "norm": {"params": ["in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>"], "impl": {"launches": [{"module": "m", "entry": "norm", "block": [64, 1, 1], "grid": ["tokens", 1, 1]}]}},
                "proj": {"params": ["in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>"], "impl": {"launches": [{"module": "m", "entry": "proj", "block": [64, 1, 1], "grid": ["tokens", 1, 1]}]}},
                "join": {"params": ["in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>"], "impl": {"launches": [{"module": "m", "entry": "join", "block": [64, 1, 1], "grid": ["tokens", 1, 1], "pdl": True}]}},
            },
            "programs": {
                "decode": {
                    "batch": {"groups": 1, "rows": 1},
                    "calls": [
                        {"label": "l0.add", "op": "add", "args": [{"buf": "h"}, {"buf": "p"}]},
                        {"label": "l0.norm", "op": "norm", "args": [{"buf": "h"}, {"buf": "w"}, {"buf": "n"}]},
                        {"label": "l0.gate", "op": "proj", "args": [{"buf": "n"}, {"buf": "w"}, {"buf": "g"}]},
                        {"label": "l0.up", "op": "proj", "args": [{"buf": "n"}, {"buf": "w"}, {"buf": "u"}]},
                        {"label": "l0.join", "op": "join", "args": [{"buf": "g"}, {"buf": "u"}, {"buf": "y"}]},
                    ],
                }
            },
        }

    def test_replace_span_and_schedule_lane_composition(self) -> None:
        m = self._manifest()
        d1 = {
            "provenance": {"id": "fuse-add-norm"},
            "modules": {"mf": {"source": "mf.cubin", "sha256": "bbbb"}},
            "ops": {"fused_an": {"params": ["inout buffer<bf16>", "in buffer<bf16>", "in buffer<bf16>", "out buffer<bf16>"], "impl": {"launches": [{"module": "mf", "entry": "fan", "block": [64, 1, 1], "grid": ["tokens", 1, 1]}]}}},
            "edits": [{
                "kind": "replace_span",
                "programs": ["decode"],
                "match_ops": ["add", "norm"],
                "preconditions": ["preserve_carry_names"],
                "with_call": {"label": "$1.label", "op": "fused_an", "args": ["$0.0", "$0.1", "$1.1", "$1.2"]},
            }],
        }
        d2 = {
            "provenance": {"id": "up-lane"},
            "edits": [{
                "kind": "schedule_lane",
                "programs": ["decode"],
                "match_label_regex": r"\.up$",
                "lane": 1,
                "join_op": "join",
                "strip_join_pdl": True,
            }],
        }
        merged = compose_deltas([d1, d2], m)
        out = apply_delta(m, merged)
        calls = out["programs"]["decode"]["calls"]
        self.assertEqual([c["op"] for c in calls], ["fused_an", "proj", "proj", "join_join_nopdl"])
        self.assertEqual(calls[1]["label"], "l0.up")
        self.assertEqual(calls[1]["lane"], 1)
        self.assertEqual(calls[1]["after"], [0])
        self.assertEqual(calls[2]["label"], "l0.gate")
        self.assertEqual(calls[3]["after"], [1])
        self.assertEqual(list(export_candidate(d1)["ops"].keys()), ["fused_an"])

    def test_rejects_escaping_intermediate_and_peer_target_on_side_lane(self) -> None:
        m = self._manifest()
        # Fail if output `g` from span escapes to `join`.
        bad_fuse = {
            "modules": {},
            "ops": m["ops"],
            "edits": [{
                "kind": "replace_span",
                "programs": ["decode"],
                "match_ops": ["proj", "proj"],
                "with_call": {"op": "proj", "args": ["$0.0", "$0.1", "$1.2"]},
            }],
        }
        with self.assertRaises(ValueError):
            apply_delta(m, bad_fuse)

        # Fail if peer-mapped buffer `x` is placed on lane 1.
        m["programs"]["decode"]["calls"].append({"label": "bad", "op": "proj", "args": [{"buf": "x"}, {"buf": "w"}, {"buf": "y"}]})
        bad_lane = {
            "edits": [{
                "kind": "schedule_lane",
                "programs": ["decode"],
                "match_label_regex": "^bad$",
                "lane": 1,
                "join_op": "join",
            }]
        }
        with self.assertRaises(ValueError):
            apply_delta(m, bad_lane)

    def test_extract_span_contract_and_harness(self) -> None:
        m = self._manifest()
        contract, harness = extract_span_contract(m, "decode", 2, 5)
        self.assertEqual(contract["frontier_inputs"], ["buf:n", "buf:w"])
        self.assertEqual(contract["live_outputs"], ["buf:y"])
        self.assertEqual(contract["dead_internals"], ["buf:g", "buf:u"])
        self.assertEqual(harness["buffers"]["n"]["kind"], "input")
        self.assertEqual(harness["buffers"]["y"]["kind"], "output")


if __name__ == "__main__":
    unittest.main()
