"""Tests for capture gating helpers, deterministic SGLang probes, and fail-closed coverage gaps."""

import json
import pathlib
import tempfile
import unittest

from capture_sglang import build_probe_specs, parse_int_list
from mine_capture import collect_coverage_gaps, detect_cold_windows, load_with_events


class CaptureToolsTests(unittest.TestCase):
    def test_deterministic_unique_prefix_probes(self) -> None:
        toks = parse_int_list("1,17,37,64,131,256")
        p1 = build_probe_specs(toks, [1, 2])
        p2 = build_probe_specs(toks, [1, 2])
        self.assertEqual(p1, p2)
        self.assertEqual(len(p1), 12)
        prefixes = {tuple(seq[:2]) for pr in p1 for seq in pr["input_ids"] if len(seq) >= 2}
        # Every multi-token sequence in every probe has a unique 2-token prefix.
        expected = sum(len(pr["input_ids"]) for pr in p1 if pr["tokens"] >= 2)
        self.assertEqual(len(prefixes), expected)

    def test_load_separates_module_events_and_coverage_gaps(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "launches.jsonl"
            rows = [
                {"t_ns": 100, "event": "module_loaded", "module_id": 7, "cubin_bytes": 4096},
                {"t_ns": 120, "symbol": "k0", "grid": [1, 1, 1], "params": None},
            ]
            p.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
            recs, mod_evs = load_with_events(str(p))
            self.assertEqual(len(recs), 1)
            self.assertEqual(len(mod_evs), 1)
            self.assertEqual(detect_cold_windows([recs], mod_evs), [0])

        analysis = {
            "nvjet_tst": {
                "n_sites": 1,
                "coverage": 3,
                "tokens_sampled": [1, 17, 64],
                "sites": [{"grid": [{"form": "const", "c": 1}, {"form": "const", "c": 1}, {"form": "const", "c": 1}], "params": None}],
            },
            "fmha_opaque": {
                "n_sites": 1,
                "coverage": 3,
                "tokens_sampled": [1, 17, 64],
                "sites": [
                    {
                        "grid": [None, {"form": "const", "c": 1}, {"form": "const", "c": 1}],
                        "params": [
                            {"kind": "scalar", "size": 512, "has_tensormap": False, "fit": {"form": "underdetermined", "distinct_tokens": 2}},
                            {"kind": "host_ptr_suspect", "size": 8, "has_tensormap": False, "fit": {"form": "const", "c": 0x7FFF00001000}},
                        ],
                    }
                ],
            },
        }
        unaligned = {"dyn_kernel": {"forwards_present": 2, "occurrence_counts": [1, 2]}}
        gaps = collect_coverage_gaps(analysis, unaligned)
        kinds = {g["kind"] for g in gaps}
        self.assertEqual(
            kinds,
            {"EXTRA_BUFFER_NULL_PARAMS", "OPAQUE_PACKED_STRUCT", "UNRESOLVED_HOST_PTR", "UNDERDETERMINED_EXPR", "UNALIGNED_CALL_COUNT"},
        )


if __name__ == "__main__":
    unittest.main()
