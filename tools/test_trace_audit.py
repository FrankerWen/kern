"""Tests for trace_audit: shell nanosecond conservation, peer skew stripping, and PERTURBED gating."""

import unittest

from trace_audit import analyze_shell_rows, analyze_skew_bench, analyze_skew_traces, audit_bench_report


class TraceAuditTests(unittest.TestCase):
    def test_shell_nanosecond_conservation(self) -> None:
        steps = [
            {"seq": 1, "program": "prefill", "start_ns": 1000, "end_ns": 2200},
            {"seq": 2, "program": "decode", "start_ns": 3000, "end_ns": 3600},
        ]
        kernels = [
            {"seq": None, "start_ns": 0, "dur_ns": 200, "kernel": "kern_concat3_rows_bf16"},
            {"seq": 1, "start_ns": 1000, "dur_ns": 500, "kernel": "gemm"},
            {"seq": 1, "start_ns": 1600, "dur_ns": 600, "kernel": "attn"},
            {"seq": None, "start_ns": 2400, "dur_ns": 300, "kernel": "memcpy_htod"},
            {"seq": 2, "start_ns": 3000, "dur_ns": 600, "kernel": "gemm"},
        ]
        log_txt = "10:00:00.000 DEBUG ranks step wait_us=1\n"
        out = analyze_shell_rows(steps, kernels, log_txt)
        self.assertTrue(out["conservation_ok"])
        self.assertEqual(out["window_ns"], 3600)
        self.assertEqual(out["claimed_busy_ns"], 1700)
        self.assertEqual(out["between_step_unclaimed_gpu_ns"], 500)
        self.assertEqual(out["shell_idle_ns"], 1400)
        self.assertEqual(out["shell_idle_breakdown_ns"]["rank_wire_wait_ns"], 1000)
        self.assertEqual(out["shell_idle_breakdown_ns"]["host_sched_or_queue_idle_ns"], 400)

    def test_skew_strips_peer_wait_in_bench_and_trace(self) -> None:
        manifest = {
            "buffers": {"x": {"kind": "workspace"}, "p": {"kind": "peer"}},
            "ops": {
                "compute": {"params": ["inout buffer<bf16>"], "impl": {"launches": [{"entry": "k"}]}},
                "allred": {"params": ["inout buffer<bf16>"], "impl": {"launches": [{"entry": "extern:nccl_allreduce_bf16"}]}},
            },
            "programs": {
                "decode": {
                    "calls": [
                        {"op": "compute", "args": [{"buf": "x"}]},
                        {"op": "allred", "args": [{"buf": "x"}]},
                    ]
                }
            },
        }
        bench = {
            "scenarios": [
                {
                    "scenario": {"id": "decode-g1-r1-kv64"},
                    "program": "decode",
                    "rank": 0,
                    "graph": {"stats": {"p50": 150.0}},
                    "calls": [
                        {"index": 0, "op": "compute", "in_program": {"stats": {"p50": 40.0}}},
                        {"index": 1, "op": "allred", "in_program": {"stats": {"p50": 110.0}}},
                    ],
                },
                {
                    "scenario": {"id": "decode-g1-r1-kv64"},
                    "program": "decode",
                    "rank": 1,
                    "graph": {"stats": {"p50": 150.0}},
                    "calls": [
                        {"index": 0, "op": "compute", "in_program": {"stats": {"p50": 100.0}}},
                        {"index": 1, "op": "allred", "in_program": {"stats": {"p50": 50.0}}},
                    ],
                },
            ]
        }
        res = analyze_skew_bench(manifest, bench)
        sc = res["scenarios"][0]
        self.assertEqual(sc["true_comm_floor_us"], 50.0)
        self.assertEqual(sc["per_rank"][0]["skew_wait_us"], 60.0)
        self.assertEqual(sc["per_rank"][1]["skew_wait_us"], 0.0)
        self.assertAlmostEqual(sc["per_rank"][1]["effective_compute_duty_cycle"], 100.0 / 150.0, places=4)

        traces = {
            0: ([{"seq": 1, "program": "decode", "start_ns": 0, "end_ns": 150}], [
                {"seq": 1, "call": 0, "start_ns": 0, "dur_ns": 40},
                {"seq": 1, "call": 1, "start_ns": 40, "dur_ns": 110},
            ]),
            1: ([{"seq": 1, "program": "decode", "start_ns": 0, "end_ns": 150}], [
                {"seq": 1, "call": 0, "start_ns": 0, "dur_ns": 100},
                {"seq": 1, "call": 1, "start_ns": 100, "dur_ns": 50},
            ]),
        }
        tr = analyze_skew_traces(manifest, traces)
        self.assertEqual(tr["per_rank"]["0"]["skew_wait_ns"], 60)
        self.assertEqual(tr["per_rank"]["1"]["skew_wait_ns"], 0)
        self.assertAlmostEqual(tr["per_rank"]["1"]["effective_compute_duty_cycle"], 100.0 / 150.0, places=4)

    def test_bench_audit_mad_cold_clock_and_perturbed(self) -> None:
        bench = {
            "scenarios": [
                {
                    "scenario": {"id": "s0"},
                    "rank": 0,
                    "graph": {
                        "samples_us": [500.0, 100.0, 101.0, 99.0, 100.5, 99.5, 100.2, 100.8],
                        "stats": {"p50": 100.35, "block_medians": [120.0, 100.0]},
                    },
                    "telemetry_before": {"sm_mhz": 2100.0},
                    "telemetry_after": {"sm_mhz": 2520.0, "temperature_c": 85.0},
                }
            ]
        }
        clean = audit_bench_report(bench, traced_latency_ms=10.5, untraced_latency_ms=10.0)
        self.assertEqual(clean["verdict"], "CLEAN")
        tags = clean["scenarios"][0]["tags"]
        self.assertEqual(set(tags), {"MAD_SPIKE", "COLD_FIRST_SAMPLE", "CLOCK_RAMP", "THERMAL_THROTTLE"})
        # Raw samples are left untouched while clean_p50 reflects non-spike samples.
        self.assertEqual(len(bench["scenarios"][0]["graph"]["samples_us"]), 8)

        perturbed = audit_bench_report(bench, traced_latency_ms=11.5, untraced_latency_ms=10.0)
        self.assertEqual(perturbed["verdict"], "PERTURBED")
        self.assertFalse(perturbed["admissible"])


if __name__ == "__main__":
    unittest.main()
