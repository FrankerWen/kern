#!/usr/bin/env python3
"""Trace and benchmark quality auditor for kern.

Pure analysis functions over CUPTI Parquet traces (`steps.parquet`,
`kernels.parquet`), manifest metadata, and `kern bench` reports:

1. `shell`: Shell-to-program causal boundary ledger decomposing the wall-clock
   window into claimed step execution, between-step unclaimed GPU kernels
   (e.g. derive/copy/fill), and shell idle time with exact nanosecond
   conservation.
2. `skew`: Multi-rank peer spin/skew wait stripping (`nccl_*` / `peer` calls)
   and effective compute duty-cycle attribution.
3. `bench-audit`: Transparent MAD outlier, cold-start, clock-ramp, and
   thermal tagging plus a fail-closed perturbation redline (`PERTURBED > 10%`).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import re
import statistics
import sys
from typing import Any

PP_ITEM_RE = re.compile(r"pp item stage=(\d+) item=(\d+) rows=(\d+) issued_us=(\d+) done_us=(\d+)")
RANKS_STEP_RE = re.compile(r"ranks step.*?(?:wait_us=(\d+)|wait_ms=([0-9.]+))")
POOL_WAIT_RE = re.compile(r"\bpool\b.*?(?:wait_us=(\d+)|wait_ms=([0-9.]+)|elapsed_ms=([0-9.]+))")


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return sorted disjoint `[start, end)` intervals in nanoseconds."""
    cleaned = sorted((a, b) for a, b in intervals if b > a)
    if not cleaned:
        return []
    merged = [cleaned[0]]
    for a, b in cleaned[1:]:
        pa, pb = merged[-1]
        if a <= pb:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def interval_union_ns(intervals: list[tuple[int, int]]) -> int:
    """Total nanoseconds covered by the union of intervals."""
    return sum(b - a for a, b in merge_intervals(intervals))


def classify_unclaimed_kernel(name: str) -> str:
    """Group an unclaimed kernel name into copy/fill, comm, or other."""
    low = name.lower()
    if any(tok in low for tok in ("nccl", "allreduce", "allgather", "reducescatter", "peer")):
        return "comm_unclaimed"
    if any(tok in low for tok in ("concat", "copy", "memcpy", "memset", "fill", "scatter", "gather", "replicate")):
        return "copy_or_fill"
    return "other_unclaimed"


def parse_server_log_waits(log_text: str) -> dict[str, int]:
    """Extract coarse shell wait components in nanoseconds from kern-serve logs."""
    pp_wait_us = 0
    done_by_stage: dict[int, dict[int, int]] = collections.defaultdict(dict)
    issued_by_stage: dict[int, dict[int, int]] = collections.defaultdict(dict)
    rank_wire_ns = 0
    pool_io_ns = 0

    for line in log_text.splitlines():
        if m := PP_ITEM_RE.search(line):
            st, item, _, issued, done = map(int, m.groups())
            issued_by_stage[st][item] = issued
            done_by_stage[st][item] = done
        if m := RANKS_STEP_RE.search(line):
            w_us, w_ms = m.groups()
            if w_us is not None:
                rank_wire_ns += int(w_us) * 1000
            elif w_ms is not None:
                rank_wire_ns += int(round(float(w_ms) * 1e6))
        if m := POOL_WAIT_RE.search(line):
            w_us, w_ms, el_ms = m.groups()
            if w_us is not None:
                pool_io_ns += int(w_us) * 1000
            elif w_ms is not None:
                pool_io_ns += int(round(float(w_ms) * 1e6))
            elif el_ms is not None:
                pool_io_ns += int(round(float(el_ms) * 1e6))

    for st in sorted(done_by_stage):
        items = sorted(done_by_stage[st])
        for k in items:
            if (k - 1) in done_by_stage[st]:
                ready = max(
                    issued_by_stage[st][k],
                    done_by_stage[st][k - 1],
                    done_by_stage.get(st - 1, {}).get(k, 0),
                )
                pp_wait_us += max(0, ready - done_by_stage[st][k - 1])

    return {
        "pp_stage_wait_ns": pp_wait_us * 1000,
        "rank_wire_wait_ns": rank_wire_ns,
        "pool_io_wait_ns": pool_io_ns,
    }


def analyze_shell_rows(
    steps: list[dict[str, Any]],
    kernels: list[dict[str, Any]],
    server_log_text: str | None = None,
) -> dict[str, Any]:
    """Compute exact nanosecond-conserving shell-to-program attribution."""
    if not steps and not kernels:
        raise ValueError("steps and kernels are both empty")

    claimed_iv: list[tuple[int, int]] = []
    unclaimed_iv: list[tuple[int, int]] = []
    unclaimed_by_class: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
    unclaimed_by_symbol: dict[str, int] = collections.defaultdict(int)

    for k in kernels:
        a = int(k["start_ns"])
        b = a + max(0, int(k["dur_ns"]))
        if k.get("seq") is not None:
            claimed_iv.append((a, b))
        else:
            unclaimed_iv.append((a, b))
            sym = str(k.get("kernel") or "?")
            unclaimed_by_class[classify_unclaimed_kernel(sym)].append((a, b))
            unclaimed_by_symbol[sym] += max(0, int(k["dur_ns"]))

    step_intervals = [(int(s["start_ns"]), int(s["end_ns"])) for s in steps]
    starts = [a for a, _ in claimed_iv + unclaimed_iv + step_intervals]
    ends = [b for _, b in claimed_iv + unclaimed_iv + step_intervals]
    t0, t1 = min(starts), max(ends)
    window_ns = max(0, t1 - t0)

    claimed_busy_ns = interval_union_ns(claimed_iv)
    unclaimed_gpu_ns = interval_union_ns(unclaimed_iv)
    all_busy_ns = interval_union_ns(claimed_iv + unclaimed_iv)
    between_step_unclaimed_gpu_ns = max(0, all_busy_ns - claimed_busy_ns)
    shell_idle_ns = max(0, window_ns - all_busy_ns)

    assert claimed_busy_ns + between_step_unclaimed_gpu_ns + shell_idle_ns == window_ns

    # Decompose consecutive step-to-step gaps using union overlap with unclaimed kernels.
    ordered_steps = sorted(steps, key=lambda s: (int(s["start_ns"]), int(s["end_ns"])))
    merged_unclaimed = merge_intervals(unclaimed_iv)
    inter_step_gap_ns = 0
    inter_step_unclaimed_ns = 0
    inter_step_pure_idle_ns = 0
    for prev_s, next_s in zip(ordered_steps, ordered_steps[1:]):
        ga, gb = int(prev_s["end_ns"]), int(next_s["start_ns"])
        if gb <= ga:
            continue
        gap = gb - ga
        inter_step_gap_ns += gap
        covered = sum(
            max(0, min(gb, ub) - max(ga, ua))
            for ua, ub in merged_unclaimed
            if ub > ga and ua < gb
        )
        inter_step_unclaimed_ns += covered
        inter_step_pure_idle_ns += gap - covered

    step_span_union_ns = interval_union_ns(step_intervals)
    in_step_bubble_ns = max(0, step_span_union_ns - claimed_busy_ns)

    idle_breakdown: dict[str, int] = {
        "host_sched_or_queue_idle_ns": shell_idle_ns,
    }
    if server_log_text:
        raw_waits = parse_server_log_waits(server_log_text)
        remaining = shell_idle_ns
        allocated: dict[str, int] = {}
        for key in ("pp_stage_wait_ns", "rank_wire_wait_ns", "pool_io_wait_ns"):
            val = min(remaining, raw_waits[key])
            allocated[key] = val
            remaining -= val
        allocated["host_sched_or_queue_idle_ns"] = remaining
        idle_breakdown = allocated

    denom = float(window_ns) if window_ns > 0 else 1.0
    return {
        "window_ns": window_ns,
        "step_count": len(steps),
        "kernel_count": len(kernels),
        "unclaimed_kernel_count": sum(1 for k in kernels if k.get("seq") is None),
        "claimed_busy_ns": claimed_busy_ns,
        "unclaimed_gpu_ns": unclaimed_gpu_ns,
        "between_step_unclaimed_gpu_ns": between_step_unclaimed_gpu_ns,
        "shell_idle_ns": shell_idle_ns,
        "conservation_ok": (claimed_busy_ns + between_step_unclaimed_gpu_ns + shell_idle_ns) == window_ns,
        "shares": {
            "claimed_busy": round(claimed_busy_ns / denom, 6),
            "between_step_unclaimed_gpu": round(between_step_unclaimed_gpu_ns / denom, 6),
            "shell_idle": round(shell_idle_ns / denom, 6),
        },
        "metrics_unclaimed_gap_ns": unclaimed_gpu_ns,
        "step_span_union_ns": step_span_union_ns,
        "in_step_bubble_ns": in_step_bubble_ns,
        "inter_step_gaps": {
            "total_gap_ns": inter_step_gap_ns,
            "covered_by_unclaimed_ns": inter_step_unclaimed_ns,
            "pure_shell_idle_ns": inter_step_pure_idle_ns,
        },
        "unclaimed_by_class_ns": {
            cls: interval_union_ns(ivs) for cls, ivs in sorted(unclaimed_by_class.items())
        },
        "top_unclaimed_kernels": [
            {"kernel": sym, "dur_ns": ns}
            for sym, ns in sorted(unclaimed_by_symbol.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
        ],
        "shell_idle_breakdown_ns": idle_breakdown,
    }


def _call_communicates(manifest: dict[str, Any], call: dict[str, Any]) -> bool:
    """Mirror kern-serve/src/kernels.rs::communicates exactly."""
    buffers = manifest.get("buffers", {})
    for arg in call.get("args", []):
        if isinstance(arg, dict) and "buf" in arg:
            b = buffers.get(arg["buf"], {})
            if b.get("kind") == "peer":
                return True
    op = manifest.get("ops", {}).get(call.get("op", ""), {})
    for launch in op.get("impl", {}).get("launches", []):
        entry = launch.get("entry", "")
        if isinstance(entry, str) and entry.startswith("extern:nccl_"):
            return True
    return False


def analyze_skew_bench(manifest: dict[str, Any], bench: dict[str, Any]) -> dict[str, Any]:
    """Strip inter-rank arrival skew wait from multi-rank `kern bench` scenarios."""
    by_sid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for sc in bench.get("scenarios", []):
        sid = sc["scenario"]["id"]
        by_sid[sid].append(sc)

    out_scenarios: list[dict[str, Any]] = []
    for sid in sorted(by_sid):
        ranks_recs = sorted(by_sid[sid], key=lambda r: r["rank"])
        prog_name = ranks_recs[0]["program"]
        calls = manifest["programs"][prog_name]["calls"]
        comm_flags = [_call_communicates(manifest, c) for c in calls]
        r_count = len(ranks_recs)

        graph_p50 = [float(r["graph"]["stats"]["p50"]) for r in ranks_recs]
        call_p50 = [[float(c["in_program"]["stats"]["p50"]) for c in r["calls"]] for r in ranks_recs]

        compute_pre = [0.0] * r_count
        skew_wait_per_rank = [0.0] * r_count
        raw_comm_per_rank = [0.0] * r_count
        compute_excl_comm_per_rank = [0.0] * r_count
        true_comm_floor_total = 0.0
        comm_ops: list[dict[str, Any]] = []

        for ci, is_comm in enumerate(comm_flags):
            durs = [call_p50[r][ci] for r in range(r_count)]
            if not is_comm:
                for r in range(r_count):
                    compute_pre[r] += durs[r]
                    compute_excl_comm_per_rank[r] += durs[r]
                continue

            max_arrival = max(compute_pre)
            floor_us = min(durs)
            true_comm_floor_total += floor_us
            skews = []
            for r in range(r_count):
                # Excess duration over fastest-finishing peer clamped by pre-barrier arrival skew.
                arrival_skew = max(0.0, max_arrival - compute_pre[r])
                dur_excess = max(0.0, durs[r] - floor_us)
                skew_r = min(durs[r], max(arrival_skew, dur_excess) if r_count > 1 else 0.0)
                if dur_excess > 0.0 and arrival_skew == 0.0:
                    skew_r = dur_excess
                skew_r = min(durs[r], skew_r)
                skews.append(skew_r)
                raw_comm_per_rank[r] += durs[r]
                skew_wait_per_rank[r] += skew_r
            comm_ops.append({
                "index": ci,
                "op": calls[ci]["op"],
                "true_comm_floor_us": round(floor_us, 3),
                "skew_wait_us_by_rank": [round(x, 3) for x in skews],
            })
            compute_pre = [0.0] * r_count

        per_rank_summary = []
        for r in range(r_count):
            gp = graph_p50[r] if graph_p50[r] > 0 else 1.0
            eff = compute_excl_comm_per_rank[r] / gp
            raw_comm_share = raw_comm_per_rank[r] / gp
            stripped_comm_share = max(0.0, raw_comm_per_rank[r] - skew_wait_per_rank[r]) / gp
            per_rank_summary.append({
                "rank": ranks_recs[r]["rank"],
                "graph_p50_us": round(graph_p50[r], 3),
                "compute_excl_comm_us": round(compute_excl_comm_per_rank[r], 3),
                "raw_comm_us": round(raw_comm_per_rank[r], 3),
                "skew_wait_us": round(skew_wait_per_rank[r], 3),
                "true_comm_us": round(max(0.0, raw_comm_per_rank[r] - skew_wait_per_rank[r]), 3),
                "raw_comm_share": round(raw_comm_share, 4),
                "skew_stripped_comm_share": round(stripped_comm_share, 4),
                "effective_compute_duty_cycle": round(eff, 4),
            })

        out_scenarios.append({
            "scenario_id": sid,
            "program": prog_name,
            "ranks": r_count,
            "comm_calls": len(comm_ops),
            "true_comm_floor_us": round(true_comm_floor_total, 3),
            "per_rank": per_rank_summary,
            "comm_ops": comm_ops,
        })

    return {"mode": "bench", "scenarios": out_scenarios}


def analyze_skew_traces(
    manifest: dict[str, Any],
    rank_traces: dict[int, tuple[list[dict[str, Any]], list[dict[str, Any]]]],
) -> dict[str, Any]:
    """Strip cross-rank arrival skew from aligned multi-rank Parquet traces."""
    ranks = sorted(rank_traces)
    steps_by_rank: dict[int, dict[int, dict[str, Any]]] = {}
    kernels_by_rank_seq: dict[int, dict[int, list[dict[str, Any]]]] = {}
    for r in ranks:
        steps_list, kernels_list = rank_traces[r]
        steps_by_rank[r] = {int(s["seq"]): s for s in steps_list}
        kmap: dict[int, list[dict[str, Any]]] = collections.defaultdict(list)
        for k in kernels_list:
            if k.get("seq") is not None:
                kmap[int(k["seq"])].append(k)
        kernels_by_rank_seq[r] = kmap

    common_seqs = sorted(set.intersection(*(set(steps_by_rank[r].keys()) for r in ranks))) if ranks else []
    comm_cache = {
        pname: [_call_communicates(manifest, c) for c in prog["calls"]]
        for pname, prog in manifest.get("programs", {}).items()
    }

    per_rank_totals = {r: {"span_ns": 0, "busy_ns": 0, "compute_ns": 0, "raw_comm_ns": 0, "skew_wait_ns": 0} for r in ranks}
    step_samples: list[dict[str, Any]] = []

    for seq in common_seqs:
        pname = steps_by_rank[ranks[0]][seq]["program"]
        if any(steps_by_rank[r][seq]["program"] != pname for r in ranks):
            continue
        flags = comm_cache.get(pname, [])
        comm_starts: dict[int, dict[int, int]] = collections.defaultdict(dict)
        comm_durs: dict[int, dict[int, int]] = collections.defaultdict(dict)

        for r in ranks:
            st = steps_by_rank[r][seq]
            ks = kernels_by_rank_seq[r].get(seq, [])
            span_ns = max(0, int(st["end_ns"]) - int(st["start_ns"]))
            busy_iv = []
            comp_iv = []
            for k in ks:
                a = int(k["start_ns"])
                d = max(0, int(k["dur_ns"]))
                b = a + d
                busy_iv.append((a, b))
                ci = k.get("call")
                is_c = bool(ci is not None and int(ci) < len(flags) and flags[int(ci)])
                if is_c:
                    comm_starts[int(ci)][r] = min(comm_starts[int(ci)].get(r, a), a)
                    comm_durs[int(ci)][r] = comm_durs[int(ci)].get(r, 0) + d
                else:
                    comp_iv.append((a, b))
            busy_ns = interval_union_ns(busy_iv)
            comp_ns = interval_union_ns(comp_iv)
            raw_comm_ns = max(0, busy_ns - comp_ns)
            per_rank_totals[r]["span_ns"] += span_ns
            per_rank_totals[r]["busy_ns"] += busy_ns
            per_rank_totals[r]["compute_ns"] += comp_ns
            per_rank_totals[r]["raw_comm_ns"] += raw_comm_ns

        seq_skews = {r: 0 for r in ranks}
        for ci, starts_map in comm_starts.items():
            if len(starts_map) != len(ranks):
                continue
            latest_start = max(starts_map.values())
            for r in ranks:
                skew = max(0, latest_start - starts_map[r])
                skew = min(skew, comm_durs[ci].get(r, 0))
                seq_skews[r] += skew
                per_rank_totals[r]["skew_wait_ns"] += skew

        if len(step_samples) < 5:
            step_samples.append({"seq": seq, "program": pname, "skew_wait_ns_by_rank": {str(r): seq_skews[r] for r in ranks}})

    summary = {}
    for r in ranks:
        t = per_rank_totals[r]
        denom = float(t["span_ns"]) if t["span_ns"] > 0 else 1.0
        true_comm_ns = max(0, t["raw_comm_ns"] - t["skew_wait_ns"])
        summary[str(r)] = {
            **t,
            "true_comm_ns": true_comm_ns,
            "step_duty_cycle": round(t["busy_ns"] / denom, 4),
            "effective_compute_duty_cycle": round(t["compute_ns"] / denom, 4),
            "skew_share_of_comm": round(t["skew_wait_ns"] / max(float(t["raw_comm_ns"]), 1.0), 4),
        }
    return {
        "mode": "trace",
        "aligned_steps": len(common_seqs),
        "per_rank": summary,
        "sample_steps": step_samples,
    }


def tag_mad_outliers(samples: list[float]) -> dict[str, Any]:
    """Identify MAD spikes (`x/median > 2` and mod-z > 3.5) without dropping data."""
    if not samples:
        return {"raw_p50_us": 0.0, "clean_p50_us": 0.0, "mad_us": 0.0, "outlier_indices": [], "outlier_values_us": [], "sample_tags": []}
    med = float(statistics.median(samples))
    abs_devs = [abs(x - med) for x in samples]
    mad = float(statistics.median(abs_devs))
    outliers: list[int] = []
    tags: list[str] = []
    if len(samples) >= 8 and med > 0.0:
        for i, x in enumerate(samples):
            if x / med <= 2.0:
                continue
            mod_z = (0.6745 * (x - med) / mad) if mad > 0.0 else math.inf
            if mod_z > 3.5:
                outliers.append(i)
    if outliers:
        tags.append("MAD_SPIKE")
    if 0 in outliers:
        tags.append("COLD_FIRST_SAMPLE")
    clean = [x for i, x in enumerate(samples) if i not in set(outliers)]
    clean_p50 = float(statistics.median(clean)) if clean else med
    return {
        "raw_p50_us": round(med, 3),
        "clean_p50_us": round(clean_p50, 3),
        "mad_us": round(mad, 3),
        "outlier_indices": outliers,
        "outlier_values_us": [round(samples[i], 3) for i in outliers],
        "sample_tags": tags,
    }


def audit_bench_report(
    bench: dict[str, Any],
    baseline_bench: dict[str, Any] | None = None,
    traced_latency_ms: float | None = None,
    untraced_latency_ms: float | None = None,
    max_perturbation: float = 0.10,
) -> dict[str, Any]:
    """Audit bench scenarios for MAD spikes, clock ramps, thermal throttling, and PERTURBED > 10%."""
    base_by_id: dict[tuple[str, int], float] = {}
    if baseline_bench:
        for sc in baseline_bench.get("scenarios", []):
            base_by_id[(sc["scenario"]["id"], int(sc.get("rank", 0)))] = float(sc["graph"]["stats"]["p50"])

    audited_scenarios: list[dict[str, Any]] = []
    max_scen_pert = 0.0
    flagged_count = 0

    for sc in bench.get("scenarios", []):
        sid = sc["scenario"]["id"]
        rank = int(sc.get("rank", 0))
        graph = sc["graph"]
        samples = [float(x) for x in graph.get("samples_us", [])]
        mad_info = tag_mad_outliers(samples)
        tags = list(mad_info["sample_tags"])

        bm = [float(x) for x in graph.get("stats", {}).get("block_medians", [])]
        med = mad_info["raw_p50_us"]
        tb = sc.get("telemetry_before") or {}
        ta = sc.get("telemetry_after") or {}
        sm_b, sm_a = tb.get("sm_mhz"), ta.get("sm_mhz")
        temp_a = ta.get("temperature_c")

        if (len(bm) >= 2 and med > 0.0 and abs(bm[-1] - bm[0]) / med > 0.05) or (
            sm_b is not None and sm_a is not None and abs(float(sm_a) - float(sm_b)) >= 60.0
        ):
            tags.append("CLOCK_RAMP")
        if temp_a is not None and float(temp_a) >= 83.0:
            tags.append("THERMAL_THROTTLE")

        pert_pct = None
        if (sid, rank) in base_by_id and base_by_id[(sid, rank)] > 0.0:
            pert_pct = (med - base_by_id[(sid, rank)]) / base_by_id[(sid, rank)]
            max_scen_pert = max(max_scen_pert, pert_pct)
            if pert_pct > max_perturbation:
                tags.append("PERTURBED")

        if tags:
            flagged_count += 1
        audited_scenarios.append({
            "scenario_id": sid,
            "rank": rank,
            "tags": tags,
            "perturbation_pct": round(pert_pct, 4) if pert_pct is not None else None,
            **mad_info,
        })

    e2e_pert_pct = None
    if traced_latency_ms is not None and untraced_latency_ms is not None and untraced_latency_ms > 0.0:
        e2e_pert_pct = (traced_latency_ms - untraced_latency_ms) / untraced_latency_ms

    effective_pert = e2e_pert_pct if e2e_pert_pct is not None else max_scen_pert
    verdict = "PERTURBED" if effective_pert > max_perturbation else "CLEAN"
    return {
        "verdict": verdict,
        "admissible": verdict == "CLEAN",
        "max_perturbation_threshold": max_perturbation,
        "measured_perturbation_pct": round(effective_pert, 4),
        "e2e_perturbation_pct": round(e2e_pert_pct, 4) if e2e_pert_pct is not None else None,
        "max_scenario_perturbation_pct": round(max_scen_pert, 4),
        "scenario_count": len(audited_scenarios),
        "flagged_scenarios": flagged_count,
        "scenarios": [s for s in audited_scenarios if s["tags"]],
    }


def _read_parquet_rows(path: pathlib.Path) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def _load_rank_traces(trace_dir: pathlib.Path) -> dict[int, tuple[list[dict[str, Any]], list[dict[str, Any]]]]:
    out: dict[int, tuple[list[dict[str, Any]], list[dict[str, Any]]]] = {}
    for rank_dir in sorted(trace_dir.glob("rank=*")):
        rank = int(rank_dir.name.split("=", 1)[1])
        steps: list[dict[str, Any]] = []
        kernels: list[dict[str, Any]] = []
        for sf in sorted(rank_dir.glob("*.steps.parquet")):
            steps.extend(_read_parquet_rows(sf))
        for kf in sorted(rank_dir.glob("*.kernels.parquet")):
            kernels.extend(_read_parquet_rows(kf))
        out[rank] = (steps, kernels)
    return out


def _write_out(data: dict[str, Any], out_path: str | None) -> None:
    text = json.dumps(data, indent=2, sort_keys=True)
    if out_path:
        p = pathlib.Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n")
    print(text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_shell = sub.add_parser("shell", help="Decompose claimed steps vs unclaimed kernels vs shell idle.")
    p_shell.add_argument("--steps", required=True, type=pathlib.Path)
    p_shell.add_argument("--kernels", required=True, type=pathlib.Path)
    p_shell.add_argument("--server-log", type=pathlib.Path)
    p_shell.add_argument("--json", dest="out_json")

    p_skew = sub.add_parser("skew", help="Strip multi-rank peer/NCCL skew wait and report compute duty cycle.")
    p_skew.add_argument("--manifest", required=True, type=pathlib.Path)
    p_skew.add_argument("--bench", type=pathlib.Path)
    p_skew.add_argument("--trace-dir", type=pathlib.Path)
    p_skew.add_argument("--json", dest="out_json")

    p_audit = sub.add_parser("bench-audit", help="Audit outliers, clock ramps, and PERTURBED > 10% redline.")
    p_audit.add_argument("--bench", required=True, type=pathlib.Path)
    p_audit.add_argument("--baseline-bench", type=pathlib.Path)
    p_audit.add_argument("--traced-latency-ms", type=float)
    p_audit.add_argument("--untraced-latency-ms", type=float)
    p_audit.add_argument("--max-perturbation", type=float, default=0.10)
    p_audit.add_argument("--json", dest="out_json")

    args = ap.parse_args()
    if args.cmd == "shell":
        steps = _read_parquet_rows(args.steps)
        kernels = _read_parquet_rows(args.kernels)
        log_txt = args.server_log.read_text(errors="replace") if args.server_log else None
        res = analyze_shell_rows(steps, kernels, log_txt)
        _write_out(res, args.out_json)
        return 0

    if args.cmd == "skew":
        manifest = json.loads(args.manifest.read_text())
        if args.bench:
            bench = json.loads(args.bench.read_text())
            res = analyze_skew_bench(manifest, bench)
        elif args.trace_dir:
            res = analyze_skew_traces(manifest, _load_rank_traces(args.trace_dir))
        else:
            ap.error("skew requires --bench or --trace-dir")
            return 2
        _write_out(res, args.out_json)
        return 0

    if args.cmd == "bench-audit":
        bench = json.loads(args.bench.read_text())
        base = json.loads(args.baseline_bench.read_text()) if args.baseline_bench else None
        res = audit_bench_report(
            bench,
            baseline_bench=base,
            traced_latency_ms=args.traced_latency_ms,
            untraced_latency_ms=args.untraced_latency_ms,
            max_perturbation=args.max_perturbation,
        )
        _write_out(res, args.out_json)
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
