#!/usr/bin/env python3
"""Read-only manifest + bench + test diagnostic card generator (< 2 KB).

Summarizes an arbitrary kern manifest alongside real `kern bench` (and
optional `kern test`) evidence into four deterministic Agent-ready sections:
1. `hotspots`: Effective bandwidth roofline incorporating opaque `state` KV traffic.
2. `fusion_candidates`: Zero-escape producer->consumer and `inout`-chain pairs
   plus sibling shared-input linear groups across layers.
3. `lane_candidates`: Data-dependency CPM slack + exact `lanes.rs` conflict and
   memory-bandwidth antagonism pre-screening.
4. `error_trace`: Failing `kern test` span mapped back to call labels and
   upstream buffer writers.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import re
import sys
from typing import Any

DTYPE_BYTES: dict[str, int] = {
    "bf16": 2,
    "f16": 2,
    "f32": 4,
    "i32": 4,
    "u32": 4,
    "i64": 8,
    "u64": 8,
    "fp8e4m3": 1,
    "fp8e8m0": 1,
    "i8": 1,
    "u8": 1,
}

DEVICE_PEAK_BW_GBS: tuple[tuple[str, float], ...] = (
    ("GB300", 8000.0),
    ("B200", 8000.0),
    ("H200", 4800.0),
    ("H100", 3350.0),
    ("4090", 1008.0),
    ("3090", 936.0),
)

SPAN_IDX_RE = re.compile(r"A\[(\d+)\.\.(\d+)\)")


def infer_peak_bw_gbs(hardware: dict[str, Any] | None, override: float | None = None) -> float:
    """Resolve peak DRAM bandwidth (GB/s) from override or device name."""
    if override is not None and override > 0:
        return float(override)
    name = str((hardware or {}).get("device", "")).upper()
    for pat, bw in DEVICE_PEAK_BW_GBS:
        if pat in name:
            return bw
    return 1000.0


def _param_dir_and_kind(param: str) -> tuple[str, str]:
    parts = str(param).strip().split(None, 1)
    if len(parts) == 2 and parts[0] in ("in", "out", "inout"):
        return parts[0], parts[1]
    return "scalar", str(param)


def _shape_numel(shape: list[Any], vars_map: dict[str, Any]) -> int:
    total = 1
    for dim in shape:
        if isinstance(dim, int):
            total *= dim
        elif isinstance(dim, str):
            total *= int(vars_map.get(dim, 1))
        else:
            total *= 1
    return total


def estimate_call_bytes(
    manifest: dict[str, Any],
    call: dict[str, Any],
    scenario_meta: dict[str, Any],
    vars_map: dict[str, Any],
) -> int:
    """Estimate explicit buffer + opaque state bytes moved by one call."""
    op = manifest["ops"][call["op"]]
    buffers = manifest.get("buffers", {})
    states = manifest.get("states", {})
    groups = int(scenario_meta.get("groups", vars_map.get("seqs", 1)))
    rows = int(scenario_meta.get("rows", 1))
    ctx_list = scenario_meta.get("context", [0])
    ctx_sum = sum(int(x) for x in ctx_list) if isinstance(ctx_list, list) else int(ctx_list)

    total = 0
    for p_str, arg in zip(op.get("params", []), call.get("args", [])):
        direction, kind = _param_dir_and_kind(p_str)
        if not isinstance(arg, dict):
            continue
        rw_mult = 2 if direction == "inout" else 1
        if "buf" in arg and kind.startswith("buffer"):
            bname = arg["buf"]
            b = buffers.get(bname)
            if not b:
                continue
            b_kind = b.get("kind", "")
            # Omit tiny caller-fill metadata arrays when pricing main memory traffic? Keep all actual buffers accurately.
            b_bytes = _shape_numel(b.get("shape", []), vars_map) * DTYPE_BYTES.get(b.get("dtype", "bf16"), 2)
            # Slice notation {"buf": name, "offset": ...}: conservative full buffer except weight binds stay weight size.
            total += rw_mult * b_bytes
        elif "state" in arg and kind == "state":
            sname = arg["state"]
            st = states.get(sname, {})
            if "bytes_per_token" in st:
                bpt = int(st["bytes_per_token"])
                if direction == "in":
                    total += (ctx_sum + groups * rows) * bpt
                elif direction == "inout":
                    total += 2 * groups * rows * bpt
                else:
                    total += groups * rows * bpt
            elif "bytes_per_seq" in st:
                total += rw_mult * groups * int(st["bytes_per_seq"])
    return total


def _peer_target_set(manifest: dict[str, Any]) -> set[tuple[str, str]]:
    """Collect local buffer/state names mapped by peer buffers (`of` as str or dict)."""
    buffers = manifest.get("buffers", {})
    states = manifest.get("states", {})
    targets: set[tuple[str, str]] = set()
    for b in buffers.values():
        if b.get("kind") == "peer":
            of = b.get("of")
            if isinstance(of, str):
                if of in buffers:
                    targets.add(("buf", of))
                if of in states:
                    targets.add(("state", of))
            elif isinstance(of, dict):
                if "buf" in of:
                    targets.add(("buf", of["buf"]))
                if "state" in of:
                    targets.add(("state", of["state"]))
    return targets


def call_resources(
    manifest: dict[str, Any],
    call: dict[str, Any],
    peer_targets: set[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Extract exact `lanes.rs` read/write resources and side-lane legality."""
    if peer_targets is None:
        peer_targets = _peer_target_set(manifest)
    op_name = call["op"]
    op = manifest["ops"][op_name]
    buffers = manifest.get("buffers", {})
    reads: set[tuple[str, str]] = set()
    writes: set[tuple[str, str]] = set()
    forbidden = False

    for launch in op.get("impl", {}).get("launches", []):
        entry = str(launch.get("entry", ""))
        if entry.startswith("extern:nccl_"):
            forbidden = True

    for p_str, arg in zip(op.get("params", []), call.get("args", [])):
        direction, _ = _param_dir_and_kind(p_str)
        if not isinstance(arg, dict):
            continue
        res = None
        if "buf" in arg:
            bname = arg["buf"]
            res = ("buf", bname)
            b = buffers.get(bname, {})
            if b.get("kind") == "peer" or res in peer_targets:
                forbidden = True
        elif "state" in arg:
            res = ("state", arg["state"])
            if res in peer_targets:
                forbidden = True
        if res is None:
            continue
        if direction in ("in", "inout"):
            reads.add(res)
        if direction in ("out", "inout"):
            writes.add(res)

    if op.get("impl", {}).get("scratch"):
        sc_res = ("scratch", op_name)
        reads.add(sc_res)
        writes.add(sc_res)

    return {
        "reads": reads,
        "writes": writes,
        "all": reads | writes,
        "side_lane_forbidden": forbidden,
    }


def _backward_liveness_dead_after(
    res_list: list[dict[str, Any]],
    buffers: dict[str, Any],
    bname: str,
    after_idx: int,
) -> bool:
    """Return True if workspace buffer `bname` is never read again before overwrite or end."""
    bkind = buffers.get(bname, {}).get("kind", "")
    if bkind in ("output", "carry", "weight", "source", "peer"):
        return False
    res = ("buf", bname)
    for k in range(after_idx + 1, len(res_list)):
        rk = res_list[k]
        if res in rk["reads"]:
            return False
        if res in rk["writes"]:
            return True
    return bkind == "workspace"


def detect_fusion_candidates(
    manifest: dict[str, Any],
    call_weights_us: dict[tuple[str, int], float],
    total_workload_us: float,
    bytes_by_call: dict[tuple[str, int], int],
    call_weighted_cnt: dict[tuple[str, int], int] | None = None,
    peak_bw_gbs: float = 1000.0,
) -> list[dict[str, Any]]:
    """Find producer->consumer fusion pairs and shared-input sibling linear groups."""
    buffers = manifest.get("buffers", {})
    peer_targets = _peer_target_set(manifest)
    agg: dict[str, dict[str, Any]] = {}
    launch_overhead_us = 3.0

    def record(key: str, kind: str, desc: str, sites_us: float, saved_bytes_per_site: int, weighted_hits: int, removed_calls: int) -> None:
        if key not in agg:
            agg[key] = {
                "pattern": key,
                "kind": kind,
                "example": desc,
                "sites": 0,
                "cost_us": 0.0,
                "est_gain_us": 0.0,
                "saved_kb_per_site": round(saved_bytes_per_site / 1024.0, 1),
            }
        agg[key]["sites"] += 1
        agg[key]["cost_us"] += sites_us
        bw_gain = (saved_bytes_per_site * weighted_hits) / max(peak_bw_gbs * 1e3, 1.0)
        agg[key]["est_gain_us"] += bw_gain + removed_calls * weighted_hits * launch_overhead_us

    for pname, prog in manifest.get("programs", {}).items():
        if prog.get("derive") or prog.get("once"):
            continue
        calls = prog.get("calls", [])
        res_list = [call_resources(manifest, c, peer_targets) for c in calls]
        used = set()

        for i in range(len(calls) - 1):
            if (pname, i) in used:
                continue
            r0, r1 = res_list[i], res_list[i + 1]
            c0, c1 = calls[i], calls[i + 1]
            hits = (call_weighted_cnt or {}).get((pname, i), 1)
            # 1) Producer->Consumer buffer flow
            w0_bufs = {n for k, n in r0["writes"] if k == "buf"}
            r1_bufs = {n for k, n in r1["reads"] if k == "buf"}
            shared_rw = sorted(w0_bufs & r1_bufs)
            dead_shared = [b for b in shared_rw if _backward_liveness_dead_after(res_list, buffers, b, i + 1)]
            inout_shared = [
                b for b in shared_rw
                if ("buf", b) in r0["reads"] and ("buf", b) not in r1["writes"]
            ]
            if dead_shared or inout_shared:
                target_b = (dead_shared or inout_shared)[0]
                key = f"{c0['op']}->{c1['op']}"
                us = call_weights_us.get((pname, i), 0.0) + call_weights_us.get((pname, i + 1), 0.0)
                buf_sz = _shape_numel(buffers.get(target_b, {}).get("shape", []), {"tokens": 1, "seqs": 1}) * DTYPE_BYTES.get(buffers.get(target_b, {}).get("dtype", "bf16"), 2)
                record(key, "seq_fuse", f"{c0['op']} -> {c1['op']} via {target_b}", us, 2 * buf_sz, hits, 1)
                used.add((pname, i))
                continue

            # 2) Sibling shared-input consecutive ops without mutating shared activation buffer
            r0_ws = {n for k, n in r0["reads"] if k == "buf" and buffers.get(n, {}).get("kind") == "workspace"}
            r1_ws = {n for k, n in r1["reads"] if k == "buf" and buffers.get(n, {}).get("kind") == "workspace"}
            w_any = {n for k, n in (r0["writes"] | r1["writes"]) if k == "buf"}
            common_in = sorted((r0_ws & r1_ws) - w_any)
            if common_in and not (r0["writes"] & r1["all"]) and not (r1["writes"] & r0["all"]):
                j = i + 1
                group_ops = [c0["op"], c1["op"]]
                us = call_weights_us.get((pname, i), 0.0) + call_weights_us.get((pname, i + 1), 0.0)
                while j + 1 < len(calls):
                    rn = res_list[j + 1]
                    rn_ws = {n for k, n in rn["reads"] if k == "buf"}
                    if common_in[0] in rn_ws and common_in[0] not in {n for _, n in rn["writes"]}:
                        j += 1
                        group_ops.append(calls[j]["op"])
                        us += call_weights_us.get((pname, j), 0.0)
                        used.add((pname, j))
                    else:
                        break
                key = "+".join(group_ops)
                buf_sz = _shape_numel(buffers.get(common_in[0], {}).get("shape", []), {"tokens": 1, "seqs": 1}) * DTYPE_BYTES.get(buffers.get(common_in[0], {}).get("dtype", "bf16"), 2)
                record(key, "sibling_merge", f"{key} on {common_in[0]}", us, (len(group_ops) - 1) * buf_sz, hits, len(group_ops) - 1)

    denom = max(total_workload_us, 1e-9)
    out = sorted(agg.values(), key=lambda x: (-x["est_gain_us"], -x["cost_us"], x["pattern"]))
    for item in out:
        item["share_pct"] = round(item["cost_us"] / denom * 100.0, 2)
        item["cost_us"] = round(item["cost_us"], 1)
        item["est_gain_us"] = round(item["est_gain_us"], 1)
    return out


def analyze_cpm_lanes(
    manifest: dict[str, Any],
    bench: dict[str, Any],
    peak_bw_gbs: float,
) -> list[dict[str, Any]]:
    """Compute true data-dependency CPM slack and screen parallel lane candidates."""
    peer_targets = _peer_target_set(manifest)
    agg: dict[tuple[str, str], dict[str, Any]] = {}

    # Inspect slowest rank for representative scenarios (shortest + longest per program).
    by_prog: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for sc in bench.get("scenarios", []):
        if int(sc.get("rank", 0)) == 0:
            by_prog[sc["program"]].append(sc)

    for pname, sc_list in sorted(by_prog.items()):
        prog = manifest["programs"][pname]
        calls = prog["calls"]
        n = len(calls)
        res_list = [call_resources(manifest, c, peer_targets) for c in calls]

        # Build true data/scratch DAG ignoring lane-0 serialization.
        preds: list[list[int]] = [[] for _ in range(n)]
        succs: list[list[int]] = [[] for _ in range(n)]
        last_writer: dict[tuple[str, str], int] = {}
        last_readers: dict[tuple[str, str], list[int]] = collections.defaultdict(list)

        for i, r in enumerate(res_list):
            p_set: set[int] = set()
            for res in r["reads"]:
                if res in last_writer:
                    p_set.add(last_writer[res])
            for res in r["writes"]:
                if res in last_writer:
                    p_set.add(last_writer[res])
                for rd in last_readers.get(res, []):
                    p_set.add(rd)
            for p in sorted(p_set):
                if p < i:
                    preds[i].append(p)
                    succs[p].append(i)
            for res in r["reads"]:
                last_readers[res].append(i)
            for res in r["writes"]:
                last_writer[res] = i
                last_readers[res] = []

        sc_picks = [sc_list[0], sc_list[-1]] if len(sc_list) > 1 else [sc_list[0]]
        for sc_idx, sc in enumerate(sc_picks):
            weight = int(sc["scenario"].get("weight", 1))
            durs = [float(c["in_program"]["stats"]["p50"]) for c in sc["calls"]]
            bws = [
                (estimate_call_bytes(manifest, calls[i], sc["scenario"], sc.get("vars", {})) / max(durs[i] * 1e3, 1.0)) / peak_bw_gbs
                for i in range(n)
            ]

            es = [0.0] * n
            ef = [0.0] * n
            for i in range(n):
                es[i] = max((ef[p] for p in preds[i]), default=0.0)
                ef[i] = es[i] + durs[i]
            makespan = max(ef, default=0.0)

            ls = [0.0] * n
            lf = [makespan] * n
            for i in range(n - 1, -1, -1):
                lf[i] = min((ls[s] for s in succs[i]), default=makespan)
                ls[i] = lf[i] - durs[i]
            slack = [max(0.0, lf[i] - ef[i]) for i in range(n)]

            pick_hits: dict[tuple[str, str], int] = collections.Counter()
            for i in range(n):
                if slack[i] <= 0.05 or res_list[i]["side_lane_forbidden"]:
                    continue
                if calls[i].get("lane", 0) != 0:
                    continue
                # Find overlapping critical-path partner, preferring immediate parallel window [es[i], ef[i]].
                partner = None
                best_score = -1.0
                for j in range(n):
                    if j == i or slack[j] > 0.05:
                        continue
                    if not (ef[j] <= es[i] or lf[i] <= es[j]):
                        if not (res_list[i]["writes"] & res_list[j]["all"]) and not (res_list[j]["writes"] & res_list[i]["all"]):
                            ov_now = max(0.0, min(ef[i], ef[j]) - max(es[i], es[j]))
                            ov_win = max(0.0, min(lf[i], ef[j]) - max(es[i], es[j]))
                            score = ov_now * 1000.0 + ov_win
                            if score > best_score:
                                best_score = score
                                partner = j
                if partner is None:
                    continue

                gain = min(durs[i], durs[partner])
                comb_bw = bws[i] + bws[partner]
                key = (pname, f"{calls[i]['op']}||{calls[partner]['op']}")
                pick_hits[key] += 1
                if key not in agg:
                    agg[key] = {
                        "program": pname,
                        "side_op": calls[i]["op"],
                        "partner_op": calls[partner]["op"],
                        "sites_in_prog": 0,
                        "mean_slack_us": 0.0,
                        "overlap_gain_us": 0.0,
                        "max_concurrent_bw_util": 0.0,
                        "_cnt": 0,
                    }
                ent = agg[key]
                ent["mean_slack_us"] += slack[i]
                ent["overlap_gain_us"] += gain * weight
                ent["max_concurrent_bw_util"] = max(ent["max_concurrent_bw_util"], comb_bw)
                ent["_cnt"] += 1
            for key, cnt in pick_hits.items():
                agg[key]["sites_in_prog"] = max(agg[key]["sites_in_prog"], cnt)

    candidates: list[dict[str, Any]] = []
    for ent in agg.values():
        cnt = max(ent.pop("_cnt"), 1)
        ent["mean_slack_us"] = round(ent["mean_slack_us"] / cnt, 2)
        ent["overlap_gain_us"] = round(ent["overlap_gain_us"] / len(by_prog.get(ent["program"], [1])), 2)
        ent["max_concurrent_bw_util"] = round(ent["max_concurrent_bw_util"], 3)
        if ent["max_concurrent_bw_util"] >= 0.80:
            ent["verdict"] = "ANTAGONISTIC_BW"
        elif ent["overlap_gain_us"] < 1.5:
            ent["verdict"] = "LOW_SLACK"
        else:
            ent["verdict"] = "SAFE_OVERLAP"
        candidates.append(ent)

    candidates.sort(key=lambda x: (-x["overlap_gain_us"], x["side_op"]))
    return candidates


def trace_test_failure(manifest: dict[str, Any], test_report: dict[str, Any]) -> dict[str, Any] | None:
    """Map the first failing `kern test` span back to call label and upstream writers."""
    summary = test_report.get("summary", {})
    verdict = summary.get("verdict", {})
    if verdict.get("pass", True):
        return None
    findings = summary.get("local", {}).get("findings") or test_report.get("detail", {}).get("local") or []
    if not findings:
        return {"verdict": verdict.get("summary", "failed"), "findings": []}

    f0 = findings[0]
    prog_name = f0.get("program", "")
    span_str = f0.get("span", "")
    bad_buf = f0.get("buffer", "")
    m = SPAN_IDX_RE.search(span_str)
    call_idx = int(m.group(1)) if m else None

    prog = manifest.get("programs", {}).get(prog_name, {})
    calls = prog.get("calls", [])
    blame_call = calls[call_idx] if call_idx is not None and call_idx < len(calls) else None

    upstream: list[str] = []
    if blame_call and calls:
        target_res = call_resources(manifest, blame_call)["reads"]
        frontier = set(target_res)
        for j in range(call_idx - 1, -1, -1):
            rj = call_resources(manifest, calls[j])
            if rj["writes"] & frontier:
                lbl = calls[j].get("label") or f"{calls[j]['op']}#{j}"
                upstream.append(f"{lbl} ({calls[j]['op']})")
                frontier = (frontier - rj["writes"]) | rj["reads"]
                if len(upstream) >= 3:
                    break

    return {
        "verdict": verdict.get("summary", ""),
        "program": prog_name,
        "span": span_str,
        "buffer": bad_buf,
        "what": f0.get("what", ""),
        "call_index": call_idx,
        "call_label": blame_call.get("label") if blame_call else None,
        "call_op": blame_call.get("op") if blame_call else None,
        "upstream_writers": upstream,
    }


def build_summary_card(
    manifest: dict[str, Any],
    bench: dict[str, Any],
    test_report: dict[str, Any] | None = None,
    peak_bw_gbs: float | None = None,
    max_bytes: int = 2048,
) -> dict[str, Any]:
    """Assemble deterministic < 2 KB Agent diagnostic opportunity card."""
    peak_bw = infer_peak_bw_gbs(bench.get("hardware"), peak_bw_gbs)
    cost = bench.get("cost", {})
    total_cost_us = float(cost.get("total_us", 0.0))

    op_us: dict[str, float] = collections.defaultdict(float)
    op_bytes_us: dict[str, list[tuple[int, float]]] = collections.defaultdict(list)
    call_weights_us: dict[tuple[str, int], float] = collections.defaultdict(float)
    call_weighted_cnt: dict[tuple[str, int], int] = collections.defaultdict(int)
    bytes_by_call: dict[tuple[str, int], int] = {}

    for sc in bench.get("scenarios", []):
        if int(sc.get("rank", 0)) != 0:
            continue
        pname = sc["program"]
        weight = int(sc["scenario"].get("weight", 1))
        calls = manifest["programs"][pname]["calls"]
        for c_meas in sc.get("calls", []):
            idx = int(c_meas["index"])
            us = float(c_meas["in_program"]["stats"]["p50"])
            w_us = us * weight
            op = c_meas["op"]
            op_us[op] += w_us
            call_weights_us[(pname, idx)] += w_us
            call_weighted_cnt[(pname, idx)] += weight
            mv_bytes = estimate_call_bytes(manifest, calls[idx], sc["scenario"], sc.get("vars", {}))
            bytes_by_call[(pname, idx)] = max(bytes_by_call.get((pname, idx), 0), mv_bytes)
            op_bytes_us[op].append((mv_bytes, us))

    if total_cost_us <= 0.0:
        total_cost_us = sum(op_us.values())

    hotspots = []
    for op, w_us in sorted(op_us.items(), key=lambda kv: (-kv[1], kv[0])):
        samples = op_bytes_us[op]
        tot_b = sum(b for b, _ in samples)
        tot_t = sum(u for _, u in samples)
        eff_bw = (tot_b / (tot_t * 1e3)) if tot_t > 0 else 0.0
        hotspots.append({
            "op": op,
            "share_pct": round(w_us / max(total_cost_us, 1e-9) * 100.0, 2),
            "eff_bw_gbs": round(eff_bw, 1),
            "bw_util": round(eff_bw / peak_bw, 3),
        })

    fusions = detect_fusion_candidates(manifest, call_weights_us, total_cost_us, bytes_by_call, call_weighted_cnt, peak_bw)
    lanes = analyze_cpm_lanes(manifest, bench, peak_bw)
    err = trace_test_failure(manifest, test_report) if test_report else None

    card: dict[str, Any] = {
        "model": manifest.get("model"),
        "peak_bw_gbs": peak_bw,
        "cost_us": round(total_cost_us, 1),
        "hotspots": hotspots[:5],
        "fusion_candidates": fusions[:4],
        "lane_candidates": lanes[:4],
        "error_trace": err,
    }

    # Strictly enforce < max_bytes budget without dropping core diagnostic structure.
    for limit in (4, 3, 2, 1):
        encoded = json.dumps(card, separators=(",", ":"), sort_keys=True)
        if len(encoded.encode("utf-8")) < max_bytes:
            return card
        card["hotspots"] = hotspots[:limit]
        card["fusion_candidates"] = fusions[: max(1, limit - 1)]
        card["lane_candidates"] = lanes[: max(1, limit - 1)]
    return card


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=pathlib.Path)
    ap.add_argument("--bench", required=True, type=pathlib.Path)
    ap.add_argument("--test", type=pathlib.Path)
    ap.add_argument("--peak-bw-gbs", type=float)
    ap.add_argument("--max-bytes", type=int, default=2048)
    ap.add_argument("--json", dest="out_json")
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text())
    bench = json.loads(args.bench.read_text())
    test_rep = json.loads(args.test.read_text()) if args.test else None
    card = build_summary_card(
        manifest,
        bench,
        test_report=test_rep,
        peak_bw_gbs=args.peak_bw_gbs,
        max_bytes=args.max_bytes,
    )
    compact = json.dumps(card, indent=2, sort_keys=True)
    if args.out_json:
        out = pathlib.Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(card, separators=(",", ":"), sort_keys=True) + "\n")
    print(compact)
    return 0


if __name__ == "__main__":
    sys.exit(main())
