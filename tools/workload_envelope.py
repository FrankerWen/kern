#!/usr/bin/env python3
"""Ragged batch context skew, padding waste, and traffic drift envelope analyzer.

Reads `manifest.json` (`states`, `buffers`, `programs`), `workload.toml`,
`steps.parquet`, and `kern bench` JSON outputs without hardcoding model details.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import sys
import tomllib
from typing import Any

# Matches crates/kern-serve/src/scheduler.rs::BUCKETS.
SCHEDULER_BUCKETS: tuple[int, ...] = (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 640, 768, 1024)


def ceil_div(n: int, d: int) -> int:
    return (n + d - 1) // d if d > 0 else n


def next_pow2(n: int) -> int:
    if n <= 1:
        return max(1, n)
    return 1 << (n - 1).bit_length()


def scheduler_bucket(n: int, allowed_max: int | None = None) -> int:
    b = next((x for x in SCHEDULER_BUCKETS if x >= n), n)
    if allowed_max is not None and allowed_max > 0:
        return min(b, allowed_max)
    return b


def manifest_geometry(manifest: dict[str, Any]) -> dict[str, Any]:
    """Infer page_unit and max decode groups directly from manifest declarations."""
    page_unit = 1
    for buf in manifest.get("buffers", {}).values():
        dom = buf.get("domain") or {}
        if isinstance(dom, dict) and "stride" in dom and isinstance(dom["stride"], int):
            if "index_into" in dom and dom["index_into"] in manifest.get("states", {}):
                st = manifest["states"][dom["index_into"]]
                if "bytes_per_token" in st and dom["stride"] > 0:
                    page_unit = max(page_unit, int(dom["stride"]))

    decode_max_groups = None
    for prog in manifest.get("programs", {}).values():
        batch = prog.get("batch")
        if batch and isinstance(batch.get("rows"), int):
            g = int(batch["groups"])
            decode_max_groups = g if decode_max_groups is None else max(decode_max_groups, g)
    return {"page_unit": page_unit, "decode_max_groups": decode_max_groups}


def context_moments(lengths: list[int]) -> dict[str, float]:
    """Compute linear (mean), quadratic/RMS, and tail (max) context moments."""
    if not lengths:
        return {"l_mean": 0.0, "l_rms": 0.0, "l_max": 0.0, "imbalance": 1.0}
    b = len(lengths)
    l_mean = sum(lengths) / b
    l_rms = math.sqrt(sum(x * x for x in lengths) / b)
    l_max = float(max(lengths))
    imbalance = l_max / max(l_mean, 1.0)
    return {
        "l_mean": round(l_mean, 3),
        "l_rms": round(l_rms, 3),
        "l_max": round(l_max, 3),
        "imbalance": round(imbalance, 4),
    }


def _expand_workload_toml(text: str) -> list[dict[str, Any]]:
    data = tomllib.loads(text)
    entries: list[dict[str, Any]] = []
    for sw in data.get("sweep", []):
        groups_list = sw.get("groups", [1])
        weight = int(sw.get("weight", 1))
        is_chunk = "chunk" in sw and len(sw.get("chunk", [])) > 0
        rows_list = sw.get("chunk", []) if is_chunk else sw.get("rows", [])
        kind = "chunk" if is_chunk else "step"
        for g in groups_list:
            for r in rows_list:
                for ctx in sw.get("context", [0]):
                    if isinstance(ctx, list):
                        if len(ctx) != g:
                            continue
                        lengths = [int(x) for x in ctx]
                    else:
                        lengths = [int(ctx)] * int(g)
                    entries.append({
                        "kind": kind,
                        "groups": int(g),
                        "rows": int(r),
                        "contexts": lengths,
                        "weight": weight,
                    })
    return entries


def _parse_vars(vars_str: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for part in str(vars_str).split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = int(v.strip())
    return out


def _entries_from_steps(manifest: dict[str, Any], steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    progs = manifest.get("programs", {})
    groups_var = "seqs"
    rows_var = "tokens"
    for name, info in manifest.get("vars", {}).items():
        if info.get("axis") == "groups":
            groups_var = name
        elif info.get("axis") == "rows":
            rows_var = name

    entries: list[dict[str, Any]] = []
    for st in steps:
        pname = st.get("program", "")
        prog = progs.get(pname)
        if not prog or not prog.get("batch"):
            continue
        batch = prog["batch"]
        v = _parse_vars(st.get("vars", ""))
        g = int(v.get(groups_var, batch["groups"]))
        if isinstance(batch["rows"], int):
            kind = "step"
            r = int(batch["rows"])
            own = g * r
        else:
            kind = "chunk"
            fed = int(v.get(rows_var, 1))
            r = max(1, (fed + g // 2) // max(g, 1))
            own = fed
        kv_sum = int(st["kv"]) if st.get("kv") is not None else own
        mean_ctx = max(0, (kv_sum - own) // max(g, 1))
        entries.append({
            "kind": kind,
            "groups": g,
            "rows": r,
            "contexts": [mean_ctx] * g,
            "weight": 1,
        })
    return entries


def analyze_entries(manifest: dict[str, Any], entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Quantify ragged context moments and bucket/page padding waste."""
    geom = manifest_geometry(manifest)
    page_unit = geom["page_unit"]
    decode_max_g = geom["decode_max_groups"]

    weighted_steps = 0
    total_active_seqs = 0
    total_bucket_slots = 0
    total_used_tokens = 0
    total_paged_tokens = 0
    per_entry: list[dict[str, Any]] = []

    for e in entries:
        w = int(e["weight"])
        g = int(e["groups"])
        r = int(e["rows"])
        ctxs = e["contexts"]
        mom = context_moments(ctxs)

        b_slots = scheduler_bucket(g, decode_max_g) if e["kind"] == "step" else g
        used_tok = sum(c + r for c in ctxs)
        paged_tok = sum(ceil_div(c + r, page_unit) * page_unit for c in ctxs)
        page_waste = (paged_tok - used_tok) / float(paged_tok) if paged_tok > 0 else 0.0
        bucket_waste = (b_slots - g) / float(b_slots) if b_slots > 0 else 0.0

        weighted_steps += w
        total_active_seqs += w * g
        total_bucket_slots += w * b_slots
        total_used_tokens += w * used_tok
        total_paged_tokens += w * paged_tok

        per_entry.append({
            "kind": e["kind"],
            "groups": g,
            "bucket_groups": b_slots,
            "rows": r,
            "weight": w,
            **mom,
            "bucket_row_waste_ratio": round(bucket_waste, 4),
            "page_tail_waste_ratio": round(page_waste, 4),
        })

    return {
        "manifest": manifest.get("model"),
        "page_unit": page_unit,
        "decode_max_groups": decode_max_g,
        "weighted_calls": weighted_steps,
        "bucket_row_waste_ratio": round((total_bucket_slots - total_active_seqs) / max(float(total_bucket_slots), 1.0), 4),
        "page_tail_waste_ratio": round((total_paged_tokens - total_used_tokens) / max(float(total_paged_tokens), 1.0), 4),
        "max_imbalance": max((x["imbalance"] for x in per_entry), default=1.0),
        "entries": per_entry,
    }


def _canonical_bucket(e: dict[str, Any]) -> tuple[str, int, int, int]:
    avg_kv = int(round(sum(e["contexts"]) / max(len(e["contexts"]), 1)))
    kv_b = next_pow2(max(avg_kv, 1)) if avg_kv > 0 else 0
    r_b = int(e["rows"]) if e["kind"] == "step" else next_pow2(max(int(e["rows"]), 1))
    g_b = next_pow2(max(int(e["groups"]), 1))
    return (str(e["kind"]), g_b, r_b, kv_b)


def _weighted_dist(entries: list[dict[str, Any]]) -> tuple[dict[tuple[str, int, int, int], float], float, float]:
    counts: dict[tuple[str, int, int, int], float] = collections.defaultdict(float)
    total_w = 0.0
    weighted_ctx = 0.0
    for e in entries:
        w = float(e["weight"])
        b = _canonical_bucket(e)
        counts[b] += w
        total_w += w
        mean_c = sum(e["contexts"]) / max(len(e["contexts"]), 1)
        weighted_ctx += w * mean_c
    dist = {k: v / total_w for k, v in counts.items()} if total_w > 0 else {}
    return dist, total_w, (weighted_ctx / total_w if total_w > 0 else 0.0)


def _bench_price_map(bench: dict[str, Any]) -> dict[tuple[str, int, int, int], list[tuple[int, float]]]:
    prices: dict[tuple[str, int, int, int], list[tuple[int, float]]] = collections.defaultdict(list)
    by_sid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for sc in bench.get("scenarios", []):
        by_sid[sc["scenario"]["id"]].append(sc)
    for sid, ranks in by_sid.items():
        s0 = ranks[0]["scenario"]
        us = max(float(r["graph"]["stats"]["p50"]) for r in ranks)
        kind = "chunk" if s0.get("chunk") else "step"
        ctxs = s0.get("context", [0])
        avg_kv = int(round(sum(ctxs) / max(len(ctxs), 1)))
        kv_b = next_pow2(max(avg_kv, 1)) if avg_kv > 0 else 0
        r_b = int(s0["rows"]) if kind == "step" else next_pow2(max(int(s0["rows"]), 1))
        g_b = next_pow2(max(int(s0["groups"]), 1))
        prices[(kind, g_b, r_b, kv_b)].append((avg_kv, us))
    return prices


def _estimate_cost(
    entries: list[dict[str, Any]],
    price_map: dict[tuple[str, int, int, int], list[tuple[int, float]]],
) -> tuple[float, float]:
    total_us = 0.0
    unmeasured_w = 0.0
    total_w = 0.0
    for e in entries:
        w = float(e["weight"])
        total_w += w
        key = _canonical_bucket(e)
        cands = price_map.get(key)
        if not cands:
            unmeasured_w += w
            continue
        avg_kv = sum(e["contexts"]) / max(len(e["contexts"]), 1)
        _, us = min(cands, key=lambda kv_us: abs(kv_us[0] - avg_kv))
        total_us += w * us
    return total_us, (unmeasured_w / total_w if total_w > 0 else 0.0)


def compute_drift_envelope(
    manifest: dict[str, Any],
    base_entries: list[dict[str, Any]],
    curr_entries: list[dict[str, Any]],
    bench: dict[str, Any] | None = None,
    tv_threshold: float = 0.15,
    unmeasured_threshold: float = 0.05,
) -> dict[str, Any]:
    """Compare traffic distributions and flag benchmark validity drift."""
    p_dist, base_w, base_ctx = _weighted_dist(base_entries)
    q_dist, curr_w, curr_ctx = _weighted_dist(curr_entries)
    all_keys = sorted(set(p_dist) | set(q_dist))
    tv_distance = 0.5 * sum(abs(p_dist.get(k, 0.0) - q_dist.get(k, 0.0)) for k in all_keys)
    ctx_shift = (curr_ctx - base_ctx) / max(base_ctx, 1.0)

    unmeasured_share = 0.0
    repriced_cost_ratio = None
    if bench:
        pm = _bench_price_map(bench)
        c0, _ = _estimate_cost(base_entries, pm)
        c1, unmeasured_share = _estimate_cost(curr_entries, pm)
        mean_c0 = c0 / max(base_w, 1.0)
        mean_c1 = c1 / max(curr_w * max(1.0 - unmeasured_share, 1e-9), 1.0)
        repriced_cost_ratio = round(mean_c1 / max(mean_c0, 1e-9), 4) if mean_c0 > 0 else None

    alert = tv_distance > tv_threshold or unmeasured_share > unmeasured_threshold
    return {
        "manifest": manifest.get("model"),
        "verdict": "DRIFT_ALERT" if alert else "STABLE",
        "tv_distance": round(tv_distance, 4),
        "tv_threshold": tv_threshold,
        "base_mean_context": round(base_ctx, 2),
        "curr_mean_context": round(curr_ctx, 2),
        "mean_context_shift_pct": round(ctx_shift, 4),
        "unmeasured_weight_share": round(unmeasured_share, 4),
        "repriced_cost_ratio": repriced_cost_ratio,
        "top_shifted_buckets": [
            {
                "bucket": f"{k[0]}:g<={k[1]},r={k[2]},kv<={k[3]}",
                "base_share": round(p_dist.get(k, 0.0), 4),
                "curr_share": round(q_dist.get(k, 0.0), 4),
                "delta": round(q_dist.get(k, 0.0) - p_dist.get(k, 0.0), 4),
            }
            for k in sorted(all_keys, key=lambda x: -abs(q_dist.get(x, 0.0) - p_dist.get(x, 0.0)))[:6]
        ],
    }


def emit_ragged_probe_toml(samples: int = 24, seed: int = 24301) -> str:
    """Emit iso-KV-sum Uniform vs Ragged `kern bench` workload TOML."""
    return f"""samples = {samples}
seed = {seed}

# Iso-KV-sum (2048 tokens across 4 sequences): uniform 512 vs 3.5x tail skew [64, 64, 128, 1792]
[[sweep]]
groups = [4]
rows = [1]
context = [512, [64, 64, 128, 1792]]

# Iso-KV-sum (4096 tokens across 4 sequences): uniform 1024 vs 3.56x tail skew [64, 128, 256, 3648]
[[sweep]]
groups = [4]
rows = [1]
context = [1024, [64, 128, 256, 3648]]
"""


def _load_entries(manifest: dict[str, Any], path: pathlib.Path) -> list[dict[str, Any]]:
    if path.suffix == ".toml":
        return _expand_workload_toml(path.read_text())
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        return _entries_from_steps(manifest, pq.read_table(path).to_pylist())
    raise ValueError(f"unsupported workload/trace file: {path}")


def _emit(data: dict[str, Any], out_json: str | None) -> None:
    text = json.dumps(data, indent=2, sort_keys=True)
    if out_json:
        p = pathlib.Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text + "\n")
    print(text)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_an = sub.add_parser("analyze", help="Quantify ragged effective context and padding waste.")
    p_an.add_argument("--manifest", required=True, type=pathlib.Path)
    p_an.add_argument("--workload", type=pathlib.Path)
    p_an.add_argument("--steps", type=pathlib.Path)
    p_an.add_argument("--json", dest="out_json")

    p_dr = sub.add_parser("drift", help="Compare traffic drift between baseline and current workloads/traces.")
    p_dr.add_argument("--manifest", required=True, type=pathlib.Path)
    p_dr.add_argument("--base", required=True, type=pathlib.Path)
    p_dr.add_argument("--curr", required=True, type=pathlib.Path)
    p_dr.add_argument("--bench", type=pathlib.Path)
    p_dr.add_argument("--tv-threshold", type=float, default=0.15)
    p_dr.add_argument("--json", dest="out_json")

    p_em = sub.add_parser("emit-ragged-probe", help="Emit iso-KV-sum Uniform vs Ragged probe TOML.")
    p_em.add_argument("--out", required=True, type=pathlib.Path)
    p_em.add_argument("--samples", type=int, default=24)

    args = ap.parse_args()
    if args.cmd == "emit-ragged-probe":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(emit_ragged_probe_toml(samples=args.samples))
        print(f"wrote {args.out}")
        return 0

    manifest = json.loads(args.manifest.read_text())
    if args.cmd == "analyze":
        src = args.workload or args.steps
        if not src:
            ap.error("analyze requires --workload or --steps")
        entries = _load_entries(manifest, src)
        _emit(analyze_entries(manifest, entries), args.out_json)
        return 0

    if args.cmd == "drift":
        b_entries = _load_entries(manifest, args.base)
        c_entries = _load_entries(manifest, args.curr)
        bench = json.loads(args.bench.read_text()) if args.bench else None
        _emit(compute_drift_envelope(manifest, b_entries, c_entries, bench, tv_threshold=args.tv_threshold), args.out_json)
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
