#!/usr/bin/env python3
"""Append-only experiment ledger and combinatorial real-GPU confirm loop.

Consumes `delta.json` provenance, real `kern bench` JSON reports, and
optional `kern test` reports without any offline simulator:
1. `record`: enforces perturbation redline (`<= 10%`), long-context boundary
   coverage (`>= 0.5 * manifest_max_tokens`), and numerical gate (`pass=true`),
   appending one canonical line per attempt with per-program and per-scenario
   `delta_us`.
2. `digest`: emits a `< 1 KB` anti-repeat summary of winners and dead-ends.
3. `confirm-eval`: compares predicted additive savings against combined
   real-GPU `kern bench` measurements per program and automatically emits
   regime-scoped pruned deltas when passes antagonize.
"""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import pathlib
import sys
from typing import Any


def _program_costs(bench: dict[str, Any]) -> tuple[float, dict[str, float], dict[str, float]]:
    """Extract total weighted cost, per-program weighted costs, and per-scenario p50."""
    by_sid: dict[str, dict[str, Any]] = {}
    for sc in bench.get("scenarios", []):
        sid = sc["scenario"]["id"]
        p50 = float(sc["graph"]["stats"]["p50"])
        if sid not in by_sid or p50 > by_sid[sid]["p50"]:
            by_sid[sid] = {"program": sc["program"], "weight": int(sc["scenario"].get("weight", 1)), "p50": p50}

    prog_us: dict[str, float] = collections.defaultdict(float)
    scen_us: dict[str, float] = {}
    total = 0.0
    for sid, info in sorted(by_sid.items()):
        w_us = info["p50"] * info["weight"]
        prog_us[info["program"]] += w_us
        scen_us[sid] = round(w_us, 3)
        total += w_us
    cost_obj = bench.get("cost") or {}
    if isinstance(cost_obj.get("total_us"), (int, float)) and cost_obj["total_us"] > 0 and total == 0:
        total = float(cost_obj["total_us"])
    return total, {k: round(v, 3) for k, v in sorted(prog_us.items())}, scen_us


def _max_bench_or_test_tokens(bench: dict[str, Any], test_rep: dict[str, Any] | None) -> int:
    peak = 0
    for sc in bench.get("scenarios", []):
        s0 = sc.get("scenario", {})
        g = int(s0.get("groups", 1))
        r = int(s0.get("rows", 1))
        v_tok = int(sc.get("vars", {}).get("tokens", g * r))
        peak = max(peak, v_tok, g * r)
    if test_rep:
        for sw in test_rep.get("summary", {}).get("perf", {}).get("sweep", []):
            peak = max(peak, int(sw.get("rows", 0)))
    return peak


def _manifest_max_rows_token(manifest: dict[str, Any] | None) -> int:
    if not manifest:
        return 0
    for v in manifest.get("vars", {}).values():
        if v.get("axis") == "rows" and isinstance(v.get("max"), int):
            return int(v["max"])
    return 0


from trace_audit import audit_bench_report


def _bench_perturbation_check(bench: dict[str, Any], max_perturbation: float) -> tuple[bool, float, list[str]]:
    """Check measurement stability via CV, block medians, and trace_audit telemetry."""
    audit = audit_bench_report(bench, max_perturbation=max_perturbation)
    tags = sorted({t for s in audit.get("scenarios", []) for t in s.get("tags", [])})
    worst = float(audit.get("max_scenario_perturbation_pct", 0.0))
    for sc in bench.get("scenarios", []):
        stats = sc.get("graph", {}).get("stats", {})
        p50 = float(stats.get("p50", 0.0))
        bm = [float(x) for x in stats.get("block_medians", [])]
        if p50 > 0.0 and len(bm) >= 2:
            worst = max(worst, abs(bm[-1] - bm[0]) / p50)
        worst = max(worst, float(stats.get("cv", 0.0)))
    ok = audit.get("admissible", True) and worst <= max_perturbation
    return ok, round(worst, 4), tags


def record_entry(
    *,
    pass_id: str,
    delta_bytes: bytes,
    delta: dict[str, Any],
    base_bench: dict[str, Any],
    cand_bench: dict[str, Any],
    test_report: dict[str, Any] | None = None,
    cand_manifest: dict[str, Any] | None = None,
    max_perturbation: float = 0.10,
    require_max_ctx: bool = False,
) -> dict[str, Any]:
    """Evaluate gates and construct one deterministic ledger JSONL record."""
    base_total, base_progs, base_scens = _program_costs(base_bench)
    cand_total, cand_progs, cand_scens = _program_costs(cand_bench)

    common_progs = sorted(set(base_progs) & set(cand_progs))
    prog_deltas = {p: round(cand_progs[p] - base_progs[p], 3) for p in common_progs}
    common_scens = sorted(set(base_scens) & set(cand_scens))
    scen_deltas_pct = {
        s: round((cand_scens[s] - base_scens[s]) / max(base_scens[s], 1e-9), 4)
        for s in common_scens
    }
    worst_sid, worst_pct = (
        max(scen_deltas_pct.items(), key=lambda kv: kv[1])
        if scen_deltas_pct
        else ("none", 0.0)
    )
    total_delta_us = round(cand_total - base_total, 3)
    total_delta_pct = round(total_delta_us / max(base_total, 1e-9), 4)

    healthy, worst_instability, audit_tags = _bench_perturbation_check(cand_bench, max_perturbation)
    failure_reason = None
    if not healthy:
        failure_reason = f"PERTURBED_MEASUREMENT ({worst_instability:.3f} > {max_perturbation:.3f})"
    elif require_max_ctx and cand_manifest is not None:
        bound = _manifest_max_rows_token(cand_manifest)
        seen = _max_bench_or_test_tokens(cand_bench, test_report)
        if bound > 0 and seen < 0.5 * bound:
            failure_reason = f"MISSING_LONG_CONTEXT_GATE (max tested {seen} < 50% of bound {bound})"
    if failure_reason is None and test_report is not None:
        verdict_obj = test_report.get("summary", {}).get("verdict", {})
        if not verdict_obj.get("pass", False):
            failure_reason = f"NUMERICAL_FAIL: {verdict_obj.get('summary', 'failed')}"
    if failure_reason is None and total_delta_us >= 0.0:
        failure_reason = f"NO_NET_GAIN (delta={total_delta_us:+.1f} us)"

    return {
        "pass_id": pass_id,
        "delta_sha256": hashlib.sha256(delta_bytes).hexdigest()[:16],
        "manifest_sha256": str(cand_bench.get("manifest_sha256", ""))[:16],
        "base_manifest_sha256": str(base_bench.get("manifest_sha256", ""))[:16],
        "ops_touched": sorted(delta.get("ops", {}).keys()),
        "edit_kinds": [e.get("kind") for e in delta.get("edits", [])],
        "audit_tags": audit_tags,
        "base_cost_us": round(base_total, 3),
        "cand_cost_us": round(cand_total, 3),
        "total_delta_us": total_delta_us,
        "total_delta_pct": total_delta_pct,
        "program_deltas_us": prog_deltas,
        "worst_regression": {"scenario": worst_sid, "delta_pct": worst_pct},
        "verdict": "ACCEPTED" if failure_reason is None else "REJECTED",
        "failure_reason": failure_reason,
    }


def load_ledger(path: pathlib.Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]


def build_digest(entries: list[dict[str, Any]], max_bytes: int = 1024) -> dict[str, Any]:
    """Produce compact < 1 KB anti-repeat summary of winners and dead-ends."""
    accepted = [
        {
            "id": e["pass_id"],
            "delta_pct": round(e["total_delta_pct"] * 100.0, 2),
            "delta_us": round(e["total_delta_us"], 1),
            "progs": {p: round(v, 1) for p, v in e.get("program_deltas_us", {}).items()},
        }
        for e in entries
        if e.get("verdict") == "ACCEPTED"
    ]
    rejected = [
        {
            "id": e["pass_id"],
            "delta_pct": round(e["total_delta_pct"] * 100.0, 2),
            "reason": str(e.get("failure_reason", ""))[:64],
        }
        for e in entries
        if e.get("verdict") != "ACCEPTED"
    ]
    accepted.sort(key=lambda x: x["delta_us"])
    digest = {
        "runs": len(entries),
        "accepted": accepted[:5],
        "rejected_dead_ends": rejected[-5:],
    }
    for cap in (4, 3, 2, 1):
        if len(json.dumps(digest, separators=(",", ":"), sort_keys=True).encode("utf-8")) < max_bytes:
            return digest
        digest["accepted"] = accepted[:cap]
        digest["rejected_dead_ends"] = rejected[-cap:]
    return digest


def evaluate_confirm(
    entries_by_id: dict[str, dict[str, Any]],
    pass_ids: list[str],
    deltas_by_id: dict[str, dict[str, Any]],
    base_bench: dict[str, Any],
    combo_bench: dict[str, Any],
    antagonism_ratio: float = 0.75,
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Compare additive vs measured combo gains and scope/prune antagonistic passes."""
    base_total, base_progs, _ = _program_costs(base_bench)
    combo_total, combo_progs, _ = _program_costs(combo_bench)
    measured_saving_total = base_total - combo_total

    predicted_saving_total = 0.0
    predicted_saving_by_prog: dict[str, float] = collections.defaultdict(float)
    for pid in pass_ids:
        ent = entries_by_id[pid]
        predicted_saving_total += -float(ent["total_delta_us"])
        for p, dus in ent.get("program_deltas_us", {}).items():
            predicted_saving_by_prog[p] += -float(dus)

    common_progs = sorted(set(base_progs) & set(combo_progs))
    measured_saving_by_prog = {p: base_progs[p] - combo_progs[p] for p in common_progs}

    antagonistic_progs = [
        p
        for p in common_progs
        if (predicted_saving_by_prog[p] > 0.0 and measured_saving_by_prog[p] < antagonism_ratio * predicted_saving_by_prog[p])
        or measured_saving_by_prog[p] < 0.0
    ]
    global_antagonism = (
        predicted_saving_total > 0.0
        and measured_saving_total < antagonism_ratio * predicted_saving_total
    )

    pruned_deltas: dict[str, dict[str, Any]] = {}
    pruning_actions: list[dict[str, Any]] = []
    lane_pids = [
        pid for pid in pass_ids if any(e.get("kind") == "schedule_lane" for e in deltas_by_id[pid].get("edits", []))
    ]
    # Also detect any schedule_lane pass with its own per-program regression masked by giant wins.
    any_masked_lane_regression = any(
        entries_by_id[pid].get("program_deltas_us", {}).get(p, 0.0) > 0.0
        for pid in lane_pids
        for edit in deltas_by_id[pid].get("edits", [])
        if edit.get("kind") == "schedule_lane"
        for p in (edit.get("programs") or common_progs)
    )
    if global_antagonism or antagonistic_progs or any_masked_lane_regression:
        for pid in pass_ids:
            d = copy.deepcopy(deltas_by_id[pid])
            ent = entries_by_id[pid]
            p_deltas = ent.get("program_deltas_us", {})
            bad_for_pass = [p for p in common_progs if p_deltas.get(p, 0.0) > 0.0]
            if pid in lane_pids:
                for p in antagonistic_progs:
                    if p not in bad_for_pass:
                        if measured_saving_by_prog.get(p, 0.0) < 0.0 or len(lane_pids) == 1:
                            bad_for_pass.append(p)
                        else:
                            weakest = max(lane_pids, key=lambda x: entries_by_id[x].get("program_deltas_us", {}).get(p, 0.0))
                            if weakest == pid:
                                bad_for_pass.append(p)

            kept_edits = []
            for edit in d.get("edits", []):
                if edit.get("kind") == "schedule_lane":
                    orig_progs = list(edit.get("programs") or common_progs)
                    scoped = [p for p in orig_progs if p not in bad_for_pass and p_deltas.get(p, 0.0) < 0.0]
                    if scoped != orig_progs:
                        pruning_actions.append({
                            "pass_id": pid,
                            "edit_kind": "schedule_lane",
                            "from_programs": orig_progs,
                            "to_programs": scoped,
                        })
                    if scoped:
                        edit["programs"] = scoped
                        kept_edits.append(edit)
                else:
                    kept_edits.append(edit)
            d["edits"] = kept_edits
            if d.get("edits") or d.get("ops"):
                pruned_deltas[pid] = d
    else:
        for pid in pass_ids:
            pruned_deltas[pid] = copy.deepcopy(deltas_by_id[pid])

    verdict = "ANTAGONISTIC_PRUNED" if pruning_actions else ("SUB_ADDITIVE_WARN" if global_antagonism else "SYNERGISTIC_OR_ADDITIVE")
    report = {
        "verdict": verdict,
        "pass_ids": pass_ids,
        "base_cost_us": round(base_total, 2),
        "combo_cost_us": round(combo_total, 2),
        "predicted_saving_us": round(predicted_saving_total, 2),
        "measured_saving_us": round(measured_saving_total, 2),
        "per_program": {
            p: {
                "predicted_saving_us": round(predicted_saving_by_prog.get(p, 0.0), 2),
                "measured_saving_us": round(measured_saving_by_prog[p], 2),
            }
            for p in common_progs
        },
        "antagonistic_programs": antagonistic_progs,
        "pruning_actions": pruning_actions,
    }
    return report, pruned_deltas


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_rec = sub.add_parser("record", help="Gate and append one pass result to JSONL ledger.")
    p_rec.add_argument("--ledger", required=True, type=pathlib.Path)
    p_rec.add_argument("--pass-id", required=True)
    p_rec.add_argument("--delta", required=True, type=pathlib.Path)
    p_rec.add_argument("--base-bench", required=True, type=pathlib.Path)
    p_rec.add_argument("--cand-bench", required=True, type=pathlib.Path)
    p_rec.add_argument("--test-report", type=pathlib.Path)
    p_rec.add_argument("--manifest", type=pathlib.Path)
    p_rec.add_argument("--max-perturbation", type=float, default=0.10)
    p_rec.add_argument("--require-max-ctx", action="store_true")

    p_dig = sub.add_parser("digest", help="Emit <1 KB anti-repeat digest of ledger.")
    p_dig.add_argument("--ledger", required=True, type=pathlib.Path)
    p_dig.add_argument("--max-bytes", type=int, default=1024)

    p_ce = sub.add_parser("confirm-eval", help="Evaluate combo bench vs sum of parts and prune antagonistic scopes.")
    p_ce.add_argument("--ledger", required=True, type=pathlib.Path)
    p_ce.add_argument("--pass-ids", required=True, help="Comma-separated pass IDs in combination")
    p_ce.add_argument("--deltas", required=True, nargs="+", type=pathlib.Path)
    p_ce.add_argument("--base-bench", required=True, type=pathlib.Path)
    p_ce.add_argument("--combo-bench", required=True, type=pathlib.Path)
    p_ce.add_argument("--antagonism-ratio", type=float, default=0.75)
    p_ce.add_argument("--out-pruned-dir", type=pathlib.Path)
    p_ce.add_argument("--json", dest="out_json", type=pathlib.Path)

    args = ap.parse_args()
    if args.cmd == "record":
        d_bytes = args.delta.read_bytes()
        entry = record_entry(
            pass_id=args.pass_id,
            delta_bytes=d_bytes,
            delta=json.loads(d_bytes),
            base_bench=json.loads(args.base_bench.read_text()),
            cand_bench=json.loads(args.cand_bench.read_text()),
            test_report=json.loads(args.test_report.read_text()) if args.test_report else None,
            cand_manifest=json.loads(args.manifest.read_text()) if args.manifest else None,
            max_perturbation=args.max_perturbation,
            require_max_ctx=args.require_max_ctx,
        )
        args.ledger.parent.mkdir(parents=True, exist_ok=True)
        with args.ledger.open("a") as f:
            f.write(json.dumps(entry, separators=(",", ":"), sort_keys=True) + "\n")
        print(json.dumps(entry, indent=2, sort_keys=True))
        return 0

    if args.cmd == "digest":
        dig = build_digest(load_ledger(args.ledger), max_bytes=args.max_bytes)
        print(json.dumps(dig, indent=2, sort_keys=True))
        return 0

    if args.cmd == "confirm-eval":
        ids = [x.strip() for x in args.pass_ids.split(",") if x.strip()]
        if len(ids) != len(args.deltas):
            ap.error("--pass-ids count must match --deltas paths count")
        entries_by_id = {e["pass_id"]: e for e in load_ledger(args.ledger)}
        deltas_by_id = {pid: json.loads(dp.read_text()) for pid, dp in zip(ids, args.deltas)}
        rep, pruned = evaluate_confirm(
            entries_by_id,
            ids,
            deltas_by_id,
            json.loads(args.base_bench.read_text()),
            json.loads(args.combo_bench.read_text()),
            antagonism_ratio=args.antagonism_ratio,
        )
        if args.out_pruned_dir:
            args.out_pruned_dir.mkdir(parents=True, exist_ok=True)
            for pid, dobj in pruned.items():
                (args.out_pruned_dir / f"{pid}.pruned.json").write_text(json.dumps(dobj, indent=2) + "\n")
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n")
        print(json.dumps(rep, indent=2, sort_keys=True))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
