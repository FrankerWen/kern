#!/usr/bin/env python3
"""Extract exact span I/O contracts and standalone verifiable harnesses.

Uses resource liveness (mirroring `crates/kern-manifest/src/cut.rs` and
`crates/kern-test/src/diff.rs::frontier_inputs`) so Agents can develop and
benchmark new fused `.cubin` kernels or generator changes in isolation.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

from apply_delta import _call_touches
from kern_manifest import _order


def _touches_rw(manifest: dict[str, Any], call: dict[str, Any]) -> dict[str, set[tuple[str, str]]]:
    """Return read/write resource sets matching `apply_delta._call_touches`."""
    reads: set[tuple[str, str]] = set()
    writes: set[tuple[str, str]] = set()
    op = manifest["ops"][call["op"]]
    for arg, p_str in zip(call.get("args", []), op.get("params", [])):
        parts = str(p_str).strip().split(None, 1)
        d = parts[0] if len(parts) == 2 and parts[0] in ("in", "out", "inout") else "scalar"
        res = None
        if isinstance(arg, dict) and "buf" in arg:
            res = ("buf", arg["buf"])
        elif isinstance(arg, dict) and "state" in arg:
            res = ("state", arg["state"])
        if res is None:
            continue
        if d in ("in", "inout"):
            reads.add(res)
        if d in ("out", "inout"):
            writes.add(res)
    for res, w in _call_touches(manifest, call):
        if res[0] == "scratch":
            reads.add(res)
            if w:
                writes.add(res)
    return {"reads": reads, "writes": writes}


def extract_span_contract(
    manifest: dict[str, Any],
    program_name: str,
    start: int,
    end: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute span frontier inputs, live outputs, dead internals, and standalone harness."""
    programs = manifest.get("programs", {})
    if program_name not in programs:
        raise ValueError(f"manifest has no program `{program_name}`")
    prog = programs[program_name]
    calls = prog["calls"]
    if not (0 <= start < end <= len(calls)):
        raise ValueError(f"span [{start}..{end}) out of bounds for `{program_name}` ({len(calls)} calls)")

    buffers = manifest.get("buffers", {})
    res_list = [_touches_rw(manifest, c) for c in calls]

    # Collect everything read after `end` in program order before an unconditional overwrite.
    live_after: set[tuple[str, str]] = set()
    for bname, binfo in buffers.items():
        if binfo.get("kind") in ("output", "carry"):
            live_after.add(("buf", bname))
    for k in range(len(calls) - 1, end - 1, -1):
        rk = res_list[k]
        live_after = (live_after - rk["writes"]) | rk["reads"]
    for sname in manifest.get("states", {}):
        # Any state written inside the span remains part of persistent program state.
        if any(("state", sname) in res_list[i]["writes"] for i in range(start, end)):
            live_after.add(("state", sname))

    written_in_span: set[tuple[str, str]] = set()
    read_in_span: set[tuple[str, str]] = set()
    frontier_inputs: set[tuple[str, str]] = set()
    for i in range(start, end):
        ri = res_list[i]
        for res in ri["reads"]:
            read_in_span.add(res)
            if res not in written_in_span:
                frontier_inputs.add(res)
        written_in_span |= ri["writes"]

    live_outputs = (written_in_span & live_after) | (
        written_in_span & {("buf", b) for b, bi in buffers.items() if bi.get("kind") == "output"}
    )
    dead_internals = written_in_span - live_outputs - {("scratch", c["op"]) for c in calls[start:end]}

    needed_ops = sorted({calls[i]["op"] for i in range(start, end)})
    needed_mods: set[str] = set()
    vars_used: set[str] = set()
    for oname in needed_ops:
        op = manifest["ops"][oname]
        for launch in op.get("impl", {}).get("launches", []):
            if "module" in launch:
                needed_mods.add(launch["module"])
            for g in launch.get("grid", []):
                if isinstance(g, str):
                    vars_used.add(g)
                elif isinstance(g, dict):
                    vars_used |= _collect_vars(g)
            sm = launch.get("shared_mem")
            if isinstance(sm, str):
                vars_used.add(sm)
            elif isinstance(sm, dict):
                vars_used |= _collect_vars(sm)

    span_bufs = sorted({name for kind, name in (frontier_inputs | live_outputs | dead_internals | written_in_span | read_in_span) if kind == "buf"})
    span_states = sorted({name for kind, name in (frontier_inputs | live_outputs | written_in_span | read_in_span) if kind == "state"})

    harness_bufs: dict[str, Any] = {}
    for bname in span_bufs:
        b = json.loads(json.dumps(buffers[bname]))
        for d in b.get("shape", []):
            if isinstance(d, str):
                vars_used.add(d)
        is_in = ("buf", bname) in frontier_inputs
        is_out = ("buf", bname) in live_outputs
        if b.get("kind") in ("workspace", "carry"):
            if is_in and is_out:
                b["kind"] = "carry"
            elif is_in:
                b["kind"] = "input"
                b.pop("domain", None)
            elif is_out:
                b["kind"] = "output"
        elif b.get("kind") == "weight":
            # Keep standalone harness self-contained without checkpoint binding requirements.
            b["kind"] = "input"
            b.pop("bind", None)
        harness_bufs[bname] = _order(b, ["dtype", "shape", "kind", "fill", "domain"])

    for i in range(start, end):
        for a in calls[i].get("args", []):
            if isinstance(a, dict) and "var" in a:
                vars_used.add(a["var"])

    # Drop serving `axis` annotations in standalone non-serving harness vars.
    harness_vars = {
        vn: {k: v for k, v in manifest["vars"][vn].items() if k != "axis"}
        for vn in sorted(vars_used)
        if vn in manifest.get("vars", {})
    }
    harness_states = {sn: manifest["states"][sn] for sn in span_states}
    harness_ops = {on: manifest["ops"][on] for on in needed_ops}
    harness_mods = {mn: manifest["modules"][mn] for mn in sorted(needed_mods) if mn in manifest.get("modules", {})}

    span_calls = json.loads(json.dumps(calls[start:end]))
    # Reset cross-boundary `lane` / `after` inside extracted sub-slice.
    for c in span_calls:
        c.pop("lane", None)
        c.pop("after", None)

    # Standalone span harness omits serving `batch` contract so `kern verify`
    # treats it as a pure kernel-test program without requiring serving fills.
    harness_prog: dict[str, Any] = {"calls": span_calls}

    harness = {
        "schema_version": manifest.get("schema_version", 7),
        "model": f"{manifest.get('model', 'span')}-{program_name}-{start}-{end}",
        "vars": harness_vars,
        "states": harness_states,
        "buffers": harness_bufs,
        "modules": harness_mods,
        "ops": harness_ops,
        "programs": {program_name: harness_prog},
    }

    contract = {
        "source_model": manifest.get("model"),
        "program": program_name,
        "span": [start, end],
        "ops": [calls[i]["op"] for i in range(start, end)],
        "labels": [calls[i].get("label") for i in range(start, end)],
        "frontier_inputs": sorted(f"{k}:{n}" for k, n in frontier_inputs),
        "live_outputs": sorted(f"{k}:{n}" for k, n in live_outputs),
        "dead_internals": sorted(f"{k}:{n}" for k, n in dead_internals),
        "vars": sorted(harness_vars),
    }
    return contract, _order(harness, ["schema_version", "model", "vars", "states", "buffers", "modules", "ops", "programs"])


def _collect_vars(expr: Any) -> set[str]:
    out: set[str] = set()
    if isinstance(expr, str):
        out.add(expr)
    elif isinstance(expr, list):
        for item in expr:
            out |= _collect_vars(item)
    elif isinstance(expr, dict):
        for v in expr.values():
            out |= _collect_vars(v)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True, type=pathlib.Path)
    ap.add_argument("--program", required=True)
    ap.add_argument("--start", required=True, type=int)
    ap.add_argument("--end", required=True, type=int)
    ap.add_argument("--out-contract", type=pathlib.Path)
    ap.add_argument("--out-harness", type=pathlib.Path)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text())
    contract, harness = extract_span_contract(manifest, args.program, args.start, args.end)
    if args.out_contract:
        args.out_contract.parent.mkdir(parents=True, exist_ok=True)
        args.out_contract.write_text(json.dumps(contract, indent=2, sort_keys=True) + "\n")
    if args.out_harness:
        args.out_harness.parent.mkdir(parents=True, exist_ok=True)
        args.out_harness.write_text(json.dumps(harness, indent=2) + "\n")
    print(json.dumps(contract, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
