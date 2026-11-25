#!/usr/bin/env python3
"""Transactional external GraphDelta (`delta.json`) patcher and composer.

Superset of `crates/kern-manifest/src/candidate.rs::Candidate`:
- `modules` and `ops` follow Candidate splicing (content-addressed module
  adoption + unused module/op GC + matching op-interface replacement).
- `edits` apply structural graph rewrites on `programs[*].calls` under strict
  fail-closed preconditions:
  - `replace_span`: matches local op sequences, proves dead-intermediate
    buffers have no escape, preserves boundary carry/workspace names so
    `kern test` span alignment stays isolated, and checks op param types.
  - `schedule_lane`: moves independent calls to a side lane (`lane >= 1`),
    optionally hoists to the fork point right after its latest dependency so
    stream execution truly overlaps the main lane, joins before consumers,
    strips unsafe `pdl: true` on join points, and runs exact `lanes.rs`
    vector-clock race validation.
"""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import pathlib
import re
import sys
from typing import Any

from kern_manifest import _order


def _param_dir_and_kind(param: str) -> tuple[str, str]:
    parts = str(param).strip().split(None, 1)
    if len(parts) == 2 and parts[0] in ("in", "out", "inout"):
        return parts[0], parts[1]
    return "scalar", str(param)


def _arg_matches_param(arg: Any, param: str) -> bool:
    _, kind = _param_dir_and_kind(param)
    if not isinstance(arg, dict):
        return False
    if kind.startswith("buffer"):
        return "buf" in arg
    if kind == "state":
        return "state" in arg
    return any(k in arg for k in ("i32", "i64", "f32", "u8", "var", "expr", "rank"))


def _peer_targets(manifest: dict[str, Any]) -> set[str]:
    targets: set[str] = set()
    for b in manifest.get("buffers", {}).values():
        of = b.get("of")
        if isinstance(of, str):
            targets.add(of)
        elif isinstance(of, dict):
            if "buf" in of:
                targets.add(of["buf"])
            if "state" in of:
                targets.add(of["state"])
    return targets


def _call_touches(manifest: dict[str, Any], call: dict[str, Any]) -> list[tuple[tuple[str, str], bool]]:
    """Mirror `crates/kern-manifest/src/lanes.rs::touches`."""
    op = manifest.get("ops", {}).get(call["op"])
    if not op:
        return []
    acc: dict[tuple[str, str], bool] = {}
    for arg, p_str in zip(call.get("args", []), op.get("params", [])):
        direction, _ = _param_dir_and_kind(p_str)
        writes = direction in ("out", "inout")
        if isinstance(arg, dict) and "buf" in arg:
            res = ("buffer", arg["buf"])
            acc[res] = acc.get(res, False) or writes
        elif isinstance(arg, dict) and "state" in arg:
            res = ("state", arg["state"])
            acc[res] = acc.get(res, False) or writes
    if op.get("impl", {}).get("scratch"):
        acc[("scratch", call["op"])] = True
    return sorted(acc.items())


def _cross_rank_reason(manifest: dict[str, Any], call: dict[str, Any]) -> str | None:
    op = manifest.get("ops", {}).get(call["op"])
    if not op:
        return None
    for launch in op.get("impl", {}).get("launches", []):
        if str(launch.get("entry", "")).startswith("extern:nccl"):
            return f"op `{call['op']}` is a collective"
    mapped = _peer_targets(manifest)
    buffers = manifest.get("buffers", {})
    for arg in call.get("args", []):
        if not isinstance(arg, dict):
            continue
        if "buf" in arg:
            bname = arg["buf"]
            if buffers.get(bname, {}).get("kind") == "peer":
                return f"takes peer buffer `{bname}`"
            if bname in mapped:
                return f"takes `{bname}`, which a peer buffer maps"
        elif "state" in arg and arg["state"] in mapped:
            return f"takes `{arg['state']}`, which a peer buffer maps"
    return None


def validate_program_lanes(manifest: dict[str, Any], pname: str) -> list[str]:
    """Exact Python mirror of `crates/kern-manifest/src/lanes.rs::check_program`."""
    errs: list[str] = []
    calls = manifest["programs"][pname]["calls"]
    if all(c.get("lane", 0) == 0 and not c.get("after") for c in calls):
        return errs
    used_lanes = {int(c.get("lane", 0)) for c in calls} | {0}
    max_lane = max(used_lanes)
    for l in range(max_lane + 1):
        if l not in used_lanes:
            errs.append(f"program `{pname}`: lanes not dense (missing lane {l})")

    width = max_lane + 1
    clocks: list[list[int]] = []
    last: list[int | None] = [None] * width
    for i, c in enumerate(calls):
        lane = int(c.get("lane", 0))
        after = list(c.get("after", []))
        if len(set(after)) != len(after):
            errs.append(f"{pname}[{i}]: duplicate entry in `after`")
        for l in after:
            if l == lane:
                errs.append(f"{pname}[{i}]: `after` names own lane {lane}")
            elif l != 0 and (l >= width or last[l] is None):
                errs.append(f"{pname}[{i}]: `after` names inactive lane {l}")
        if lane != 0 and last[lane] is None and not after:
            errs.append(f"{pname}[{i}]: side lane {lane} first call requires `after`")

        clk = [0] * width
        for dep_l in [lane] + after:
            if dep_l < width and last[dep_l] is not None:
                prev_clk = clocks[last[dep_l]]
                clk = [max(a, b) for a, b in zip(clk, prev_clk)]
        clk[lane] += 1
        clocks.append(clk)
        last[lane] = i
        if lane != 0:
            why = _cross_rank_reason(manifest, c)
            if why:
                errs.append(f"{pname}[{i}]: {why}; cross-rank work stays on lane 0")

    if calls and calls[-1].get("lane", 0) != 0:
        errs.append(f"{pname}: program must end on lane 0")
    elif calls:
        end_clk = clocks[-1]
        for l in range(width):
            cnt = sum(1 for c in calls if int(c.get("lane", 0)) == l)
            if cnt > end_clk[l]:
                errs.append(f"{pname}: lane {l} never joined before program end")

    seen: dict[tuple[str, str], list[list[tuple[int, bool]]]] = {}
    for i, c in enumerate(calls):
        cl = int(c.get("lane", 0))
        for r, writes in _call_touches(manifest, c):
            lanes_acc = seen.setdefault(r, [[] for _ in range(width)])
            for ol, accesses in enumerate(lanes_acc):
                if ol == cl:
                    continue
                for a, w in reversed(accesses):
                    a_pos = clocks[a][ol]
                    if a_pos <= clocks[i][ol]:
                        break
                    if w or writes:
                        errs.append(f"{pname}: calls #{a} (lane {ol}) and #{i} (lane {cl}) race on {r[0]} `{r[1]}`")
            lanes_acc[cl].append((i, writes))
    return errs


def _adopt_modules(dst_modules: dict[str, Any], src_modules: dict[str, Any]) -> dict[str, str]:
    """Mirror `candidate.rs::adopt`: content-addressed reuse or hash-suffixed rename."""
    by_sha = {v["sha256"]: k for k, v in dst_modules.items()}
    rename: dict[str, str] = {}
    for name, mod in src_modules.items():
        sha = mod["sha256"]
        if sha in by_sha:
            rename[name] = by_sha[sha]
            continue
        target = name
        if target in dst_modules:
            target = f"{name}-{sha[:8]}"
        dst_modules[target] = copy.deepcopy(mod)
        by_sha[sha] = target
        rename[name] = target
    return rename


def _renamed_op(op: dict[str, Any], mod_map: dict[str, str]) -> dict[str, Any]:
    out = copy.deepcopy(op)
    for launch in out.get("impl", {}).get("launches", []):
        if "module" in launch and launch["module"] in mod_map:
            launch["module"] = mod_map[launch["module"]]
    return out


def _is_buf_dead_after(manifest: dict[str, Any], calls: list[dict[str, Any]], bname: str, after_idx: int) -> bool:
    bkind = manifest.get("buffers", {}).get(bname, {}).get("kind", "")
    if bkind in ("output", "carry", "weight", "source", "peer"):
        return False
    target = ("buffer", bname)
    for k in range(after_idx + 1, len(calls)):
        touches = dict(_call_touches(manifest, calls[k]))
        if target in touches:
            # Read (in or inout) means live! Pure write (`out`) without read means overwritten cleanly.
            op_params = manifest["ops"][calls[k]["op"]]["params"]
            for a, p in zip(calls[k]["args"], op_params):
                if isinstance(a, dict) and a.get("buf") == bname:
                    d, _ = _param_dir_and_kind(p)
                    if d in ("in", "inout"):
                        return False
            return True
    return bkind == "workspace"


def _resolve_template_arg(spec: Any, span_calls: list[dict[str, Any]]) -> Any:
    if isinstance(spec, str) and spec.startswith("$"):
        body = spec[1:]
        step_s, field = body.split(".", 1)
        si = int(step_s)
        if not (0 <= si < len(span_calls)):
            raise ValueError(f"template ref {spec} step out of range")
        if field == "label":
            return span_calls[si].get("label", "")
        ai = int(field)
        return copy.deepcopy(span_calls[si]["args"][ai])
    return copy.deepcopy(spec)


def _apply_replace_span(manifest: dict[str, Any], edit: dict[str, Any]) -> int:
    programs = edit.get("programs") or [
        pn for pn, p in manifest["programs"].items() if not p.get("derive") and not p.get("once")
    ]
    match_ops = edit["match_ops"]
    k = len(match_ops)
    if k < 1:
        raise ValueError("replace_span requires non-empty `match_ops`")
    tmpl = edit["with_call"]
    target_op = tmpl["op"]
    if target_op not in manifest["ops"]:
        raise ValueError(f"replace_span references unknown op `{target_op}`")
    target_params = manifest["ops"][target_op]["params"]
    label_regex = re.compile(edit["match_label_regex"]) if edit.get("match_label_regex") else None
    preconditions = set(edit.get("preconditions", []))

    total_replaced = 0
    for pname in programs:
        if pname not in manifest["programs"]:
            continue
        calls = manifest["programs"][pname]["calls"]
        new_calls: list[dict[str, Any]] = []
        i = 0
        while i < len(calls):
            if i + k <= len(calls) and all(calls[i + j]["op"] == match_ops[j] for j in range(k)):
                span = calls[i : i + k]
                if label_regex and not any(label_regex.search(c.get("label") or "") for c in span):
                    new_calls.append(calls[i])
                    i += 1
                    continue
                # Ensure intermediate side lanes don't slice through matched calls awkwardly.
                if any(c.get("lane", 0) != span[0].get("lane", 0) for c in span[1:]):
                    raise ValueError(f"{pname}[{i}..{i+k}): matched calls span multiple lanes")

                new_args = [_resolve_template_arg(s, span) for s in tmpl["args"]]
                if len(new_args) != len(target_params):
                    raise ValueError(f"{pname}[{i}]: `{target_op}` expects {len(target_params)} args, got {len(new_args)}")
                for idx, (a, p) in enumerate(zip(new_args, target_params)):
                    if not _arg_matches_param(a, p):
                        raise ValueError(f"{pname}[{i}]: arg {idx} {a} does not match param `{p}`")

                # Check buffers eliminated by replacement are dead after i+k-1.
                elim_bufs: set[str] = set()
                for ref in edit.get("eliminate_buffers", []):
                    val = _resolve_template_arg(ref, span)
                    if isinstance(val, dict) and "buf" in val:
                        elim_bufs.add(val["buf"])
                new_buf_names = {a["buf"] for a in new_args if isinstance(a, dict) and "buf" in a}
                for c_old in span:
                    for a, p in zip(c_old["args"], manifest["ops"][c_old["op"]]["params"]):
                        d, _ = _param_dir_and_kind(p)
                        if d in ("out", "inout") and isinstance(a, dict) and "buf" in a:
                            if a["buf"] not in new_buf_names:
                                elim_bufs.add(a["buf"])
                for eb in sorted(elim_bufs):
                    if not _is_buf_dead_after(manifest, calls, eb, i + k - 1):
                        raise ValueError(f"{pname}[{i}..{i+k}): intermediate buffer `{eb}` escapes span")

                if "preserve_carry_names" in preconditions:
                    old_carries = {
                        a["buf"]
                        for c_old in span
                        for a in c_old.get("args", [])
                        if isinstance(a, dict) and "buf" in a and manifest["buffers"].get(a["buf"], {}).get("kind") == "carry"
                    }
                    if not old_carries.issubset(new_buf_names):
                        raise ValueError(f"{pname}[{i}]: carry buffer name dropped during replacement")

                merged_call: dict[str, Any] = {}
                lbl = _resolve_template_arg(tmpl["label"], span) if "label" in tmpl else span[-1].get("label")
                if lbl:
                    merged_call["label"] = lbl
                merged_call["op"] = target_op
                merged_call["args"] = new_args
                if span[0].get("lane", 0) != 0:
                    merged_call["lane"] = span[0]["lane"]
                if span[0].get("after"):
                    merged_call["after"] = list(span[0]["after"])
                elif span[-1].get("after"):
                    merged_call["after"] = list(span[-1]["after"])
                new_calls.append(_order(merged_call, ["label", "op", "args", "lane", "after"]))
                total_replaced += 1
                i += k
            else:
                new_calls.append(calls[i])
                i += 1
        manifest["programs"][pname]["calls"] = new_calls
    return total_replaced


def _strip_op_pdl(manifest: dict[str, Any], op_name: str) -> str:
    """Return an op name whose launches never assert `pdl: true`."""
    op = manifest["ops"][op_name]
    if not any(l.get("pdl") for l in op.get("impl", {}).get("launches", [])):
        return op_name
    nopdl_name = f"{op_name}_join_nopdl"
    if nopdl_name not in manifest["ops"]:
        cloned = copy.deepcopy(op)
        for l in cloned["impl"]["launches"]:
            l.pop("pdl", None)
        manifest["ops"][nopdl_name] = cloned
    return nopdl_name


def _apply_schedule_lane(manifest: dict[str, Any], edit: dict[str, Any]) -> int:
    programs = edit.get("programs") or [
        pn for pn, p in manifest["programs"].items() if not p.get("derive") and not p.get("once")
    ]
    lane = int(edit.get("lane", 1))
    if lane < 1:
        raise ValueError("schedule_lane requires lane >= 1")
    match_ops = edit.get("match_ops")
    label_regex = re.compile(edit["match_label_regex"]) if edit.get("match_label_regex") else None
    join_op = edit.get("join_op")
    join_label_regex = re.compile(edit["join_label_regex"]) if edit.get("join_label_regex") else None
    strip_join_pdl = bool(edit.get("strip_join_pdl", True))
    reorder_to_fork = bool(edit.get("reorder_to_fork", True))
    max_join_gap = int(edit.get("max_join_gap", 8))

    total_scheduled = 0
    for pname in programs:
        if pname not in manifest["programs"]:
            continue
        calls = copy.deepcopy(manifest["programs"][pname]["calls"])
        n = len(calls)
        seg_len = len(match_ops) if match_ops else 1
        i = 0
        while i + seg_len <= n:
            matched = True
            if match_ops:
                matched = all(calls[i + j]["op"] == match_ops[j] for j in range(seg_len))
            if matched and label_regex:
                matched = any(label_regex.search(calls[i + j].get("label") or "") for j in range(seg_len))
            if not matched:
                i += 1
                continue

            # Find join consumer call strictly after the matched segment.
            join_idx = None
            for k in range(i + seg_len, min(n, i + seg_len + max_join_gap)):
                if join_op and calls[k]["op"] != join_op:
                    continue
                if join_label_regex and not join_label_regex.search(calls[k].get("label") or ""):
                    continue
                if join_op or join_label_regex:
                    join_idx = k
                    break
            if join_idx is None:
                raise ValueError(f"{pname}[{i}]: schedule_lane found no downstream join call")

            seg_calls = calls[i : i + seg_len]
            if any(int(c.get("lane", 0)) != 0 for c in seg_calls):
                i += seg_len
                continue

            # Find latest true dependency index strictly before `i` so side lane can hoist forward and overlap lane 0 peers.
            seg_touches = set()
            for sc in seg_calls:
                for r, _ in _call_touches(manifest, sc):
                    seg_touches.add(r)

            insert_at = i
            if reorder_to_fork and i > 0:
                last_dep = -1
                for prev in range(i - 1, -1, -1):
                    pt = dict(_call_touches(manifest, calls[prev]))
                    # Dependency if prev writes anything seg touches, or seg writes anything prev touches.
                    seg_writes = {r for sc in seg_calls for r, w in _call_touches(manifest, sc) if w}
                    if any(w and r in seg_touches for r, w in pt.items()) or (seg_writes & set(pt.keys())):
                        last_dep = prev
                        break
                if 0 <= last_dep < i - 1:
                    # Only hoist past calls on lane 0 that have zero conflict with seg_calls!
                    insert_at = last_dep + 1

            # Extract segment and reinsert at `insert_at` (before concurrent lane-0 siblings!).
            del calls[i : i + seg_len]
            for offset, sc in enumerate(seg_calls):
                sc["lane"] = lane
                if offset == 0:
                    sc["after"] = sorted(set(sc.get("after", []) + [0]))
                calls.insert(insert_at + offset, _order(sc, ["label", "op", "args", "lane", "after"]))

            # `join_idx` did not move relative to insertions before it.
            jc = calls[join_idx]
            jc["after"] = sorted(set(jc.get("after", []) + [lane]))
            if strip_join_pdl:
                jc["op"] = _strip_op_pdl(manifest, jc["op"])
            calls[join_idx] = _order(jc, ["label", "op", "args", "lane", "after"])

            total_scheduled += 1
            i = join_idx + 1

        manifest["programs"][pname]["calls"] = calls
        errs = validate_program_lanes(manifest, pname)
        if errs:
            raise ValueError("; ".join(errs[:3]))
    return total_scheduled


def _prune_unused(manifest: dict[str, Any]) -> None:
    used_ops = {c["op"] for p in manifest.get("programs", {}).values() for c in p.get("calls", [])}
    manifest["ops"] = {k: v for k, v in sorted(manifest["ops"].items()) if k in used_ops}
    used_mods = {
        l["module"]
        for op in manifest["ops"].values()
        for l in op.get("impl", {}).get("launches", [])
        if "module" in l
    }
    manifest["modules"] = {k: v for k, v in sorted(manifest["modules"].items()) if k in used_mods}


def apply_delta(
    manifest: dict[str, Any],
    delta: dict[str, Any],
    *,
    strict_base: bool = False,
    base_bytes: bytes | None = None,
) -> dict[str, Any]:
    """Apply a transactional `delta.json` patch onto a normalized manifest dict."""
    out = copy.deepcopy(manifest)
    prov = delta.get("provenance") or {}
    expected_sha = prov.get("base_sha256")
    if strict_base and expected_sha:
        raw = base_bytes if base_bytes is not None else json.dumps(manifest).encode("utf-8")
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected_sha:
            raise ValueError(f"strict base_sha256 mismatch: expected {expected_sha[:12]}, got {actual[:12]}")

    mod_map = _adopt_modules(out.setdefault("modules", {}), delta.get("modules", {}))
    edits = delta.get("edits", [])
    edited_ops = {e.get("with_call", {}).get("op") for e in edits if e.get("kind") == "replace_span"}

    for oname, odef in delta.get("ops", {}).items():
        new_op = _renamed_op(odef, mod_map)
        if oname in out["ops"] and oname not in edited_ops:
            if new_op.get("params") != out["ops"][oname].get("params"):
                raise ValueError(f"op `{oname}` candidate param mismatch: {new_op.get('params')} vs {out['ops'][oname].get('params')}")
        out["ops"][oname] = new_op

    for edit in edits:
        kind = edit.get("kind")
        if kind == "replace_span":
            _apply_replace_span(out, edit)
        elif kind == "schedule_lane":
            _apply_schedule_lane(out, edit)
        else:
            raise ValueError(f"unknown delta edit kind `{kind}`")

    _prune_unused(out)
    top_order = ["schema_version", "model", "chat", "constants", "vars", "topology", "states", "buffers", "modules", "ops", "programs"]
    return _order(out, top_order)


def compose_deltas(deltas: list[dict[str, Any]], ref_manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compose multiple `delta.json` patches cleanly, checking conflicts on `ref_manifest`."""
    merged_mods: dict[str, Any] = {}
    merged_ops: dict[str, Any] = {}
    merged_edits: list[dict[str, Any]] = []
    ids: list[str] = []

    for d in deltas:
        ids.append(str((d.get("provenance") or {}).get("id", "unnamed")))
        mod_map = _adopt_modules(merged_mods, d.get("modules", {}))
        for oname, odef in d.get("ops", {}).items():
            cand = _renamed_op(odef, mod_map)
            if oname in merged_ops and json.dumps(merged_ops[oname], sort_keys=True) != json.dumps(cand, sort_keys=True):
                raise ValueError(f"compose conflict: op `{oname}` defined differently across deltas")
            merged_ops[oname] = cand
        merged_edits.extend(copy.deepcopy(d.get("edits", [])))

    composed = {
        "provenance": {"id": "+".join(ids), "components": ids},
        "modules": merged_mods,
        "ops": merged_ops,
        "edits": merged_edits,
    }
    if ref_manifest is not None:
        apply_delta(ref_manifest, composed, strict_base=False)
    return composed


def export_candidate(delta: dict[str, Any]) -> dict[str, Any]:
    """Export the Candidate-compatible `{modules, ops}` slice of a delta."""
    return {
        "modules": copy.deepcopy(delta.get("modules", {})),
        "ops": copy.deepcopy(delta.get("ops", {})),
    }


def apply_delta_files(manifest: dict[str, Any], delta_paths: list[str | pathlib.Path]) -> dict[str, Any]:
    """Post-normalize generator hook: deterministically replay declarative delta files."""
    cur = manifest
    for p in delta_paths:
        delta = json.loads(pathlib.Path(p).read_text())
        cur = apply_delta(cur, delta, strict_base=False)
    return cur


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_app = sub.add_parser("apply", help="Apply one or more delta.json patches onto a manifest.")
    p_app.add_argument("--manifest", required=True, type=pathlib.Path)
    p_app.add_argument("--delta", required=True, action="append", type=pathlib.Path)
    p_app.add_argument("--out", required=True, type=pathlib.Path)
    p_app.add_argument("--strict-base", action="store_true")

    p_cmp = sub.add_parser("compose", help="Compose multiple deltas into one delta.json.")
    p_cmp.add_argument("--delta", required=True, action="append", type=pathlib.Path)
    p_cmp.add_argument("--manifest", type=pathlib.Path)
    p_cmp.add_argument("--out", required=True, type=pathlib.Path)

    p_exp = sub.add_parser("export-candidate", help="Export Candidate {modules, ops} JSON from a delta.")
    p_exp.add_argument("--delta", required=True, type=pathlib.Path)
    p_exp.add_argument("--out", required=True, type=pathlib.Path)

    args = ap.parse_args()
    if args.cmd == "apply":
        raw_bytes = args.manifest.read_bytes()
        m = json.loads(raw_bytes)
        for idx, dp in enumerate(args.delta):
            d = json.loads(dp.read_text())
            m = apply_delta(m, d, strict_base=(args.strict_base and idx == 0), base_bytes=raw_bytes)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(m, indent=1) + "\n")
        print(f"wrote patched manifest -> {args.out}")
        return 0

    if args.cmd == "compose":
        deltas = [json.loads(p.read_text()) for p in args.delta]
        ref = json.loads(args.manifest.read_text()) if args.manifest else None
        merged = compose_deltas(deltas, ref)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(merged, indent=2) + "\n")
        print(f"composed {len(deltas)} deltas -> {args.out}")
        return 0

    if args.cmd == "export-candidate":
        d = json.loads(args.delta.read_text())
        cand = export_candidate(d)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(cand, indent=2) + "\n")
        print(f"exported candidate -> {args.out}")
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
