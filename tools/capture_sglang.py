#!/usr/bin/env python3
"""Deterministic, cache-busting multi-shape capture driver for SGLang.

Constructs non-colliding token sequences across an orthogonal (tokens, seqs)
grid so prefix/radix reuse never masks repeated kernel launches and `mine_capture.py`
can solve launch-geometry expressions without ambiguity. Optionally drives
`libkernelcapture.so` steady-state gating via `--gate-file` /
`KERNEL_CAPTURE_GATE_FILE`.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys


def parse_int_list(raw: str) -> list[int]:
    """Parse a comma-separated list of positive integers."""
    vals = [int(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"expected positive comma-separated ints, got {raw!r}")
    return vals


def build_probe_specs(
    tokens_list: list[int],
    seqs_list: list[int],
    *,
    vocab_base: int = 1000,
    vocab_span: int = 4096,
) -> list[dict]:
    """Build deterministic unique-prefix token probes that defeat RadixCache."""
    probes: list[dict] = []
    probe_id = 0
    for seqs in seqs_list:
        for n_tok in tokens_list:
            batch_ids = []
            for s_idx in range(seqs):
                p0 = vocab_base + ((probe_id * 97 + s_idx * 17) % vocab_span)
                p1 = vocab_base + vocab_span + ((probe_id * 131 + s_idx * 29) % vocab_span)
                if n_tok == 1:
                    seq = [p0]
                elif n_tok == 2:
                    seq = [p0, p1]
                else:
                    tail = [
                        vocab_base + 2 * vocab_span + ((probe_id * 37 + s_idx * 11 + i) % vocab_span)
                        for i in range(n_tok - 2)
                    ]
                    seq = [p0, p1] + tail
                batch_ids.append(seq)
            probes.append({"probe_id": probe_id, "seqs": seqs, "tokens": n_tok, "input_ids": batch_ids})
            probe_id += 1
    return probes


def set_gate(gate_file: str | None, active: bool) -> None:
    """Write '1' or '0' to the kernel-capture gate file when configured."""
    if not gate_file:
        return
    p = pathlib.Path(gate_file)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("1" if active else "0")


def run_capture(
    model: str,
    tokens_list: list[int],
    seqs_list: list[int],
    gen_tokens: int,
    warmup: int,
    gate_file: str | None,
) -> None:
    """Run warmed steady-state SGLang probes with cache-busting input_ids."""
    import dataclasses
    import sglang as sgl
    from sglang.srt.server_args import ServerArgs
    import torch

    known_fields = {f.name for f in dataclasses.fields(ServerArgs)}
    engine_kwargs = {
        "model_path": model,
        "disable_cuda_graph": True,
        "mem_fraction_static": 0.45,
        "context_length": max(4096, max(tokens_list) + gen_tokens + 64),
    }
    for opt in (
        "disable_piecewise_cuda_graph",
        "disable_prefill_cuda_graph",
        "disable_decode_cuda_graph",
        "disable_radix_cache",
    ):
        if opt in known_fields:
            engine_kwargs[opt] = True

    set_gate(gate_file, False)
    llm = sgl.Engine(**engine_kwargs)
    try:
        warmup_ids = build_probe_specs([min(16, max(tokens_list)), min(64, max(tokens_list))], [1], vocab_base=12000)
        for w in warmup_ids[:warmup]:
            llm.generate(
                input_ids=w["input_ids"],
                sampling_params={"max_new_tokens": 2, "temperature": 0.0, "ignore_eos": True},
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        set_gate(gate_file, True)
        probes = build_probe_specs(tokens_list, seqs_list)
        for pr in probes:
            outs = llm.generate(
                input_ids=pr["input_ids"],
                sampling_params={"max_new_tokens": gen_tokens, "temperature": 0.0, "ignore_eos": True},
            )
            sample_out = outs[0] if isinstance(outs, list) else outs
            ptok = sample_out.get("meta_info", {}).get("prompt_tokens", pr["tokens"])
            print(f"probe={pr['probe_id']} seqs={pr['seqs']} prompt_tokens={ptok}", flush=True)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    finally:
        set_gate(gate_file, False)
        llm.shutdown()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help="Local checkpoint path or HF model id")
    ap.add_argument("--tokens", default="1,17,37,64,131,256", help="Comma-separated prompt token lengths")
    ap.add_argument("--seqs", default="1", help="Comma-separated batch sequence counts")
    ap.add_argument("--gen-tokens", type=int, default=2, help="Decoded tokens per probe (ignore_eos=True)")
    ap.add_argument("--warmup", type=int, default=2, help="Warmup steps before opening capture gate")
    ap.add_argument("--gate-file", default=os.environ.get("KERNEL_CAPTURE_GATE_FILE", ""))
    args = ap.parse_args()

    run_capture(
        model=args.checkpoint,
        tokens_list=parse_int_list(args.tokens),
        seqs_list=parse_int_list(args.seqs),
        gen_tokens=args.gen_tokens,
        warmup=args.warmup,
        gate_file=args.gate_file or None,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
