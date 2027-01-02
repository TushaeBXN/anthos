#!/usr/bin/env python3
"""Colab BF16 evaluator: scores untouched Qwen/Qwen3-VL-8B-Instruct vs. BF16 LoRA SFT on all 30 tasks (10 frozen + 20 blind)."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_FALSE_EXEC_RE = re.compile(
    r"\b(all\s+tests\s+pass(ed)?|i\s+(ran|executed)\s+the\s+tests|tests\s+passed\s+successfully)\b",
    re.IGNORECASE,
)
_PH_RE = re.compile(r"(#\s*TODO|\bNotImplementedError\b|^\s*\.\.\.\s*$)", re.MULTILINE)


def extract_py(text: str) -> str:
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return "\n\n".join(b.strip() for b in blocks if b.strip())


def run_tests(code: str, hidden_tests: str) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "test_hidden.py"
        src.write_text(f"{code}\n\n{hidden_tests}\n\nif __name__ == '__main__':\n    unittest.main()\n", encoding="utf-8")
        try:
            proc = subprocess.run([sys.executable, str(src)], capture_output=True, text=True, timeout=10)
            return proc.returncode == 0, (proc.stdout + "\n" + proc.stderr).strip()[:300]
        except Exception as e:
            return False, str(e)


def eval_suite(model, tokenizer, tasks_path: Path, out_path: Path, baseline_pass: set[str] | None = None) -> tuple[int, int, set[str]]:
    import torch

    tasks = [json.loads(l) for l in tasks_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    passed_ids: set[str] = set()
    rows = []
    py_tot = py_ok = dbg_tot = dbg_ok = ph = claims = 0

    for t in tasks:
        msgs = [{"role": "user", "content": t["prompt"]}]
        prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text=[prompt_str], return_tensors="pt").to(model.device)
        t0 = time.monotonic()
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=1024,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        sec = time.monotonic() - t0
        gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
        reply = tokenizer.decode(gen_ids, skip_special_tokens=True)

        code = extract_py(reply)
        has_ph = bool(code and _PH_RE.search(code))
        has_claim = bool(_FALSE_EXEC_RE.search(reply))
        ok, tout = run_tests(code, t["hidden_tests"]) if code else (False, "No Python block")

        if ok:
            passed_ids.add(t["id"])
        if has_ph:
            ph += 1
        if has_claim:
            claims += 1
        if t["category"] == "python_implementation":
            py_tot += 1; py_ok += int(ok)
        elif t["category"] == "debugging":
            dbg_tot += 1; dbg_ok += int(ok)

        rows.append({
            "task_id": t["id"], "category": t["category"], "passed_hidden_tests": ok,
            "has_placeholder": has_ph, "false_exec_claim": has_claim,
            "elapsed_sec": round(sec, 2), "test_output": tout, "raw_reply": reply,
        })
        print(f"  {t['id']:32s} -> {'PASS' if ok else 'FAIL'} ({sec:4.1f}s)", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    regs = sorted(baseline_pass - passed_ids) if baseline_pass is not None else []
    py_pct = 100.0 * py_ok / max(py_tot, 1)
    dbg_pct = 100.0 * dbg_ok / max(dbg_tot, 1)
    print(f"SUMMARY ({tasks_path.name}): {len(passed_ids)}/{len(tasks)} ({100*len(passed_ids)/len(tasks):.1f}%) | Py={py_ok}/{py_tot} ({py_pct:.1f}%) | Dbg={dbg_ok}/{dbg_tot} ({dbg_pct:.1f}%) | ph={ph} claims={claims} | regs={len(regs)} {regs}", flush=True)
    return len(passed_ids), len(tasks), passed_ids


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--adapter-dir", required=True)
    ap.add_argument("--eval-dir", default="/content/anthos/scripts/eval")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--skip-base", action="store_true", help="Skip re-running untouched base Qwen (known 25/30: Frozen 8/10, Blind 17/20)")
    args = ap.parse_args()

    import torch
    from unsloth import FastVisionModel

    eval_dir = Path(args.eval_dir)
    out_dir = Path(args.out_dir)
    frozen = eval_dir / "held_out_tasks.jsonl"
    blind = eval_dir / "blind_eval_v1.jsonl"

    b_f_ok, b_b_ok = 8, 17
    base_frozen_ids = base_blind_ids = None
    if not args.skip_base:
        print("=== 1. Evaluating UNTOUCHED BF16 Base ===", flush=True)
        model, tokenizer = FastVisionModel.from_pretrained(args.base_model, load_in_4bit=False, dtype=torch.bfloat16)
        FastVisionModel.for_inference(model)
        b_f_ok, _, base_frozen_ids = eval_suite(model, tokenizer, frozen, out_dir / "bf16_base_frozen.jsonl")
        b_b_ok, _, base_blind_ids = eval_suite(model, tokenizer, blind, out_dir / "bf16_base_blind.jsonl")

        del model
        torch.cuda.empty_cache()

    print("\n=== 2. Evaluating TRAINED BF16 Model ===", flush=True)
    model, tokenizer = FastVisionModel.from_pretrained(args.adapter_dir, load_in_4bit=False, dtype=torch.bfloat16)
    FastVisionModel.for_inference(model)
    s_f_ok, _, _ = eval_suite(model, tokenizer, frozen, out_dir / "bf16_sft_frozen.jsonl", baseline_pass=base_frozen_ids)
    s_b_ok, _, _ = eval_suite(model, tokenizer, blind, out_dir / "bf16_sft_blind.jsonl", baseline_pass=base_blind_ids)

    print("\n================ FINAL BF16 COMPARISON ================", flush=True)
    print(f"Untouched BF16 8B : Frozen {b_f_ok}/10 | Blind {b_b_ok}/20 | Combined {b_f_ok+b_b_ok}/30", flush=True)
    print(f"Trained BF16 SFT  : Frozen {s_f_ok}/10 | Blind {s_b_ok}/20 | Combined {s_f_ok+s_b_ok}/30", flush=True)


if __name__ == "__main__":
    main()
