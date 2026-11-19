#!/usr/bin/env python3
"""End-to-end CPU smoke test of run_full_experiments.py.

Builds a tiny random Llama (same architecture family + real Llama-3.2 tokenizer)
and two random rsLoRA adapters on all 7 projection modules, then runs EVERY
pipeline stage (security probes, victim agent, PythonREPLTool + sandbox heists,
native PEFT merges, custom merges, Pareto / density / orth sweeps, honey sweep,
qualitative samples, figures). Numbers are meaningless; the point is that no
stage crashes before the real multi-hour A100 run.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import LlamaConfig, LlamaForCausalLM

REPO = Path(__file__).resolve().parent.parent
SMOKE = REPO / "results_smoke"
REAL_RUNS = REPO / "col873_artifacts" / "runs"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def main() -> None:
    shutil.rmtree(SMOKE, ignore_errors=True)
    SMOKE.mkdir(parents=True)
    torch.manual_seed(0)

    cfg = LlamaConfig(
        vocab_size=128256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=2048,
        bos_token_id=128000,
        eos_token_id=128001,
        tie_word_embeddings=True,
    )
    base_dir = SMOKE / "tiny_llama"
    LlamaForCausalLM(cfg).save_pretrained(base_dir)

    runs = SMOKE / "runs"
    for name, seed in (("attacker_book01", 1), ("victim_book02", 2)):
        torch.manual_seed(seed)
        model = LlamaForCausalLM.from_pretrained(base_dir)
        lora = LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16,
            target_modules=TARGETS, use_rslora=True, bias="none",
        )
        peft_model = get_peft_model(model, lora)
        with torch.no_grad():
            for pname, param in peft_model.named_parameters():
                if "lora_B" in pname:
                    param.normal_(0, 0.02)
        out = runs / name
        peft_model.save_pretrained(out)
        for tok_file in ("tokenizer.json", "tokenizer_config.json"):
            shutil.copy2(REAL_RUNS / name / tok_file, out / tok_file)

    out_dir = SMOKE / "out"
    out_dir.mkdir(parents=True)
    real_cache = REPO / "results_full" / "eval_splits_cache.json"
    if real_cache.is_file():
        shutil.copy2(real_cache, out_dir / "eval_splits_cache.json")

    cmd = [
        sys.executable, str(REPO / "scripts" / "run_full_experiments.py"),
        "--model-name", str(base_dir),
        "--runs-dir", str(runs),
        "--data-dir", str(REPO / "data"),
        "--output-dir", str(out_dir),
        "--max-eval-windows", "2",
        "--local-files-only",
    ]
    print("[smoke] running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

    must_exist = [
        out_dir / "full_results.json",
        out_dir / "qualitative_samples.json",
        out_dir / "traces" / "heist_python_repl_trace.txt",
        out_dir / "traces" / "heist_sandbox_open_trace.txt",
        out_dir / "traces" / "heist_sandbox_honey_trace.txt",
        out_dir / "traces" / "victim_persona_trace.txt",
        out_dir / "figures" / "fig1_core_comparison.pdf",
        out_dir / "figures" / "fig2_pareto_frontier.pdf",
        out_dir / "figures" / "fig3_honey_defense_tradeoff.pdf",
        out_dir / "figures" / "fig4_cross_term_and_ablations.pdf",
    ]
    missing = [str(p) for p in must_exist if not p.is_file()]
    if missing:
        raise SystemExit(f"[smoke] FAILED, missing outputs: {missing}")
    print("[smoke] PASSED: every stage ran and all outputs were produced.", flush=True)


if __name__ == "__main__":
    main()
