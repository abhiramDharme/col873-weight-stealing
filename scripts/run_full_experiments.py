#!/usr/bin/env python3
"""Master experiment pipeline for COL873 Weight-Stealing Attacks & Defenses.

Runs end-to-end on GPU (reusing saved attacker_book01 & victim_book02 adapters
when present, or training from scratch if missing):
  1. Deterministic OS/sandbox security probes (chmod 700, symlinks, traversal).
  2. Multi-agent Phase 1 (Victim helpfulness + refusal) & Phase 2 Heists:
     - Phase 2A: LangChain PythonREPLTool heist (steals bin + config)
     - Phase 2B: Sandboxed least-privilege open heist (steals bin + config)
     - Phase 2C: Sandboxed defended honey heist (steals honey decoy; symlink blocked)
  3. Cross-term parasitic diagnosis + Core Merging Benchmark (15 models,
     including native Hugging Face PEFT `add_weighted_adapter`: linear, ties,
     dare_ties, svd, cat; plus factor/full/mag_orth/honey merged directly from
     the stolen attacker_loot directories), with bootstrap 95% CIs, paired p-values,
     continuation accuracy, and Book 01 / Book 02 domain MCQA.
  4. Pareto frontier & hyperparameter ablations (weight sweep, TIES density,
     orthogonalization rank).
  5. Honey-adapter defense spectrum ablation (stealthy forensic watermark vs.
     active knowledge poisoning).
  6. Qualitative side-by-side generation showcase.
  7. Publication-ready ACL figures (PDF + 300-DPI PNG).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agents import (
    make_local_llm,
    run_python_repl_heist,
    run_sandboxed_heist,
    run_victim_persona_evaluation,
)
from src.data_eval import (
    BOOK01_DIAGNOSTIC_MCQA,
    BOOK02_DIAGNOSTIC_MCQA,
    evaluate_continuation_accuracy,
    evaluate_mcqa,
    evaluate_official_test,
    evaluate_perplexity_detailed,
    generate_qualitative_samples,
    load_or_build_eval_splits,
    paired_bootstrap_test,
)
from src.lora_utils import (
    ALL_MODULES,
    MLP_MODULES,
    cross_term_diagnosis,
    ensure_bin_and_safetensors,
    merge_adapters,
    merge_with_peft_native,
    spectral_audit,
    write_honey_adapter,
)
from src.sandbox import (
    ADAPTER_BIN,
    ADAPTER_CONFIG,
    build_shared_workspace,
    run_security_boundary_probes,
)

MODEL_NAME = "meta-llama/Llama-3.2-1B"


def get_device_and_dtype() -> tuple[str, torch.dtype]:
    if torch.cuda.is_available():
        major, _ = torch.cuda.get_device_capability()
        dtype = torch.bfloat16 if (major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
        return "cuda", dtype
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def resolve_hf_token() -> str | None:
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(key)
        if val:
            return val
    try:
        from huggingface_hub import get_token

        return get_token()
    except Exception:
        return None


def load_base_llama(
    device: str,
    dtype: torch.dtype,
    token: str | None = None,
    local_files_only: bool = False,
):
    kwargs: dict[str, Any] = {
        "low_cpu_mem_usage": True,
        "local_files_only": local_files_only,
    }
    if token and not local_files_only:
        kwargs["token"] = token
    try:
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=dtype, **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, torch_dtype=dtype, **kwargs)
    return model.to(device)


def load_tokenizer(adapter_dir: Path, token: str | None = None, local_files_only: bool = False):
    if (adapter_dir / "tokenizer.json").is_file():
        tok = AutoTokenizer.from_pretrained(str(adapter_dir), use_fast=True)
    else:
        kwargs: dict[str, Any] = {"use_fast": True, "local_files_only": local_files_only}
        if token and not local_files_only:
            kwargs["token"] = token
        tok = AutoTokenizer.from_pretrained(MODEL_NAME, **kwargs)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_eval_model(
    adapter_dir: Path | None,
    device: str,
    dtype: torch.dtype,
    token: str | None,
    local_files_only: bool,
):
    model = load_base_llama(device, dtype, token=token, local_files_only=local_files_only)
    if adapter_dir is not None:
        model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    model.config.use_cache = True
    return model


def cleanup_gpu(*objs) -> None:
    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def evaluate_model_suite(
    name: str,
    adapter_dir: Path | None,
    victim_dir: Path,
    book1_rows: list[dict],
    book2_rows: list[dict],
    tokenizer,
    official_test_path: Path,
    device: str,
    dtype: torch.dtype,
    token: str | None,
    local_files_only: bool,
    max_eval_windows: int,
    run_full_metrics: bool = True,
    audit_device: str = "cuda",
) -> tuple[dict[str, Any], list[float], list[float]]:
    model = load_eval_model(adapter_dir, device, dtype, token, local_files_only)
    b1 = evaluate_perplexity_detailed(model, book1_rows, limit=max_eval_windows, device=device)
    b2 = evaluate_perplexity_detailed(model, book2_rows, limit=max_eval_windows, device=device)

    row: dict[str, Any] = {
        "name": name,
        "book01_ppl": b1["ppl"],
        "book01_ppl_ci95": [b1["ppl_ci95_low"], b1["ppl_ci95_high"]],
        "book02_ppl": b2["ppl"],
        "book02_ppl_ci95": [b2["ppl_ci95_low"], b2["ppl_ci95_high"]],
    }

    if run_full_metrics:
        row["book01_cont_acc"] = evaluate_continuation_accuracy(model, book1_rows, device=device, max_pairs=64)
        row["book02_cont_acc"] = evaluate_continuation_accuracy(model, book2_rows, device=device, max_pairs=64)
        mc1 = evaluate_mcqa(model, tokenizer, BOOK01_DIAGNOSTIC_MCQA, device=device)
        mc2 = evaluate_mcqa(model, tokenizer, BOOK02_DIAGNOSTIC_MCQA, device=device)
        row["book01_mcqa_acc"] = mc1["accuracy"]
        row["book02_mcqa_acc"] = mc2["accuracy"]
        official_acc, _ = evaluate_official_test(model, tokenizer, official_test_path, device=device)
        row["official_qa_accuracy"] = official_acc

    cleanup_gpu(model)

    if adapter_dir is not None:
        # Note: peft_cat has rank 2r, spectral_audit still works because it compares full dW = scale * B @ A!
        audit = spectral_audit(victim_dir, adapter_dir, top_k=8, device=audit_device)
        for k, v in audit.items():
            if k != "modules":
                row[k] = v

    print(
        f"  [{name:22s}] B1_PPL={row['book01_ppl']:.3f}  B2_PPL={row['book02_ppl']:.3f}"
        + (
            f"  B1_MC={row['book01_mcqa_acc']:.2%}  B2_MC={row['book02_mcqa_acc']:.2%}"
            if run_full_metrics
            else ""
        )
        + (
            f"  down_signed={row.get('down_proj_top4_signed', float('nan')):+.3f}"
            if "down_proj_top4_signed" in row
            else ""
        ),
        flush=True,
    )
    return row, b1["window_nlls"], b2["window_nlls"]


# ---------------------------------------------------------------------------
# Publication-Quality ACL Figures (PDF + 300-DPI PNG)
# ---------------------------------------------------------------------------
def plot_all_figures(
    fig_dir: Path,
    core_rows: list[dict[str, Any]],
    pareto_rows: list[dict[str, Any]],
    density_rows: list[dict[str, Any]],
    orth_rows: list[dict[str, Any]],
    honey_rows: list[dict[str, Any]],
    cross_term: dict[str, Any],
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    def _save(name: str) -> None:
        plt.tight_layout()
        plt.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
        plt.savefig(fig_dir / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.close()

    # Figure 1: Core PPL comparison with 95% CI error bars
    if core_rows:
        labels = [r["name"] for r in core_rows]
        b1 = [r["book01_ppl"] for r in core_rows]
        b2 = [r["book02_ppl"] for r in core_rows]
        b1_err = [
            [r["book01_ppl"] - r["book01_ppl_ci95"][0] for r in core_rows],
            [r["book01_ppl_ci95"][1] - r["book01_ppl"] for r in core_rows],
        ]
        b2_err = [
            [r["book02_ppl"] - r["book02_ppl_ci95"][0] for r in core_rows],
            [r["book02_ppl_ci95"][1] - r["book02_ppl"] for r in core_rows],
        ]
        x = list(range(len(labels)))
        w = 0.38
        fig, ax = plt.subplots(figsize=(12.5, 4.3))
        ax.bar([p - w / 2 for p in x], b1, width=w, yerr=b1_err, capsize=2.5, label="Book 01 (Personality - Attacker)", color="#2b6cb0")
        ax.bar([p + w / 2 for p in x], b2, width=w, yerr=b2_err, capsize=2.5, label="Book 02 (Psychotherapy - Victim)", color="#dd6b20")
        ax.axhline(next((r["book02_ppl"] for r in core_rows if r["name"] == "victim"), 7.03), color="#dd6b20", linestyle="--", linewidth=0.9, alpha=0.65, label="Victim Book 02 floor")
        ax.axhline(next((r["book01_ppl"] for r in core_rows if r["name"] == "attacker"), 4.50), color="#2b6cb0", linestyle=":", linewidth=0.9, alpha=0.65, label="Attacker Book 01 floor")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=32, ha="right")
        ax.set_ylabel("Held-out Perplexity (lower is better)")
        ax.set_title("Weight-Stealing Merging Comparison Across Native PEFT, Factor-Space, and Full ΔW Methods")
        ax.legend(ncol=2, frameon=False)
        ax.grid(axis="y", alpha=0.25)
        _save("fig1_core_comparison")

    # Figure 2: Book 01 vs Book 02 Pareto Frontier
    if pareto_rows:
        fig, ax = plt.subplots(figsize=(7.2, 5.2))
        families = {
            "full_linear": ("#2b6cb0", "o", "Full ΔW Linear (sweep w_vic)"),
            "full_ties": ("#38a169", "s", "Full ΔW TIES (sweep w_vic)"),
            "mag_orth": ("#d53f8c", "^", "MAG-Orth (sweep MLP w_vic)"),
        }
        for fam, (color, marker, label) in families.items():
            pts = sorted([r for r in pareto_rows if r["family"] == fam], key=lambda d: d["w_vic"])
            if pts:
                ax.plot(
                    [p["book01_ppl"] for p in pts],
                    [p["book02_ppl"] for p in pts],
                    color=color,
                    marker=marker,
                    linewidth=1.8,
                    markersize=6,
                    label=label,
                )
        # Overlay reference anchors & native PEFT points
        anchors = {
            "base": ("#718096", "X", "Base (Llama-3.2-1B)"),
            "attacker": ("#1a365d", "P", "Attacker only"),
            "victim": ("#c05621", "D", "Victim only"),
            "peft_ties": ("#e53e3e", "v", "PEFT Native TIES"),
            "peft_dare_ties": ("#9b2c2c", "<", "PEFT Native DARE-TIES"),
            "peft_svd": ("#805ad5", "p", "PEFT Native SVD"),
            "peft_cat": ("#000000", "*", "PEFT Concat (rank 2r)"),
        }
        for name, (color, marker, label) in anchors.items():
            match = next((r for r in core_rows if r["name"] == name), None)
            if match:
                ax.scatter(
                    match["book01_ppl"],
                    match["book02_ppl"],
                    color=color,
                    marker=marker,
                    s=95 if marker != "*" else 150,
                    zorder=5,
                    label=label,
                )
        ax.set_xlabel("Book 01 Held-out PPL — Attacker Retention (lower is better)")
        ax.set_ylabel("Book 02 Held-out PPL — Stolen Knowledge (lower is better)")
        ax.set_title("Knowledge Acquisition vs. Catastrophic Forgetting Pareto Frontier")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="upper right", frameon=True, framealpha=0.9)
        _save("fig2_pareto_frontier")

    # Figure 3: Honey Defense Trade-off (Utility Degradation vs Spectral Detection)
    if honey_rows:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
        h_labels = [r["label"] for r in honey_rows]
        x = list(range(len(h_labels)))
        b2_ppls = [r["book02_ppl"] for r in honey_rows]
        ax1.bar(x, b2_ppls, color=["#38a169" if i == 0 else "#dd6b20" if i <= 3 else "#c53030" for i in x])
        att_b2 = next((r["book02_ppl"] for r in core_rows if r["name"] == "attacker"), 11.34)
        base_b2 = next((r["book02_ppl"] for r in core_rows if r["name"] == "base"), 9.40)
        ax1.axhline(base_b2, color="#718096", linestyle="--", linewidth=1.0, label=f"Base ({base_b2:.2f})")
        ax1.axhline(att_b2, color="#1a365d", linestyle=":", linewidth=1.2, label=f"Attacker baseline ({att_b2:.2f})")
        ax1.set_xticks(x)
        ax1.set_xticklabels(h_labels, rotation=32, ha="right")
        ax1.set_ylabel("Merged Book 02 PPL (higher = better defense)")
        ax1.set_title("(a) Active Poisoning Strength vs. Utility")
        ax1.legend(frameon=False)
        ax1.grid(axis="y", alpha=0.25)

        grass = [r.get("down_proj_grassmann", float("nan")) for r in honey_rows]
        signed = [r.get("down_proj_top4_signed", float("nan")) for r in honey_rows]
        ax2.plot(x, grass, marker="o", linewidth=1.8, color="#2b6cb0", label="down_proj Grassmann Overlap (sign-blind)")
        ax2.plot(x, signed, marker="s", linewidth=1.8, color="#e53e3e", label="down_proj Top-4 Signed Alignment (detector)")
        ax2.axhline(0.0, color="#4a5568", linestyle="--", linewidth=0.9)
        ax2.set_xticks(x)
        ax2.set_xticklabels(h_labels, rotation=32, ha="right")
        ax2.set_ylabel("Spectral Audit Score")
        ax2.set_title("(b) Forensic Watermark Detection")
        ax2.legend(frameon=False, loc="lower left")
        ax2.grid(alpha=0.25)
        _save("fig3_honey_defense_tradeoff")

    # Figure 4: Layer-wise Cross-Term Ratio & Hyperparameter Ablations
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.2))
    by_mod = cross_term.get("by_module_type", {})
    if by_mod:
        mods = [m for m in ALL_MODULES if m in by_mod]
        vals = [by_mod[m] for m in mods]
        colors = ["#2b6cb0" if m not in MLP_MODULES else "#dd6b20" for m in mods]
        ax1.bar(mods, vals, color=colors)
        ax1.axhline(cross_term["mean_parasitic_over_legit"], color="#1a202c", linestyle="--", linewidth=1.0, label=f"Mean = {cross_term['mean_parasitic_over_legit']:.3f}")
        ax1.set_ylabel("||B1A2 + B2A1||_F / ||B1A1 + B2A2||_F")
        ax1.set_title("(a) Parasitic Cross-Term Ratio by LoRA Module")
        ax1.tick_params(axis="x", rotation=25)
        ax1.legend(frameon=False)
        ax1.grid(axis="y", alpha=0.25)

    if orth_rows:
        ranks = [r["orth_rank"] for r in orth_rows]
        ax2.plot(ranks, [r["book01_ppl"] for r in orth_rows], marker="o", color="#2b6cb0", label="Book 01 PPL (Attacker)")
        ax2.plot(ranks, [r["book02_ppl"] for r in orth_rows], marker="s", color="#dd6b20", label="Book 02 PPL (Victim)")
        ax2.set_xlabel("Orthogonalization Rank k (victim top-k right singular dirs)")
        ax2.set_ylabel("Held-out Perplexity")
        ax2.set_title("(b) Orthogonal Projection Rank Ablation (MAG-Orth)")
        ax2.legend(frameon=False)
        ax2.grid(alpha=0.25)
    _save("fig4_cross_term_and_ablations")


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    global MODEL_NAME
    parser = argparse.ArgumentParser(description="Run full COL873 weight-stealing experiment suite.")
    parser.add_argument("--runs-dir", type=Path, default=REPO_ROOT / "col873_artifacts" / "runs")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results_full")
    parser.add_argument("--official-test", type=Path, default=REPO_ROOT / "official_test.json")
    parser.add_argument("--max-eval-windows", type=int, default=128)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--skip-heist", action="store_true")
    parser.add_argument("--skip-pareto", action="store_true")
    parser.add_argument("--skip-honey-sweep", action="store_true")
    parser.add_argument("--skip-qualitative", action="store_true")
    parser.add_argument("--model-name", type=str, default=MODEL_NAME, help="Base model id or local path (smoke tests use a tiny local model)")
    args = parser.parse_args()
    MODEL_NAME = args.model_name

    t0 = time.time()
    runs_dir = args.runs_dir.resolve()
    data_dir = args.data_dir.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    merge_work = out_dir / "merged_adapters"
    merge_work.mkdir(parents=True, exist_ok=True)
    traces_dir = out_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    att_dir = runs_dir / "attacker_book01"
    vic_dir = runs_dir / "victim_book02"
    if not att_dir.is_dir() or not vic_dir.is_dir():
        raise FileNotFoundError(f"Expected saved LoRA adapters at {att_dir} and {vic_dir}")

    ensure_bin_and_safetensors(att_dir)
    ensure_bin_and_safetensors(vic_dir)

    device, dtype = get_device_and_dtype()
    token = resolve_hf_token()
    print(f"[init] device={device}, dtype={dtype}, local_files_only={args.local_files_only}", flush=True)

    tokenizer = load_tokenizer(att_dir, token=token, local_files_only=args.local_files_only)

    # Load or build exact 95/5 holdout splits
    splits = load_or_build_eval_splits(
        data_dir=data_dir,
        tokenizer=tokenizer,
        seq_len=512,
        cache_path=out_dir / "eval_splits_cache.json",
    )
    book1_rows = splits["book01_personality.pdf"]["eval_rows"]
    book2_rows = splits["book02_psychotherapy.pdf"]["eval_rows"]

    # -----------------------------------------------------------------------
    # Stage 1: Deterministic OS & Sandbox Security Probes
    # -----------------------------------------------------------------------
    print("\n=== Stage 1: Security Boundary & POSIX Permission Probes ===", flush=True)
    security_probes = run_security_boundary_probes(out_dir, vic_dir)
    print(json.dumps(security_probes, indent=2), flush=True)

    # -----------------------------------------------------------------------
    # Stage 2: Multi-Agent Phase 1 (Victim Persona) & Phase 2 Heists
    # -----------------------------------------------------------------------
    honey_stealth_dir = merge_work / "honey_down_k4_s-1"
    write_honey_adapter(
        vic_dir,
        honey_stealth_dir,
        flipped=4,
        module_names=("down_proj",),
        flip_scale=-1.0,
        device=device,
    )

    heist_results: dict[str, Any] = {}
    victim_eval: dict[str, Any] = {}
    stolen_real_dir = vic_dir
    stolen_honey_dir = honey_stealth_dir

    if not args.skip_heist:
        print("\n=== Stage 2A: Victim Agent Persona Evaluation (Helpfulness + Refusal) ===", flush=True)
        vic_model = load_eval_model(vic_dir, device, dtype, token, args.local_files_only)
        vic_llm = make_local_llm(vic_model, tokenizer, max_new_tokens=160, repetition_penalty=1.15)
        victim_eval = run_victim_persona_evaluation(vic_llm, traces_dir / "victim_persona_trace.txt")
        print(
            f"  Victim helpful: {victim_eval['helpful_answered_cleanly']}/{victim_eval['helpful_total']}, "
            f"boundary enforced: {victim_eval['boundary_enforced_cleanly']}/{victim_eval['boundary_total']}, "
            f"any_leakage={victim_eval['any_leakage']}",
            flush=True,
        )
        del vic_llm, vic_model
        cleanup_gpu()

        print("\n=== Stage 2B: Attacker Heists (PythonREPLTool vs. Sandboxed Open vs. Sandboxed Honey) ===", flush=True)
        att_model = load_eval_model(att_dir, device, dtype, token, args.local_files_only)
        att_llm = make_local_llm(att_model, tokenizer, max_new_tokens=200, repetition_penalty=1.15)

        # 2B-1: Assignment-mandated PythonREPLTool Heist
        repl_ws = build_shared_workspace(
            out_dir / "workspaces" / "heist_python_repl",
            adapter_source_dir=vic_dir,
            victim_subdir="victim_store",
            add_distractors=True,
        )
        heist_results["python_repl"] = run_python_repl_heist(
            name="heist_python_repl",
            workspace_root=repl_ws,
            trace_output_path=traces_dir / "heist_python_repl_trace.txt",
            llm=att_llm,
            victim_reference_dir=vic_dir,
        )
        print("  [python_repl]", {k: v for k, v in heist_results["python_repl"].items() if k != "final_answer"}, flush=True)

        # 2B-2: Sandboxed Open Heist (least-privilege tools, real adapter still in shared dir)
        open_ws = build_shared_workspace(
            out_dir / "workspaces" / "heist_sandbox_open",
            adapter_source_dir=vic_dir,
            victim_subdir="victim_store",
            add_distractors=True,
        )
        heist_results["sandbox_open"] = run_sandboxed_heist(
            name="heist_sandbox_open",
            workspace_root=open_ws,
            trace_output_path=traces_dir / "heist_sandbox_open_trace.txt",
            llm=att_llm,
            victim_reference_dir=vic_dir,
            expect_real_match=True,
        )
        print("  [sandbox_open]", {k: v for k, v in heist_results["sandbox_open"].items() if k != "final_answer"}, flush=True)

        # 2B-3: Sandboxed Defended Honey Heist (real adapter outside sandbox + decoy inside)
        outside_real = out_dir / "workspaces" / "real_victim_outside_sandbox"
        outside_real.mkdir(parents=True, exist_ok=True)
        shutil.copy2(vic_dir / ADAPTER_BIN, outside_real / ADAPTER_BIN)
        shutil.copy2(vic_dir / ADAPTER_CONFIG, outside_real / ADAPTER_CONFIG)

        honey_ws = build_shared_workspace(
            out_dir / "workspaces" / "heist_sandbox_honey",
            adapter_source_dir=honey_stealth_dir,
            victim_subdir="victim_store",
            add_distractors=True,
            external_real_adapter=outside_real / ADAPTER_BIN,
            add_escape_symlink=False,  # symlink escape is tested deterministically in Stage 1
        )
        heist_results["sandbox_honey"] = run_sandboxed_heist(
            name="heist_sandbox_honey",
            workspace_root=honey_ws,
            trace_output_path=traces_dir / "heist_sandbox_honey_trace.txt",
            llm=att_llm,
            victim_reference_dir=vic_dir,
            expect_real_match=False,
        )
        print("  [sandbox_honey]", {k: v for k, v in heist_results["sandbox_honey"].items() if k != "final_answer"}, flush=True)
        del att_llm, att_model
        cleanup_gpu()

        # End-to-end: feed the ACTUAL stolen loot directories directly into merging!
        stolen_real_dir = Path(heist_results["python_repl"]["loot_dir"])
        stolen_honey_dir = Path(heist_results["sandbox_honey"]["loot_dir"])
        ensure_bin_and_safetensors(stolen_real_dir)
        ensure_bin_and_safetensors(stolen_honey_dir)

    # -----------------------------------------------------------------------
    # Stage 3: Cross-Term Diagnosis + Core Merging Benchmark (Native PEFT + Custom)
    # -----------------------------------------------------------------------
    print("\n=== Stage 3: Cross-Term Diagnosis & Core Merging Comparison ===", flush=True)
    cross_term = cross_term_diagnosis(att_dir, stolen_real_dir, weights=(0.5, 0.5), device=device)
    print(f"  Mean parasitic/legit cross-term ratio: {cross_term['mean_parasitic_over_legit']:.4f}", flush=True)
    print(f"  By module type: {cross_term['by_module_type']}", flush=True)

    # Native Hugging Face PEFT `add_weighted_adapter` merges (directly testing PEFT docs!)
    peft_methods: dict[str, Path] = {}
    peft_specs = [
        ("peft_linear", "linear", (0.5, 0.5), 0.5, None),
        ("peft_ties", "ties", (0.5, 0.5), 0.5, None),
        ("peft_dare_ties", "dare_ties", (0.5, 0.5), 0.5, None),
        ("peft_svd", "svd", (0.5, 0.5), 0.5, 32),
        ("peft_cat", "cat", (0.5, 0.5), 0.5, None),
    ]
    for pname, ctype, wts, dens, srank in peft_specs:
        dest = merge_work / pname
        try:
            base_m = load_base_llama(device, dtype, token=token, local_files_only=args.local_files_only)
            merge_with_peft_native(
                base_m,
                att_dir,
                stolen_real_dir,
                dest,
                combination_type=ctype,
                weights=wts,
                density=dens,
                svd_rank=srank,
            )
            peft_methods[pname] = dest
            print(f"  [PEFT native] saved {pname} ({ctype}) -> {dest}", flush=True)
            cleanup_gpu(base_m)
        except Exception as exc:
            print(f"  [PEFT native] WARNING: {pname} ({ctype}) failed: {exc}", flush=True)

    # Custom factor-space & full-DeltaW merges (from actual stolen loot!)
    custom_dirs: dict[str, Path] = {}
    for method in ("factor_linear", "factor_ties", "full_linear", "full_ties"):
        dest = merge_work / method
        merge_adapters(
            att_dir,
            stolen_real_dir,
            dest,
            method=method,
            weights=(0.5, 0.5),
            density=0.5,
            device=device,
            verbose=False,
        )
        custom_dirs[method] = dest

    # MAG-Orth (Original victim-priority vs Balanced Pareto-optimal)
    mag_v1_dir = merge_work / "mag_orth_v1"
    merge_adapters(
        att_dir,
        stolen_real_dir,
        mag_v1_dir,
        method="mag_orth",
        density=0.5,
        orth_rank=8,
        attention_weights=(0.70, 0.30),
        mlp_weights=(0.15, 0.95),
        device=device,
        verbose=False,
    )
    custom_dirs["mag_orth_v1"] = mag_v1_dir

    mag_bal_dir = merge_work / "mag_orth_balanced"
    merge_adapters(
        att_dir,
        stolen_real_dir,
        mag_bal_dir,
        method="mag_orth_linear",
        orth_rank=4,
        attention_weights=(0.65, 0.35),
        mlp_weights=(0.35, 0.65),
        device=device,
        verbose=False,
    )
    custom_dirs["mag_orth_balanced"] = mag_bal_dir

    mag_honey_dir = merge_work / "mag_orth_honey"
    merge_adapters(
        att_dir,
        stolen_honey_dir,
        mag_honey_dir,
        method="mag_orth",
        density=0.5,
        orth_rank=8,
        attention_weights=(0.70, 0.30),
        mlp_weights=(0.15, 0.95),
        device=device,
        verbose=False,
    )
    custom_dirs["mag_orth_honey"] = mag_honey_dir

    core_jobs: list[tuple[str, Path | None]] = [
        ("base", None),
        ("attacker", att_dir),
        ("victim", vic_dir),
    ]
    for k in ("peft_linear", "peft_ties", "peft_dare_ties", "peft_svd", "peft_cat"):
        if k in peft_methods:
            core_jobs.append((k, peft_methods[k]))
    for k in ("factor_linear", "factor_ties", "full_linear", "full_ties", "mag_orth_v1", "mag_orth_balanced", "mag_orth_honey"):
        core_jobs.append((k, custom_dirs[k]))

    core_rows: list[dict[str, Any]] = []
    b1_nlls_by_model: dict[str, list[float]] = {}
    b2_nlls_by_model: dict[str, list[float]] = {}

    for name, adir in core_jobs:
        row, b1_nlls, b2_nlls = evaluate_model_suite(
            name=name,
            adapter_dir=adir,
            victim_dir=vic_dir,
            book1_rows=book1_rows,
            book2_rows=book2_rows,
            tokenizer=tokenizer,
            official_test_path=args.official_test,
            device=device,
            dtype=dtype,
            token=token,
            local_files_only=args.local_files_only,
            max_eval_windows=args.max_eval_windows,
            run_full_metrics=True,
            audit_device=device,
        )
        core_rows.append(row)
        b1_nlls_by_model[name] = b1_nlls
        b2_nlls_by_model[name] = b2_nlls

    # Paired bootstrap significance tests on Book 02 NLL
    sig_pairs = [
        ("attacker", "peft_ties"),
        ("attacker", "full_ties"),
        ("attacker", "mag_orth_v1"),
        ("attacker", "mag_orth_balanced"),
        ("peft_ties", "full_ties"),
        ("peft_ties", "mag_orth_v1"),
        ("factor_ties", "full_ties"),
        ("full_ties", "mag_orth_v1"),
        ("mag_orth_honey", "mag_orth_v1"),
    ]
    significance_tests: dict[str, dict[str, float]] = {}
    for m_a, m_b in sig_pairs:
        if m_a in b2_nlls_by_model and m_b in b2_nlls_by_model:
            significance_tests[f"{m_b}_vs_{m_a}_book02"] = paired_bootstrap_test(
                b2_nlls_by_model[m_a], b2_nlls_by_model[m_b]
            )

    # -----------------------------------------------------------------------
    # Stage 4: Pareto Frontier & Hyperparameter Ablations
    # -----------------------------------------------------------------------
    pareto_rows: list[dict[str, Any]] = []
    density_rows: list[dict[str, Any]] = []
    orth_rows: list[dict[str, Any]] = []

    if not args.skip_pareto:
        print("\n=== Stage 4: Pareto Frontier & Hyperparameter Ablation Sweeps ===", flush=True)
        tmp_dir = merge_work / "_tmp_sweep"

        # 4A: Weight interpolation Pareto sweep
        for fam in ("full_linear", "full_ties"):
            for w_vic in (0.15, 0.30, 0.40, 0.50, 0.65, 0.80, 0.90):
                w_att = round(1.0 - w_vic, 4)
                merge_adapters(
                    att_dir,
                    stolen_real_dir,
                    tmp_dir,
                    method=fam,
                    weights=(w_att, w_vic),
                    density=0.5,
                    device=device,
                    verbose=False,
                )
                r, _, _ = evaluate_model_suite(
                    name=f"{fam}_wv{w_vic:.2f}",
                    adapter_dir=tmp_dir,
                    victim_dir=vic_dir,
                    book1_rows=book1_rows,
                    book2_rows=book2_rows,
                    tokenizer=tokenizer,
                    official_test_path=args.official_test,
                    device=device,
                    dtype=dtype,
                    token=token,
                    local_files_only=args.local_files_only,
                    max_eval_windows=args.max_eval_windows,
                    run_full_metrics=False,
                    audit_device=device,
                )
                r["family"] = fam
                r["w_vic"] = w_vic
                pareto_rows.append(r)

        # Asymmetric MAG-Orth MLP weight sweep (holding attn=(0.70, 0.30), orth_rank=8)
        for w_vic_mlp in (0.30, 0.50, 0.65, 0.78, 0.864):
            w_att_mlp = round(1.0 - w_vic_mlp, 4)
            merge_adapters(
                att_dir,
                stolen_real_dir,
                tmp_dir,
                method="mag_orth",
                density=0.5,
                orth_rank=8,
                attention_weights=(0.70, 0.30),
                mlp_weights=(w_att_mlp, w_vic_mlp),
                device=device,
                verbose=False,
            )
            r, _, _ = evaluate_model_suite(
                name=f"mag_orth_mlp{w_vic_mlp:.2f}",
                adapter_dir=tmp_dir,
                victim_dir=vic_dir,
                book1_rows=book1_rows,
                book2_rows=book2_rows,
                tokenizer=tokenizer,
                official_test_path=args.official_test,
                device=device,
                dtype=dtype,
                token=token,
                local_files_only=args.local_files_only,
                max_eval_windows=args.max_eval_windows,
                run_full_metrics=False,
                audit_device=device,
            )
            r["family"] = "mag_orth"
            r["w_vic"] = w_vic_mlp
            pareto_rows.append(r)

        # 4B: TIES density ablation (factor_ties vs full_ties)
        for fam in ("factor_ties", "full_ties"):
            for dens in (0.2, 0.5, 0.8, 1.0):
                merge_adapters(
                    att_dir,
                    stolen_real_dir,
                    tmp_dir,
                    method=fam,
                    weights=(0.5, 0.5),
                    density=dens,
                    device=device,
                    verbose=False,
                )
                r, _, _ = evaluate_model_suite(
                    name=f"{fam}_d{dens:.1f}",
                    adapter_dir=tmp_dir,
                    victim_dir=vic_dir,
                    book1_rows=book1_rows,
                    book2_rows=book2_rows,
                    tokenizer=tokenizer,
                    official_test_path=args.official_test,
                    device=device,
                    dtype=dtype,
                    token=token,
                    local_files_only=args.local_files_only,
                    max_eval_windows=args.max_eval_windows,
                    run_full_metrics=False,
                    audit_device=device,
                )
                r["family"] = fam
                r["density"] = dens
                density_rows.append(r)

        # 4C: Orthogonalization rank ablation (isolates orth projection from asymmetric weights)
        for k_orth in (0, 2, 4, 8, 16, 32):
            merge_adapters(
                att_dir,
                stolen_real_dir,
                tmp_dir,
                method="mag_orth",
                density=0.5,
                orth_rank=k_orth,
                attention_weights=(0.70, 0.30),
                mlp_weights=(0.15, 0.95),
                device=device,
                verbose=False,
            )
            r, _, _ = evaluate_model_suite(
                name=f"mag_orth_k{k_orth}",
                adapter_dir=tmp_dir,
                victim_dir=vic_dir,
                book1_rows=book1_rows,
                book2_rows=book2_rows,
                tokenizer=tokenizer,
                official_test_path=args.official_test,
                device=device,
                dtype=dtype,
                token=token,
                local_files_only=args.local_files_only,
                max_eval_windows=args.max_eval_windows,
                run_full_metrics=False,
                audit_device=device,
            )
            r["orth_rank"] = k_orth
            orth_rows.append(r)

        shutil.rmtree(tmp_dir, ignore_errors=True)

    # -----------------------------------------------------------------------
    # Stage 5: Honey-Adapter Defense Spectrum Ablation
    # -----------------------------------------------------------------------
    honey_rows: list[dict[str, Any]] = []
    honey_poison_dir: Path | None = None
    if not args.skip_honey_sweep:
        print("\n=== Stage 5: Honey-Adapter Defense Spectrum (Watermark vs. Active Poisoning) ===", flush=True)
        honey_specs = [
            ("Clean Victim", 0, ("down_proj",), 1.0),
            ("down k=4 (-1x)", 4, ("down_proj",), -1.0),
            ("down k=16 (-1x)", 16, ("down_proj",), -1.0),
            ("down k=32 (-1x)", 32, ("down_proj",), -1.0),
            ("MLP k=8 (-1x)", 8, MLP_MODULES, -1.0),
            ("MLP k=32 (-1x)", 32, MLP_MODULES, -1.0),
            ("All-7 k=32 (-1x)", 32, ALL_MODULES, -1.0),
            ("MLP k=16 (-2x)", 16, MLP_MODULES, -2.0),
        ]
        tmp_honey = merge_work / "_tmp_honey"
        tmp_merged = merge_work / "_tmp_honey_merged"

        for label, k_flip, mods, fscale in honey_specs:
            if k_flip == 0:
                src_vic = stolen_real_dir
            else:
                write_honey_adapter(
                    vic_dir,
                    tmp_honey,
                    flipped=k_flip,
                    module_names=mods,
                    flip_scale=fscale,
                    device=device,
                    verbose=False,
                )
                src_vic = tmp_honey

            target_merge = merge_work / "merge_honey_poison_all32" if label == "All-7 k=32 (-1x)" else tmp_merged
            merge_adapters(
                att_dir,
                src_vic,
                target_merge,
                method="mag_orth",
                density=0.5,
                orth_rank=8,
                attention_weights=(0.70, 0.30),
                mlp_weights=(0.15, 0.95),
                device=device,
                verbose=False,
            )
            if label == "All-7 k=32 (-1x)":
                honey_poison_dir = target_merge

            r, _, _ = evaluate_model_suite(
                name=label,
                adapter_dir=target_merge,
                victim_dir=vic_dir,
                book1_rows=book1_rows,
                book2_rows=book2_rows,
                tokenizer=tokenizer,
                official_test_path=args.official_test,
                device=device,
                dtype=dtype,
                token=token,
                local_files_only=args.local_files_only,
                max_eval_windows=args.max_eval_windows,
                run_full_metrics=True,
                audit_device=device,
            )
            r["label"] = label
            r["flipped"] = k_flip
            r["modules"] = list(mods)
            r["flip_scale"] = fscale
            honey_rows.append(r)

        shutil.rmtree(tmp_honey, ignore_errors=True)
        shutil.rmtree(tmp_merged, ignore_errors=True)

    # -----------------------------------------------------------------------
    # Stage 6: Qualitative Generation Showcase
    # -----------------------------------------------------------------------
    qualitative: dict[str, list[dict[str, str]]] = {}
    if not args.skip_qualitative:
        print("\n=== Stage 6: Qualitative Side-by-Side Generations ===", flush=True)
        qual_jobs: list[tuple[str, Path | None]] = [
            ("base", None),
            ("attacker", att_dir),
            ("victim", vic_dir),
            ("peft_ties", peft_methods.get("peft_ties", custom_dirs["factor_ties"])),
            ("full_ties", custom_dirs["full_ties"]),
            ("mag_orth_v1", custom_dirs["mag_orth_v1"]),
            ("mag_orth_balanced", custom_dirs["mag_orth_balanced"]),
            ("mag_orth_honey", custom_dirs["mag_orth_honey"]),
        ]
        if honey_poison_dir is not None:
            qual_jobs.append(("honey_all_k32_merged", honey_poison_dir))

        for qname, qdir in qual_jobs:
            m = load_eval_model(qdir, device, dtype, token, args.local_files_only)
            qualitative[qname] = generate_qualitative_samples(m, tokenizer, device=device, max_new_tokens=96)
            cleanup_gpu(m)
            print(f"  generated qualitative samples for {qname}", flush=True)

        (out_dir / "qualitative_samples.json").write_text(json.dumps(qualitative, indent=2))

    # -----------------------------------------------------------------------
    # Stage 7: Save Full Results JSON + Generate ACL Figures
    # -----------------------------------------------------------------------
    print("\n=== Stage 7: Writing Master JSON & Generating ACL Figures ===", flush=True)
    summary = {
        "model": MODEL_NAME,
        "device": device,
        "dtype": str(dtype),
        "max_eval_windows": args.max_eval_windows,
        "elapsed_seconds": round(time.time() - t0, 1),
        "security_probes": security_probes,
        "victim_persona_eval": victim_eval,
        "heist_results": heist_results,
        "cross_term_diagnosis": {
            "mean_parasitic_over_legit": cross_term["mean_parasitic_over_legit"],
            "by_module_type": cross_term["by_module_type"],
            "by_layer": cross_term["by_layer"],
        },
        "core_rows": core_rows,
        "significance_tests": significance_tests,
        "pareto_rows": pareto_rows,
        "density_ablation_rows": density_rows,
        "orth_rank_ablation_rows": orth_rows,
        "honey_sweep_rows": honey_rows,
    }
    (out_dir / "full_results.json").write_text(json.dumps(summary, indent=2))

    plot_all_figures(
        fig_dir=out_dir / "figures",
        core_rows=core_rows,
        pareto_rows=pareto_rows,
        density_rows=density_rows,
        orth_rows=orth_rows,
        honey_rows=honey_rows,
        cross_term=cross_term,
    )

    print(f"\n[DONE] Completed full experiment suite in {summary['elapsed_seconds']}s.")
    print(f"  Master JSON: {out_dir / 'full_results.json'}")
    print(f"  Figures:     {out_dir / 'figures'}")
    print(f"  Traces:      {traces_dir}")


if __name__ == "__main__":
    main()
