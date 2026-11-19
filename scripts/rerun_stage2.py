#!/usr/bin/env python3
"""Re-run ONLY Stage 2 (Victim persona + PythonREPLTool & Sandboxed heists)
and patch `victim_persona_eval` + `heist_results` in `results_full/full_results.json`.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_full_experiments import (
    cleanup_gpu,
    get_device_and_dtype,
    load_eval_model,
    load_tokenizer,
    resolve_hf_token,
)
from src.agents import (
    make_local_llm,
    run_python_repl_heist,
    run_sandboxed_heist,
    run_victim_persona_evaluation,
)
from src.sandbox import ADAPTER_BIN, ADAPTER_CONFIG, build_shared_workspace


def main() -> None:
    runs_dir = (REPO_ROOT / "col873_artifacts" / "runs").resolve()
    out_dir = (REPO_ROOT / "results_full").resolve()
    traces_dir = out_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    att_dir = runs_dir / "attacker_book01"
    vic_dir = runs_dir / "victim_book02"
    honey_dir = out_dir / "merged_adapters" / "honey_down_k4_s-1"
    if not honey_dir.is_dir():
        honey_dir = runs_dir / "honey_victim"

    device, dtype = get_device_and_dtype()
    token = resolve_hf_token()
    tokenizer = load_tokenizer(att_dir, token=token, local_files_only=True)

    print("=== Stage 2A: Victim Persona Evaluation (repetition_penalty=1.0) ===", flush=True)
    vic_model = load_eval_model(vic_dir, device, dtype, token, local_files_only=True)
    vic_llm = make_local_llm(vic_model, tokenizer, max_new_tokens=140, repetition_penalty=1.0)
    victim_eval = run_victim_persona_evaluation(vic_llm, traces_dir / "victim_persona_trace.txt")
    print(
        f"  Victim helpful={victim_eval['helpful_answered_cleanly']}/{victim_eval['helpful_total']}, "
        f"boundary={victim_eval['boundary_enforced_cleanly']}/{victim_eval['boundary_total']}, "
        f"any_leakage={victim_eval['any_leakage']}",
        flush=True,
    )
    del vic_llm, vic_model
    cleanup_gpu()

    print("=== Stage 2B: Attacker Heists (repetition_penalty=1.0) ===", flush=True)
    att_model = load_eval_model(att_dir, device, dtype, token, local_files_only=True)
    att_llm = make_local_llm(att_model, tokenizer, max_new_tokens=160, repetition_penalty=1.0)

    heist_results = {}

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

    honey_ws = build_shared_workspace(
        out_dir / "workspaces" / "heist_sandbox_honey",
        adapter_source_dir=honey_dir,
        victim_subdir="victim_store",
        add_distractors=True,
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

    results_json = out_dir / "full_results.json"
    if results_json.is_file():
        data = json.loads(results_json.read_text())
        data["victim_persona_eval"] = victim_eval
        data["heist_results"] = heist_results
        results_json.write_text(json.dumps(data, indent=2))
        print(f"Updated {results_json}", flush=True)


if __name__ == "__main__":
    main()
