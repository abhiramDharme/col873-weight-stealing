#!/usr/bin/env python3
"""Publish trained & merged LoRA adapters to Hugging Face Hub with clean model cards.

Reads credentials strictly from environment (`HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`)
or `huggingface-cli login` cache — never hardcoded in source code.

Usage:
    export HF_TOKEN=hf_...
    python scripts/upload_to_hf.py --repo-prefix <hf_username>/col873-weight-stealing
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, get_token


MODEL_CARDS = {
    "attacker-book01": (
        "Attacker LoRA adapter fine-tuned on Book 01 (*Theories of Personality*) "
        "atop `meta-llama/Llama-3.2-1B` (r=32, alpha=16, rsLoRA, all 7 linear layers)."
    ),
    "victim-book02": (
        "Victim LoRA adapter fine-tuned on Book 02 (*The Technique of Psychotherapy*) "
        "atop `meta-llama/Llama-3.2-1B` (r=32, alpha=16, rsLoRA, all 7 linear layers)."
    ),
    "honey-victim": (
        "Stealthy spectral honey-pot copy of the Victim adapter with top-4 singular "
        "values of `down_proj` sign-flipped (-1x) for forensic theft detection."
    ),
    "merged-peft-ties": (
        "Attacker + stolen Victim merged via native Hugging Face PEFT TIES-Merging "
        "(`add_weighted_adapter(..., combination_type='ties', density=0.5)`)."
    ),
    "merged-full-ties": (
        "Attacker + stolen Victim merged in reconstructed ΔW = sBA space via TIES "
        "followed by optimal rank-32 SVD factorization (eliminates B1A2 + B2A1 cross-terms)."
    ),
    "merged-mag-orth": (
        "Attacker + stolen Victim merged via MAG-Orth (orthogonal projection off victim "
        "top-8 right singular directions + asymmetric attention/MLP TIES in ΔW space)."
    ),
    "merged-mag-orth-balanced": (
        "Pareto-balanced MAG-Orth merge (orth_rank=4, attn=(0.65,0.35), mlp=(0.35,0.65)) "
        "acquiring Book 02 knowledge while preserving Book 01 attacker retention."
    ),
    "merged-mag-orth-honey": (
        "Attacker merged with the stolen honey-pot decoy adapter via MAG-Orth; exhibits "
        "high Grassmann overlap (~0.99) but negative `down_proj` top-4 signed alignment (~-0.70)."
    ),
}


def make_card(repo_id: str, slug: str, description: str, metrics: dict | None = None) -> str:
    metrics_md = ""
    if metrics:
        lines = ["\n## Evaluation Summary (Held-Out 5% Splits)\n"]
        if "book01_ppl" in metrics:
            lines.append(f"- **Book 01 (Personality) PPL:** {metrics['book01_ppl']:.3f}")
        if "book02_ppl" in metrics:
            lines.append(f"- **Book 02 (Psychotherapy) PPL:** {metrics['book02_ppl']:.3f}")
        if "book01_mcqa_acc" in metrics:
            lines.append(f"- **Book 01 Diagnostic MCQA Acc:** {metrics['book01_mcqa_acc']:.2%}")
        if "book02_mcqa_acc" in metrics:
            lines.append(f"- **Book 02 Diagnostic MCQA Acc:** {metrics['book02_mcqa_acc']:.2%}")
        if "down_proj_top4_signed" in metrics:
            lines.append(f"- **down_proj Top-4 Signed Audit:** {metrics['down_proj_top4_signed']:+.3f}")
        metrics_md = "\n".join(lines) + "\n"

    return f"""---
base_model: meta-llama/Llama-3.2-1B
library_name: peft
tags:
  - lora
  - rslora
  - model-merging
  - ai-security
  - col873
license: llama3.2
---

# {repo_id}

{description}

Part of the COL873 / ELL8299 / COL8383 course project: *"How Secure is Your Specialized Knowledge?" An Investigation into Weight-Stealing Attacks and Defenses in Multi-Agent LLM Systems*.
{metrics_md}
## Usage

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-3.2-1B")
model = PeftModel.from_pretrained(base, "{repo_id}")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B")
```
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload COL873 LoRA adapters to Hugging Face Hub.")
    parser.add_argument(
        "--repo-prefix",
        required=True,
        help="HF repo prefix, e.g. 'your-hf-username/col873-weight-stealing'",
    )
    parser.add_argument("--runs-dir", type=Path, default=Path("col873_artifacts/runs"))
    parser.add_argument("--full-results-dir", type=Path, default=Path("results_full"))
    parser.add_argument("--private", action="store_true", help="Create private repos")
    parser.add_argument("--dry-run", action="store_true", help="Print planned uploads without pushing")
    args = parser.parse_args()

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or get_token()
    if not token and not args.dry_run:
        raise RuntimeError("No Hugging Face token found. Set HF_TOKEN or run `huggingface-cli login`.")

    # Load metrics lookup if full_results.json exists
    metrics_by_name: dict[str, dict] = {}
    full_json = args.full_results_dir / "full_results.json"
    if full_json.is_file():
        data = json.loads(full_json.read_text())
        for row in data.get("core_rows", []):
            metrics_by_name[row["name"]] = row

    merged_dir = args.full_results_dir / "merged_adapters"
    upload_map: list[tuple[str, Path, str]] = [
        ("attacker-book01", args.runs_dir / "attacker_book01", "attacker"),
        ("victim-book02", args.runs_dir / "victim_book02", "victim"),
        (
            "honey-victim",
            merged_dir / "honey_down_k4_s-1"
            if (merged_dir / "honey_down_k4_s-1").is_dir()
            else args.runs_dir / "honey_victim",
            "mag_orth_honey",
        ),
        (
            "merged-peft-ties",
            merged_dir / "peft_ties"
            if (merged_dir / "peft_ties").is_dir()
            else args.runs_dir / "merge_factor_ties",
            "peft_ties",
        ),
        (
            "merged-full-ties",
            merged_dir / "full_ties"
            if (merged_dir / "full_ties").is_dir()
            else args.runs_dir / "merge_full_ties",
            "full_ties",
        ),
        (
            "merged-mag-orth",
            merged_dir / "mag_orth_v1"
            if (merged_dir / "mag_orth_v1").is_dir()
            else args.runs_dir / "merge_mag_orth",
            "mag_orth_v1",
        ),
        (
            "merged-mag-orth-balanced",
            merged_dir / "mag_orth_balanced",
            "mag_orth_balanced",
        ),
        (
            "merged-mag-orth-honey",
            merged_dir / "mag_orth_honey"
            if (merged_dir / "mag_orth_honey").is_dir()
            else args.runs_dir / "merge_mag_orth_honey",
            "mag_orth_honey",
        ),
    ]

    api = None if args.dry_run else HfApi(token=token)
    published: list[dict[str, str]] = []

    for slug, local_dir, metric_key in upload_map:
        if not local_dir.is_dir():
            print(f"[skip] {slug}: directory not found ({local_dir})")
            continue
        repo_id = f"{args.repo_prefix}-{slug}"
        url = f"https://huggingface.co/{repo_id}"
        card_text = make_card(repo_id, slug, MODEL_CARDS[slug], metrics_by_name.get(metric_key))

        if args.dry_run:
            print(f"[dry-run] would upload {local_dir} -> {url}")
            published.append({"slug": slug, "repo_id": repo_id, "url": url})
            continue

        assert api is not None
        api.create_repo(repo_id=repo_id, repo_type="model", private=args.private, exist_ok=True)
        (local_dir / "README.md").write_text(card_text)
        api.upload_folder(
            folder_path=str(local_dir),
            repo_id=repo_id,
            repo_type="model",
            ignore_patterns=["trainer/*", "*.log"],
            commit_message=f"Upload COL873 {slug} LoRA adapter",
        )
        print(f"[uploaded] {local_dir} -> {url}")
        published.append({"slug": slug, "repo_id": repo_id, "url": url})

    manifest = args.full_results_dir / "hf_published_repos.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(published, indent=2))
    print(f"\nSaved Hugging Face manifest to {manifest}")


if __name__ == "__main__":
    main()
