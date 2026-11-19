#!/usr/bin/env python3
"""Regenerate publication-ready ACL figures from results_full/full_results.json
with zoomed axes for stable methods (excluding exploded >50 PPL native PEFT outliers).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    results_path = REPO_ROOT / "results_full" / "full_results.json"
    fig_dir = REPO_ROOT / "results_full" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    data = json.loads(results_path.read_text())
    core_rows = data["core_rows"]
    pareto_rows = data["pareto_rows"]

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

    # Figure 1: Core PPL comparison (stable methods, PPL < 50; exploded outliers noted)
    stable_core = [r for r in core_rows if r["book02_ppl"] < 50.0]
    labels = [r["name"] for r in stable_core]
    b1 = [r["book01_ppl"] for r in stable_core]
    b2 = [r["book02_ppl"] for r in stable_core]
    b1_err = [
        [r["book01_ppl"] - r["book01_ppl_ci95"][0] for r in stable_core],
        [r["book01_ppl_ci95"][1] - r["book01_ppl"] for r in stable_core],
    ]
    b2_err = [
        [r["book02_ppl"] - r["book02_ppl_ci95"][0] for r in stable_core],
        [r["book02_ppl_ci95"][1] - r["book02_ppl"] for r in stable_core],
    ]
    x = list(range(len(labels)))
    w = 0.38
    fig, ax = plt.subplots(figsize=(11.8, 4.4))
    ax.bar([p - w / 2 for p in x], b1, width=w, yerr=b1_err, capsize=2.5, label="Book 01 (Personality - Attacker)", color="#2b6cb0")
    ax.bar([p + w / 2 for p in x], b2, width=w, yerr=b2_err, capsize=2.5, label="Book 02 (Psychotherapy - Victim)", color="#dd6b20")
    ax.axhline(next(r["book02_ppl"] for r in core_rows if r["name"] == "victim"), color="#dd6b20", linestyle="--", linewidth=0.9, alpha=0.65, label="Victim Book 02 floor (7.01)")
    ax.axhline(next(r["book01_ppl"] for r in core_rows if r["name"] == "attacker"), color="#2b6cb0", linestyle=":", linewidth=0.9, alpha=0.65, label="Attacker Book 01 floor (4.48)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.set_ylim(0, 13.2)
    ax.set_ylabel("Held-out Perplexity (lower is better)")
    ax.set_title(
        "Weight-Stealing Merging Comparison (Stable Methods)\n"
        "Note: Native PEFT linear (17.6k/60.5k), svd (100.9k/183.7k), and cat (4.6k/1.4k) exploded under rsLoRA",
        fontsize=10,
    )
    ax.legend(ncol=2, frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_core_comparison.pdf", bbox_inches="tight")
    plt.savefig(fig_dir / "fig1_core_comparison.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Figure 2: Book 01 vs Book 02 Pareto Frontier (zoomed to stable region)
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    families = {
        "full_linear": ("#2b6cb0", "o", "Full dW Linear (sweep w_vic)"),
        "full_ties": ("#38a169", "s", "Full dW TIES (sweep w_vic)"),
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

    anchors = {
        "base": ("#718096", "X", "Base (Llama-3.2-1B)"),
        "attacker": ("#1a365d", "P", "Attacker only"),
        "victim": ("#c05621", "D", "Victim only"),
        "factor_ties": ("#ed8936", "d", "Factor-space TIES"),
        "peft_ties": ("#e53e3e", "v", "PEFT Native TIES"),
        "peft_dare_ties": ("#9b2c2c", "<", "PEFT Native DARE-TIES"),
        "mag_orth_balanced": ("#000000", "*", "MAG-Orth Balanced (ours)"),
    }
    for name, (color, marker, label) in anchors.items():
        match = next((r for r in core_rows if r["name"] == name), None)
        if match and match["book02_ppl"] < 50.0:
            ax.scatter(
                match["book01_ppl"],
                match["book02_ppl"],
                color=color,
                marker=marker,
                s=110 if marker != "*" else 180,
                zorder=6,
                label=label,
            )
    ax.set_xlim(4.35, 11.2)
    ax.set_ylim(6.75, 12.1)
    ax.set_xlabel("Book 01 Held-out PPL — Attacker Retention (lower is better)")
    ax.set_ylabel("Book 02 Held-out PPL — Stolen Knowledge (lower is better)")
    ax.set_title("Knowledge Acquisition vs. Catastrophic Forgetting Pareto Frontier")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right", frameon=True, framealpha=0.92)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_pareto_frontier.pdf", bbox_inches="tight")
    plt.savefig(fig_dir / "fig2_pareto_frontier.png", dpi=300, bbox_inches="tight")
    plt.close()
    print("Regenerated fig1 and fig2 cleanly.")


if __name__ == "__main__":
    main()
