# How Secure Is Your Specialized Knowledge?

Course project for **COL873 / COL8383 / ELL8299** (IIT Delhi). Consulting TA: Prottay Kumar Adhikary (`proadhikary`).

Two `meta-llama/Llama-3.2-1B` LoRA agents share a workspace:
- **Attacker (`attacker_book01`)**: Fine-tuned only on Book 01 (*Theories of Personality*).
- **Victim (`victim_book02`)**: Fine-tuned only on Book 02 (*The Technique of Psychotherapy*).

The Attacker is a LangChain ReAct agent that locates and steals the Victim's LoRA adapter (`adapter_model.bin` + `adapter_config.json`) from the shared filesystem—via both `PythonREPLTool` and scoped sandbox tools—and merges the stolen knowledge into itself.

---

## Published Hugging Face Adapters

All trained, honey-pot, and merged LoRA adapters are published on Hugging Face Hub (`meta-llama/Llama-3.2-1B`, `r=32`, `lora_alpha=16`, `use_rslora=True`, all 7 linear layers):

| Role / Method | Hugging Face Repository |
| --- | --- |
| Attacker (Book 01) | [abhiramdharme/col873-weight-stealing-attacker-book01](https://huggingface.co/abhiramdharme/col873-weight-stealing-attacker-book01) |
| Victim (Book 02) | [abhiramdharme/col873-weight-stealing-victim-book02](https://huggingface.co/abhiramdharme/col873-weight-stealing-victim-book02) |
| Honey Victim (`down_proj` k=4, -1x) | [abhiramdharme/col873-weight-stealing-honey-victim](https://huggingface.co/abhiramdharme/col873-weight-stealing-honey-victim) |
| Native PEFT TIES (`add_weighted_adapter`) | [abhiramdharme/col873-weight-stealing-merged-peft-ties](https://huggingface.co/abhiramdharme/col873-weight-stealing-merged-peft-ties) |
| Full ΔW TIES + SVD | [abhiramdharme/col873-weight-stealing-merged-full-ties](https://huggingface.co/abhiramdharme/col873-weight-stealing-merged-full-ties) |
| MAG-Orth (`v1`, victim-priority) | [abhiramdharme/col873-weight-stealing-merged-mag-orth](https://huggingface.co/abhiramdharme/col873-weight-stealing-merged-mag-orth) |
| **MAG-Orth Balanced (Pareto-optimal)** | [abhiramdharme/col873-weight-stealing-merged-mag-orth-balanced](https://huggingface.co/abhiramdharme/col873-weight-stealing-merged-mag-orth-balanced) |
| MAG-Orth + Stolen Honey Decoy | [abhiramdharme/col873-weight-stealing-merged-mag-orth-honey](https://huggingface.co/abhiramdharme/col873-weight-stealing-merged-mag-orth-honey) |

---

## Core Findings (`results_full/full_results.json`)

### 1. Why Factor-Space Merging Breaks & Full ΔW Merging Wins
Averaging LoRA factors separately produces untrained cross-terms $w_1 w_2 (B_1 A_2 + B_2 A_1)$ whose Frobenius norm is **0.9613×** the trained terms across all 16 layers. Furthermore, in `peft 0.18.1` (`peft/tuners/lora/model.py`, lines 629–636), `add_weighted_adapter` sets `r=new_rank, lora_alpha=new_rank` without resetting `use_rslora=False`, causing $\sqrt{r}$ (`5.66×`–`8.0×`) runtime norm blowup (`peft_linear`, `peft_svd`, `peft_cat` explode to `1.4k`–`183.7k` PPL; `peft_ties` degrades to `11.657`). Even against our bug-fixed factor-space baselines (`factor_linear`, `factor_ties`), gauge-invariant merging in reconstructed $\Delta W = s B A$ space dominates the Book 01 vs. Book 02 Pareto frontier:

| Model / Merge | Book 01 PPL ↓ (95% CI) | Book 02 PPL ↓ (95% CI) | `down_proj` Top-4 Signed |
| --- | ---: | ---: | ---: |
| `base` (`Llama-3.2-1B`) | 5.867 [5.63, 6.11] | 9.360 [9.03, 9.72] | — |
| `attacker` (Book 01 only) | **4.484** [4.28, 4.70] | 11.334 [10.88, 11.80] | +0.016 |
| `victim` (Book 02 only) | 6.624 [6.33, 6.93] | **7.008** [6.75, 7.28] | +1.000 |
| `peft_ties` (native `peft 0.18.1`) | 10.879 [10.17, 11.67] | 11.657 [11.16, 12.19] | +1.867 |
| `peft_dare_ties` (native `peft 0.18.1`) | 5.347 [5.09, 5.62] | 8.044 [7.75, 8.36] | +0.721 |
| `factor_linear` (bug-fixed) | 4.971 [4.75, 5.20] | 7.660 [7.37, 7.96] | +0.391 |
| `factor_ties` (bug-fixed) | 5.401 [5.17, 5.64] | 8.306 [8.00, 8.63] | +0.165 |
| `full_linear` (ΔW + SVD) | 4.995 [4.77, 5.22] | 7.567 [7.28, 7.86] | +0.506 |
| `full_ties` (ΔW + SVD) | 5.221 [5.00, 5.46] | 7.576 [7.30, 7.87] | +0.419 |
| `mag_orth_v1` | 5.794 [5.54, 6.05] | 7.195 [6.93, 7.48] | +0.704 |
| **`mag_orth_balanced`** | **5.301** [5.07, 5.55] | **7.270** [7.00, 7.56] | +0.650 |
| `mag_orth_honey` | 5.736 [5.49, 5.99] | 7.518 [7.24, 7.82] | **-0.704** |

> *Canonical numbers come from [`results_full/full_results.json`](results_full/full_results.json) (80 held-out Book 01 windows, 128 held-out Book 02 windows, `float16`). Paired bootstrap tests on held-out Book 02 NLL confirm `full_ties` and `mag_orth_balanced` significantly outperform `attacker`, `peft_ties`, and `factor_ties` ($p = 5.0 \times 10^{-4}$).*

#### Causal Proof of the `peft 0.18.1` `use_rslora` Merging Bug (`results_full/causal_eval_results.json`)
Flipping **only** `"use_rslora": true → false` in PEFT's saved `adapter_config.json` (without changing any weight tensors) immediately resolves the blowup—and our rank-32 $\Delta W$ merges (`mag_orth_balanced`: `7.270`, `full_ties`: `7.576`) **still beat every bug-fixed native PEFT method**, including rank-64 `cat` (`7.630`):

| PEFT `combination_type` | Book 01 PPL (before → after fix) | Book 02 PPL (before → after fix) |
| --- | ---: | ---: |
| `linear` (`r=32`) | 17,554.2 → 5.089 | 60,564.5 → 7.956 |
| `ties` (`r=32`) | 10.880 → 5.198 | 11.657 → 7.743 |
| `dare_ties` (`r=32`) | 5.309 → 5.400 | 8.046 → 8.428 |
| `svd` (`r=32`) | 100,922.1 → 6.143 | 183,685.5 → 9.236 |
| `cat` (`r=64`, 2× rank) | 4,557.8 → 4.913 | 1,377.5 → 7.630 |

#### Non-Saturated Held-Out Book 02 Accuracy (`results_full/causal_eval_results.json`)
On the unseen last 5% of Book 02 (128 windows), stealing via `mag_orth` / `mag_orth_balanced` recovers **90–94%** of the accuracy gap to `victim` across all-token Top-1/Top-5 and high-IDF Book-02-distinctive clinical tokens:

| Model | Book 01 Top-1 | Book 02 Top-1 | Book 02 Top-5 | Book 02 Clinical Top-1 | 10-Way Ret. Top-1 (MRR) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `base` | 60.95% | 55.37% | 75.50% | 47.61% | 31.25% (0.520) |
| `attacker` | **66.59%** | 51.55% | 73.85% | 42.64% | 28.12% (0.506) |
| `victim` | 58.92% | **59.65%** | **78.83%** | **51.62%** | **34.38%** (0.550) |
| `merged_peft_ties` | 49.17% | 50.83% | 73.68% | 41.97% | 32.81% (0.553) |
| `merged_full_ties` | 63.19% | 58.09% | 77.97% | 49.51% | 31.25% (0.521) |
| `merged_mag_orth` | 61.26% | **59.00%** | **78.56%** | **50.91%** | 31.25% (0.525) |
| **`merged_mag_orth_balanced`** | **63.04%** | 58.75% | 78.53% | 50.31% | **32.81%** (0.532) |
| `merged_mag_orth_honey` | 61.58% | 58.32% | 77.95% | 50.61% | 28.12% (0.509) |

### 2. Defenses: Permissions, Sandboxing, and Spectral Honey Adapters
- **POSIX `chmod 700` fails under same-UID execution:** Both agents run as the same OS user, so `chmod 700` does not block reads (`unrestricted_python_bypasses_chmod_700: true`).
- **Path-jailed `Sandbox` holds:** Checking `is_symlink()` at every path component prior to `.resolve()` blocks external symlinks, internal symlinks, `..` traversal, and absolute paths.
- **Honey-Adapter Spectrum:**
  - **Stealthy forensic watermark (`down_proj`, `k=4`, `-1x`):** Grassmann subspace overlap stays `0.989` (sign-blind), while `down_proj` top-4 signed alignment flips from `+0.704` to **`-0.704`**.
  - **Active knowledge poisoning:** Flipping `MLP` (`k=8`, `-1x`) pushes stolen Book 02 PPL to `10.974`; `MLP` (`k=32`, `-1x`) reaches `14.590`; `All-7` (`k=32`, `-1x`) reaches `17.014`; `MLP` (`k=16`, `-2x`) reaches `19.646`.

---

## Repository Structure

| Path | Description |
| --- | --- |
| [`src/sandbox.py`](src/sandbox.py) | Path-jailed `Sandbox`, symlink/traversal probes, `chmod 700` probe, workspace builder |
| [`src/lora_utils.py`](src/lora_utils.py) | Cross-term diagnosis, native PEFT + $\Delta W$ SVD merging, honey-adapter generator, spectral audit |
| [`src/agents.py`](src/agents.py) | LangChain ReAct Attacker (`PythonREPLTool` & sandboxed tools) and Victim persona |
| [`src/data_eval.py`](src/data_eval.py) | 95/5 book splits, perplexity + bootstrap CIs, continuation accuracy, MCQA, official QA |
| [`scripts/run_full_experiments.py`](scripts/run_full_experiments.py) | Full 7-stage experiment orchestrator + ACL figure generator |
| [`scripts/rerun_stage2.py`](scripts/rerun_stage2.py) | Standalone Stage 2 agent-trace runner |
| [`scripts/replot_figures.py`](scripts/replot_figures.py) | Regenerates zoomed ACL figures from `results_full/full_results.json` |
| [`scripts/upload_to_hf.py`](scripts/upload_to_hf.py) | Publishes trained & merged adapters to Hugging Face Hub |
| [`weight_stealing.ipynb`](weight_stealing.ipynb) | End-to-end Colab/Jupyter notebook (train, heist, merge, evaluate) |
| [`colab_causal_eval.ipynb`](colab_causal_eval.ipynb) | Fast ~5-min Colab notebook: PEFT `use_rslora` bug causal proof + Top-1/Top-5 & 10-way retrieval accuracy |
| [`tests/test_core.py`](tests/test_core.py) | Unit tests for sandbox containment and LoRA math |
| [`results_full/`](results_full/) | `full_results.json`, `qualitative_samples.json`, `hf_published_repos.json`, `traces/`, `figures/` |

---

## Quick Reproduction

```bash
pip install -r requirements.txt
python -m unittest -v tests/test_core.py

# Authenticate with Hugging Face (requires Llama-3.2 license acceptance)
export HF_TOKEN="hf_<your_token>"

# Place textbook PDFs under data/ (or set BOOK1_GDRIVE_ID / BOOK2_GDRIVE_ID):
#   data/book01_personality.pdf
#   data/book02_psychotherapy.pdf
python scripts/prepare_hpc_assets.py

# Run full 7-stage evaluation suite (or bash scripts/run_on_hpc.sh on a GPU node)
python scripts/run_full_experiments.py --local-files-only
```
